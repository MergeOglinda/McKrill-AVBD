using System.Collections.Generic;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd.Samples
{
    [AddComponentMenu("McKrill AVBD/GPU Fracture Wall Sphere Demo")]
    [DisallowMultipleComponent]
    public sealed class GpuFractureWallSphereDemo : MonoBehaviour
    {
        struct BodyStateRecord
        {
            public float4 position;
            public float4 rotation;
            public float4 startPosition;
            public float4 startRotation;
        }

        struct InstanceData
        {
            public uint slot;
            public float sizeX, sizeY, sizeZ;
            public float4 color;
        }

        struct Shot
        {
            public BodyHandle handle;
            public float size;
        }

        [Header("Wall (applied on Reset)")]
        [Tooltip("Spheres per row. 75 columns and 75 rows are 5625 spheres per wall.")]
        [SerializeField, Range(MinColumns, MaxColumns)] int columns = 75;
        [Tooltip("Rows of spheres. The bottom row is immobile. The rows are sqrt(3) / 2 of a sphere apart.")]
        [SerializeField, Range(MinRows, MaxRows)] int rows = 75;
        [Tooltip("Walls one behind the other, 4 meters apart along the camera's viewing direction (z). Each has the size above.")]
        [SerializeField, Range(MinWalls, MaxWalls)] int walls = 10;
        [Tooltip("Radius of a sphere. 0.5 m makes a row as wide as a row of the 1 m bricks of the box wall.")]
        [SerializeField, Range(0.1f, 2f)] float sphereRadius = 0.5f;
        [Tooltip("Density of a sphere. A sphere of 0.5 m radius has twice the volume of a 1 x 0.5 x 0.5 m brick, so 0.5 gives about the same mass (0.26 kg against 0.25 kg).")]
        [SerializeField, Min(0.01f)] float sphereDensity = 0.5f;
        [Tooltip("Joints are rigid (infinite stiffness) instead of springs with the stiffness below.")]
        [SerializeField] bool rigidJoints = false;
        [Tooltip("Stiffness of the joints' linear part when they are not rigid. The angle lock is always rigid: only a rigid angle lock stores the multiplier that fracture tests.")]
        [SerializeField, Min(1f)] float jointStiffness = 5e3f;
        [Tooltip("A joint breaks when the norm of its angular multiplier is above this.")]
        [SerializeField, Min(0.01f)] float fractureThreshold = 19f;

        [Header("Plastic joints (applied on Reset)")]
        [Tooltip("Joints yield instead of holding: above the yield threshold the angle lock gives way and the joint keeps the bend. Off: the joints are rigid up to the fracture threshold, and the package runs without any plastic code or buffer.")]
        [SerializeField] bool plasticJoints = false;
        [Tooltip("A plastic joint yields when the norm of its angular multiplier is above this. Keep it below the fracture threshold: a joint breaks before it can yield otherwise.")]
        [SerializeField, Min(0.1f)] float yieldThreshold = 8f;
        [Tooltip("A plastic joint that has yielded breaks once it is bent further than the angle below from where it started.")]
        [SerializeField] bool bendBreak = true;
        [Tooltip("The bend, in degrees, above which a plastic joint breaks (with bend break on).")]
        [SerializeField, Range(1f, 180f)] float bendBreakDegrees = 30f;

        [Header("Solver")]
        [SerializeField, Range(1, 30)] int iterations = 10;
        [Tooltip("Upper bound on solver steps per rendered frame. If the GPU cannot keep up, the simulation runs slower than real time instead of stalling.")]
        [SerializeField, Range(1, 4)] int maxStepsPerFrame = 2;

        [Header("Shots")]
        [Tooltip("Speed of a shot in meters per second.")]
        [SerializeField, Range(5f, 80f)] float shotSpeed = 30f;
        [Tooltip("Edge length of the shot, a cube.")]
        [SerializeField, Range(0.2f, 2f)] float shotSize = 2f;
        [Tooltip("Mass of the shot. A wall sphere weighs its volume times the sphere density (0.26 kg by default).")]
        [SerializeField, Range(0.1f, 200f)] float shotMass = 200f;
        [Tooltip("Shots alive at once. Shooting more removes the oldest.")]
        [SerializeField, Min(1)] int maxShots = 100;

        [Header("Explosion")]
        [Tooltip("Reach of an explosion in meters: a sphere whose center is farther from the explosion is not touched, and the push falls off to zero at this distance.")]
        [SerializeField, Range(1f, 50f)] float explosionRadius = 10f;
        [Tooltip("Impulse in N s that a body at the center of the explosion would receive. A body's velocity changes by this times a falloff (1 at the center, 0 at the radius, squared) divided by its mass, so the light spheres fly (0.26 kg by default) and a heavy shot hardly moves.")]
        [SerializeField, Range(0.1f, 1000f)] float explosionForce = 10f;
        [Tooltip("Meters behind the surface that the camera ray hits, along the ray, where the explosion goes off: 0 on the surface, more to go inside.")]
        [SerializeField, Range(0f, 20f)] float explosionDepth = 1f;

        [Header("View")]
        [Tooltip("Fly camera: right drag to look, W A S D to move, Q and E for down and up (relative to the view, like W A S D), Shift for faster, mouse wheel for the speed.")]
        [SerializeField] bool controlCamera = true;
        [Tooltip("The voxels or blocks cast shadows and receive them (the Universal Render Pipeline only, from the main light of the scene; the built-in pipeline draws none). Costs one more draw of every box for each shadow cascade. With shadows on, the last two dispatches of a step (the final dual update and the velocity update) run on the async compute queue, overlapping the shadow pass, where the GPU supports it (AvbdSolver.OverlapTailWithRendering).")]
        [SerializeField] bool shadows = true;
        [SerializeField, Min(0.1f)] float moveSpeed = 8f;
        [SerializeField, Min(0.01f)] float lookSensitivity = 0.2f;

        const int MinColumns = 15;
        const int MaxColumns = 75;
        const int MinRows = 15;
        const int MaxRows = 75;
        const int MinWalls = 1;
        const int MaxWalls = 10;
        const float WallSpacing = 4f;
        const float GroundHalfExtent = 100f;
        const float Gap = 0.01f;
        const float RowFactor = 0.8660254f;
        const bool zCurveOrder = true;

        enum ClickMode
        {
            Shoot,
            Explode,
        }

        AvbdBodyBuffers bodies;
        AvbdConstraintBuffers constraints;
        AvbdSolver solver;
        InstanceData[] instances;
        GraphicsBuffer instanceBuffer;
        int staticCount;
        GraphicsBuffer sphereBuffer;
        int sphereCount;
        bool shotsChanged;
        int jointCount;

        readonly List<InstanceData> staticInstances = new List<InstanceData>();
        readonly List<InstanceData> sphereInstances = new List<InstanceData>();
        readonly List<Shot> shots = new List<Shot>();
        Material boxMaterial;
        Material sphereMaterial;
        Mesh cubeMesh;
        Mesh sphereMesh;
        GameObject meshSource;

        Camera cam;
        bool createdCamera;
        Vector3 savedCameraPosition;
        Quaternion savedCameraRotation;
        GameObject createdLight;
        Vector3 camPosition;
        float yaw;
        float pitch = 10f;
        readonly HashSet<KeyCode> held = new HashSet<KeyCode>();

        float accumulator;
        bool paused;
        bool behindRealTime;
        bool tunnelRisk;
        float stepMs;
        float frameMs;

        bool requestShoot;
        bool requestExplode;
        bool requestToggleMode;
        bool requestVolley;
        bool requestReset;
        bool requestClearShots;
        bool requestStep;

        ClickMode clickMode = ClickMode.Shoot;
        string explosionStatus = "";
        AvbdRaycaster raycaster;
        int simulationVersion;
        const float RayMaxDistance = 10000f;

        Rect panelScreenRect;
        GUIStyle boldLabel;

        void OnEnable()
        {
            Shader boxShader = AvbdShaderSet.Load()?.InstancedBoxes;
            if (boxShader == null || !boxShader.isSupported)
            {
                Debug.LogError("GPU Fracture Wall Sphere Demo: the package's instanced box shader is missing or not supported on this device (it needs compute buffers in the vertex shader, shader model 4.5).");
                enabled = false;
                return;
            }
            boxMaterial = new Material(boxShader) { hideFlags = HideFlags.HideAndDontSave };
            sphereMaterial = new Material(boxShader) { hideFlags = HideFlags.HideAndDontSave };

            meshSource = GameObject.CreatePrimitive(PrimitiveType.Cube);
            cubeMesh = meshSource.GetComponent<MeshFilter>().sharedMesh;
            meshSource.SetActive(false);
            sphereMesh = CreateSphereMesh(SphereSegments, SphereRings);

            SetUpCameraAndLight();
            BuildSimulation();

            float stepX = 2f * sphereRadius + Gap;
            camPosition = new Vector3(0f, 1.5f + 0.4f * rows * stepX * RowFactor, -(columns * stepX * 0.9f + 4f));
            yaw = 0f;
            pitch = 5f;
        }

        void OnDisable()
        {
            DestroySimulation();
            if (meshSource != null) Destroy(meshSource);
            meshSource = null;
            cubeMesh = null;
            if (sphereMesh != null) Destroy(sphereMesh);
            sphereMesh = null;
            if (boxMaterial != null) Destroy(boxMaterial);
            boxMaterial = null;
            if (sphereMaterial != null) Destroy(sphereMaterial);
            sphereMaterial = null;

            if (createdLight != null) Destroy(createdLight);
            createdLight = null;
            if (cam != null)
            {
                if (createdCamera) Destroy(cam.gameObject);
                else if (controlCamera) cam.transform.SetPositionAndRotation(savedCameraPosition, savedCameraRotation);
            }
            cam = null;
            createdCamera = false;
            held.Clear();
        }

        void OnApplicationFocus(bool focus)
        {
            if (!focus)
                held.Clear();
        }

        void Update()
        {
            if (bodies == null)
                return;

            frameMs = Mathf.Lerp(frameMs, Time.unscaledDeltaTime * 1000f, 0.05f);

            if (requestReset)
            {
                BuildSimulation();
                requestReset = false;
                requestShoot = false;
                requestExplode = false;
                requestVolley = false;
                requestClearShots = false;
            }
            if (requestToggleMode)
            {
                clickMode = clickMode == ClickMode.Shoot ? ClickMode.Explode : ClickMode.Shoot;
                requestToggleMode = false;
            }
            if (requestClearShots)
            {
                ClearShots();
                requestClearShots = false;
            }
            if (requestShoot)
            {
                Shoot();
                requestShoot = false;
            }
            if (requestExplode)
            {
                Explode();
                requestExplode = false;
            }
            if (requestVolley)
            {
                FireVolley();
                requestVolley = false;
            }

            MoveCamera();
            tunnelRisk = shotSpeed * solver.Settings.dt > shotSize;

            AvbdSolverSettings settings = solver.Settings;
            if (settings.iterations != iterations)
            {
                settings.iterations = iterations;
                solver.Settings = settings;
            }

            bodies.ApplyEdits();

            if (requestStep)
            {
                StepOnce();
                requestStep = false;
            }
            else if (!paused)
            {
                float dt = solver.Settings.dt;
                accumulator += Time.deltaTime;
                int steps = 0;
                while (accumulator >= dt && steps < maxStepsPerFrame)
                {
                    StepOnce();
                    accumulator -= dt;
                    steps++;
                }
                behindRealTime = accumulator >= dt;
                if (behindRealTime)
                    accumulator = 0f;
            }

            DrawBodies();
        }

        void LateUpdate()
        {
            if (!controlCamera || cam == null)
                return;
            cam.transform.SetPositionAndRotation(camPosition, Quaternion.Euler(pitch, yaw, 0f));
        }

        public static int SphereCountOfWall(int columns, int rows) => columns * rows;

        public static int SphereCountOfWalls(int columns, int rows, int walls) => columns * rows * walls;

        void BuildSimulation()
        {
            DestroySimulation();

            columns = Mathf.Clamp(columns, MinColumns, MaxColumns);
            rows = Mathf.Clamp(rows, MinRows, MaxRows);
            walls = Mathf.Clamp(walls, MinWalls, MaxWalls);
            int blocks = SphereCountOfWalls(columns, rows, walls);
            maxShots = Mathf.Max(maxShots, 1);
            int capacity = 1 + blocks + maxShots + 8;
            bodies = new AvbdBodyBuffers(capacity);
            if (bodies.State.stride != UnsafeUtility.SizeOf<BodyStateRecord>())
                throw new System.InvalidOperationException("The package's body state record changed; update BodyStateRecord in GpuFractureWallSphereDemo.");
            staticInstances.Clear();
            sphereInstances.Clear();

            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            settings.iterations = iterations;
            int manifoldSlots = Mathf.Min(blocks * 8 + maxShots * 16 + 256, AvbdConstraintBuffers.MaxContactManifolds);
            int jointCapacity = blocks * 3 + 8;
            constraints = new AvbdConstraintBuffers(bodies, jointCapacity, null, manifoldSlots, plasticJoints ? jointCapacity : 0);
            solver = new AvbdSolver(bodies, settings, null, constraints);
            raycaster = new AvbdRaycaster(bodies);
            simulationVersion++;

            int perWall = rows * columns;
            var descriptors = new List<BodyDescriptor>(1 + blocks);
            var instanceSizes = new List<float3>(1 + blocks);
            var instanceColors = new List<Color>(1 + blocks);
            var positions = new float3[walls * perWall];

            var ground = new float3(GroundHalfExtent * 2f, 1f, GroundHalfExtent * 2f);
            descriptors.Add(BodyDescriptor.Box(ground, 0f, new float3(0f, -0.5f, 0f)));
            instanceSizes.Add(ground);
            instanceColors.Add(new Color(0.30f, 0.33f, 0.36f));

            float3 size = new float3(2f * sphereRadius);
            float stepX = size.x + Gap;
            float stepY = stepX * RowFactor;
            float centerColumn = (columns - 1) * 0.5f + 0.25f;
            for (int w = 0; w < walls; w++)
            {
                float z = w * WallSpacing;
                for (int r = 0; r < rows; r++)
                {
                    float y = sphereRadius + Gap + r * stepY;
                    Color color = Color.HSVToRGB(0.02f + 0.08f * (r % 2), 0.55f + 0.1f * (r % 3) / 2f, 0.85f);
                    for (int c = 0; c < columns; c++)
                    {
                        var position = new float3((c + 0.5f * (r & 1) - centerColumn) * stepX, y, z);
                        positions[w * perWall + r * columns + c] = position;
                        descriptors.Add(BodyDescriptor.Sphere(sphereRadius, r == 0 ? 0f : sphereDensity, position));
                        instanceSizes.Add(size);
                        instanceColors.Add(color);
                    }
                }
            }
            var spawned = new BodyHandle[descriptors.Count];
            bodies.SpawnBatch(descriptors, spawned, zCurveOrder);
            for (int i = 0; i < spawned.Length; i++)
            {
                if (i == 0)
                    AddStaticInstance(spawned[i], instanceSizes[i], instanceColors[i]);
                else
                    AddSphereInstance(spawned[i], instanceSizes[i], instanceColors[i]);
            }

            jointCount = 0;
            for (int w = 0; w < walls; w++)
            {
                int first = w * perWall;
                for (int r = 1; r < rows; r++)
                    for (int c = 0; c < columns; c++)
                    {
                        BodyHandle self = spawned[1 + first + r * columns + c];
                        float3 selfPosition = positions[first + r * columns + c];
                        if (c > 0)
                            Join(self, selfPosition, spawned[1 + first + r * columns + c - 1], positions[first + r * columns + c - 1]);
                        int firstBelow = (r & 1) == 1 ? c : c - 1;
                        for (int k = 0; k < 2; k++)
                        {
                            int below = firstBelow + k;
                            if (below >= 0 && below < columns)
                                Join(self, selfPosition, spawned[1 + first + (r - 1) * columns + below], positions[first + (r - 1) * columns + below]);
                        }
                    }
            }
            bodies.ApplyEdits();

            CreateInstanceBuffer();

            accumulator = 0f;
            stepMs = 0f;
        }

        void Join(BodyHandle a, float3 positionA, BodyHandle b, float3 positionB)
        {
            if (!a.IsValid || !b.IsValid)
                return;
            float3 anchor = (positionA + positionB) * 0.5f;
            float linear = rigidJoints ? float.PositiveInfinity : jointStiffness;
            float yield = plasticJoints ? yieldThreshold : float.PositiveInfinity;
            float bendLimit = plasticJoints && bendBreak ? Mathf.Min(bendBreakDegrees * Mathf.Deg2Rad, Mathf.PI) : float.PositiveInfinity;
            if (constraints.AddJoint(a, b, anchor - positionA, anchor - positionB, linear, float.PositiveInfinity, fractureThreshold, yield, bendLimit) >= 0)
                jointCount++;
        }

        void AddStaticInstance(BodyHandle handle, float3 size, Color color)
        {
            if (!handle.IsValid)
                return;
            staticInstances.Add(MakeInstance(handle, size, color));
        }

        void AddSphereInstance(BodyHandle handle, float3 size, Color color)
        {
            if (!handle.IsValid)
                return;
            sphereInstances.Add(MakeInstance(handle, size, color));
        }

        static InstanceData MakeInstance(BodyHandle handle, float3 size, Color color)
        {
            if (QualitySettings.activeColorSpace == ColorSpace.Linear)
                color = color.linear;
            return new InstanceData { slot = (uint)handle.Slot, sizeX = size.x, sizeY = size.y, sizeZ = size.z, color = new float4(color.r, color.g, color.b, 1f) };
        }

        void CreateInstanceBuffer()
        {
            sphereCount = sphereInstances.Count;
            sphereBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(sphereCount, 1), UnsafeUtility.SizeOf<InstanceData>());
            if (sphereCount > 0)
                sphereBuffer.SetData(sphereInstances);

            staticCount = staticInstances.Count;
            instances = new InstanceData[staticCount + maxShots];
            staticInstances.CopyTo(instances);
            instanceBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, instances.Length, UnsafeUtility.SizeOf<InstanceData>());
            instanceBuffer.SetData(instances, 0, 0, staticCount);
            shotsChanged = false;

            boxMaterial.SetBuffer("_Poses", bodies.State);
            boxMaterial.SetBuffer("_Instances", instanceBuffer);
            sphereMaterial.SetBuffer("_Poses", bodies.State);
            sphereMaterial.SetBuffer("_Instances", sphereBuffer);
        }

        void DestroySimulation()
        {
            shots.Clear();
            staticInstances.Clear();
            sphereInstances.Clear();
            if (instanceBuffer != null) instanceBuffer.Release();
            instanceBuffer = null;
            if (sphereBuffer != null) sphereBuffer.Release();
            sphereBuffer = null;
            instances = null;
            staticCount = 0;
            sphereCount = 0;
            if (raycaster != null) raycaster.Dispose();
            raycaster = null;
            if (solver != null) solver.Dispose();
            if (constraints != null) constraints.Dispose();
            if (bodies != null) bodies.Dispose();
            solver = null;
            constraints = null;
            bodies = null;
        }

        void Shoot()
        {
            if (cam == null)
                return;
            int shotLimit = Mathf.Min(maxShots, instances.Length - staticCount);
            while (shots.Count >= shotLimit)
                RemoveShot(0);

            Transform t = cam.transform;
            float3 direction = t.forward;
            float size = shotSize;

            BodyDescriptor descriptor = BodyDescriptor.Box(new float3(size), shotMass / (size * size * size), (float3)t.position + direction * (size + 0.6f));
            descriptor.rotation = t.rotation;
            descriptor.linearVelocity = direction * shotSpeed;

            BodyHandle handle = bodies.Spawn(descriptor);
            if (!handle.IsValid)
                return;

            shots.Add(new Shot { handle = handle, size = size });
            shotsChanged = true;
        }

        static readonly float[] VolleyX = { -30f, -15f, 0f, 15f, 30f };
        static readonly float[] VolleyY = { 6f, 19f, 32f };
        const float VolleyZ = -10f;

        void FireVolley()
        {
            int volley = VolleyX.Length * VolleyY.Length;
            int shotLimit = Mathf.Min(maxShots, instances.Length - staticCount);
            while (shots.Count > 0 && shots.Count + volley > shotLimit)
                RemoveShot(0);

            float size = shotSize;
            float density = shotMass / (size * size * size);
            for (int i = 0; i < volley && shots.Count < shotLimit; i++)
            {
                float x = VolleyX[i % VolleyX.Length] * (columns / 75f);
                float y = VolleyY[i / VolleyX.Length] * (rows / 75f);
                BodyDescriptor descriptor = BodyDescriptor.Box(new float3(size), density, new float3(x, y, VolleyZ));
                descriptor.linearVelocity = new float3(0f, 0f, shotSpeed);
                BodyHandle handle = bodies.Spawn(descriptor);
                if (!handle.IsValid)
                    break;
                shots.Add(new Shot { handle = handle, size = size });
            }
            shotsChanged = true;
        }

        void Explode()
        {
            if (cam == null)
                return;

            Transform t = cam.transform;
            float3 origin = t.position;
            float3 direction = t.forward;
            float radius = explosionRadius;
            float force = explosionForce;
            float depth = explosionDepth;
            int version = simulationVersion;

            explosionStatus = "Casting the ray...";
            raycaster.Cast(origin, direction, RayMaxDistance, (hit, distance) =>
            {
                if (version != simulationVersion || solver == null)
                    return;
                if (!hit)
                {
                    explosionStatus = "No explosion: the ray from the camera hit nothing.";
                    return;
                }

                float3 center = origin + math.normalizesafe(direction) * (distance + depth);
                explosionStatus = solver.Explode(center, radius, force)
                    ? "Explosion at (" + center.x.ToString("0.0") + ", " + center.y.ToString("0.0") + ", " + center.z.ToString("0.0") + "), "
                        + distance.ToString("0.0") + " m to the surface" + (paused ? " (waits for the next step)" : "")
                    : "Not queued: too many explosions for one step.";
            });
        }

        void RemoveShot(int index)
        {
            bodies.Remove(shots[index].handle);
            shots.RemoveAt(index);
            shotsChanged = true;
        }

        void ClearShots()
        {
            while (shots.Count > 0)
                RemoveShot(shots.Count - 1);
        }

        void StepOnce()
        {
            var watch = System.Diagnostics.Stopwatch.StartNew();
            solver.OverlapTailWithRendering = shadows;
            solver.Step();
            watch.Stop();
            float ms = (float)watch.Elapsed.TotalMilliseconds;
            stepMs = stepMs <= 0f ? ms : Mathf.Lerp(stepMs, ms, 0.1f);
        }

        void DrawBodies()
        {
            if (shotsChanged)
            {
                for (int i = 0; i < shots.Count; i++)
                    instances[staticCount + i] = MakeInstance(shots[i].handle, new float3(shots[i].size), ShotColor);
                if (shots.Count > 0)
                    instanceBuffer.SetData(instances, staticCount, staticCount, shots.Count);
                shotsChanged = false;
            }

            Vector3 toLight = new Vector3(0.45f, 0.75f, -0.45f).normalized;
            Color lightColor = new Color(0.85f, 0.85f, 0.85f);
            Light sun = RenderSettings.sun != null ? RenderSettings.sun : createdLight != null ? createdLight.GetComponent<Light>() : null;
            if (sun != null && sun.isActiveAndEnabled)
            {
                toLight = -sun.transform.forward;
                lightColor = sun.color * sun.intensity;
            }
            Color ambient = new Color(0.35f, 0.37f, 0.40f);
            SetLight(boxMaterial, toLight, lightColor, ambient);
            SetLight(sphereMaterial, toLight, lightColor, ambient);

            var bounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f));
            var boxParams = new RenderParams(boxMaterial)
            {
                worldBounds = bounds,
                shadowCastingMode = shadows ? UnityEngine.Rendering.ShadowCastingMode.On : UnityEngine.Rendering.ShadowCastingMode.Off,
                receiveShadows = shadows,
                layer = gameObject.layer,
            };
            var sphereParams = boxParams;
            sphereParams.material = sphereMaterial;
            Graphics.RenderMeshPrimitives(boxParams, cubeMesh, 0, staticCount + shots.Count);
            if (sphereCount > 0)
                Graphics.RenderMeshPrimitives(sphereParams, sphereMesh, 0, sphereCount);
        }

        static void SetLight(Material material, Vector3 toLight, Color lightColor, Color ambient)
        {
            material.SetVector("_LightDirection", toLight);
            material.SetColor("_LightColor", lightColor);
            material.SetColor("_AmbientColor", ambient);
        }

        const int SphereSegments = 12;
        const int SphereRings = 8;

        static Mesh CreateSphereMesh(int segments, int rings)
        {
            var vertices = new Vector3[(rings + 1) * (segments + 1)];
            var normals = new Vector3[vertices.Length];
            for (int ring = 0; ring <= rings; ring++)
            {
                float polar = ring / (float)rings * Mathf.PI;
                float y = Mathf.Cos(polar);
                float radial = Mathf.Sin(polar);
                for (int seg = 0; seg <= segments; seg++)
                {
                    float azimuth = seg / (float)segments * 2f * Mathf.PI;
                    var n = new Vector3(radial * Mathf.Cos(azimuth), y, radial * Mathf.Sin(azimuth));
                    int i = ring * (segments + 1) + seg;
                    normals[i] = n;
                    vertices[i] = n * 0.5f;
                }
            }

            var triangles = new List<int>(rings * segments * 6);
            for (int ring = 0; ring < rings; ring++)
                for (int seg = 0; seg < segments; seg++)
                {
                    int a = ring * (segments + 1) + seg;
                    int b = a + segments + 1;
                    int c = a + 1;
                    int d = b + 1;
                    triangles.Add(a); triangles.Add(c); triangles.Add(b);
                    triangles.Add(c); triangles.Add(d); triangles.Add(b);
                }

            var mesh = new Mesh { name = "AVBD Sphere", hideFlags = HideFlags.HideAndDontSave };
            mesh.vertices = vertices;
            mesh.normals = normals;
            mesh.SetTriangles(triangles, 0);
            mesh.bounds = new Bounds(Vector3.zero, Vector3.one);
            return mesh;
        }

        void SetUpCameraAndLight()
        {
            cam = Camera.main;
            if (cam == null)
                cam = FindFirstObjectByType<Camera>();
            if (cam == null)
            {
                var go = new GameObject("AVBD Demo Camera");
                go.tag = "MainCamera";
                cam = go.AddComponent<Camera>();
                cam.nearClipPlane = 0.1f;
                cam.farClipPlane = 500f;
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = new Color(0.55f, 0.70f, 0.85f);
                createdCamera = true;
            }
            else
            {
                savedCameraPosition = cam.transform.position;
                savedCameraRotation = cam.transform.rotation;
            }

            if (FindFirstObjectByType<Light>() == null)
            {
                createdLight = new GameObject("AVBD Demo Light");
                Light light = createdLight.AddComponent<Light>();
                light.type = LightType.Directional;
                light.shadows = LightShadows.Soft;
                light.transform.rotation = Quaternion.Euler(50f, -30f, 0f);
            }
        }

        void MoveCamera()
        {
            if (!controlCamera || cam == null)
                return;

            Quaternion rotation = Quaternion.Euler(pitch, yaw, 0f);
            Vector3 move = Vector3.zero;
            if (held.Contains(KeyCode.W)) move += rotation * Vector3.forward;
            if (held.Contains(KeyCode.S)) move -= rotation * Vector3.forward;
            if (held.Contains(KeyCode.D)) move += rotation * Vector3.right;
            if (held.Contains(KeyCode.A)) move -= rotation * Vector3.right;
            if (held.Contains(KeyCode.E)) move += rotation * Vector3.up;
            if (held.Contains(KeyCode.Q)) move -= rotation * Vector3.up;

            float speed = moveSpeed * (held.Contains(KeyCode.LeftShift) || held.Contains(KeyCode.RightShift) ? 3f : 1f);
            camPosition += move * (speed * Time.unscaledDeltaTime);
        }

        float SphereMass() => 4f / 3f * Mathf.PI * sphereRadius * sphereRadius * sphereRadius * sphereDensity;

        void OnGUI()
        {
            if (bodies == null)
                return;

            if (boldLabel == null)
                boldLabel = new GUIStyle(GUI.skin.label) { fontStyle = FontStyle.Bold };

            Event e = Event.current;
            if (e.type == EventType.Repaint)
                DrawCrosshair();

            DrawPanel();
            HandleInput(e);
        }

        static void DrawCrosshair()
        {
            Color old = GUI.color;
            GUI.color = new Color(1f, 1f, 1f, 0.9f);
            float cx = Screen.width * 0.5f;
            float cy = Screen.height * 0.5f;
            GUI.DrawTexture(new Rect(cx - 9f, cy - 1f, 18f, 2f), Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(cx - 1f, cy - 9f, 2f, 18f), Texture2D.whiteTexture);
            GUI.color = old;
        }

        void DrawPanel()
        {
            const float margin = 8f;
            const float width = 340f;
            float scale = Mathf.Clamp(Screen.height / 800f, 1f, 2.5f);

            Matrix4x4 oldMatrix = GUI.matrix;
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));

            GUILayout.BeginArea(new Rect(margin, margin, width, Screen.height / scale - 2f * margin));
            GUILayout.BeginVertical(GUI.skin.box);

            if (GUILayout.Button(clickMode == ClickMode.Shoot ? "Left click: shoot boxes   (switch to explosions)" : "Left click: explosions   (switch to shooting boxes)"))
                requestToggleMode = true;

            if (clickMode == ClickMode.Shoot)
            {
                GUILayout.Label("Speed: " + shotSpeed.ToString("0") + " m/s");
                shotSpeed = GUILayout.HorizontalSlider(shotSpeed, 5f, 80f);

                GUILayout.Label("Size: " + shotSize.ToString("0.00") + " m");
                shotSize = GUILayout.HorizontalSlider(shotSize, 0.2f, 2f);

                GUILayout.Label("Mass: " + shotMass.ToString(shotMass < 10f ? "0.0" : "0") + " kg   (density " + (shotMass / (shotSize * shotSize * shotSize)).ToString("0.#") + ")");
                float logMass = GUILayout.HorizontalSlider(Mathf.Log10(shotMass), -1f, Mathf.Log10(200f));
                shotMass = Mathf.Clamp(Mathf.Pow(10f, logMass), 0.1f, 200f);

                if (tunnelRisk)
                    GUILayout.Label("A shot moves farther than its size per step: it may pass through thin objects.");
            }
            else
            {
                GUILayout.Label("Radius: " + explosionRadius.ToString("0.0") + " m");
                explosionRadius = GUILayout.HorizontalSlider(explosionRadius, 1f, 50f);

                GUILayout.Label("Force: " + explosionForce.ToString(explosionForce < 10f ? "0.0" : "0") + " N s   (" + (explosionForce / SphereMass()).ToString("0") + " m/s for a sphere at the center)");
                explosionForce = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(explosionForce), -1f, 3f)), 0.1f, 1000f);

                GUILayout.Label("Depth: " + explosionDepth.ToString("0.0") + " m   (behind the surface the camera ray hits)");
                explosionDepth = GUILayout.HorizontalSlider(explosionDepth, 0f, 20f);

                GUILayout.Label(explosionStatus);
            }

            GUILayout.Space(4f);
            GUILayout.Label("Iterations: " + iterations);
            iterations = Mathf.RoundToInt(GUILayout.HorizontalSlider(iterations, 1, 30));

            GUILayout.Space(4f);
            GUILayout.Label("Wall size (Reset to apply)", boldLabel);
            GUILayout.BeginHorizontal();
            GUILayout.Label("C " + columns, GUILayout.Width(38f));
            columns = Mathf.RoundToInt(GUILayout.HorizontalSlider(columns, MinColumns, MaxColumns));
            GUILayout.Label("R " + rows, GUILayout.Width(38f));
            rows = Mathf.RoundToInt(GUILayout.HorizontalSlider(rows, MinRows, MaxRows));
            GUILayout.Label("W " + walls, GUILayout.Width(38f));
            walls = Mathf.RoundToInt(GUILayout.HorizontalSlider(walls, MinWalls, MaxWalls));
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            if (GUILayout.Button(paused ? "Play" : "Pause")) paused = !paused;
            if (GUILayout.Button("Step")) { paused = true; requestStep = true; }
            if (GUILayout.Button("Clear shots")) requestClearShots = true;
            if (GUILayout.Button("Reset")) requestReset = true;
            GUILayout.EndHorizontal();

            GUILayout.Label("Sphere density: " + sphereDensity.ToString("0.00") + "   (" + SphereMass().ToString("0.00") + " kg per sphere)");
            sphereDensity = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(sphereDensity), -1f, 1f)), 0.1f, 10f);

            rigidJoints = GUILayout.Toggle(rigidJoints, "Rigid joints");
            GUILayout.Label("Joint stiffness: " + (rigidJoints ? "rigid (the slider is not used)" : jointStiffness.ToString("0.0e+0")));
            jointStiffness = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(jointStiffness), 2f, 8f)), 1e2f, 1e8f);

            GUILayout.Label("Fracture threshold: " + fractureThreshold.ToString(fractureThreshold < 10f ? "0.0" : "0"));
            fractureThreshold = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(fractureThreshold), 0f, 4f)), 1f, 1e4f);

            GUILayout.Space(4f);
            plasticJoints = GUILayout.Toggle(plasticJoints, "Plastic yield: joints give way and keep the bend");
            bool wasEnabled = GUI.enabled;
            GUI.enabled = wasEnabled && plasticJoints;
            GUILayout.Label("Yield threshold: " + yieldThreshold.ToString(yieldThreshold < 10f ? "0.0" : "0")
                + (yieldThreshold >= fractureThreshold ? "   (not below the fracture threshold: joints break first)" : ""));
            yieldThreshold = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(yieldThreshold), -1f, 4f)), 0.1f, 1e4f);
            bendBreak = GUILayout.Toggle(bendBreak, "Bend break: a joint breaks when bent too far");
            GUI.enabled = wasEnabled && plasticJoints && bendBreak;
            GUILayout.Label("Bend limit: " + bendBreakDegrees.ToString("0") + " degrees");
            bendBreakDegrees = Mathf.Round(GUILayout.HorizontalSlider(bendBreakDegrees, 1f, 180f));
            GUI.enabled = wasEnabled;
            GUILayout.Space(4f);
            GUILayout.Space(4f);
            GUILayout.Label("bodies " + (staticCount + sphereCount + shots.Count) + "   shots " + shots.Count + "/" + maxShots);
            GUILayout.Label("joints broken " + (constraints != null ? constraints.BrokenCount : 0) + " / " + jointCount);
            GUILayout.Label("step " + stepMs.ToString("0.00") + " ms (CPU side)   frame " + frameMs.ToString("0.0") + " ms");
            if (behindRealTime)
                GUILayout.Label("running slower than real time");

            GUILayout.Space(4f);
            GUILayout.Label("Left click: shoot or explode (the mode button)   V: volley\nSpace: pause   R: reset\nRight drag: look   W A S D Q E: move (Shift: faster)\nMouse wheel: camera speed (" + moveSpeed.ToString("0.#") + " m/s)");

            GUILayout.EndVertical();
            Rect used = GUILayoutUtility.GetLastRect();
            GUILayout.EndArea();

            if (Event.current.type == EventType.Repaint)
                panelScreenRect = new Rect(0f, 0f, (width + 2f * margin) * scale, (used.yMax + 2f * margin) * scale);

            GUI.matrix = oldMatrix;
        }

        void HandleInput(Event e)
        {
            switch (e.type)
            {
                case EventType.KeyDown:
                    held.Add(e.keyCode);
                    if (e.keyCode == KeyCode.Space) { paused = !paused; e.Use(); }
                    else if (e.keyCode == KeyCode.R) { requestReset = true; e.Use(); }
                    else if (e.keyCode == KeyCode.V) { requestVolley = true; e.Use(); }
                    else if (e.keyCode == KeyCode.N) { paused = true; requestStep = true; e.Use(); }
                    return;

                case EventType.KeyUp:
                    held.Remove(e.keyCode);
                    return;
            }

            if (panelScreenRect.Contains(e.mousePosition))
                return;

            if (e.type == EventType.MouseDown && e.button == 0)
            {
                if (clickMode == ClickMode.Explode)
                    requestExplode = true;
                else
                    requestShoot = true;
                e.Use();
            }
            else if (controlCamera && e.type == EventType.MouseDrag && e.button == 1)
            {
                yaw += e.delta.x * lookSensitivity;
                pitch = Mathf.Clamp(pitch + e.delta.y * lookSensitivity, -89f, 89f);
                e.Use();
            }
            else if (controlCamera && e.type == EventType.ScrollWheel)
            {
                if (e.delta.y != 0f)
                    moveSpeed = Mathf.Clamp(moveSpeed * (e.delta.y < 0f ? 1.2f : 1f / 1.2f), 0.1f, 1000f);
                e.Use();
            }
        }

        static readonly Color ShotColor = new Color(1f, 0.25f, 0.15f);
    }

#if UNITY_EDITOR
    static class GpuFractureWallDemoMenu
    {
        [UnityEditor.MenuItem("GameObject/McKrill AVBD/GPU Fracture Wall Demo", false, 11)]
        static void Create(UnityEditor.MenuCommand command)
        {
            var go = new GameObject("AVBD GPU Fracture Wall Demo");
            UnityEditor.GameObjectUtility.SetParentAndAlign(go, command.context as GameObject);
            go.AddComponent<GpuFractureWallDemo>();
            UnityEditor.Undo.RegisterCreatedObjectUndo(go, "Create AVBD GPU Fracture Wall Demo");
            UnityEditor.Selection.activeObject = go;
        }
    }
#endif
}
