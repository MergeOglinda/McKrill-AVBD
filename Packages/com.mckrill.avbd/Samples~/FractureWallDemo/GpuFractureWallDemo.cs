using System.Collections.Generic;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd.Samples
{
    [AddComponentMenu("McKrill AVBD/GPU Fracture Wall Demo")]
    [DisallowMultipleComponent]
    public sealed class GpuFractureWallDemo : MonoBehaviour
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
        [Tooltip("Blocks per row. 75 columns and 75 rows are 5625 blocks per wall.")]
        [SerializeField, Range(MinColumns, MaxColumns)] int columns = 75;
        [Tooltip("Rows of blocks. The bottom row is immobile.")]
        [SerializeField, Range(MinRows, MaxRows)] int rows = 75;
        [Tooltip("Walls one behind the other, 4 meters apart along the camera's viewing direction (z). Each has the size above.")]
        [SerializeField, Range(MinWalls, MaxWalls)] int walls = 10;
        [SerializeField] Vector3 blockSize = new Vector3(1f, 0.5f, 0.5f);
        [SerializeField, Min(0.01f)] float blockDensity = 1f;
        [Tooltip("Joints are rigid (infinite stiffness) instead of springs with the stiffness below.")]
        [SerializeField] bool rigidJoints = false;
        [Tooltip("Stiffness of the joints' linear part when they are not rigid. The angle lock is always rigid: only a rigid angle lock stores the multiplier that fracture tests.")]
        [SerializeField, Min(1f)] float jointStiffness = 5e3f;
        [Tooltip("A joint breaks when the norm of its angular multiplier is above this.")]
        [SerializeField, Min(0.01f)] float fractureThreshold = 40f;

        [Header("Plastic joints (applied on Reset)")]
        [Tooltip("Joints yield instead of holding: above the yield threshold the angle lock gives way and the joint keeps the bend. Off: the joints are rigid up to the fracture threshold, and the package runs without any plastic code or buffer.")]
        [SerializeField] bool plasticJoints = false;
        [Tooltip("A plastic joint yields when the norm of its angular multiplier is above this. Keep it below the fracture threshold: a joint breaks before it can yield otherwise.")]
        [SerializeField, Min(0.1f)] float yieldThreshold = 8f;
        [Tooltip("A plastic joint that has yielded breaks once it is bent further than the angle below from where it started.")]
        [SerializeField] bool bendBreak = true;
        [Tooltip("The bend, in degrees, above which a plastic joint breaks (with bend break on).")]
        [SerializeField, Range(1f, 180f)] float bendBreakDegrees = 30f;

        [Header("Linear fracture and plasticity (applied on Reset; need rigid joints)")]
        [Tooltip("A joint breaks when the norm of its linear multiplier (the force it carries) is above the threshold below. Needs rigid joints.")]
        [SerializeField] bool linearFracture = false;
        [SerializeField, Min(0.01f)] float linearFractureThreshold = 400f;
        [Tooltip("Joints yield in the linear row too: above the yield threshold the joint gives way and keeps the stretch. Needs rigid joints.")]
        [SerializeField] bool linearYield = false;
        [SerializeField, Min(0.1f)] float linearYieldThreshold = 100f;
        [Tooltip("A joint that has yielded linearly breaks once its anchors have moved apart further than the distance below.")]
        [SerializeField] bool stretchBreak = true;
        [SerializeField, Range(0.01f, 2f)] float stretchBreakMeters = 0.25f;

        [Header("Solver")]
        [SerializeField, Range(1, 30)] int iterations = 10;
        [Tooltip("Upper bound on solver steps per rendered frame. If the GPU cannot keep up, the simulation runs slower than real time instead of stalling.")]
        [SerializeField, Range(1, 4)] int maxStepsPerFrame = 2;

        [Header("Throw")]
        [Tooltip("Speed in meters per second of the blocks that Throw lets fly. They leave from the middle of the screen, the way the camera looks.")]
        [SerializeField, Range(5f, 200f)] float throwSpeed = 30f;

        [Header("Shots")]
        [Tooltip("Speed of a shot in meters per second.")]
        [SerializeField, Range(5f, 80f)] float shotSpeed = 30f;
        [Tooltip("Edge length of the shot, a cube.")]
        [SerializeField, Range(0.2f, 2f)] float shotSize = 2f;
        [Tooltip("Mass of the shot. A wall block weighs its volume times the block density (0.25 by default).")]
        [SerializeField, Range(0.1f, 200f)] float shotMass = 200f;
        [Tooltip("Shots alive at once. Shooting more removes the oldest.")]
        [SerializeField, Min(1)] int maxShots = 100;

        [Header("Explosion")]
        [Tooltip("Reach of an explosion in meters: a block whose center is farther from the explosion is not touched, and the push falls off to zero at this distance.")]
        [SerializeField, Range(1f, 50f)] float explosionRadius = 10f;
        [Tooltip("Impulse in N s that a body at the center of the explosion would receive. A body's velocity changes by this times a falloff (1 at the center, 0 at the radius, squared) divided by its mass, so the light blocks fly (0.25 kg by default) and a heavy shot hardly moves.")]
        [SerializeField, Range(0.1f, 1000f)] float explosionForce = 10f;
        [Tooltip("Meters behind the surface that the camera ray hits, along the ray, where the explosion goes off: 0 on the surface, more to go inside.")]
        [SerializeField, Range(0f, 20f)] float explosionDepth = 1f;

        [Header("Grab")]
        [Tooltip("Meters around the point the camera ray hits: every body whose box is this close to the point is grabbed (the nearest block alone for a small radius, a group of blocks for a large one).")]
        [SerializeField, Range(0.1f, 10f)] float grabRadius = 1.5f;
        [Tooltip("Stiffness in N/m of the spring that pulls the grabbed blocks (as one group, by their centroid) to the point at the center of the screen: each block gets this times how far the centroid is from that point, in newtons. It grows with the distance of the blocks from the center of the screen (see Offset gain).")]
        [SerializeField, Range(10f, 2000f)] float grabForce = 100f;
        [Tooltip("Damping ratio of the velocity of each grabbed block. 0 is a spring that swings, 1 is critical damping.")]
        [SerializeField, Range(0f, 3f)] float grabDamping = 1f;
        [Tooltip("How much the force grows with the distance of the grabbed blocks from the center of the screen, per meter: the stiffness is Force times (1 + gain times the distance in meters of the blocks from the line of sight through the held point). 0 is a constant stiffness.")]
        [SerializeField, Range(0f, 5f)] float grabOffsetGain = 0.5f;
        [Tooltip("Off: the grabbed blocks are pulled with a spring force (Force, Damping ratio and Offset gain). On: each block is placed directly, every frame, at its own place relative to the held point (the point at the center of the screen, at the distance the ray hit) and gets the velocity of that point, so it can be thrown. No force acts, and their mass and inertia are not touched (AvbdGroupMover).")]
        [SerializeField] bool grabDirect = false;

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
        const float BlockGap = 0.01f;
        const bool zCurveOrder = true;

        enum ClickMode
        {
            Explode,
            Shoot,
            Grab,
            Throw,
        }

        const uint DemoGroup = 1u;
        const uint GrabGroup = 2u;

        AvbdBodyBuffers bodies;
        AvbdConstraintBuffers constraints;
        AvbdSolver solver;
        InstanceData[] instances;
        GraphicsBuffer instanceBuffer;
        int staticCount;
        bool shotsChanged;
        int jointCount;

        readonly List<InstanceData> staticInstances = new List<InstanceData>();
        readonly List<Shot> shots = new List<Shot>();
        Material boxMaterial;
        Mesh cubeMesh;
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
        int requestMode = -1;
        bool requestGrabStart;
        bool requestThrowClick;
        bool requestVolley;
        bool requestReset;
        bool requestClearShots;
        bool requestStep;

        ClickMode clickMode = ClickMode.Shoot;
        string explosionStatus = "";
        AvbdRaycaster raycaster;
        int simulationVersion;
        const float RayMaxDistance = 10000f;

        AvbdGroupLabeler labeler;
        AvbdGroupMover mover;
        int requestGrabDirect = -1;
        bool grabIsDirect;
        float3 grabLastTarget;
        bool grabFirstMove;
        bool grabHeld;
        bool grabActive;
        int grabToken;
        float grabDistance;
        ForceFieldHandle grabField;
        string grabStatus = "";

        static readonly Color SelectedColor = new Color(0.2f, 0.95f, 0.35f);
        int[] staticIndexOfSlot = new int[0];
        readonly List<int> selectedStatic = new List<int>();
        BodyHandle selectedShot;
        bool selectionAnchored;
        bool castingSelection;
        string throwStatus = "";

        Rect panelScreenRect;
        GUIStyle boldLabel;

        void OnEnable()
        {
            Shader boxShader = AvbdShaderSet.Load()?.InstancedBoxes;
            if (boxShader == null || !boxShader.isSupported)
            {
                Debug.LogError("GPU Fracture Wall Demo: the package's instanced box shader is missing or not supported on this device (it needs compute buffers in the vertex shader, shader model 4.5).");
                enabled = false;
                return;
            }
            boxMaterial = new Material(boxShader) { hideFlags = HideFlags.HideAndDontSave };

            meshSource = GameObject.CreatePrimitive(PrimitiveType.Cube);
            cubeMesh = meshSource.GetComponent<MeshFilter>().sharedMesh;
            meshSource.SetActive(false);

            SetUpCameraAndLight();
            BuildSimulation();

            camPosition = new Vector3(0f, 1.5f + 0.4f * rows * (blockSize.y + BlockGap), -(columns * (blockSize.x + BlockGap) * 0.9f + 4f));
            yaw = 0f;
            pitch = 5f;
        }

        void OnDisable()
        {
            DestroySimulation();
            if (meshSource != null) Destroy(meshSource);
            meshSource = null;
            cubeMesh = null;
            if (boxMaterial != null) Destroy(boxMaterial);
            boxMaterial = null;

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
            {
                held.Clear();
                grabHeld = false;
            }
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
                requestGrabStart = false;
                requestThrowClick = false;
                requestVolley = false;
                requestClearShots = false;
            }
            if (requestMode >= 0)
            {
                if ((ClickMode)requestMode != ClickMode.Grab)
                    EndGrab();
                if ((ClickMode)requestMode != ClickMode.Throw)
                {
                    ClearSelection();
                    castingSelection = false;
                    throwStatus = "";
                }
                clickMode = (ClickMode)requestMode;
                requestMode = -1;
            }
            if (requestGrabDirect >= 0)
            {
                EndGrab();
                grabToken++;
                grabDirect = requestGrabDirect == 1;
                requestGrabDirect = -1;
            }
            if (requestGrabStart)
            {
                if (grabHeld && clickMode == ClickMode.Grab)
                    StartGrab();
                requestGrabStart = false;
            }
            if (!grabHeld)
                EndGrab();
            if (requestClearShots)
            {
                ClearShots();
                requestClearShots = false;
            }
            if (selectedShot.IsValid && !bodies.IsAlive(selectedShot))
                ClearSelection();
            if (requestThrowClick)
            {
                if (clickMode == ClickMode.Throw)
                    ThrowClick();
                requestThrowClick = false;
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
            UpdateGrab();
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

        public static int BlockCount(int columns, int rows) => columns * rows;

        public static int BlockCount(int columns, int rows, int walls) => columns * rows * walls;

        void BuildSimulation()
        {
            DestroySimulation();

            columns = Mathf.Clamp(columns, MinColumns, MaxColumns);
            rows = Mathf.Clamp(rows, MinRows, MaxRows);
            walls = Mathf.Clamp(walls, MinWalls, MaxWalls);
            int blocks = BlockCount(columns, rows, walls);
            maxShots = Mathf.Max(maxShots, 1);
            int capacity = 1 + blocks + maxShots + 8;
            bodies = new AvbdBodyBuffers(capacity);
            if (bodies.State.stride != UnsafeUtility.SizeOf<BodyStateRecord>())
                throw new System.InvalidOperationException("The package's body state record changed; update BodyStateRecord in GpuFractureWallDemo.");
            staticInstances.Clear();

            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            settings.iterations = iterations;
            int manifoldSlots = Mathf.Min(blocks * 8 + maxShots * 16 + 256, AvbdConstraintBuffers.MaxContactManifolds);
            int jointCapacity = blocks * 3 + 8;
            constraints = new AvbdConstraintBuffers(bodies, jointCapacity, null, manifoldSlots, (plasticJoints || (linearYield && rigidJoints)) ? jointCapacity : 0);
            solver = new AvbdSolver(bodies, settings, null, constraints);
            raycaster = new AvbdRaycaster(bodies);
            labeler = new AvbdGroupLabeler(bodies);
            mover = new AvbdGroupMover(bodies);
            simulationVersion++;

            int perWall = rows * columns;
            var descriptors = new List<BodyDescriptor>(1 + blocks);
            var instanceSizes = new List<float3>(1 + blocks);
            var instanceColors = new List<Color>(1 + blocks);
            var instanceImmobile = new List<bool>(1 + blocks);
            staticHandleList.Clear();
            var positions = new float3[walls * perWall];

            var ground = new float3(GroundHalfExtent * 2f, 1f, GroundHalfExtent * 2f);
            descriptors.Add(DemoBox(ground, 0f, new float3(0f, -0.5f, 0f)));
            instanceSizes.Add(ground);
            instanceColors.Add(new Color(0.30f, 0.33f, 0.36f));
            instanceImmobile.Add(true);

            float3 size = new float3(blockSize.x, blockSize.y, blockSize.z);
            float stepX = size.x + BlockGap;
            float stepY = size.y + BlockGap;
            float centerColumn = (columns - 1) * 0.5f + 0.25f;
            for (int w = 0; w < walls; w++)
            {
                float z = w * WallSpacing;
                for (int r = 0; r < rows; r++)
                {
                    float y = size.y * 0.5f + BlockGap + r * stepY;
                    Color color = Color.HSVToRGB(0.02f + 0.08f * (r % 2), 0.55f + 0.1f * (r % 3) / 2f, 0.85f);
                    for (int c = 0; c < columns; c++)
                    {
                        var position = new float3((c + 0.5f * (r & 1) - centerColumn) * stepX, y, z);
                        positions[w * perWall + r * columns + c] = position;
                        descriptors.Add(DemoBox(size, r == 0 ? 0f : blockDensity, position));
                        instanceSizes.Add(size);
                        instanceColors.Add(color);
                        instanceImmobile.Add(r == 0);
                    }
                }
            }
            var spawned = new BodyHandle[descriptors.Count];
            bodies.SpawnBatch(descriptors, spawned, zCurveOrder);
            staticImmobileList.Clear();
            for (int i = 0; i < spawned.Length; i++)
                AddStaticInstance(spawned[i], instanceSizes[i], instanceColors[i], instanceImmobile[i]);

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
            float fractureLinear = rigidJoints && linearFracture ? linearFractureThreshold : float.PositiveInfinity;
            float yieldLinear = rigidJoints && linearYield ? linearYieldThreshold : float.PositiveInfinity;
            float stretchLimit = rigidJoints && linearYield && stretchBreak ? stretchBreakMeters : float.PositiveInfinity;
            if (constraints.AddJoint(a, b, anchor - positionA, anchor - positionB, linear, float.PositiveInfinity, fractureThreshold, yield, bendLimit,
                    fractureLinear, yieldLinear, stretchLimit) >= 0)
                jointCount++;
        }

        readonly List<BodyHandle> staticHandleList = new List<BodyHandle>();
        readonly List<bool> staticImmobileList = new List<bool>();

        void AddStaticInstance(BodyHandle handle, float3 size, Color color, bool immobile = false)
        {
            if (!handle.IsValid)
                return;
            staticInstances.Add(MakeInstance(handle, size, color));
            staticHandleList.Add(handle);
            staticImmobileList.Add(immobile);
        }

        static InstanceData MakeInstance(BodyHandle handle, float3 size, Color color)
        {
            return new InstanceData { slot = (uint)handle.Slot, sizeX = size.x, sizeY = size.y, sizeZ = size.z, color = ShaderColor(color) };
        }

        static float4 ShaderColor(Color color)
        {
            if (QualitySettings.activeColorSpace == ColorSpace.Linear)
                color = color.linear;
            return new float4(color.r, color.g, color.b, 1f);
        }

        void CreateInstanceBuffer()
        {
            staticCount = staticInstances.Count;
            staticIndexOfSlot = new int[bodies.Capacity];
            for (int i = 0; i < staticIndexOfSlot.Length; i++)
                staticIndexOfSlot[i] = -1;
            for (int i = 0; i < staticCount; i++)
                staticIndexOfSlot[staticHandleList[i].Slot] = i;
            instances = new InstanceData[staticCount + maxShots];
            staticInstances.CopyTo(instances);
            instanceBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, instances.Length, UnsafeUtility.SizeOf<InstanceData>());
            instanceBuffer.SetData(instances, 0, 0, staticCount);
            shotsChanged = false;

            boxMaterial.SetBuffer("_Poses", bodies.State);
            boxMaterial.SetBuffer("_Instances", instanceBuffer);
        }

        static BodyDescriptor DemoBox(float3 size, float density, float3 position)
        {
            BodyDescriptor d = BodyDescriptor.Box(size, density, position);
            d.groupMask = DemoGroup;
            return d;
        }

        void DestroySimulation()
        {
            grabActive = false;
            grabHeld = false;
            grabToken++;
            grabField = ForceFieldHandle.Invalid;
            grabStatus = "";
            selectedStatic.Clear();
            selectedShot = BodyHandle.Invalid;
            selectionAnchored = false;
            castingSelection = false;
            throwStatus = "";
            staticHandleList.Clear();
            staticImmobileList.Clear();
            staticIndexOfSlot = new int[0];
            if (labeler != null) labeler.Dispose();
            labeler = null;
            if (mover != null) mover.Dispose();
            mover = null;
            shots.Clear();
            staticInstances.Clear();
            if (instanceBuffer != null) instanceBuffer.Release();
            instanceBuffer = null;
            instances = null;
            staticCount = 0;
            if (raycaster != null) raycaster.Dispose();
            raycaster = null;
            if (solver != null) solver.Dispose();
            if (constraints != null) constraints.Dispose();
            if (bodies != null) bodies.Dispose();
            solver = null;
            constraints = null;
            bodies = null;
        }

        void ThrowClick()
        {
            if (castingSelection || cam == null)
                return;
            if (selectedStatic.Count > 0 || selectedShot.IsValid)
                ThrowSelection();
            else
                SelectUnderCrosshair();
        }

        void SelectUnderCrosshair()
        {
            GetCameraRay(out float3 origin, out float3 direction);
            direction = math.normalizesafe(direction);
            int version = simulationVersion;

            castingSelection = true;
            throwStatus = "Casting the ray...";
            raycaster.Cast(origin, direction, RayMaxDistance, (hit, distance) =>
            {
                if (version != simulationVersion || solver == null)
                    return;
                castingSelection = false;
                if (clickMode != ClickMode.Throw)
                    return;
                if (!hit)
                {
                    throwStatus = "Nothing selected: the ray from the camera hit nothing.";
                    return;
                }
                SelectAt(origin + direction * distance);
            });
        }

        static float BoxDistance(in BodyStateRecord state, float3 size, float3 point)
        {
            quaternion rotation = new quaternion(state.rotation);
            float3 local = math.mul(math.conjugate(rotation), point - state.position.xyz);
            return math.length(math.max(math.abs(local) - size * 0.5f, 0f));
        }

        void SelectAt(float3 point)
        {
            var state = new BodyStateRecord[bodies.Capacity];
            bodies.State.GetData(state);

            const float tolerance = 0.1f;
            float best = tolerance;
            int bestStatic = -1;
            BodyHandle bestShot = BodyHandle.Invalid;
            for (int i = 0; i < staticCount; i++)
            {
                float d = BoxDistance(state[staticHandleList[i].Slot], new float3(instances[i].sizeX, instances[i].sizeY, instances[i].sizeZ), point);
                if (d < best)
                {
                    best = d;
                    bestStatic = i;
                    bestShot = BodyHandle.Invalid;
                }
            }
            for (int i = 0; i < shots.Count; i++)
            {
                float d = BoxDistance(state[shots[i].handle.Slot], new float3(shots[i].size), point);
                if (d < best)
                {
                    best = d;
                    bestStatic = -1;
                    bestShot = shots[i].handle;
                }
            }

            ClearSelection();
            if (bestShot.IsValid)
            {
                selectedShot = bestShot;
                shotsChanged = true;
                selectionAnchored = false;
                throwStatus = "Selected a shot.";
                return;
            }
            if (bestStatic < 0)
            {
                throwStatus = "Nothing selected: no body at the place the ray hit.";
                return;
            }
            if (staticImmobileList[bestStatic])
            {
                throwStatus = "Nothing selected: that body is immobile.";
                return;
            }

            var links = new List<int2>();
            constraints.ReadIntactJointLinks(links);
            int capacity = bodies.Capacity;
            var first = new int[capacity + 1];
            foreach (int2 link in links)
            {
                first[link.x + 1]++;
                first[link.y + 1]++;
            }
            for (int i = 0; i < capacity; i++)
                first[i + 1] += first[i];
            var fill = new int[capacity];
            var neighbors = new int[2 * links.Count];
            foreach (int2 link in links)
            {
                neighbors[first[link.x] + fill[link.x]++] = link.y;
                neighbors[first[link.y] + fill[link.y]++] = link.x;
            }

            var visited = new bool[capacity];
            var pending = new Stack<int>();
            int seed = staticHandleList[bestStatic].Slot;
            visited[seed] = true;
            pending.Push(seed);
            int heldByImmobile = 0;
            while (pending.Count > 0)
            {
                int slot = pending.Pop();
                int index = staticIndexOfSlot[slot];
                if (index >= 0)
                    selectedStatic.Add(index);
                for (int k = first[slot]; k < first[slot + 1]; k++)
                {
                    int other = neighbors[k];
                    int otherIndex = staticIndexOfSlot[other];
                    if (otherIndex >= 0 && staticImmobileList[otherIndex])
                    {
                        heldByImmobile++;
                        continue;
                    }
                    if (visited[other])
                        continue;
                    visited[other] = true;
                    pending.Push(other);
                }
            }

            selectionAnchored = heldByImmobile > 0;
            for (int i = 0; i < selectedStatic.Count; i++)
            {
                InstanceData instance = instances[selectedStatic[i]];
                instance.color = ShaderColor(SelectedColor);
                instances[selectedStatic[i]] = instance;
            }
            instanceBuffer.SetData(instances, 0, 0, staticCount);

            throwStatus = "Selected " + selectedStatic.Count + (selectedStatic.Count == 1 ? " block." : " blocks.")
                + (selectionAnchored ? " " + heldByImmobile + " joints still hold them to the ground: they cannot be thrown until those break." : "");
        }

        void ClearSelection()
        {
            if (selectedStatic.Count > 0 && instanceBuffer != null && instances != null)
            {
                for (int i = 0; i < selectedStatic.Count; i++)
                    instances[selectedStatic[i]] = staticInstances[selectedStatic[i]];
                instanceBuffer.SetData(instances, 0, 0, staticCount);
            }
            selectedStatic.Clear();
            if (selectedShot.IsValid)
                shotsChanged = true;
            selectedShot = BodyHandle.Invalid;
            selectionAnchored = false;
        }

        void ThrowSelection()
        {
            if (selectionAnchored)
            {
                throwStatus = "Cannot throw: the selection is still held to the ground by joints.";
                return;
            }

            var handles = new List<BodyHandle>();
            var sizes = new List<float>();
            if (selectedShot.IsValid)
            {
                for (int i = 0; i < shots.Count; i++)
                    if (shots[i].handle == selectedShot)
                    {
                        handles.Add(selectedShot);
                        sizes.Add(shots[i].size * 0.87f);
                    }
            }
            else
            {
                foreach (int index in selectedStatic)
                {
                    handles.Add(staticHandleList[index]);
                    sizes.Add(0.5f * math.length(new float3(instances[index].sizeX, instances[index].sizeY, instances[index].sizeZ)));
                }
            }
            if (handles.Count == 0)
            {
                ClearSelection();
                throwStatus = "Nothing to throw.";
                return;
            }

            var state = new BodyStateRecord[bodies.Capacity];
            bodies.State.GetData(state);
            float3 centroid = float3.zero;
            foreach (BodyHandle h in handles)
                centroid += state[h.Slot].position.xyz;
            centroid /= handles.Count;
            float radius = 0f;
            for (int i = 0; i < handles.Count; i++)
                radius = math.max(radius, math.length(state[handles[i].Slot].position.xyz - centroid) + sizes[i]);

            GetCameraRay(out float3 origin, out float3 direction);
            direction = math.normalizesafe(direction);
            float3 target = origin + direction * (radius + 0.6f);
            float3 velocity = direction * throwSpeed;
            for (int i = 0; i < handles.Count; i++)
            {
                BodyStateRecord s = state[handles[i].Slot];
                bodies.SetPose(handles[i], s.position.xyz - centroid + target, new quaternion(s.rotation));
                bodies.SetVelocity(handles[i], velocity, float3.zero);
            }
            bodies.ApplyEdits();

            throwStatus = "Threw " + handles.Count + (handles.Count == 1 ? " body" : " bodies") + " at " + throwSpeed.ToString("0") + " m/s.";
            ClearSelection();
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

            BodyDescriptor descriptor = DemoBox(new float3(size), shotMass / (size * size * size), (float3)t.position + direction * (size + 0.6f));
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
                BodyDescriptor descriptor = DemoBox(new float3(size), density, new float3(x, y, VolleyZ));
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

        void GetCameraRay(out float3 origin, out float3 direction)
        {
            if (controlCamera || cam == null)
            {
                origin = camPosition;
                direction = Quaternion.Euler(pitch, yaw, 0f) * Vector3.forward;
            }
            else
            {
                origin = cam.transform.position;
                direction = cam.transform.forward;
            }
        }

        ForceFieldDescriptor GrabSpring(float3 origin, float3 direction)
        {
            float3 forward = math.normalizesafe(direction);
            return ForceFieldDescriptor.Spring(GrabGroup, origin + forward * grabDistance, grabForce, grabDamping, forward, grabOffsetGain);
        }

        void StartGrab()
        {
            if (cam == null || grabActive)
                return;

            GetCameraRay(out float3 origin, out float3 direction);
            float radius = grabRadius;
            int version = simulationVersion;
            int token = ++grabToken;
            bool direct = grabDirect;

            grabStatus = "Casting the ray...";
            raycaster.Cast(origin, direction, RayMaxDistance, (hit, distance) =>
            {
                if (token != grabToken || version != simulationVersion || solver == null || !grabHeld || clickMode != ClickMode.Grab)
                    return;
                if (!hit)
                {
                    grabStatus = "Nothing to grab: the ray from the camera hit nothing.";
                    return;
                }

                float3 point = origin + math.normalizesafe(direction) * distance;
                labeler.Label(point, radius, GrabGroup, 0u);

                grabDistance = distance;
                if (direct)
                {
                    grabIsDirect = true;
                    grabFirstMove = true;
                    grabActive = true;
                    grabStatus = "";
                    return;
                }
                ForceFieldHandle field = solver.AddForceField(GrabSpring(origin, direction));
                if (!field.IsValid)
                {
                    labeler.ClearAll(GrabGroup);
                    grabStatus = "Not grabbed: no force field left.";
                    return;
                }
                grabField = field;
                grabIsDirect = false;
                grabActive = true;
                grabStatus = "";
            });
        }

        void UpdateGrab()
        {
            if (!grabActive || solver == null)
                return;

            GetCameraRay(out float3 origin, out float3 direction);
            if (!grabIsDirect)
            {
                solver.UpdateForceField(grabField, GrabSpring(origin, direction));
                return;
            }

            float3 target = origin + math.normalizesafe(direction) * grabDistance;
            if (grabFirstMove)
            {
                grabLastTarget = target;
                grabFirstMove = false;
                mover.BeginHold(GrabGroup, target);
                return;
            }
            float3 velocity = paused ? float3.zero : (target - grabLastTarget) / Mathf.Max(Time.deltaTime, 0.004f);
            grabLastTarget = target;
            mover.Hold(GrabGroup, target, velocity);
        }

        void EndGrab()
        {
            if (!grabActive)
                return;
            grabToken++;
            grabActive = false;
            if (solver != null && !grabIsDirect)
                solver.RemoveForceField(grabField);
            grabField = ForceFieldHandle.Invalid;
            if (labeler != null)
                labeler.ClearAll(GrabGroup);
            grabStatus = "Released.";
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
                    instances[staticCount + i] = MakeInstance(shots[i].handle, new float3(shots[i].size), shots[i].handle == selectedShot ? SelectedColor : ShotColor);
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
            boxMaterial.SetVector("_LightDirection", toLight);
            boxMaterial.SetColor("_LightColor", lightColor);
            boxMaterial.SetColor("_AmbientColor", new Color(0.35f, 0.37f, 0.40f));

            var renderParams = new RenderParams(boxMaterial)
            {
                worldBounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f)),
                shadowCastingMode = shadows ? UnityEngine.Rendering.ShadowCastingMode.On : UnityEngine.Rendering.ShadowCastingMode.Off,
                receiveShadows = shadows,
                layer = gameObject.layer,
            };
            Graphics.RenderMeshPrimitives(renderParams, cubeMesh, 0, staticCount + shots.Count);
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

        void OnGUI()
        {
            if (bodies == null)
                return;

            if (boldLabel == null)
                boldLabel = new GUIStyle(GUI.skin.label) { fontStyle = FontStyle.Bold };

            Event e = Event.current;
            if (e.type == EventType.Repaint)
                DrawCrosshair();
            if (e.rawType == EventType.MouseUp && e.button == 0)
                grabHeld = false;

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
            bool wasEnabled = GUI.enabled;

            Matrix4x4 oldMatrix = GUI.matrix;
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));

            GUILayout.BeginArea(new Rect(margin, margin, width, Screen.height / scale - 2f * margin));
            GUILayout.BeginVertical(GUI.skin.box);

            GUILayout.Label("Left click:", boldLabel);
            GUILayout.BeginHorizontal();
            for (int i = 0; i < ClickModeNames.Length; i++)
            {
                if (GUILayout.Toggle(clickMode == (ClickMode)i, ClickModeNames[i], GUI.skin.button) && clickMode != (ClickMode)i)
                    requestMode = i;
            }
            GUILayout.EndHorizontal();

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
                    GUILayout.Label("A shot moves farther than its size per step: it may pass through thin boxes.");
            }
            else if (clickMode == ClickMode.Throw)
            {
                GUILayout.Label("Speed: " + throwSpeed.ToString("0") + " m/s");
                throwSpeed = GUILayout.HorizontalSlider(throwSpeed, 5f, 200f);
                GUILayout.Label(selectedStatic.Count > 0 || selectedShot.IsValid
                    ? "Click again to throw the selection from the middle of the screen."
                    : "Click a block to select it and every block joined to it.");
                GUILayout.Label(throwStatus);
            }
            else if (clickMode == ClickMode.Explode)
            {
                GUILayout.Label("Radius: " + explosionRadius.ToString("0.0") + " m");
                explosionRadius = GUILayout.HorizontalSlider(explosionRadius, 1f, 50f);

                float blockMass = blockDensity * blockSize.x * blockSize.y * blockSize.z;
                GUILayout.Label("Force: " + explosionForce.ToString(explosionForce < 10f ? "0.0" : "0") + " N s   (" + (explosionForce / blockMass).ToString("0") + " m/s for a block at the center)");
                explosionForce = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(explosionForce), -1f, 3f)), 0.1f, 1000f);

                GUILayout.Label("Depth: " + explosionDepth.ToString("0.0") + " m   (behind the surface the camera ray hits)");
                explosionDepth = GUILayout.HorizontalSlider(explosionDepth, 0f, 20f);

                GUILayout.Label(explosionStatus);
            }
            else
            {
                GUILayout.Label("Radius: " + grabRadius.ToString("0.0") + " m   (blocks around the point the ray hits)");
                grabRadius = GUILayout.HorizontalSlider(grabRadius, 0.1f, 10f);

                if (GUILayout.Toggle(grabDirect, "Direct: move the blocks, no force (mass and inertia unchanged)") != grabDirect)
                    requestGrabDirect = grabDirect ? 0 : 1;

                GUI.enabled = wasEnabled && !grabDirect;

                GUILayout.Label("Force: " + grabForce.ToString("0") + " N/m   (a pull of this many N per meter the blocks are from the held point)");
                grabForce = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(grabForce), 1f, Mathf.Log10(2000f))), 10f, 2000f);

                GUILayout.Label("Damping ratio: " + grabDamping.ToString("0.00") + "   (0 swings, 1 is critical)");
                grabDamping = GUILayout.HorizontalSlider(grabDamping, 0f, 3f);

                GUILayout.Label("Offset gain: " + grabOffsetGain.ToString("0.00") + " per m   (the force grows with the distance of the blocks from the center of the screen)");
                grabOffsetGain = GUILayout.HorizontalSlider(grabOffsetGain, 0f, 5f);

                GUI.enabled = wasEnabled;

                GUILayout.Label(grabActive ? "Holding at " + grabDistance.ToString("0.0") + " m from the camera" : grabStatus);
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

            GUILayout.Label("Block density: " + blockDensity.ToString("0.00") + "   (" + (blockDensity * blockSize.x * blockSize.y * blockSize.z).ToString("0.00") + " kg per block)");
            blockDensity = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(blockDensity), -1f, 1f)), 0.1f, 10f);

            rigidJoints = GUILayout.Toggle(rigidJoints, "Rigid joints");
            GUILayout.Label("Joint stiffness: " + (rigidJoints ? "rigid (the slider is not used)" : jointStiffness.ToString("0.0e+0")));
            jointStiffness = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(jointStiffness), 2f, 8f)), 1e2f, 1e8f);

            GUILayout.Label("Fracture threshold: " + fractureThreshold.ToString(fractureThreshold < 10f ? "0.0" : "0"));
            fractureThreshold = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(fractureThreshold), 0f, 4f)), 1f, 1e4f);

            GUILayout.Space(4f);
            plasticJoints = GUILayout.Toggle(plasticJoints, "Plastic yield: joints give way and keep the bend");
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
            bool linearEnabled = wasEnabled && rigidJoints;
            GUI.enabled = linearEnabled;
            linearFracture = GUILayout.Toggle(linearFracture, "Linear fracture: a joint breaks under force" + (rigidJoints ? "" : "   (needs rigid joints)"));
            GUI.enabled = linearEnabled && linearFracture;
            GUILayout.Label("Linear fracture threshold: " + linearFractureThreshold.ToString("0"));
            linearFractureThreshold = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(linearFractureThreshold), 0f, 5f)), 1f, 1e5f);
            GUI.enabled = linearEnabled;
            linearYield = GUILayout.Toggle(linearYield, "Linear yield: joints give way and keep the stretch");
            GUI.enabled = linearEnabled && linearYield;
            GUILayout.Label("Linear yield threshold: " + linearYieldThreshold.ToString("0")
                + (linearFracture && linearYieldThreshold >= linearFractureThreshold ? "   (not below the fracture threshold: joints break first)" : ""));
            linearYieldThreshold = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(linearYieldThreshold), -1f, 5f)), 0.1f, 1e5f);
            stretchBreak = GUILayout.Toggle(stretchBreak, "Stretch break: a joint breaks when stretched too far");
            GUI.enabled = linearEnabled && linearYield && stretchBreak;
            GUILayout.Label("Stretch limit: " + stretchBreakMeters.ToString("0.00") + " m");
            stretchBreakMeters = Mathf.Round(GUILayout.HorizontalSlider(stretchBreakMeters, 0.01f, 2f) * 100f) / 100f;
            GUI.enabled = wasEnabled;
            GUILayout.Space(4f);
            GUILayout.Space(4f);
            GUILayout.Label("bodies " + (staticCount + shots.Count) + "   shots " + shots.Count + "/" + maxShots);
            GUILayout.Label("joints broken " + (constraints != null ? constraints.BrokenCount : 0) + " / " + jointCount);
            GUILayout.Label("step " + stepMs.ToString("0.00") + " ms (CPU side)   frame " + frameMs.ToString("0.0") + " ms");
            if (behindRealTime)
                GUILayout.Label("running slower than real time");

            GUILayout.Space(4f);
            GUILayout.Label("Left click: explosion, shot, hold to grab, or click to select and click again to throw (the mode buttons)   V: volley\nSpace: pause   R: reset\nRight drag: look   W A S D Q E: move (Shift: faster)\nMouse wheel: camera speed (" + moveSpeed.ToString("0.#") + " m/s)");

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
                {
                    requestExplode = true;
                }
                else if (clickMode == ClickMode.Shoot)
                {
                    requestShoot = true;
                }
                else if (clickMode == ClickMode.Throw)
                {
                    requestThrowClick = true;
                }
                else
                {
                    grabHeld = true;
                    requestGrabStart = true;
                }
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

        static readonly string[] ClickModeNames = { "Explosion", "Shot", "Grab", "Throw" };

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
