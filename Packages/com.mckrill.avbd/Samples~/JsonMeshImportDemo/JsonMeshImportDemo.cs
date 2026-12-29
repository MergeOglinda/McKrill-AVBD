using System.Collections.Generic;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace McKrill.Avbd.Samples
{
    [AddComponentMenu("McKrill AVBD/JSON Mesh Import Demo")]
    [DisallowMultipleComponent]
    public sealed class JsonMeshImportDemo : MonoBehaviour
    {
        const string VoxelFolder = "JsonMeshImportDemo";

        const float ObjectSpacing = 25f;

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

        struct ChunkVertex
        {
            public float3 position;
            public float3 normal;
            public uint block;
        }

        sealed class VoxelObject
        {
            public string name;
            public VoxelMeshData data;
            public float3 offset;
            public float3 extent;
            public float3 boxMin;
            public float3 boxMax;
        }

        [Header("Objects (applied on Reset)")]
        [SerializeField] bool smoothSurface = true;
        [Tooltip("Off: every voxel is a box. On: every voxel is a sphere whose diameter is the edge of the box it replaces (the voxel size less the gap), with the same mass (the density follows from the volume). The joints are the same. The objects are drawn exactly as the box objects (a cube of the box's edge for every voxel, the smooth surface on the surface), so only the physics differs. The ground and the shots stay boxes.")]
        [SerializeField] bool sphereVoxels = false;
        [Tooltip("Mass of one voxel in kg.")]
        [SerializeField, Min(0.001f)] float voxelMass = 0.161f;
        [SerializeField] bool rigidJoints = true;
        [Tooltip("Stiffness of the joints' linear part when they are not rigid. The angle lock is always rigid: only a rigid angle lock stores the multiplier that fracture tests.")]
        [SerializeField, Min(1f)] float jointStiffness = 5e3f;
        [Tooltip("A joint breaks when the norm of its angular multiplier is above this.")]
        [SerializeField, Min(0.01f)] float fractureThreshold = 1000f;

        [Header("Ground (applied on Reset)")]
        [Tooltip("The heights of the ground: the red channel of this texture, from 0 (black) to 1 (white), stretched over the ground. Empty: a flat ground at y = 0. The texture has to be readable (Read/Write Enabled in its import settings). The ground is a heightfield body (AVBD_KIND_HEIGHTFIELD): static, solid below its surface without a bottom, nothing beyond its edges. The objects stand on it at the height under their footprint.")]
        [SerializeField] Texture2D heightMap;
        [Tooltip("Width and depth of the ground in meters, centered on the origin.")]
        [SerializeField, Min(10f)] float groundSize = 2000f;
        [Tooltip("Distance between the vertices of the height grid in meters (with a height map; a flat ground has one cell). The surface is bilinear in a cell, and a cell should be larger than a voxel of the objects: a box that has an edge on a sharp ridge and no corner under the surface gets no contact. At most 1025 vertices along a side.")]
        [SerializeField, Min(0.05f)] float groundCellSize = 4f;
        [Tooltip("Height in meters of a black texel (with a height map).")]
        [SerializeField] float groundHeightOffset = 0f;
        [Tooltip("Meters from black to white (with a height map).")]
        [SerializeField] float groundHeightScale = 10f;

        [Header("Plastic joints (applied on Reset)")]
        [SerializeField] bool plasticJoints = true;
        [Tooltip("A plastic joint yields when the norm of its angular multiplier is above this. Keep it below the fracture threshold: a joint breaks before it can yield otherwise.")]
        [SerializeField, Min(0.1f)] float yieldThreshold = 500f;
        [Tooltip("A plastic joint that has yielded breaks once it is bent further than the angle below from where it started.")]
        [SerializeField] bool bendBreak = true;
        [Tooltip("The bend, in degrees, above which a plastic joint breaks (with bend break on).")]
        [SerializeField, Range(1f, 180f)] float bendBreakDegrees = 30f;

        [Header("Linear fracture and plasticity (applied on Reset; need rigid joints)")]
        [Tooltip("A joint breaks when the norm of its linear multiplier (the force it carries) is above the threshold below. Needs rigid joints.")]
        [SerializeField] bool linearFracture = true;
        [SerializeField, Min(0.01f)] float linearFractureThreshold = 1000f;
        [Tooltip("Joints yield in the linear row too: above the yield threshold the joint gives way and keeps the stretch. Needs rigid joints.")]
        [SerializeField] bool linearYield = true;
        [SerializeField, Min(0.1f)] float linearYieldThreshold = 500f;
        [Tooltip("A joint that has yielded linearly breaks once its anchors have moved apart further than the distance below.")]
        [SerializeField] bool stretchBreak = true;
        [SerializeField, Range(0.01f, 2f)] float stretchBreakMeters = 0.09f;

        [Header("Solver")]
        [Tooltip("The solver's constants (AvbdSolverSettings). They are in the panel at the right of the screen and take effect at the next step, no Reset needed. The defaults are the package's, except the lowest penalty (2000, as the demo always used).")]
        [SerializeField, Range(15f, 240f)] float stepsPerSecond = 60f;
        [SerializeField] Vector3 gravity = new Vector3(0f, -10f, 0f);
        [SerializeField, Range(1, 30)] int iterations = 30;
        [Tooltip("Passes of color reduction after each coloring from scratch (AvbdConstraintBuffers.ColoringReductionPasses). Every graph color is one dispatch of the primal sweep, and for a few thousand voxels per color a dispatch costs the latency of one body, not its work, so fewer colors are a faster sweep: about a sixth fewer colors on a voxel lattice with 4 passes. Zero is off. Takes effect at Reset.")]
        [SerializeField, Range(0, 8)] int colorReductionPasses = 4;
        [SerializeField, Range(0f, 1f)] float alpha = 0.925f;
        [SerializeField, Min(0f)] float betaLin = 1e4f;
        [SerializeField, Min(0f)] float betaAng = 100f;
        [SerializeField, Range(0f, 1f)] float gamma = 0.999f;
        [SerializeField, Min(1e-3f)] float penaltyMin = 2000f;
        [SerializeField, Min(1e-3f)] float penaltyMax = 1e10f;
        [Tooltip("Rolling resistance of spheres (AvbdSolverSettings.sphereContactAngularDamping), in 1/s: the spin of a sphere that touches something decays at this rate, so a ball comes to rest instead of rolling for a long time; a rolling ball slows down at about a third of it. The voxels of an object that touch something are damped too. Only with Spheres instead of boxes. 0 is off.")]
        [SerializeField, Min(0f)] float sphereRollingDamping = 5f;
        [Tooltip("Linear velocity damping of spheres (AvbdSolverSettings.sphereContactLinearDamping), in 1/s: the velocity of a sphere that touches something decays at this rate, in every direction, so it also falls and slides more slowly while it touches something; a rolling ball slows down at about 0.7 of it. The voxels of an object that touch something are damped too. Only with Spheres instead of boxes. 0 is off.")]
        [SerializeField, Min(0f)] float sphereLinearDamping;
        [Tooltip("Lets quiet objects fall asleep (AvbdSolverSettings.enableSleeping): bodies that joints or contacts hold together are one island (the solver finds the islands on the GPU every step; the ground joins nothing), so an object, and the objects piled on it, sleep together, when every awake voxel of the island is quiet (only its position counts, not its rotation), and wake together. A sleeping voxel leaves the solve and is a fixed body to the others until something wakes it. The demo builds the settings from these fields every frame, so set the sleeping values here or in the panel, not on the solver.")]
        [SerializeField] bool enableSleeping;
        [Tooltip("Steps in a row that a voxel has to be quiet before it can sleep (AvbdSolverSettings.sleepMinSteps). Every twice this many steps the awake voxels take a new reference position and count again.")]
        [SerializeField, Min(1)] int sleepMinSteps = 30;
        [Tooltip("How far in meters a voxel may move within those steps and still be quiet (AvbdSolverSettings.sleepDistance).")]
        [SerializeField, Min(0f)] float sleepDistance = 0.01f;
        [Tooltip("Unbalanced force below which a driven voxel (one that a group drive of the airplane moves) is quiet, as the speed in m/s that it would give the voxel in one step (AvbdSolverSettings.sleepForce). The other voxels only have the distance test.")]
        [SerializeField, Min(0f)] float sleepForce = 0.05f;
        [Tooltip("The most steps run in one frame; a frame that needs more runs slower than real time.")]
        [SerializeField, Range(1, 4)] int maxStepsPerFrame = 1;
        [Tooltip("Run the dual update of the joints and the contacts inside the primal sweeps and once more after the last one (AvbdSolver.FuseDualUpdate), instead of a dispatch after every sweep. The same result; compare the frame time of both.")]
        [SerializeField] bool fuseDualUpdate = true;

        [Header("Objects")]
        [Tooltip("A folder on disk whose .json voxel files are spawned (one object each, in the order of the file names), read again on Reset. Also typed in the Objects panel. Empty: a built player uses the Objects folder next to the application (made at the first start with the objects that came with the build in it), the editor uses the files of the Resources/JsonMeshImportDemo folder. A player never reads anything else: a folder without .json files is an empty scene.")]
        [SerializeField] string objectFolder = "";

        [Header("Throw")]
        [Tooltip("Speed in meters per second of the voxels that Throw lets fly.")]
        [SerializeField, Range(5f, 200f)] float throwSpeed = 30f;

        [Header("Shots")]
        [Tooltip("Speed of a shot in meters per second.")]
        [SerializeField, Range(5f, 80f)] float shotSpeed = 30f;
        [Tooltip("Edge length of the shot, a cube.")]
        [SerializeField, Range(0.2f, 2f)] float shotSize = 1f;
        [Tooltip("Mass of the shot. A voxel weighs 0.25 kg by default.")]
        [SerializeField, Range(0.1f, 200f)] float shotMass = 50f;
        [Tooltip("Shots alive at once. Shooting more removes the oldest.")]
        [SerializeField, Min(1)] int maxShots = 100;

        [Header("Explosion")]
        [SerializeField, Range(1f, 50f)] float explosionRadius = 5f;
        [SerializeField, Range(0.1f, 1000f)] float explosionForce = 5.1f;
        [SerializeField, Range(0f, 20f)] float explosionDepth = 0.5f;

        [Header("Grab")]
        [SerializeField, Range(0.1f, 10f)] float grabRadius = 1.5f;
        [SerializeField, Range(10f, 2000f)] float grabForce = 10f;
        [Tooltip("Damping ratio of the velocity of each grabbed block. 0 is a spring that swings, 1 is critical damping.")]
        [SerializeField, Range(0f, 3f)] float grabDamping = 1f;
        [Tooltip("How much the force grows with the distance of the grabbed blocks from the center of the screen, per meter: the stiffness is Force times (1 + gain times the distance in meters of the blocks from the line of sight through the held point). 0 is a constant stiffness.")]
        [SerializeField, Range(0f, 5f)] float grabOffsetGain = 0f;

        [Tooltip("Off: the grabbed blocks are pulled with a spring force (Force, Damping ratio and Offset gain). On: each block is placed directly, every frame, at its own place relative to the held point.")]
        [SerializeField] bool grabDirect = false;

        [Header("Air")]
        [Tooltip("Drag on every voxel of the demo: a force against its velocity that grows with the square of the speed, F = k |v| v (a ForceFieldDescriptor.Drag field on DemoGroup). It takes effect at the next step, without a Reset.")]
        [SerializeField] bool airDrag = true;
        [Tooltip("k in N s^2/m^2: half the air density times the drag coefficient times the area of a voxel. 0.024 is a 0.2 m voxel in air (1.2 kg/m^3) with a coefficient of 1; a voxel of 0.25 kg then has a terminal velocity of about 10 m/s.")]
        [SerializeField, Range(0.0005f, 1f)] float dragCoefficient = 0.003f;
        [Tooltip("A voxel with many joints is inside a chunk and is out of the wind: its drag falls from full at the joints of a voxel on a flat face (13 of 18) to none at the joints of a buried voxel (18). A voxel that broke off feels all of it. Off: every voxel has the full drag.")]
        [SerializeField] bool shieldBuriedVoxels = true;

        [Header("View")]
        [Tooltip("Fly camera: right drag to look, W A S D to move, Q and E for down and up (relative to the view, like W A S D), Shift for faster, mouse wheel for the speed.")]
        [SerializeField] bool controlCamera = true;
        [Tooltip("The voxels or blocks cast shadows and receive them (the Universal Render Pipeline only, from the main light of the scene; the built-in pipeline draws none). Costs one more draw of every box for each shadow cascade. With shadows on, the last two dispatches of a step (the final dual update and the velocity update) run on the async compute queue, overlapping the shadow pass, where the GPU supports it (AvbdSolver.OverlapTailWithRendering).")]
        [SerializeField] bool shadows = true;
        [Tooltip("Draws every voxel object with a continuous surface (AvbdVoxelSurface): the voxels share the corners of their lattice while they are joined, so a voxel that moves or bends against its neighbors makes a slope, not a step, and a broken joint opens a crack. Drawing only: the physics and the picking are the same. Off: every voxel is drawn rigidly with its body.")]
        [SerializeField] bool continuousSurface = true;
        [Tooltip("With the continuous surface: blend the normals across joined voxels (AvbdVoxelSurface.SmoothLighting). Off is cheaper to draw.")]
        [SerializeField] bool smoothLighting = false;
        [Tooltip("With the continuous surface: leave out the faces between joined voxels (AvbdVoxelSurface.HideCoveredFaces). Off skips the passes that find them and draws every face.")]
        [SerializeField] bool hideCoveredFaces = true;
        [Tooltip("With the continuous surface: how much the material narrows where it is stretched (AvbdVoxelSurface.Narrowing). 0 = off.")]
        [SerializeField, Range(0f, 1f)] float surfaceNarrowing = 1f;
        [Tooltip("Runs the whole physics step on the GPU's async compute queue while the graphics queue draws the previous step: the picture is one frame behind the physics (AvbdSolver.OverlapStepWithRendering, drawing from AvbdBodyBuffers.RenderState). Only where the GPU and graphics API have an async compute queue and graphics fences (DX12, Vulkan, Metal; not in every editor setup); elsewhere the step runs as usual. Whether it is faster depends on how much of the frame the rendering takes: compare in a GPU trace.")]
        [SerializeField] bool asyncPhysics = false;
        [SerializeField, Min(0.1f)] float moveSpeed = 8f;
        [SerializeField, Min(0.01f)] float lookSensitivity = 0.2f;

        const float VoxelGap = 0.01f;
        const float MaxGapFraction = 0.05f;
        const bool zCurveOrder = true;

        enum ClickMode
        {
            Shoot,
            Explode,
            Throw,
            Grab,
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
        int voxelTotal;

        readonly List<InstanceData> staticInstances = new List<InstanceData>();
        readonly List<Shot> shots = new List<Shot>();
        readonly List<VoxelObject> objects = new List<VoxelObject>();
        readonly List<string> objectLines = new List<string>();
        Material boxMaterial;
        Material chunkMaterial;
        HeightfieldData terrain;
        Material groundMaterial;
        Mesh groundMesh;
        GraphicsBuffer groundInstanceBuffer;
        Mesh cubeMesh;
        GraphicsBuffer chunkInstanceBuffer;
        InstanceData[] chunkInstances;
        InstanceData[] chunkBaseInstances;
        int[] chunkBlockOfSlot = new int[0];
        Mesh chunkMesh;
        readonly List<float3> chunkPositions = new List<float3>();
        readonly List<float3> chunkNormals = new List<float3>();
        readonly List<uint> chunkBlocks = new List<uint>();
        int chunkBlockCount;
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

        const string MasterLabel = "master", LeftElevatorLabel = "left_elevator", RightElevatorLabel = "right_elevator";
        const float LeftElevatorHue = 0f, RightElevatorHue = 1f / 3f, ElevatorSaturation = 0.85f;
        static readonly Vector3 ElevatorAxisLocal = new Vector3(0f, 0f, 1f);
        const float ElevatorPivotChord = 1f / 3f;
        const float OrbitRadius = 40f;
        const float OrbitHeight = 20f;
        const float OrbitSpeed = 30f;
        const float ClimbSpeed = 10f;
        const float ElevatorMaxDegrees = 45f;
        const float ElevatorDegreesPerSecond = 30f;
        const float MaxFlightSpeed = 60f;
        const float MaxTurnRate = 2f;
        static readonly float3 NoseDirection = new float3(-1f, 0f, 0f);
        AvbdGroupRotator rotator;
        AvbdConnectivity connectivity;
        AvbdVoxelSurface surface;
        BodyHandle masterHandle = BodyHandle.Invalid;
        readonly BodySelection[] plateSelection = new BodySelection[2];
        readonly GroupRotateSet[] plateSets = new GroupRotateSet[2];
        GroupRotateSet bodySet;
        readonly BodyHandle[] elevatorPivot = new BodyHandle[2];
        readonly float3[] elevatorPivotLocal = new float3[2];
        readonly List<int>[] elevatorJoints = { new List<int>(), new List<int>() };
        float3 yawPivotLocal;
        bool hasFlyer;
        bool orbitOn;
        bool flying;
        bool elevatorsUp;
        float climb;
        float orbitAngle;
        float3 flightMiddle;
        AvbdGroupRotationDriver flightDriver;
        GroupMoveToDrive moveDrive;
        GroupRotateToDrive turnDrive;
        readonly GroupRotationDrive[] elevatorDrives = new GroupRotationDrive[2];

        static sbyte[] ElevatorSides(VoxelMeshData data)
        {
            int[] left = data.FindLabel(LeftElevatorLabel);
            int[] right = data.FindLabel(RightElevatorLabel);
            if (left == null && right == null)
                return null;
            var sides = new sbyte[data.voxelCount];
            for (int n = 0; n < sides.Length; n++)
                sides[n] = -1;
            if (left != null)
                foreach (int n in left)
                    sides[n] = 0;
            if (right != null)
                foreach (int n in right)
                    sides[n] = 1;
            return sides;
        }

        static int FlyerMaster(VoxelMeshData data)
        {
            int[] master = data.FindLabel(MasterLabel);
            int[] left = data.FindLabel(LeftElevatorLabel);
            int[] right = data.FindLabel(RightElevatorLabel);
            if (master == null || master.Length != 1 || left == null || left.Length == 0 || right == null || right.Length == 0)
                return -1;
            return master[0];
        }

        static void MarkRootRows(VoxelMeshData data, sbyte[] sides, float3[] positions, int first, int masterNumber, bool[] rootRow)
        {
            var joined = new bool[data.voxelCount];
            for (int m = 0; m < data.jointCount; m++)
            {
                int a = data.joints[2 * m], b = data.joints[2 * m + 1];
                if ((sides[a] >= 0) != (sides[b] >= 0))
                    joined[sides[a] >= 0 ? a : b] = true;
            }
            float masterZ = positions[first + masterNumber].z;
            for (int side = 0; side < 2; side++)
            {
                float rootZ = float.NaN;
                float best = float.MaxValue;
                for (int n = 0; n < data.voxelCount; n++)
                {
                    if (!joined[n] || sides[n] != side)
                        continue;
                    float d = Mathf.Abs(positions[first + n].z - masterZ);
                    if (d < best)
                    {
                        best = d;
                        rootZ = positions[first + n].z;
                    }
                }
                if (float.IsNaN(rootZ))
                    continue;
                for (int n = 0; n < data.voxelCount; n++)
                    if (joined[n] && sides[n] == side && Mathf.Abs(positions[first + n].z - rootZ) < 0.5f * data.voxelSize)
                        rootRow[first + n] = true;
            }
        }

        static long HingePairKey(int a, int b) => a < b ? ((long)a << 32) | (uint)b : ((long)b << 32) | (uint)a;

        static void AddFileHinges(VoxelMeshData data, float3 offset, int first, List<(float3 p1, float3 p2)> axes, Dictionary<long, (int axis, VoxelHingeData hinge)> pairs)
        {
            foreach (VoxelHingeData hinge in data.hinges)
            {
                var p1 = new float3(hinge.axisPoints[0], hinge.axisPoints[1], hinge.axisPoints[2]) + offset;
                var p2 = new float3(hinge.axisPoints[3], hinge.axisPoints[4], hinge.axisPoints[5]) + offset;
                axes.Add((p1, p2));
                for (int m = 0; m < hinge.pairs.Length; m += 2)
                    pairs[HingePairKey(first + hinge.pairs[m], first + hinge.pairs[m + 1])] = (axes.Count - 1, hinge);
            }
        }

        bool AddHingeJoints(BodyHandle bodyA, float3 positionA, BodyHandle bodyB, float3 positionB, (float3 p1, float3 p2) axis, JointParameters parameters, float friction = 0f)
        {
            if (!bodyA.IsValid || !bodyB.IsValid)
                return false;
            HingeJoints hinge = constraints.AddHinge(bodyA, positionA, quaternion.identity, bodyB, positionB, quaternion.identity, axis.p1, axis.p2,
                parameters.stiffness, parameters.fractureLinear, parameters.yieldLinear, parameters.stretchLimit, friction);
            return hinge.IsValid;
        }

        void AddHingeAxes(VoxelMeshData data, sbyte[] sides, float3[] positions, int first, int[] hingeOf, List<(float3 p1, float3 p2)> axes)
        {
            for (int side = 0; side < 2; side++)
            {
                float3 low = new float3(float.MaxValue), high = new float3(float.MinValue);
                bool any = false;
                for (int n = 0; n < data.voxelCount; n++)
                {
                    if (sides[n] != side)
                        continue;
                    low = math.min(low, positions[first + n]);
                    high = math.max(high, positions[first + n]);
                    any = true;
                }
                if (!any)
                    continue;
                float x = Mathf.Lerp(low.x, high.x, ElevatorPivotChord);
                float y = 0.5f * (low.y + high.y);
                float zLow = low.z, zHigh = high.z;
                if (zHigh - zLow < data.voxelSize)
                {
                    float mid = 0.5f * (zLow + zHigh);
                    zLow = mid - 0.5f * data.voxelSize;
                    zHigh = mid + 0.5f * data.voxelSize;
                }
                axes.Add((new float3(x, y, zLow), new float3(x, y, zHigh)));
                for (int n = 0; n < data.voxelCount; n++)
                    if (sides[n] == side)
                        hingeOf[first + n] = axes.Count - 1;
            }
        }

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
        ForceFieldHandle dragField;
        float dragFieldCoefficient;
        bool dragFieldShielded;

        static readonly Color SelectedColor = new Color(0.2f, 0.95f, 0.35f);
        int[] staticIndexOfSlot = new int[0];
        readonly List<BodyHandle> staticHandleList = new List<BodyHandle>();
        readonly List<float3> staticSizeList = new List<float3>();
        readonly List<bool> staticImmobileList = new List<bool>();
        readonly List<int> selectedStatic = new List<int>();
        BodyHandle selectedShot;
        bool selectionAnchored;
        bool castingSelection;
        string throwStatus = "";

        Rect panelScreenRect;
        Rect objectsPanelScreenRect;
        GUIStyle boldLabel;
        GUIStyle foldoutStyle;

        const string FolderControl = "JsonMeshImportObjectFolder";
        bool typingInText;

        enum Fold
        {
            ClickOptions, Blocks, Joints, Plastic, Linear, Help,
            Objects, Stepping, Stabilization, Gravity
        }

        readonly bool[] foldOpen = { true, true, false, false, false, true, true, true, false, false };
        int requestFold = -1;

        void OnEnable()
        {
            Shader boxShader = AvbdShaderSet.Load()?.InstancedBoxes;
            if (boxShader == null || !boxShader.isSupported)
            {
                Debug.LogError("JSON Mesh Import Demo: the package's instanced box shader is missing or not supported on this device (it needs compute buffers in the vertex shader, shader model 4.5).");
                enabled = false;
                return;
            }
            boxMaterial = new Material(boxShader) { hideFlags = HideFlags.HideAndDontSave };

            Shader chunkShader = AvbdShaderSet.Load()?.BlockChunks;
            if (chunkShader != null && chunkShader.isSupported)
            {
                chunkMaterial = new Material(chunkShader) { hideFlags = HideFlags.HideAndDontSave };
                groundMaterial = new Material(chunkShader) { hideFlags = HideFlags.HideAndDontSave };
            }
            else
                Debug.LogWarning("JSON Mesh Import Demo: the package's block chunk shader is missing or not supported on this device, so every block is drawn as a cube.");

            meshSource = GameObject.CreatePrimitive(PrimitiveType.Cube);
            cubeMesh = meshSource.GetComponent<MeshFilter>().sharedMesh;
            meshSource.SetActive(false);

            SetUpCameraAndLight();
            BuildSimulation();
            PlaceCameraInFrontOfObjects();
        }

        void OnDisable()
        {
            DestroySimulation();
            if (meshSource != null) Destroy(meshSource);
            meshSource = null;
            cubeMesh = null;
            if (boxMaterial != null) Destroy(boxMaterial);
            boxMaterial = null;
            if (chunkMaterial != null) Destroy(chunkMaterial);
            chunkMaterial = null;
            if (groundMaterial != null) Destroy(groundMaterial);
            groundMaterial = null;

            if (createdLight != null) Destroy(createdLight);
            createdLight = null;
            if (cam != null)
            {
                if (createdCamera) Destroy(cam.gameObject);
                else
                {
                    cam.enabled = true;
                    if (controlCamera) cam.transform.SetPositionAndRotation(savedCameraPosition, savedCameraRotation);
                }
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
            if (requestFold >= 0)
            {
                foldOpen[requestFold] = !foldOpen[requestFold];
                requestFold = -1;
            }
            if (selectedShot.IsValid && !bodies.IsAlive(selectedShot))
                ClearSelection();
            if (requestThrowClick)
            {
                if (clickMode == ClickMode.Throw)
                    ThrowClick();
                requestThrowClick = false;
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

            MoveCamera();
            UpdateGrab();
            tunnelRisk = shotSpeed * solver.Settings.dt > shotSize;

            solver.Settings = CurrentSettings();
            solver.FuseDualUpdate = fuseDualUpdate;

            UpdateAirDrag();

            bodies.ApplyEdits();

            if (surface != null && continuousSurface)
            {
                surface.HideCoveredFaces = hideCoveredFaces;
                surface.Refresh();
            }

            bool renderFromStep = RenderFromStep;
            if (cam != null)
                cam.enabled = !renderFromStep;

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

            if (renderFromStep)
                RenderFrameNow();
            else
                DrawBodies();
        }

        void LateUpdate()
        {
            if (!controlCamera || cam == null)
                return;
            cam.transform.SetPositionAndRotation(camPosition, Quaternion.Euler(pitch, yaw, 0f));
        }

        struct VoxelSource
        {
            public string name, text, location;
        }

        static string DefaultPlayerFolder()
        {
#if UNITY_STANDALONE_WIN || UNITY_STANDALONE_LINUX
            return System.IO.Path.Combine(System.IO.Path.GetDirectoryName(Application.dataPath), "Objects");
#elif UNITY_STANDALONE_OSX
            return System.IO.Path.Combine(System.IO.Path.GetDirectoryName(System.IO.Path.GetDirectoryName(Application.dataPath)), "Objects");
#else
            return System.IO.Path.Combine(Application.persistentDataPath, "Objects");
#endif
        }

        string ChosenFolder(out bool typed)
        {
            string text = objectFolder == null ? "" : objectFolder.Trim().Trim('"').Trim();
            typed = text.Length > 0;
            if (typed)
                return text;
            return Application.isEditor ? null : DefaultPlayerFolder();
        }

        static TextAsset[] BundledFiles()
        {
            TextAsset[] files = Resources.LoadAll<TextAsset>(VoxelFolder);
            System.Array.Sort(files, (a, b) => string.CompareOrdinal(a.name, b.name));
            return files;
        }

        int WriteBundledFiles(string folder)
        {
            int written = 0;
            foreach (TextAsset file in BundledFiles())
            {
                string path = System.IO.Path.Combine(folder, file.name + ".json");
                try
                {
                    System.IO.File.WriteAllText(path, file.text);
                    written++;
                }
                catch (System.Exception ex)
                {
                    Debug.LogError("JSON Mesh Import Demo: \"" + path + "\" could not be written: " + ex.Message);
                    objectLines.Add(DisplayName(file.name) + ": could not be written to the folder, " + ex.Message);
                }
            }
            return written;
        }

        void GatherSources(List<VoxelSource> into)
        {
            string folder = ChosenFolder(out bool typed);
            if (folder == null)
            {
                TextAsset[] files = BundledFiles();
                if (files.Length == 0)
                {
                    Debug.LogError("JSON Mesh Import Demo: there are no voxel files in a Resources/" + VoxelFolder + " folder, so there is nothing to spawn.");
                    objectLines.Add("no voxel files in Resources/" + VoxelFolder);
                }
                foreach (TextAsset file in files)
                    into.Add(new VoxelSource { name = file.name, text = file.text, location = "Resources/" + VoxelFolder + "/" + file.name });
                return;
            }

            bool exists = false;
            try
            {
                if (!System.IO.Directory.Exists(folder) && !typed)
                {
                    System.IO.Directory.CreateDirectory(folder);
                    int written = WriteBundledFiles(folder);
                    objectLines.Add("made the folder " + folder + " and put the " + written + " objects that came with the build in it");
                }
                exists = System.IO.Directory.Exists(folder);
                if (exists)
                {
                    string[] paths = System.IO.Directory.GetFiles(folder, "*.json", System.IO.SearchOption.TopDirectoryOnly);
                    System.Array.Sort(paths, System.StringComparer.Ordinal);
                    foreach (string path in paths)
                    {
                        string name = System.IO.Path.GetFileNameWithoutExtension(path);
                        try
                        {
                            into.Add(new VoxelSource { name = name, text = System.IO.File.ReadAllText(path), location = path });
                        }
                        catch (System.Exception ex)
                        {
                            Debug.LogError("JSON Mesh Import Demo: \"" + path + "\" could not be read: " + ex.Message);
                            objectLines.Add(DisplayName(name) + ": could not be read, " + ex.Message);
                        }
                    }
                }
            }
            catch (System.Exception ex)
            {
                Debug.LogError("JSON Mesh Import Demo: the folder \"" + folder + "\" could not be read: " + ex.Message);
                objectLines.Add("could not read the folder " + folder + ": " + ex.Message);
                return;
            }

            if (!exists)
            {
                Debug.LogWarning("JSON Mesh Import Demo: the folder \"" + folder + "\" does not exist, so there is nothing to spawn.");
                objectLines.Add("the folder " + folder + " does not exist: nothing to spawn");
            }
            else if (into.Count == 0)
            {
                Debug.LogWarning("JSON Mesh Import Demo: the folder \"" + folder + "\" has no .json files, so there is nothing to spawn.");
                objectLines.Add("no .json files in " + folder + ": nothing to spawn");
            }
            else
            {
                objectLines.Insert(0, "objects from the folder " + folder);
            }
        }

        void LoadObjects()
        {
            objects.Clear();
            objectLines.Clear();
            voxelTotal = 0;

            var sources = new List<VoxelSource>();
            GatherSources(sources);

            foreach (VoxelSource file in sources)
            {
                string name = DisplayName(file.name);
                if (!VoxelMeshData.TryParse(file.text, out VoxelMeshData data, out string error))
                {
                    Debug.LogError("JSON Mesh Import Demo: \"" + file.location + "\" was not loaded: " + error);
                    objectLines.Add(name + ": not loaded, " + error);
                    continue;
                }

                float3 min = new float3(float.MaxValue), max = new float3(float.MinValue);
                for (int n = 0; n < data.voxelCount; n++)
                {
                    float3 at = data.VoxelPosition(n);
                    min = math.min(min, at);
                    max = math.max(max, at);
                }
                float3 origin = new float3(data.origin[0], data.origin[1], data.origin[2]);
                float3 boxMin = origin + min * data.voxelSize;
                float3 boxMax = origin + (max + 1f) * data.voxelSize;

                var item = new VoxelObject
                {
                    name = name,
                    data = data,
                    offset = new float3(-(boxMin.x + boxMax.x) * 0.5f, -boxMin.y, -(boxMin.z + boxMax.z) * 0.5f),
                    extent = boxMax - boxMin,
                    boxMin = boxMin,
                    boxMax = boxMax,
                };
                objects.Add(item);
                voxelTotal += data.voxelCount;
                int longJoints = data.CountLongJoints();
                objectLines.Add(name + ": " + data.voxelCount + " voxels, " + data.jointCount + " joints"
                    + (longJoints > 0 ? " (" + longJoints + " between voxels that are not neighbors)" : "")
                    + (data.CountHingeJoints() > 0 ? ", " + data.CountHingeJoints() + " of them hinge joints (" + data.hinges.Length + " hinges)" : "")
                    + (data.voxelSets != null && data.voxelSets.Length > 0 ? ", " + data.voxelSets.Length + " voxel property sets" : "")
                    + (data.jointSets != null && data.jointSets.Length > 0 ? ", " + data.jointSets.Length + " joint property sets" : "") + ", "
                    + item.extent.x.ToString("0.0") + " x " + item.extent.y.ToString("0.0") + " x " + item.extent.z.ToString("0.0") + " m"
                    + (data.HasChunks ? ", " + data.chunkCount + " smooth blocks" : ", no smooth surface in the file"));
                if (item.extent.x > ObjectSpacing || item.extent.z > ObjectSpacing)
                    Debug.LogWarning("JSON Mesh Import Demo: \"" + name + "\" is wider than the " + ObjectSpacing + " m between the objects and will overlap its neighbor.");
            }

            for (int i = 0; i < objects.Count; i++)
                objects[i].offset.x += (i - (objects.Count - 1) * 0.5f) * ObjectSpacing;

            foreach (VoxelObject o in objects)
                o.offset.y += GroundTop(o.boxMin.x + o.offset.x, o.boxMax.x + o.offset.x, o.boxMin.z + o.offset.z, o.boxMax.z + o.offset.z);
        }

        HeightfieldData BuildTerrain()
        {
            float size = Mathf.Max(groundSize, 10f);
            if (heightMap != null)
            {
                try
                {
                    int count = Mathf.Clamp(Mathf.CeilToInt(size / Mathf.Max(groundCellSize, 0.05f)) + 1, 2, 1025);
                    var heights = new float[count * count];
                    for (int j = 0; j < count; j++)
                        for (int i = 0; i < count; i++)
                            heights[j * count + i] = groundHeightOffset + groundHeightScale * heightMap.GetPixelBilinear(i / (float)(count - 1), j / (float)(count - 1)).r;
                    return HeightfieldData.CreateCentered(count, count, size / (count - 1), heights);
                }
                catch (UnityException ex)
                {
                    Debug.LogError("JSON Mesh Import Demo: the height map \"" + heightMap.name + "\" cannot be read (turn on Read/Write Enabled in its import settings), so the ground is flat: " + ex.Message);
                }
            }
            return HeightfieldData.CreateFlat(size, size, size);
        }

        float GroundTop(float xMin, float xMax, float zMin, float zMax)
        {
            if (terrain == null)
                return 0f;
            float top = float.NegativeInfinity;
            float cell = terrain.CellSize;
            int i0 = Mathf.Max(0, Mathf.CeilToInt((xMin - terrain.Origin.x) / cell));
            int i1 = Mathf.Min(terrain.CountX - 1, Mathf.FloorToInt((xMax - terrain.Origin.x) / cell));
            int j0 = Mathf.Max(0, Mathf.CeilToInt((zMin - terrain.Origin.y) / cell));
            int j1 = Mathf.Min(terrain.CountZ - 1, Mathf.FloorToInt((zMax - terrain.Origin.y) / cell));
            for (int j = j0; j <= j1; j++)
                for (int i = i0; i <= i1; i++)
                    top = Mathf.Max(top, terrain.Height(i, j));

            int nx = Mathf.Clamp(Mathf.CeilToInt((xMax - xMin) / (cell * 0.25f)), 1, 256);
            int nz = Mathf.Clamp(Mathf.CeilToInt((zMax - zMin) / (cell * 0.25f)), 1, 256);
            for (int j = 0; j <= nz; j++)
                for (int i = 0; i <= nx; i++)
                    if (terrain.TrySample(Mathf.Lerp(xMin, xMax, i / (float)nx), Mathf.Lerp(zMin, zMax, j / (float)nz), out float h, out _))
                        top = Mathf.Max(top, h);
            return float.IsNegativeInfinity(top) ? 0f : top;
        }

        void CreateGroundMesh(BodyHandle ground, Color color)
        {
            if (groundMaterial == null || terrain == null || !ground.IsValid)
                return;
            int nx = terrain.CountX;
            int nz = terrain.CountZ;
            var vertices = new ChunkVertex[nx * nz + (nx - 1) * (nz - 1)];
            for (int j = 0; j < nz; j++)
                for (int i = 0; i < nx; i++)
                {
                    float hx0 = terrain.Height(Mathf.Max(i - 1, 0), j), hx1 = terrain.Height(Mathf.Min(i + 1, nx - 1), j);
                    float hz0 = terrain.Height(i, Mathf.Max(j - 1, 0)), hz1 = terrain.Height(i, Mathf.Min(j + 1, nz - 1));
                    float spanX = (Mathf.Min(i + 1, nx - 1) - Mathf.Max(i - 1, 0)) * terrain.CellSize;
                    float spanZ = (Mathf.Min(j + 1, nz - 1) - Mathf.Max(j - 1, 0)) * terrain.CellSize;
                    vertices[j * nx + i] = new ChunkVertex
                    {
                        position = terrain.Vertex(i, j),
                        normal = math.normalize(new float3(-(hx1 - hx0) / spanX, 1f, -(hz1 - hz0) / spanZ)),
                        block = 0u,
                    };
                }
            var indices = new int[(nx - 1) * (nz - 1) * 12];
            int n = 0;
            for (int j = 0; j < nz - 1; j++)
                for (int i = 0; i < nx - 1; i++)
                {
                    int v00 = j * nx + i, v10 = v00 + 1, v01 = v00 + nx, v11 = v01 + 1;
                    int middle = nx * nz + j * (nx - 1) + i;
                    float x = terrain.Origin.x + (i + 0.5f) * terrain.CellSize;
                    float z = terrain.Origin.y + (j + 0.5f) * terrain.CellSize;
                    terrain.TrySample(x, z, out float height, out float3 normal);
                    vertices[middle] = new ChunkVertex { position = new float3(x, height, z), normal = normal, block = 0u };
                    indices[n++] = middle; indices[n++] = v00; indices[n++] = v01;
                    indices[n++] = middle; indices[n++] = v01; indices[n++] = v11;
                    indices[n++] = middle; indices[n++] = v11; indices[n++] = v10;
                    indices[n++] = middle; indices[n++] = v10; indices[n++] = v00;
                }

            groundMesh = new Mesh { name = "AVBD ground", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.HideAndDontSave };
            groundMesh.SetVertexBufferParams(vertices.Length,
                new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.Float32, 3),
                new VertexAttributeDescriptor(VertexAttribute.Normal, VertexAttributeFormat.Float32, 3),
                new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.UInt32, 1));
            groundMesh.SetVertexBufferData(vertices, 0, 0, vertices.Length, 0, MeshUpdateFlags.DontRecalculateBounds);
            groundMesh.SetIndexBufferParams(indices.Length, IndexFormat.UInt32);
            groundMesh.SetIndexBufferData(indices, 0, 0, indices.Length, MeshUpdateFlags.DontRecalculateBounds);
            groundMesh.SetSubMesh(0, new SubMeshDescriptor(0, indices.Length), MeshUpdateFlags.DontRecalculateBounds);
            groundMesh.bounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f));

            groundInstanceBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, UnsafeUtility.SizeOf<InstanceData>());
            groundInstanceBuffer.SetData(new[] { MakeInstance(ground, float3.zero, color) });
            groundMaterial.SetBuffer("_Poses", bodies.State);
            groundMaterial.SetBuffer("_Instances", groundInstanceBuffer);
        }

        static string DisplayName(string assetName)
        {
            string name = assetName;
            if (name.EndsWith(".json", System.StringComparison.OrdinalIgnoreCase))
                name = name.Substring(0, name.Length - ".json".Length);
            if (name.EndsWith(".voxels", System.StringComparison.OrdinalIgnoreCase))
                name = name.Substring(0, name.Length - ".voxels".Length);
            return name;
        }

        void BuildSimulation()
        {
            DestroySimulation();
            terrain = BuildTerrain();
            LoadObjects();

            int jointsInFiles = 0;
            foreach (VoxelObject o in objects)
                jointsInFiles += o.data.jointCount;

            maxShots = Mathf.Max(maxShots, 1);
            int capacity = 1 + voxelTotal + maxShots + 8;
            bodies = new AvbdBodyBuffers(capacity);
            if (bodies.State.stride != UnsafeUtility.SizeOf<BodyStateRecord>())
                throw new System.InvalidOperationException("The package's body state record changed; update BodyStateRecord in JsonMeshImportDemo.");
            staticInstances.Clear();

            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            settings.penaltyMin = 2000f;
            settings.iterations = iterations;
            int manifoldSlots = Mathf.Min(voxelTotal * 8 + maxShots * 16 + 256, AvbdConstraintBuffers.MaxContactManifolds);
            int hingeExtra = 0;
            bool setsPlastic = false;
            foreach (VoxelObject o in objects)
            {
                hingeExtra += o.data.CountHingeJoints();
                if (o.data.hinges != null)
                    foreach (VoxelHingeData hinge in o.data.hinges)
                        if ((hinge.linearYield != null && hinge.linearYield.mode == 2) || (hinge.friction != null && hinge.friction.mode == 2))
                            setsPlastic = true;
                if (o.data.jointSets != null)
                    foreach (JointSetData set in o.data.jointSets)
                    {
                        JointParameters resolved = ResolveJointSet(set);
                        if (!float.IsPositiveInfinity(resolved.yield) || !float.IsPositiveInfinity(resolved.yieldLinear))
                            setsPlastic = true;
                    }
                sbyte[] elevators = ElevatorSides(o.data);
                if (elevators == null)
                    continue;
                for (int m = 0; m < o.data.jointCount; m++)
                    if ((elevators[o.data.joints[2 * m]] >= 0) != (elevators[o.data.joints[2 * m + 1]] >= 0))
                        hingeExtra++;
            }
            int jointCapacity = jointsInFiles + hingeExtra + 8;
            constraints = new AvbdConstraintBuffers(bodies, jointCapacity, null, manifoldSlots, (plasticJoints || (linearYield && rigidJoints) || setsPlastic) ? jointCapacity : 0);
            constraints.ColoringReductionPasses = colorReductionPasses;
            solver = new AvbdSolver(bodies, settings, null, constraints);
            raycaster = new AvbdRaycaster(bodies) { SpheresAsBoxes = sphereVoxels };
            labeler = new AvbdGroupLabeler(bodies);
            mover = new AvbdGroupMover(bodies);
            simulationVersion++;

            var descriptors = new List<BodyDescriptor>(1 + voxelTotal);
            var instanceSizes = new List<float3>(1 + voxelTotal);
            var instanceColors = new List<Color>(1 + voxelTotal);
            staticHandleList.Clear();
            staticImmobileList.Clear();
            var positions = new float3[voxelTotal];
            var elevatorSide = new sbyte[voxelTotal];
            var rootRow = new bool[voxelTotal];
            var hingeOf = new int[voxelTotal];
            for (int n = 0; n < hingeOf.Length; n++)
                hingeOf[n] = -1;
            var hingeAxes = new List<(float3 p1, float3 p2)>();
            var fileHingePairs = new Dictionary<long, (int axis, VoxelHingeData hinge)>();
            var jointSetOfPair = new Dictionary<long, int>();
            var jointSetParameters = new List<JointParameters>();

            BodyDescriptor groundBody = BodyDescriptor.Heightfield(terrain, float3.zero);
            groundBody.groupMask = DemoGroup;
            descriptors.Add(groundBody);
            instanceSizes.Add(groundMaterial != null ? terrain.BoundingSize : new float3(terrain.BoundingSize.x, 0.02f, terrain.BoundingSize.z));
            instanceColors.Add(new Color(0.30f, 0.33f, 0.36f));

            int first = 0;
            int masterVoxel = -1, masterObjectFirst = 0, masterObjectCount = 0;
            for (int i = 0; i < objects.Count; i++)
            {
                VoxelObject o = objects[i];
                VoxelMeshData data = o.data;
                sbyte[] sides = ElevatorSides(data);
                int flyerMaster = masterVoxel < 0 ? FlyerMaster(data) : -1;
                if (flyerMaster >= 0)
                {
                    masterVoxel = first + flyerMaster;
                    masterObjectFirst = first;
                    masterObjectCount = data.voxelCount;
                }
                float edge = data.voxelSize - Mathf.Min(VoxelGap, MaxGapFraction * data.voxelSize);
                var size = new float3(edge);
                float volume = sphereVoxels ? Mathf.PI / 6f * edge * edge * edge : edge * edge * edge;
                float density = voxelMass / volume;
                int[] voxelSetOf = VoxelSetIndices(data);
                AddFileJointSets(data, first, jointSetParameters, jointSetOfPair);
                int[] depths = VoxelDepths(data, out int deepest);
                for (int n = 0; n < data.voxelCount; n++)
                {
                    float3 position = data.VoxelCenter(n) + o.offset;
                    positions[first + n] = position;
                    elevatorSide[first + n] = sides != null ? sides[n] : (sbyte)-1;
                    float voxelDensity = density;
                    float? voxelFriction = null;
                    if (voxelSetOf != null && voxelSetOf[n] >= 0)
                    {
                        VoxelSetData voxelSet = data.voxelSets[voxelSetOf[n]];
                        if (voxelSet.density != null && voxelSet.density.mode == 2)
                            voxelDensity *= voxelSet.density.value;
                        if (voxelSet.friction != null && voxelSet.friction.mode == 2)
                            voxelFriction = voxelSet.friction.value;
                    }
                    BodyDescriptor voxelBody = sphereVoxels ? DemoSphere(0.5f * edge, voxelDensity, position) : DemoBox(size, voxelDensity, position);
                    if (voxelFriction.HasValue)
                        voxelBody.friction = voxelFriction.Value;
                    descriptors.Add(voxelBody);
                    instanceSizes.Add(size);
                    instanceColors.Add(elevatorSide[first + n] >= 0
                        ? Color.HSVToRGB(elevatorSide[first + n] == 0 ? LeftElevatorHue : RightElevatorHue, ElevatorSaturation, SurfaceBrightness)
                        : VoxelColor(i, depths[n], deepest));
                }
                bool fileHinges = flyerMaster < 0 && data.hinges != null && data.hinges.Length > 0;
                if (fileHinges)
                    AddFileHinges(data, o.offset, first, hingeAxes, fileHingePairs);
                if (flyerMaster >= 0)
                    MarkRootRows(data, sides, positions, first, flyerMaster, rootRow);
                else if (sides != null && !fileHinges)
                    AddHingeAxes(data, sides, positions, first, hingeOf, hingeAxes);
                first += data.voxelCount;
            }
            var spawned = new BodyHandle[descriptors.Count];
            bodies.SpawnBatch(descriptors, spawned, zCurveOrder);

            bool[] drawnAsChunk = new bool[spawned.Length];
            bool chunksWanted = smoothSurface && chunkMaterial != null;
            if (chunksWanted)
            {
                first = 0;
                foreach (VoxelObject o in objects)
                {
                    if (o.data.HasChunks)
                        for (int c = 0; c < o.data.chunkCount; c++)
                            drawnAsChunk[1 + first + o.data.chunkVoxels[c]] = spawned[1 + first + o.data.chunkVoxels[c]].IsValid;
                    first += o.data.voxelCount;
                }
            }
            for (int i = 0; i < spawned.Length; i++)
                AddStaticInstance(spawned[i], instanceSizes[i], instanceColors[i], i == 0, drawnAsChunk[i] || (i == 0 && groundMaterial != null));
            CreateGroundMesh(spawned[0], instanceColors[0]);
            var filledFaces = new byte[spawned.Length];
            for (int i = 0; i < filledFaces.Length; i++)
                filledFaces[i] = AvbdVoxelSurface.AllFaces;
            if (chunksWanted)
                CreateChunkMesh(spawned, drawnAsChunk, instanceColors, filledFaces);

            int pairCount = 0;
            foreach (VoxelObject o in objects)
                pairCount += o.data.jointCount;
            var pairKeys = new ulong[pairCount];
            var pairIds = new int[pairCount];
            var pairA = new int[pairCount];
            var pairB = new int[pairCount];
            int pair = 0;
            first = 0;
            foreach (VoxelObject o in objects)
            {
                int[] pairs = o.data.joints;
                for (int m = 0; m < o.data.jointCount; m++)
                {
                    int a = first + pairs[2 * m];
                    int b = first + pairs[2 * m + 1];
                    BodyHandle handleA = spawned[1 + a];
                    BodyHandle handleB = spawned[1 + b];
                    ulong key = ulong.MaxValue;
                    if (handleA.IsValid && handleB.IsValid)
                    {
                        uint low = (uint)Mathf.Min(handleA.Slot, handleB.Slot);
                        uint high = (uint)Mathf.Max(handleA.Slot, handleB.Slot);
                        key = ((ulong)low << 32) | high;
                    }
                    pairKeys[pair] = key;
                    pairIds[pair] = pair;
                    pairA[pair] = a;
                    pairB[pair] = b;
                    pair++;
                }
                first += o.data.voxelCount;
            }
            System.Array.Sort(pairKeys, pairIds);

            jointCount = 0;
            elevatorJoints[0].Clear();
            elevatorJoints[1].Clear();
            var surfaceJoints = new List<int>();
            JointParameters demoParameters = DemoJointParameters();
            for (int m = 0; m < pairCount; m++)
            {
                int a = pairA[pairIds[m]];
                int b = pairB[pairIds[m]];
                JointParameters parameters = demoParameters;
                if (jointSetOfPair.Count > 0 && jointSetOfPair.TryGetValue(HingePairKey(a, b), out int parameterSet))
                    parameters = jointSetParameters[parameterSet];
                if (fileHingePairs.Count > 0 && fileHingePairs.TryGetValue(HingePairKey(a, b), out (int axis, VoxelHingeData hinge) fileHinge))
                {
                    if (AddHingeJoints(spawned[1 + a], positions[a], spawned[1 + b], positions[b], hingeAxes[fileHinge.axis], ResolveFileHinge(fileHinge.hinge, parameters), Overridden(fileHinge.hinge.friction, 0f)))
                        jointCount += 2;
                    continue;
                }
                int plateVoxel = hingeOf[a] >= 0 ? a : (hingeOf[b] >= 0 ? b : -1);
                if (plateVoxel >= 0 && (elevatorSide[a] >= 0) != (elevatorSide[b] >= 0))
                {
                    int fuselageVoxel = plateVoxel == a ? b : a;
                    (float3 p1, float3 p2) axis = hingeAxes[hingeOf[plateVoxel]];
                    if (AddHingeJoints(spawned[1 + plateVoxel], positions[plateVoxel], spawned[1 + fuselageVoxel], positions[fuselageVoxel], axis, parameters))
                        jointCount += 2;
                    continue;
                }
                int joint = Join(spawned[1 + a], positions[a], spawned[1 + b], positions[b], parameters);
                if (joint < 0)
                    continue;
                if (elevatorSide[a] == elevatorSide[b])
                    surfaceJoints.Add(joint);
                if (a >= masterObjectFirst && a < masterObjectFirst + masterObjectCount && (elevatorSide[a] >= 0) != (elevatorSide[b] >= 0))
                    elevatorJoints[elevatorSide[a] >= 0 ? elevatorSide[a] : elevatorSide[b]].Add(joint);
            }
            bodies.ApplyEdits();
            BuildFlight(spawned, positions, elevatorSide, rootRow, masterVoxel, masterObjectFirst, masterObjectCount);
            BuildSurface(spawned, surfaceJoints, filledFaces);

            CreateInstanceBuffer();

            accumulator = 0f;
            stepMs = 0f;
        }

        void BuildSurface(BodyHandle[] spawned, List<int> joints, byte[] filledFaces)
        {
            if (constraints.HasPendingChanges)
                constraints.Rebuild();
            surface = new AvbdVoxelSurface(bodies, constraints);
            int first = 0;
            foreach (VoxelObject o in objects)
            {
                VoxelMeshData data = o.data;
                var voxelBodies = new BodyHandle[data.voxelCount];
                var cells = new int3[data.voxelCount];
                var filled = new byte[data.voxelCount];
                System.Array.Copy(filledFaces, 1 + first, filled, 0, data.voxelCount);
                for (int n = 0; n < data.voxelCount; n++)
                {
                    voxelBodies[n] = spawned[1 + first + n];
                    cells[n] = new int3(data.voxels[3 * n], data.voxels[3 * n + 1], data.voxels[3 * n + 2]);
                }
                surface.Add(voxelBodies, cells, data.voxelSize, joints, filled);
                first += data.voxelCount;
            }

            surface.SetBoxMesh(cubeMesh);
            if (chunkPositions.Count > 0)
                surface.SetChunkVertices(chunkPositions, chunkNormals, chunkBlocks, chunkInstanceBuffer);
        }

        void BuildFlight(BodyHandle[] spawned, float3[] positions, sbyte[] side, bool[] rootRow, int masterVoxel, int bodyFirst, int bodyCount)
        {
            hasFlyer = false;
            flying = false;
            climb = 0f;
            elevatorsUp = true;
            orbitAngle = 0f;
            masterHandle = masterVoxel >= 0 ? spawned[1 + masterVoxel] : BodyHandle.Invalid;
            if (!masterHandle.IsValid || bodyCount <= 0)
                return;

            bodySet = null;
            var airplane = new BodySelection(bodies.Capacity);
            float3 airplaneMin = new float3(float.MaxValue), airplaneMax = new float3(float.MinValue);
            for (int g = bodyFirst; g < bodyFirst + bodyCount; g++)
            {
                if (!spawned[1 + g].IsValid)
                    continue;
                airplane.Set(spawned[1 + g]);
                airplaneMin = math.min(airplaneMin, positions[g]);
                airplaneMax = math.max(airplaneMax, positions[g]);
            }
            float3 middle = (airplaneMin + airplaneMax) * 0.5f;
            yawPivotLocal = middle - positions[masterVoxel];
            flightMiddle = middle;

            for (int s = 0; s < 2; s++)
            {
                elevatorPivot[s] = BodyHandle.Invalid;
                plateSelection[s] = new BodySelection(bodies.Capacity);
                float3 min = new float3(float.MaxValue), max = new float3(float.MinValue);
                float rootZ = 0f;
                int count = 0;
                for (int g = bodyFirst; g < bodyFirst + bodyCount; g++)
                {
                    if (side[g] != s || !spawned[1 + g].IsValid)
                        continue;
                    plateSelection[s].Set(spawned[1 + g]);
                    min = math.min(min, positions[g]);
                    max = math.max(max, positions[g]);
                    if (rootRow[g])
                        rootZ = positions[g].z;
                    count++;
                }
                if (count == 0)
                    continue;

                float3 target = (min + max) * 0.5f;
                target.x = math.lerp(min.x, max.x, ElevatorPivotChord);
                target.z = rootZ;
                int best = -1;
                float bestDistance = float.MaxValue;
                for (int g = bodyFirst; g < bodyFirst + bodyCount; g++)
                {
                    if (side[g] != s || !rootRow[g] || !spawned[1 + g].IsValid)
                        continue;
                    float d = math.lengthsq(positions[g] - target);
                    if (d < bestDistance)
                    {
                        bestDistance = d;
                        best = g;
                    }
                }
                if (best < 0)
                    continue;
                elevatorPivot[s] = spawned[1 + best];
                elevatorPivotLocal[s] = target - positions[best];
            }

            rotator = new AvbdGroupRotator(bodies, constraints);
            connectivity = new AvbdConnectivity(bodies, constraints);
            if (constraints.HasPendingChanges)
                constraints.Rebuild();
            if (!bodies.IsAlive(masterHandle))
                return;
            connectivity.SetObject(masterHandle);

            flightDriver = new AvbdGroupRotationDriver(solver, rotator);
            bodySet = rotator.CreateSet(airplane);
            for (int s = 0; s < 2; s++)
            {
                if (!elevatorPivot[s].IsValid)
                    continue;
                plateSets[s] = rotator.CreateSet(plateSelection[s], elevatorJoints[s]);
                elevatorDrives[s] = flightDriver.AddDrive(connectivity, plateSets[s], elevatorPivot[s], elevatorPivotLocal[s], ElevatorAxisLocal, ElevatorDegreesPerSecond * Mathf.Deg2Rad, startPose: GroupStartPose.Shift);
            }
            moveDrive = flightDriver.AddMoveToDrive(connectivity, bodySet, masterHandle, yawPivotLocal, MaxFlightSpeed, GroupStartPose.Keep);
            turnDrive = flightDriver.AddRotateToDrive(connectivity, bodySet, masterHandle, yawPivotLocal, MaxTurnRate, GroupStartPose.Keep);
            moveDrive.TargetPosition = flightMiddle;
            turnDrive.TargetRotation = quaternion.identity;
            hasFlyer = true;
        }

        void UpdateFlight()
        {
            if (flightDriver == null || solver == null)
                return;
            if (orbitOn != flying)
            {
                flying = orbitOn;
                moveDrive.Enabled = flying;
                turnDrive.Enabled = flying;
                if (!flying)
                {
                    for (int s = 0; s < 2; s++)
                    {
                        if (elevatorDrives[s] != null)
                            elevatorDrives[s].TargetAngle = elevatorDrives[s].Angle;
                    }
                }
            }
            if (!flying)
                return;

            float dt = solver.Settings.dt;
            float3 up = new float3(0f, 1f, 0f);
            if (climb < OrbitHeight)
                climb = math.min(OrbitHeight, climb + ClimbSpeed * dt);
            else
                orbitAngle += OrbitSpeed / OrbitRadius * dt;
            float3 fromCenter = OrbitRadius * math.cross(NoseDirection, up);
            quaternion yaw = quaternion.AxisAngle(up, orbitAngle);
            moveDrive.TargetPosition = flightMiddle - fromCenter + math.mul(yaw, fromCenter) + up * climb;
            turnDrive.TargetRotation = yaw;

            float limit = ElevatorMaxDegrees * Mathf.Deg2Rad;
            for (int s = 0; s < 2; s++)
            {
                if (elevatorDrives[s] == null)
                    continue;
                if (elevatorDrives[s].Angle >= limit)
                    elevatorsUp = false;
                else if (elevatorDrives[s].Angle <= -limit)
                    elevatorsUp = true;
                break;
            }
            float plateTarget = (elevatorsUp ? 1f : -1f) * limit;
            for (int s = 0; s < 2; s++)
            {
                if (elevatorDrives[s] != null)
                    elevatorDrives[s].TargetAngle = plateTarget;
            }
        }

        void CreateChunkMesh(BodyHandle[] spawned, bool[] drawnAsChunk, List<Color> colors, byte[] filledFaces)
        {
            var blocks = new List<InstanceData>();
            var vertices = new List<ChunkVertex>();
            chunkPositions.Clear();
            chunkNormals.Clear();
            chunkBlocks.Clear();
            var indices = new List<int>();
            var positions = new List<float3>();
            var normals = new List<float3>();
            var triangles = new List<int>();
            var emitted = new Dictionary<int, int>();
            int first = 0;
            foreach (VoxelObject o in objects)
            {
                VoxelMeshData data = o.data;
                for (int c = 0; data.HasChunks && c < data.chunkCount; c++)
                {
                    int descriptorIndex = 1 + first + data.chunkVoxels[c];
                    if (!drawnAsChunk[descriptorIndex])
                        continue;
                    uint block = (uint)blocks.Count;
                    blocks.Add(MakeInstance(spawned[descriptorIndex], float3.zero, colors[descriptorIndex]));

                    int from = data.chunkVertexStart[c];
                    positions.Clear();
                    normals.Clear();
                    for (int v = from; v < data.chunkVertexStart[c + 1]; v++)
                    {
                        positions.Add(new float3(data.chunkPositions[3 * v], data.chunkPositions[3 * v + 1], data.chunkPositions[3 * v + 2]));
                        normals.Add(new float3(data.chunkNormals[3 * v], data.chunkNormals[3 * v + 1], data.chunkNormals[3 * v + 2]));
                    }
                    triangles.Clear();
                    for (int m = 3 * data.chunkTriangleStart[c]; m < 3 * data.chunkTriangleStart[c + 1]; m++)
                        triangles.Add(data.chunkTriangles[m]);
                    var triangleFaces = new int[triangles.Count / 3];
                    filledFaces[descriptorIndex] = AvbdVoxelSurface.FindCutFaces(positions, normals, triangles, data.voxelSize, triangleFaces);

                    emitted.Clear();
                    for (int m = 0; m < triangles.Count; m++)
                    {
                        int v = triangles[m];
                        int face = triangleFaces[m / 3];
                        int key = v * 7 + face + 1;
                        if (!emitted.TryGetValue(key, out int index))
                        {
                            index = vertices.Count;
                            vertices.Add(new ChunkVertex { position = positions[v], normal = normals[v], block = AvbdVoxelSurface.ChunkBlock(block, face) });
                            chunkPositions.Add(positions[v]);
                            chunkNormals.Add(normals[v]);
                            chunkBlocks.Add(AvbdVoxelSurface.ChunkBlock(block, face));
                            emitted.Add(key, index);
                        }
                        indices.Add(index);
                    }
                }
                first += data.voxelCount;
            }

            chunkBlockCount = blocks.Count;
            if (chunkBlockCount == 0)
                return;

            chunkMesh = new Mesh { name = "AVBD block chunks", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.HideAndDontSave };
            chunkMesh.SetVertexBufferParams(vertices.Count,
                new VertexAttributeDescriptor(VertexAttribute.Position, VertexAttributeFormat.Float32, 3),
                new VertexAttributeDescriptor(VertexAttribute.Normal, VertexAttributeFormat.Float32, 3),
                new VertexAttributeDescriptor(VertexAttribute.TexCoord0, VertexAttributeFormat.UInt32, 1));
            chunkMesh.SetVertexBufferData(vertices, 0, 0, vertices.Count, 0, MeshUpdateFlags.DontRecalculateBounds);
            chunkMesh.SetIndexBufferParams(indices.Count, IndexFormat.UInt32);
            chunkMesh.SetIndexBufferData(indices, 0, 0, indices.Count, MeshUpdateFlags.DontRecalculateBounds);
            chunkMesh.SetSubMesh(0, new SubMeshDescriptor(0, indices.Count), MeshUpdateFlags.DontRecalculateBounds);
            chunkMesh.bounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f));

            chunkBaseInstances = blocks.ToArray();
            chunkInstances = blocks.ToArray();
            chunkBlockOfSlot = new int[bodies.Capacity];
            for (int i = 0; i < chunkBlockOfSlot.Length; i++)
                chunkBlockOfSlot[i] = -1;
            for (int i = 0; i < chunkBaseInstances.Length; i++)
                chunkBlockOfSlot[chunkBaseInstances[i].slot] = i;
            chunkInstanceBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, blocks.Count, UnsafeUtility.SizeOf<InstanceData>());
            chunkInstanceBuffer.SetData(chunkInstances);
            chunkMaterial.SetBuffer("_Poses", bodies.State);
            chunkMaterial.SetBuffer("_Instances", chunkInstanceBuffer);
        }

        int Join(BodyHandle a, float3 positionA, BodyHandle b, float3 positionB, JointParameters p)
        {
            if (!a.IsValid || !b.IsValid)
                return -1;
            float3 anchor = (positionA + positionB) * 0.5f;
            int index = constraints.AddJoint(a, b, anchor - positionA, anchor - positionB, p.stiffness, float.PositiveInfinity, p.fracture, p.yield, p.bendLimit,
                p.fractureLinear, p.yieldLinear, p.stretchLimit);
            if (index >= 0)
                jointCount++;
            return index;
        }

        struct JointParameters
        {
            public float stiffness, fracture, yield, bendLimit, fractureLinear, yieldLinear, stretchLimit;
        }

        JointParameters DemoJointParameters()
        {
            return new JointParameters
            {
                stiffness = rigidJoints ? float.PositiveInfinity : jointStiffness,
                fracture = fractureThreshold,
                yield = plasticJoints ? yieldThreshold : float.PositiveInfinity,
                bendLimit = plasticJoints && bendBreak ? Mathf.Min(bendBreakDegrees * Mathf.Deg2Rad, Mathf.PI) : float.PositiveInfinity,
                fractureLinear = rigidJoints && linearFracture ? linearFractureThreshold : float.PositiveInfinity,
                yieldLinear = rigidJoints && linearYield ? linearYieldThreshold : float.PositiveInfinity,
                stretchLimit = rigidJoints && linearYield && stretchBreak ? stretchBreakMeters : float.PositiveInfinity,
            };
        }

        static float Overridden(VoxelPropertyData property, float demoValue, float scale = 1f)
        {
            if (property == null || property.mode == 0)
                return demoValue;
            return property.mode == 1 ? float.PositiveInfinity : property.value * scale;
        }

        JointParameters ResolveJointSet(JointSetData set)
        {
            JointParameters p = DemoJointParameters();
            p.stiffness = Overridden(set.stiffness, p.stiffness);
            p.fracture = Overridden(set.fracture, p.fracture);
            p.yield = Overridden(set.yield, p.yield);
            p.bendLimit = set.bendLimit != null && set.bendLimit.mode == 2 ? Mathf.Min(set.bendLimit.value * Mathf.Deg2Rad, Mathf.PI) : Overridden(set.bendLimit, p.bendLimit);
            p.fractureLinear = Overridden(set.linearFracture, p.fractureLinear);
            p.yieldLinear = Overridden(set.linearYield, p.yieldLinear);
            p.stretchLimit = Overridden(set.stretchLimit, p.stretchLimit);
            if (float.IsPositiveInfinity(p.yield))
                p.bendLimit = float.PositiveInfinity;
            return KeepLinearRules(p);
        }

        static JointParameters ResolveFileHinge(VoxelHingeData hinge, JointParameters p)
        {
            p.stiffness = Overridden(hinge.stiffness, p.stiffness);
            p.fractureLinear = Overridden(hinge.linearFracture, p.fractureLinear);
            p.yieldLinear = Overridden(hinge.linearYield, p.yieldLinear);
            p.stretchLimit = Overridden(hinge.stretchLimit, p.stretchLimit);
            return KeepLinearRules(p);
        }

        static JointParameters KeepLinearRules(JointParameters p)
        {
            if (!float.IsPositiveInfinity(p.stiffness))
                p.fractureLinear = p.yieldLinear = p.stretchLimit = float.PositiveInfinity;
            if (float.IsPositiveInfinity(p.yieldLinear))
                p.stretchLimit = float.PositiveInfinity;
            return p;
        }

        static int[] VoxelSetIndices(VoxelMeshData data)
        {
            if (data.voxelSets == null || data.voxelSets.Length == 0)
                return null;
            var of = new int[data.voxelCount];
            for (int n = 0; n < of.Length; n++)
                of[n] = -1;
            for (int s = 0; s < data.voxelSets.Length; s++)
                foreach (int n in data.voxelSets[s].voxels)
                    of[n] = s;
            return of;
        }

        void AddFileJointSets(VoxelMeshData data, int first, List<JointParameters> parameters, Dictionary<long, int> pairs)
        {
            if (data.jointSets == null)
                return;
            foreach (JointSetData set in data.jointSets)
            {
                parameters.Add(ResolveJointSet(set));
                for (int m = 0; m < set.pairs.Length; m += 2)
                    pairs[HingePairKey(first + set.pairs[m], first + set.pairs[m + 1])] = parameters.Count - 1;
            }
        }

        const float SurfaceBrightness = 0.92f;
        const float CoreBrightness = 0.12f;

        static Color VoxelColor(int objectIndex, int depth, int deepest)
        {
            float hue = Mathf.Repeat(0.02f + 0.17f * objectIndex, 1f);
            float t = deepest > 0 ? (float)depth / deepest : 0f;
            return Color.HSVToRGB(hue, 0.55f, Mathf.Lerp(SurfaceBrightness, CoreBrightness, t));
        }

        static int[] VoxelDepths(VoxelMeshData data, out int deepest)
        {
            int count = data.voxelCount;
            var depths = new int[count];
            deepest = 0;
            if (count == 0)
                return depths;

            int minI = int.MaxValue, minJ = int.MaxValue, minK = int.MaxValue, maxI = int.MinValue, maxJ = int.MinValue, maxK = int.MinValue;
            for (int n = 0; n < count; n++)
            {
                int i = data.voxels[3 * n], j = data.voxels[3 * n + 1], k = data.voxels[3 * n + 2];
                minI = Mathf.Min(minI, i); maxI = Mathf.Max(maxI, i);
                minJ = Mathf.Min(minJ, j); maxJ = Mathf.Max(maxJ, j);
                minK = Mathf.Min(minK, k); maxK = Mathf.Max(maxK, k);
            }
            int sizeI = maxI - minI + 3, sizeJ = maxJ - minJ + 3, sizeK = maxK - minK + 3;
            var voxelAt = new int[sizeI * sizeJ * sizeK];
            var cellOf = new int[count];
            for (int n = 0; n < count; n++)
            {
                int cell = ((data.voxels[3 * n] - minI + 1) * sizeJ + (data.voxels[3 * n + 1] - minJ + 1)) * sizeK + (data.voxels[3 * n + 2] - minK + 1);
                cellOf[n] = cell;
                voxelAt[cell] = n + 1;
            }

            var offsets = new int[26];
            int count26 = 0;
            for (int di = -1; di <= 1; di++)
                for (int dj = -1; dj <= 1; dj++)
                    for (int dk = -1; dk <= 1; dk++)
                        if (di != 0 || dj != 0 || dk != 0)
                            offsets[count26++] = (di * sizeJ + dj) * sizeK + dk;

            var queue = new int[count];
            int head = 0, tail = 0;
            for (int n = 0; n < count; n++)
            {
                depths[n] = -1;
                for (int o = 0; o < 26; o++)
                {
                    if (voxelAt[cellOf[n] + offsets[o]] == 0)
                    {
                        depths[n] = 0;
                        queue[tail++] = n;
                        break;
                    }
                }
            }
            while (head < tail)
            {
                int n = queue[head++];
                for (int o = 0; o < 26; o++)
                {
                    int next = voxelAt[cellOf[n] + offsets[o]] - 1;
                    if (next >= 0 && depths[next] < 0)
                    {
                        depths[next] = depths[n] + 1;
                        deepest = Mathf.Max(deepest, depths[next]);
                        queue[tail++] = next;
                    }
                }
            }
            return depths;
        }

        void AddStaticInstance(BodyHandle handle, float3 size, Color color, bool immobile = false, bool drawnAsChunk = false)
        {
            if (!handle.IsValid)
                return;
            staticInstances.Add(MakeInstance(handle, drawnAsChunk ? float3.zero : size, color));
            staticSizeList.Add(size);
            staticHandleList.Add(handle);
            staticImmobileList.Add(immobile);
        }

        static InstanceData MakeInstance(BodyHandle handle, float3 size, Color color)
        {
            if (QualitySettings.activeColorSpace == ColorSpace.Linear)
                color = color.linear;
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

        AvbdSolverSettings CurrentSettings()
        {
            float lowest = Mathf.Max(penaltyMin, 1e-3f);
            return new AvbdSolverSettings
            {
                dt = 1f / Mathf.Max(stepsPerSecond, 1f),
                gravity = gravity,
                iterations = iterations,
                alpha = Mathf.Clamp01(alpha),
                betaLin = Mathf.Max(betaLin, 0f),
                betaAng = Mathf.Max(betaAng, 0f),
                gamma = Mathf.Clamp01(gamma),
                penaltyMin = lowest,
                penaltyMax = Mathf.Max(penaltyMax, lowest),
                sphereContactAngularDamping = Mathf.Max(sphereRollingDamping, 0f),
                sphereContactLinearDamping = Mathf.Max(sphereLinearDamping, 0f),
                enableSleeping = enableSleeping,
                sleepMinSteps = Mathf.Max(sleepMinSteps, 1),
                sleepDistance = Mathf.Max(sleepDistance, 0f),
                sleepForce = Mathf.Max(sleepForce, 0f),
                sleepCheckInterval = AvbdSolverSettings.Default.sleepCheckInterval,
                sleepWakeRounds = AvbdSolverSettings.Default.sleepWakeRounds,
                islandIterations = AvbdSolverSettings.Default.islandIterations,
            };
        }

        static BodyDescriptor DemoSphere(float radius, float density, float3 position)
        {
            BodyDescriptor d = BodyDescriptor.Sphere(radius, density, position);
            d.groupMask = DemoGroup;
            return d;
        }

        static BodyDescriptor DemoBox(float3 size, float density, float3 position)
        {
            BodyDescriptor d = BodyDescriptor.Box(size, density, position);
            d.groupMask = DemoGroup;
            return d;
        }

        void DestroySimulation()
        {
            selectedStatic.Clear();
            selectedShot = BodyHandle.Invalid;
            selectionAnchored = false;
            castingSelection = false;
            throwStatus = "";
            staticHandleList.Clear();
            staticSizeList.Clear();
            staticImmobileList.Clear();
            staticIndexOfSlot = new int[0];
            shots.Clear();
            staticInstances.Clear();
            if (instanceBuffer != null) instanceBuffer.Release();
            instanceBuffer = null;
            instances = null;
            staticCount = 0;
            if (chunkInstanceBuffer != null) chunkInstanceBuffer.Release();
            chunkInstanceBuffer = null;
            chunkInstances = null;
            chunkBaseInstances = null;
            chunkBlockOfSlot = new int[0];
            if (chunkMesh != null) Destroy(chunkMesh);
            chunkMesh = null;
            chunkPositions.Clear();
            chunkNormals.Clear();
            chunkBlocks.Clear();
            chunkBlockCount = 0;
            if (groundMesh != null) Destroy(groundMesh);
            groundMesh = null;
            if (groundInstanceBuffer != null) groundInstanceBuffer.Release();
            groundInstanceBuffer = null;
            terrain = null;
            grabActive = false;
            grabHeld = false;
            grabToken++;
            grabField = ForceFieldHandle.Invalid;
            dragField = ForceFieldHandle.Invalid;
            grabStatus = "";
            grabIsDirect = false;
            if (labeler != null) labeler.Dispose();
            labeler = null;
            if (mover != null) mover.Dispose();
            mover = null;
            if (flightDriver != null) flightDriver.Dispose();
            flightDriver = null;
            moveDrive = null;
            turnDrive = null;
            if (bodySet != null) bodySet.Dispose();
            bodySet = null;
            for (int s = 0; s < 2; s++)
            {
                elevatorDrives[s] = null;
                if (plateSets[s] != null) plateSets[s].Dispose();
                plateSets[s] = null;
            }
            if (rotator != null) rotator.Dispose();
            rotator = null;
            if (connectivity != null) connectivity.Dispose();
            connectivity = null;
            if (surface != null) surface.Dispose();
            surface = null;
            masterHandle = BodyHandle.Invalid;
            hasFlyer = false;
            flying = false;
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
            float3 origin = cam.transform.position;
            float3 direction = cam.transform.forward;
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
            bodies.WaitForAsyncWork();
            bodies.State.GetData(state);

            const float tolerance = 0.1f;
            float best = tolerance;
            int bestStatic = -1;
            BodyHandle bestShot = BodyHandle.Invalid;
            for (int i = 0; i < staticCount; i++)
            {
                float d = BoxDistance(state[staticHandleList[i].Slot], staticSizeList[i], point);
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
            ColorChunks(true);

            throwStatus = "Selected " + selectedStatic.Count + (selectedStatic.Count == 1 ? " voxel." : " voxels.")
                + (selectionAnchored ? " " + heldByImmobile + " joints still hold them to the ground: they cannot be thrown until those break." : "");
        }

        void ColorChunks(bool selected)
        {
            if (chunkInstanceBuffer == null || chunkInstances == null)
                return;
            foreach (int index in selectedStatic)
            {
                int block = chunkBlockOfSlot[staticHandleList[index].Slot];
                if (block < 0)
                    continue;
                chunkInstances[block] = chunkBaseInstances[block];
                if (selected)
                    chunkInstances[block].color = ShaderColor(SelectedColor);
            }
            chunkInstanceBuffer.SetData(chunkInstances);
        }

        void ClearSelection()
        {
            if (selectedStatic.Count > 0 && instanceBuffer != null && instances != null)
            {
                for (int i = 0; i < selectedStatic.Count; i++)
                    instances[selectedStatic[i]] = staticInstances[selectedStatic[i]];
                instanceBuffer.SetData(instances, 0, 0, staticCount);
                ColorChunks(false);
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
                    sizes.Add(0.5f * math.length(staticSizeList[index]));
                }
            }
            if (handles.Count == 0)
            {
                ClearSelection();
                throwStatus = "Nothing to throw.";
                return;
            }

            var state = new BodyStateRecord[bodies.Capacity];
            bodies.WaitForAsyncWork();
            bodies.State.GetData(state);
            float3 centroid = float3.zero;
            foreach (BodyHandle h in handles)
                centroid += state[h.Slot].position.xyz;
            centroid /= handles.Count;
            float radius = 0f;
            for (int i = 0; i < handles.Count; i++)
                radius = math.max(radius, math.length(state[handles[i].Slot].position.xyz - centroid) + sizes[i]);

            float3 origin = cam.transform.position;
            float3 direction = cam.transform.forward;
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
            raycaster.Cast(origin, direction, RayMaxDistance, hit =>
            {
                if (version != simulationVersion || solver == null)
                    return;
                if (!hit.hit)
                {
                    explosionStatus = "No explosion: the ray from the camera hit nothing.";
                    return;
                }

                string waits = paused ? " (waits for the next step)" : "";
                if (hit.body.IsValid)
                {
                    float3 local = hit.localPoint + math.normalizesafe(hit.localDirection) * depth;
                    explosionStatus = solver.Explode(hit.body, local, radius, force)
                        ? "Explosion on block " + hit.body.Slot + ", " + hit.distance.ToString("0.0") + " m to the surface" + waits
                        : "Not queued: too many explosions for one step.";
                    return;
                }

                float3 center = origin + math.normalizesafe(direction) * (hit.distance + depth);
                explosionStatus = solver.Explode(center, radius, force)
                    ? "Explosion at (" + center.x.ToString("0.0") + ", " + center.y.ToString("0.0") + ", " + center.z.ToString("0.0") + "), "
                        + hit.distance.ToString("0.0") + " m to the surface" + waits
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

        void UpdateAirDrag()
        {
            if (solver == null)
                return;
            if (!airDrag)
            {
                if (dragField.IsValid)
                    solver.RemoveForceField(dragField);
                dragField = ForceFieldHandle.Invalid;
                return;
            }
            ForceFieldDescriptor field = shieldBuriedVoxels
                ? ForceFieldDescriptor.ShieldedDrag(DemoGroup, 0f, dragCoefficient, float3.zero, 18f, 13f)
                : ForceFieldDescriptor.Drag(DemoGroup, 0f, dragCoefficient);
            if (!dragField.IsValid)
                dragField = solver.AddForceField(field);
            else if (dragFieldCoefficient != dragCoefficient || dragFieldShielded != shieldBuriedVoxels)
                solver.UpdateForceField(dragField, field);
            dragFieldCoefficient = dragCoefficient;
            dragFieldShielded = shieldBuriedVoxels;
        }

        static bool SolverSupportsAsync => AvbdSolver.AsyncComputeSupported;

        bool RenderFromStep => asyncPhysics && SolverSupportsAsync && cam != null;
        int renderedFrame = -1;

        void RenderFrameNow()
        {
            if (renderedFrame == Time.frameCount)
                return;
            renderedFrame = Time.frameCount;
            DrawBodies();
            cam.Render();
        }

        void StepOnce()
        {
            var watch = System.Diagnostics.Stopwatch.StartNew();
            solver.OverlapTailWithRendering = shadows;
            solver.OverlapStepWithRendering = asyncPhysics;
            UpdateFlight();
            solver.RenderStateReady = RenderFromStep ? RenderFrameNow : null;
            solver.Step();
            watch.Stop();
            float ms = (float)watch.Elapsed.TotalMilliseconds;
            stepMs = stepMs <= 0f ? ms : Mathf.Lerp(stepMs, ms, 0.1f);
        }

        void DrawBodies()
        {
            boxMaterial.SetBuffer("_Poses", bodies.RenderState);
            if (chunkMaterial != null)
                chunkMaterial.SetBuffer("_Poses", bodies.RenderState);
            if (groundMaterial != null && groundMesh != null)
                groundMaterial.SetBuffer("_Poses", bodies.RenderState);

            if (surface != null && continuousSurface)
            {
                surface.SmoothLighting = smoothLighting;
                surface.Narrowing = surfaceNarrowing;
                surface.Update();
                surface.Bind(boxMaterial);
                if (chunkMaterial != null)
                    surface.Bind(chunkMaterial);
            }
            else
            {
                AvbdVoxelSurface.Unbind(boxMaterial);
                if (chunkMaterial != null)
                    AvbdVoxelSurface.Unbind(chunkMaterial);
            }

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
            Color ambient = new Color(0.35f, 0.37f, 0.40f);
            SetLight(boxMaterial, toLight, lightColor, ambient);

            var renderParams = new RenderParams(boxMaterial)
            {
                worldBounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f)),
                shadowCastingMode = shadows ? UnityEngine.Rendering.ShadowCastingMode.On : UnityEngine.Rendering.ShadowCastingMode.Off,
                receiveShadows = shadows,
                layer = gameObject.layer,
            };
            Graphics.RenderMeshPrimitives(renderParams, cubeMesh, 0, staticCount + shots.Count);

            if (groundMesh != null)
            {
                SetLight(groundMaterial, toLight, lightColor, ambient);
                renderParams.material = groundMaterial;
                Graphics.RenderMeshPrimitives(renderParams, groundMesh, 0, 1);
            }

            if (chunkMesh != null)
            {
                chunkMaterial.SetVector("_LightDirection", toLight);
                chunkMaterial.SetColor("_LightColor", lightColor);
                chunkMaterial.SetColor("_AmbientColor", new Color(0.35f, 0.37f, 0.40f));
                renderParams.material = chunkMaterial;
                Graphics.RenderMeshPrimitives(renderParams, chunkMesh, 0, 1);
            }
        }

        static void SetLight(Material material, Vector3 toLight, Color lightColor, Color ambient)
        {
            material.SetVector("_LightDirection", toLight);
            material.SetColor("_LightColor", lightColor);
            material.SetColor("_AmbientColor", ambient);
        }

        void PlaceCameraInFrontOfObjects()
        {
            float width = ObjectSpacing, height = 2f, depth = ObjectSpacing;
            foreach (VoxelObject o in objects)
            {
                width = Mathf.Max(width, o.extent.x);
                height = Mathf.Max(height, o.extent.y);
                depth = Mathf.Max(depth, o.extent.z);
            }
            width += Mathf.Max(objects.Count - 1, 0) * ObjectSpacing;
            camPosition = new Vector3(0f, 1.5f + 0.4f * height, -(0.6f * width + 0.5f * depth + 3f));
            yaw = 0f;
            pitch = 5f;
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
            if (foldoutStyle == null)
                foldoutStyle = new GUIStyle(GUI.skin.button) { alignment = TextAnchor.MiddleLeft, fontStyle = FontStyle.Bold };

            Event e = Event.current;
            if (e.type == EventType.Repaint)
                DrawCrosshair();
            if (e.rawType == EventType.MouseUp && e.button == 0)
                grabHeld = false;

            DrawObjectsPanel();
            DrawPanel();
            typingInText = GUI.GetNameOfFocusedControl() == FolderControl;
            if (typingInText)
                held.Clear();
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

            GUILayout.Label("Left click:", boldLabel);
            GUILayout.BeginHorizontal();
            for (int i = 0; i < ClickModeNames.Length; i++)
            {
                if (GUILayout.Toggle(clickMode == (ClickMode)i, ClickModeNames[i], GUI.skin.button) && clickMode != (ClickMode)i)
                    requestMode = i;
            }
            GUILayout.EndHorizontal();

            if (Foldout(Fold.ClickOptions, "Options of the click mode"))
                DrawClickModeOptions();

            GUILayout.Space(4f);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button(paused ? "Play" : "Pause")) paused = !paused;
            if (GUILayout.Button("Step")) { paused = true; requestStep = true; }
            if (GUILayout.Button("Clear shots")) requestClearShots = true;
            if (GUILayout.Button("Reset")) requestReset = true;
            GUILayout.EndHorizontal();

            if (Foldout(Fold.Blocks, "Blocks"))
                DrawBlockSettings();
            if (Foldout(Fold.Joints, "Joints and fracture"))
                DrawJointSettings();
            if (Foldout(Fold.Plastic, "Plastic yield (bending)"))
                DrawPlasticSettings();
            if (Foldout(Fold.Linear, "Linear fracture and yield (stretching)"))
                DrawLinearSettings();

            if (hasFlyer)
            {
                GUILayout.Space(4f);
                orbitOn = GUILayout.Toggle(orbitOn, "Toggle F18 orbit");
            }

            GUILayout.Space(4f);
            GUILayout.Label("bodies " + (staticCount + chunkBlockCount + shots.Count) + "   shots " + shots.Count + "/" + maxShots);

            GUILayout.Space(4f);
            if (Foldout(Fold.Help, "Controls"))
                GUILayout.Label("Left click: shoot, explode, click to select and click again to throw, or hold to grab (the mode buttons)\nSpace: pause   R: reset\nRight drag: look   W A S D Q E: move (Shift: faster)\nMouse wheel: camera speed (" + moveSpeed.ToString("0.#") + " m/s)");

            GUILayout.EndVertical();
            Rect used = GUILayoutUtility.GetLastRect();
            GUILayout.EndArea();

            if (Event.current.type == EventType.Repaint)
                panelScreenRect = new Rect(0f, 0f, (width + 2f * margin) * scale, (used.yMax + 2f * margin) * scale);

            GUI.matrix = oldMatrix;
        }

        void DrawObjectsPanel()
        {
            const float margin = 8f;
            const float width = 340f;
            float scale = Mathf.Clamp(Screen.height / 800f, 1f, 2.5f);

            Matrix4x4 oldMatrix = GUI.matrix;
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));

            GUILayout.BeginArea(new Rect(Screen.width / scale - width - margin, margin, width, Screen.height / scale - 2f * margin));
            GUILayout.BeginVertical(GUI.skin.box);
            GUILayout.Label("step " + stepMs.ToString("0.00") + " ms (CPU side)   frame " + frameMs.ToString("0.0") + " ms");
            if (behindRealTime)
                GUILayout.Label("running slower than real time");
            if (Foldout(Fold.Objects, "Objects (Reset reads the files again)"))
            {
                GUILayout.Label("Folder of voxel files (.json); empty: " + (Application.isEditor ? "the sample's own files" : "the Objects folder next to the application"));
                GUI.SetNextControlName(FolderControl);
                objectFolder = GUILayout.TextField(objectFolder ?? "");
                if (GUILayout.Button("Spawn the objects of this folder (Reset, R)"))
                    requestReset = true;
                foreach (string line in objectLines)
                    GUILayout.Label(line);
            }
            GUILayout.EndVertical();

            GUILayout.Space(4f);
            GUILayout.BeginVertical(GUI.skin.box);
            GUILayout.Label("AVBD solver settings (apply at the next step)", boldLabel);
            if (Foldout(Fold.Stepping, "Time step and iterations"))
                DrawSteppingSettings();
            if (Foldout(Fold.Stabilization, "Stabilization and penalties"))
                DrawStabilizationSettings();
            if (Foldout(Fold.Gravity, "Gravity and forces"))
                DrawGravityAndForces();

            if (GUILayout.Button("Default solver settings"))
            {
                AvbdSolverSettings d = AvbdSolverSettings.Default;
                stepsPerSecond = 1f / d.dt;
                gravity = d.gravity;
                iterations = d.iterations;
                alpha = d.alpha;
                betaLin = d.betaLin;
                betaAng = d.betaAng;
                gamma = d.gamma;
                penaltyMin = 2000f;
                penaltyMax = d.penaltyMax;
                sphereRollingDamping = 5f;
                sphereLinearDamping = d.sphereContactLinearDamping;
                enableSleeping = d.enableSleeping;
                sleepMinSteps = d.sleepMinSteps;
                sleepDistance = d.sleepDistance;
                sleepForce = d.sleepForce;
                maxStepsPerFrame = 2;
                fuseDualUpdate = true;
            }
            GUILayout.EndVertical();

            Rect used = GUILayoutUtility.GetLastRect();
            GUILayout.EndArea();

            if (Event.current.type == EventType.Repaint)
                objectsPanelScreenRect = new Rect(Screen.width - (width + 2f * margin) * scale, 0f, (width + 2f * margin) * scale, (used.yMax + 2f * margin) * scale);

            GUI.matrix = oldMatrix;
        }

        void DrawClickModeOptions()
        {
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
                    : "Click a voxel to select it and every voxel joined to it.");
                GUILayout.Label(throwStatus);
            }
            else if (clickMode == ClickMode.Explode)
            {
                GUILayout.Label("Radius: " + explosionRadius.ToString("0.0") + " m");
                explosionRadius = GUILayout.HorizontalSlider(explosionRadius, 1f, 50f);

                GUILayout.Label("Force: " + explosionForce.ToString(explosionForce < 10f ? "0.0" : "0") + " N s   (" + (explosionForce / voxelMass).ToString("0") + " m/s for a voxel at the center)");
                explosionForce = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(explosionForce), -1f, 3f)), 0.1f, 1000f);

                GUILayout.Label("Depth: " + explosionDepth.ToString("0.0") + " m   (behind the surface the camera ray hits)");
                explosionDepth = GUILayout.HorizontalSlider(explosionDepth, 0f, 20f);

                GUILayout.Label(explosionStatus);
            }
            else
            {
                GUILayout.Label("Radius: " + grabRadius.ToString("0.0") + " m   (blocks around the point the ray hits)");
                grabRadius = GUILayout.HorizontalSlider(grabRadius, 0.1f, 10f);

                bool grabEnabled = GUI.enabled;
                if (GUILayout.Toggle(grabDirect, "Direct: move the blocks, no force (mass and inertia unchanged)") != grabDirect)
                    requestGrabDirect = grabDirect ? 0 : 1;
                GUI.enabled = grabEnabled && !grabDirect;

                GUILayout.Label("Force: " + grabForce.ToString("0") + " N/m   (a pull of this many N per meter the blocks are from the held point)");
                grabForce = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(grabForce), 1f, Mathf.Log10(2000f))), 10f, 2000f);

                GUILayout.Label("Damping ratio: " + grabDamping.ToString("0.00") + "   (0 swings, 1 is critical)");
                grabDamping = GUILayout.HorizontalSlider(grabDamping, 0f, 3f);

                GUILayout.Label("Offset gain: " + grabOffsetGain.ToString("0.00") + " per m   (the force grows with the distance of the blocks from the center of the screen)");
                grabOffsetGain = GUILayout.HorizontalSlider(grabOffsetGain, 0f, 5f);

                GUI.enabled = grabEnabled;

                GUILayout.Label(grabActive ? "Holding at " + grabDistance.ToString("0.0") + " m from the camera" : grabStatus);
            }
        }

        void DrawBlockSettings()
        {
            smoothSurface = GUILayout.Toggle(smoothSurface, "Smooth surface (needs chunks in the file, see the objects panel)");
            continuousSurface = GUILayout.Toggle(continuousSurface, "Continuous surface (joined voxels share corners)");
            bool wasEnabled = GUI.enabled;
            GUI.enabled = wasEnabled && continuousSurface;
            smoothLighting = GUILayout.Toggle(smoothLighting, "Smooth lighting across voxels (off is cheaper)");
            hideCoveredFaces = GUILayout.Toggle(hideCoveredFaces, "Hide faces between joined voxels");
            GUILayout.Label("Narrowing when stretched: " + surfaceNarrowing.ToString("0.00"));
            surfaceNarrowing = GUILayout.HorizontalSlider(surfaceNarrowing, 0f, 1f);
            GUI.enabled = wasEnabled;
            shadows = GUILayout.Toggle(shadows, "Shadows (URP)");
            asyncPhysics = GUILayout.Toggle(asyncPhysics, "Physics on the async compute queue, drawing one frame behind" + (SolverSupportsAsync ? "" : "   (not supported here)"));
            if (asyncPhysics && SolverSupportsAsync)
                GUILayout.Label("   the frame is rendered from inside the step, right after the copy of the poses");
            sphereVoxels = GUILayout.Toggle(sphereVoxels, "Spheres instead of boxes   (applied on Reset)");

            GUILayout.Label("Voxel mass: " + voxelMass.ToString(voxelMass < 1f ? "0.000" : "0.0") + " kg");
            voxelMass = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(voxelMass), -2f, 1f)), 0.01f, 10f);
        }

        void DrawJointSettings()
        {
            rigidJoints = GUILayout.Toggle(rigidJoints, "Rigid joints");
            GUILayout.Label("Joint stiffness: " + (rigidJoints ? "rigid (the slider is not used)" : jointStiffness.ToString("0.0e+0")));
            jointStiffness = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(jointStiffness), 2f, 8f)), 1e2f, 1e8f);

            GUILayout.Label("Fracture threshold: " + fractureThreshold.ToString(fractureThreshold < 10f ? "0.0" : "0"));
            fractureThreshold = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(fractureThreshold), 0f, 4f)), 1f, 1e4f);
        }

        void DrawPlasticSettings()
        {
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
        }

        void DrawLinearSettings()
        {
            bool wasEnabled = GUI.enabled;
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
        }

        void DrawSteppingSettings()
        {
            GUILayout.Label("Time step: " + (1f / stepsPerSecond * 1000f).ToString("0.0") + " ms   (" + stepsPerSecond.ToString("0") + " steps per second)");
            stepsPerSecond = Mathf.Round(GUILayout.HorizontalSlider(stepsPerSecond, 15f, 240f));

            GUILayout.Label("Iterations: " + iterations + "   (a primal and a dual pass each)");
            iterations = Mathf.RoundToInt(GUILayout.HorizontalSlider(iterations, 1, 30));

            GUILayout.Label("Max steps per frame: " + maxStepsPerFrame + "   (more is slower than real time)");
            maxStepsPerFrame = Mathf.RoundToInt(GUILayout.HorizontalSlider(maxStepsPerFrame, 1, 4));

            fuseDualUpdate = GUILayout.Toggle(fuseDualUpdate, "Dual update inside the primal sweeps   (same result, fewer dispatches)");
        }

        void DrawStabilizationSettings()
        {
            GUILayout.Label("Alpha: " + alpha.ToString("0.000") + "   (stabilization: 1 none, 0 full)");
            alpha = GUILayout.HorizontalSlider(alpha, 0f, 1f);

            betaLin = LogSlider("Beta linear", betaLin, 1f, 1e7f, "   (penalty ramping, linear rows)");
            betaAng = LogSlider("Beta angular", betaAng, 1f, 1e6f, "   (penalty ramping, angular rows)");

            GUILayout.Label("Gamma: " + gamma.ToString("0.0000") + "   (warm start decay)");
            gamma = GUILayout.HorizontalSlider(gamma, 0f, 1f);

            penaltyMin = LogSlider("Penalty min", penaltyMin, 1f, 1e8f, "   (lowest penalty of a row)");
            penaltyMax = LogSlider("Penalty max", penaltyMax, 1f, 1e12f, "   (highest penalty of a row)");
        }

        void DrawGravityAndForces()
        {
            GUILayout.Label("Gravity: (" + gravity.x.ToString("0.0") + ", " + gravity.y.ToString("0.0") + ", " + gravity.z.ToString("0.0") + ") m/s^2");
            gravity.x = GUILayout.HorizontalSlider(gravity.x, -30f, 30f);
            gravity.y = GUILayout.HorizontalSlider(gravity.y, -30f, 30f);
            gravity.z = GUILayout.HorizontalSlider(gravity.z, -30f, 30f);

            GUILayout.Label("Sphere rolling damping: " + sphereRollingDamping.ToString("0.0") + " /s   (spin decay of a sphere that touches something; 0 is off)");
            sphereRollingDamping = GUILayout.HorizontalSlider(sphereRollingDamping, 0f, 20f);
            GUILayout.Label("Sphere linear damping: " + sphereLinearDamping.ToString("0.0") + " /s   (velocity decay of a sphere that touches something; 0 is off)");
            sphereLinearDamping = GUILayout.HorizontalSlider(sphereLinearDamping, 0f, 20f);

            GUILayout.Space(4f);
            enableSleeping = GUILayout.Toggle(enableSleeping, "Sleeping objects (an object sleeps whole)");
            bool sleepEnabled = GUI.enabled;
            GUI.enabled = sleepEnabled && enableSleeping;
            GUILayout.Label("Quiet for " + sleepMinSteps + " steps");
            sleepMinSteps = Mathf.Max(1, Mathf.RoundToInt(GUILayout.HorizontalSlider(sleepMinSteps, 1f, 120f)));
            GUILayout.Label("Moves less than " + sleepDistance.ToString("0.####") + " m");
            sleepDistance = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(Mathf.Max(sleepDistance, 1e-4f)), -4f, 1f)), 1e-4f, 10f);
            GUILayout.Label("Driven voxels: unbalanced force below " + sleepForce.ToString("0.###") + " m/s per step");
            sleepForce = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(Mathf.Max(sleepForce, 1e-3f)), -3f, 6f)), 1e-3f, 1e6f);
            GUI.enabled = sleepEnabled;

            GUILayout.Space(4f);
            airDrag = GUILayout.Toggle(airDrag, "Air drag on the voxels");
            bool airEnabled = GUI.enabled;
            GUI.enabled = airEnabled && airDrag;
            GUILayout.Label("Drag k: " + dragCoefficient.ToString("0.000") + " N s^2/m^2   (terminal speed of a voxel ~ " + Mathf.Sqrt(voxelMass * 9.81f / dragCoefficient).ToString("0") + " m/s)");
            dragCoefficient = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(dragCoefficient), Mathf.Log10(0.0005f), 0f)), 0.0005f, 1f);
            GUI.enabled = airEnabled;
        }

        bool Foldout(Fold category, string title)
        {
            bool open = foldOpen[(int)category];
            if (GUILayout.Button((open ? "[-]  " : "[+]  ") + title, foldoutStyle))
                requestFold = (int)category;
            return open;
        }

        static float LogSlider(string name, float value, float min, float max, string note)
        {
            GUILayout.Label(name + ": " + value.ToString("G4") + note);
            float t = GUILayout.HorizontalSlider(Mathf.Log10(Mathf.Clamp(value, min, max)), Mathf.Log10(min), Mathf.Log10(max));
            return Mathf.Clamp(Mathf.Pow(10f, t), min, max);
        }

        void HandleInput(Event e)
        {
            switch (e.type)
            {
                case EventType.KeyDown:
                    if (typingInText)
                        return;
                    held.Add(e.keyCode);
                    if (e.keyCode == KeyCode.Space) { paused = !paused; e.Use(); }
                    else if (e.keyCode == KeyCode.R) { requestReset = true; e.Use(); }
                    else if (e.keyCode == KeyCode.N) { paused = true; requestStep = true; e.Use(); }
                    return;

                case EventType.KeyUp:
                    held.Remove(e.keyCode);
                    return;
            }

            if (panelScreenRect.Contains(e.mousePosition) || objectsPanelScreenRect.Contains(e.mousePosition))
                return;

            if (e.type == EventType.MouseDown && e.button == 0)
            {
                GUI.FocusControl("");
                if (clickMode == ClickMode.Explode)
                    requestExplode = true;
                else if (clickMode == ClickMode.Throw)
                    requestThrowClick = true;
                else if (clickMode == ClickMode.Shoot)
                    requestShoot = true;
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

        static readonly string[] ClickModeNames = { "Shot", "Explosion", "Throw", "Grab" };

        static readonly Color ShotColor = new Color(1f, 0.25f, 0.15f);
    }

#if UNITY_EDITOR
    static class JsonMeshImportDemoMenu
    {
        [UnityEditor.MenuItem("GameObject/McKrill AVBD/JSON Mesh Import Demo", false, 13)]
        static void Create(UnityEditor.MenuCommand command)
        {
            var go = new GameObject("AVBD JSON Mesh Import Demo");
            UnityEditor.GameObjectUtility.SetParentAndAlign(go, command.context as GameObject);
            go.AddComponent<JsonMeshImportDemo>();
            UnityEditor.Undo.RegisterCreatedObjectUndo(go, "Create AVBD JSON Mesh Import Demo");
            UnityEditor.Selection.activeObject = go;
        }
    }
#endif
}
