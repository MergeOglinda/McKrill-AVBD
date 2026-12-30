using System.Collections.Generic;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace McKrill.Avbd.Samples
{
    /// <summary>
    /// Spawns the objects of every voxel file in the <c>JsonMeshImportDemo</c> folder under <c>Resources</c> (JSON written by <c>Tools/Voxelize/voxelize_stl.py</c> from an STL mesh) on the GPU solver. Every voxel is a box
    /// body and every joint of the file is a ball-socket joint with a hard angle lock between two boxes, at the middle between their centers (the two are
    /// neighbors in a file from the voxelizer, but any two voxels can be joined: a joint of the Voxel Object Editor Demo may reach across the object), that
    /// fractures like the joints of the GPU Fracture Wall Demo. The objects stand on the ground 5 m apart (center to center, along x); you shoot boxes at them
    /// or blow them up.
    ///
    /// The files are not listed anywhere. In the editor every text asset in a <c>Resources/JsonMeshImportDemo</c> folder is spawned, in the order of their names. A built player
    /// spawns every <c>.json</c> file of a folder on disk instead (by default the <c>Objects</c> folder next to the application; see <c>objectFolder</c>) and nothing else: an empty folder
    /// is an empty scene. The folder is made at the first start with the files that were built in. Reset reads it again.
    ///
    /// The simulation runs entirely through the package's public API (<see cref="AvbdBodyBuffers"/>, <see cref="AvbdConstraintBuffers"/>,
    /// <see cref="AvbdSolver.Step"/>), and drawing is one instanced draw call that reads the poses from the solver's buffer, as in the Fracture Wall Demo.
    ///
    /// With <c>smoothSurface</c> on, the blocks on the surface of an object are drawn as the pieces of the smooth surface that the voxelizer baked for them (a file
    /// written with <c>--smooth</c>): one mesh for all pieces, each moved rigidly with its block by the vertex shader, in one more draw call. Intact, the object
    /// looks smooth. A block that breaks off still is a block: its curved outside and its flat cut faces. The physics does not change, the bodies are the same boxes
    /// (or the same spheres with <c>sphereVoxels</c>: they are drawn as the boxes are, the pieces and the cubes, since a piece moves with the pose of its block, not with its shape).
    /// The scene is y-up, so solver positions and rotations are used as Unity world positions and rotations. Input is read through IMGUI events, so it works
    /// with the Input Manager and with the Input System package.
    /// </summary>
    [AddComponentMenu("McKrill AVBD/JSON Mesh Import Demo")]
    [DisallowMultipleComponent]
    public sealed class JsonMeshImportDemo : MonoBehaviour
    {
        /// <summary>
        /// The folder, inside any <c>Resources</c> folder of the project, whose files are spawned: one object per text asset (<c>.json</c>), in the order of their names.
        /// The sample ships a sphere, a torus and a cube in it; add a file there and it is spawned the next time the demo builds the scene (Play or Reset).
        /// </summary>
        const string VoxelFolder = "JsonMeshImportDemo";

        /// <summary>Distance between the centers of two neighboring objects, along x, in meters.</summary>
        const float ObjectSpacing = 25f;

        // Mirror of the package's state record (design doc, section 3): position, rotation, start-of-step position and rotation.
        // The package keeps its own struct internal; the demo only checks the stride of the public buffer against this copy (the draw shader reads the buffer).
        struct BodyStateRecord
        {
            public float4 position;
            public float4 rotation;
            public float4 startPosition;
            public float4 startRotation;
        }

        // What the shader reads for each box (32 B, mirrors Instance in AvbdInstancedBoxes.shader): the body slot, the size and the color.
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

        // One vertex of the mesh of all chunks (mirrors the vertex shader of AvbdBlockChunks.shader): position and normal relative to the block, and the number
        // of the block's record in the chunk instance buffer.
        struct ChunkVertex
        {
            public float3 position;
            public float3 normal;
            public uint block;
        }

        // A voxel file that was read, with where it stands in the scene.
        sealed class VoxelObject
        {
            public string name;
            public VoxelMeshData data;
            public float3 offset;   // added to the file's coordinates: puts the object on the ground at its place in the row
            public float3 extent;   // size of the object's bounding box in meters
            public float3 boxMin;   // the bounding box of the voxels in the file's frame (offset puts it in the scene)
            public float3 boxMax;
        }

        [Header("Objects (applied on Reset)")]
        [SerializeField] bool smoothSurface = true;
        [Tooltip("Off: every voxel is a box. On: every voxel is a sphere whose diameter is the edge of the box it replaces (the voxel size less the gap), with the same mass (the density follows from the volume). The joints are the same. The objects are drawn exactly as the box objects (a cube of the box's edge for every voxel, the smooth surface on the surface), so only the physics differs. The shots stay boxes, and the ground is the terrain.")]
        [SerializeField] bool sphereVoxels = false;
        [Tooltip("Mass of one voxel in kg.")]
        [SerializeField, Min(0.001f)] float voxelMass = 0.161f;
        [SerializeField] bool rigidJoints = true;
        [Tooltip("Stiffness of the joints' linear part when they are not rigid. The angle lock is always rigid: only a rigid angle lock stores the multiplier that fracture tests.")]
        [SerializeField, Min(1f)] float jointStiffness = 5e3f;
        [Tooltip("A joint breaks when the norm of its angular multiplier is above this.")]
        [SerializeField, Min(0.01f)] float fractureThreshold = 1000f;

        [Header("Ground (applied on Reset)")]
        [Tooltip("The ground: a Unity Terrain. Unity draws it and answers the game's questions about it (Terrain.SampleHeight, TerrainCollider), and the solver collides with a copy of its heights (HeightfieldData.FromTerrain: the same vertices and the same triangles). Empty: the active terrain of the scene, and without one the demo makes a Terrain from the fields below. The copy has no holes and is made at Reset: reset after you change the terrain. The solver has one heightfield, so of several terrain tiles only this one is solid.")]
        [SerializeField] Terrain groundTerrain;
        [Tooltip("Off: Unity draws the terrain. On: the demo draws the ground itself, as a mesh of the heights that the solver collides with, with the textures and normal maps of the terrain's layers (at most 8) and lit like the objects, and Unity does not draw the terrain's surface (its trees and details are still drawn). The physics is the same. Needs the demo's ground shader and at most 1025 heightmap vertices along a side, else Unity draws the terrain.")]
        [SerializeField] bool demoGroundRendering = false;
        [Tooltip("For the terrain that the demo makes: its heights are the red channel of this texture, from 0 (black) to 1 (white), stretched over the ground. Empty: a flat ground at y = 0. The texture has to be readable (Read/Write Enabled in its import settings).")]
        [SerializeField] Texture2D heightMap;
        [Tooltip("For the terrain that the demo makes: its width and depth in meters, centered on the origin.")]
        [SerializeField, Min(10f)] float groundSize = 2000f;
        [Tooltip("For the terrain that the demo makes from a height map: the largest distance between the vertices of its heightmap. A Unity heightmap has 33, 65, 129, 257, 513 or 1025 vertices along a side (the demo goes no higher), so the cells are usually a bit smaller than this. A cell should be larger than a voxel of the objects: a box that has an edge on a sharp ridge and no corner under the surface gets no contact.")]
        [SerializeField, Min(0.05f)] float groundCellSize = 4f;
        [Tooltip("For the terrain that the demo makes from a height map: the height in meters of a black texel.")]
        [SerializeField] float groundHeightOffset = 0f;
        [Tooltip("For the terrain that the demo makes from a height map: meters from black to white.")]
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
        [Tooltip("Rolling resistance coefficient of spheres (AvbdSolverSettings.sphereRollingResistance): a ball on the ground slows at about 0.7 of this times gravity, comes to rest and stays on slopes up to atan of it. The voxels of an object that touch the ground are affected too. Only with Spheres instead of boxes. 0 is off.")]
        [SerializeField, Min(0f)] float sphereRollingResistance = 0.05f;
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

        const float VoxelGap = 0.01f;       // meters between the faces of neighboring boxes (less for tiny voxels): the objects start almost at rest, and
                                            // voxels that touch only along an edge or at a corner do not start inside each other
        const float MaxGapFraction = 0.05f; // of the voxel size
        const bool zCurveOrder = true;

        // What a left click does.
        enum ClickMode
        {
            Shoot,
            Explode,
            Throw,
            Grab,
        }

        // Every body the demo spawns is in DemoGroup. The group mask of a new body has all bits set, which would put it in every group, so the bodies get
        // this one bit and the grab (a spring force field, see Grab below) labels the bodies it holds with GrabGroup and nothing else.
        const uint DemoGroup = 1u;
        const uint GrabGroup = 2u;

        AvbdBodyBuffers bodies;
        AvbdConstraintBuffers constraints;
        AvbdSolver solver;
        // Drawing: one instance per body. The first staticCount instances (the ground and the voxels) are written once per Reset, the shots follow.
        InstanceData[] instances;
        GraphicsBuffer instanceBuffer;
        int staticCount;
        bool shotsChanged;
        int jointCount;
        int voxelTotal;

        readonly List<InstanceData> staticInstances = new List<InstanceData>(); // ground and voxels
        readonly List<Shot> shots = new List<Shot>();                            // oldest first
        readonly List<VoxelObject> objects = new List<VoxelObject>();            // the files that were read
        readonly List<string> objectLines = new List<string>();                  // one line per file of the folder for the panel: what was read, or why not
        Material boxMaterial;
        Material chunkMaterial;
        // The ground: the Unity terrain (drawn by Unity and asked for heights by the demo), and the copy of its heights that the heightfield body collides with.
        Terrain ground;
        HeightfieldData groundHeights;
        // What the demo made itself when there was no terrain (CreateTerrain); null with a terrain of the scene.
        Terrain madeTerrain;
        TerrainData madeTerrainData;
        TerrainLayer madeTerrainLayer;
        Texture2D madeTerrainTexture;
        // The demo's own drawing of the ground (demoGroundRendering): a mesh of the heights in world space, and a material with the terrain's layers.
        const string GroundShaderResource = "JsonMeshImportDemoGround";
        const int MaxGroundLayers = 8;
        Material groundMaterial;
        Mesh groundMesh;
        bool terrainDrewHeightmap; // what the terrain had before the demo turned its drawing off
        Mesh cubeMesh;
        // The smooth pieces: one record (slot, color) for each block that is drawn as a chunk, and one mesh of all the chunks.
        GraphicsBuffer chunkInstanceBuffer;
        InstanceData[] chunkInstances;      // what the buffer holds now (the selection changes colors)
        InstanceData[] chunkBaseInstances;  // the colors without a selection
        int[] chunkBlockOfSlot = new int[0]; // body slot -> number of its record in the chunk buffer, or -1
        Mesh chunkMesh;
        // The vertices of chunkMesh, for the continuous surface.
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
        bool tunnelRisk; // set in Update, not in OnGUI: a control that appears or disappears between Layout and Repaint is an IMGUI error
        float stepMs;
        float frameMs;

        // Requests made from OnGUI, applied in Update so the IMGUI control count never changes between Layout and Repaint.
        bool requestShoot;
        bool requestExplode;
        int requestMode = -1;          // the click mode asked for in the panel, or -1
        bool requestGrabStart;
        bool requestThrowClick;
        bool requestReset;
        bool requestClearShots;
        bool requestStep;

        ClickMode clickMode = ClickMode.Shoot;
        string explosionStatus = "";
        AvbdRaycaster raycaster;       // the ray of an explosion, cast on the GPU
        int simulationVersion;         // counts the simulations built, so that the answer of a ray cast of an old one is dropped
        const float RayMaxDistance = 10000f;

        // Grab: hold the left mouse button in Grab mode. The ray of the click is cast on the GPU like the one of an explosion; when the hit is back, the
        // bodies within the radius of the hit get the group mask bit GrabGroup (AvbdGroupLabeler, on the GPU) and a spring force field for GrabGroup pulls their
        // centroid to a point in front of the camera, at the distance the ray hit. The blocks move together and keep their arrangement; the joints between
        // them and the rest of the object stretch and break. Letting go removes the field and the labels.
        // With grabDirect no force field is made: once a frame, before the steps, every labelled body is placed on its own (AvbdGroupMover.Hold, on the GPU) at its offset from
        // the held point (remembered when the grab began) plus the held point, and gets the velocity of the held point. The place is absolute, so what the steps did to a body
        // (gravity, contacts, the joints to the rest of the object) is undone every frame: the group does not sink and keeps its arrangement, and it follows the camera. Let
        // go, the blocks keep the velocity of the point and fly on. Their mass and moments of inertia are not touched.
        AvbdGroupLabeler labeler;
        AvbdGroupMover mover;

        // The F-18 orbit ("Toggle F18 orbit"). The F-18 file (f18.json) has three labels (the optional "labels" key of the voxel files): "master" (one voxel, in the cockpit), and "left_elevator" and
        // "right_elevator" (the horizontal stabilators, colored red and green: the left plate and the right plate, side 0 and 1). The nose of the shipped file points to -x, the model is y-up and the
        // pilot's left is -z. A file with the master label (one voxel) and both elevator labels can fly; if several such files are spawned, only the first one (in the order of the files) can fly: it is
        // the one that gets a master, a connectivity, the sets and the drives below; the others are ordinary objects (their elevators are colored as well, a file with only elevator labels too).
        // While the toggle is on, an AvbdGroupRotationDriver moves the airplane in every step, inside the step (after the solve, before the velocity update), with four drives on one
        // connectivity, so the single AvbdConnectivity.Refresh of that step (from the master over the intact joints, after the solve) serves all of them, and only the voxels that are still joined to
        // the master move (a piece that has broken off stays where it is):
        //   move   (GroupMoveToDrive)    brings the point in the middle of the airplane (fixed to the master voxel) to a target position in the world: the point on the circle, plus the climb.
        //   turn   (GroupRotateToDrive)  brings the master voxel to a target orientation: the yaw of the circle (the nose along the direction of travel), about the same point.
        //   elevators (two GroupRotationDrives, the plates)   sweep between +ElevatorMaxDegrees and -ElevatorMaxDegrees, relative moves, and the only drives that have an end (IsDone).
        // The targets of the flight are absolute: each step they are computed from how long the flight has run (the climb so far, the angle on the circle) and nothing is read back from the GPU,
        // no velocity is accounted for and nothing compensates gravity: the airplane is put on the target (or as near as MaxFlightSpeed and MaxTurnRate allow), and with the start pose kept
        // (GroupStartPose.Keep) the velocity update gives it (target - where it was at the start of the step) / dt, so the voxels that break off fly on with it. With the toggle off the two
        // drives are disabled (Enabled = false: they have no IsDone and run while enabled): nothing holds the airplane, it goes on with the velocity that the last step gave it and falls. On
        // again, it chases the target of the flight (which has stood still while the toggle was off) at the limited speed, and carries on round the circle from there.
        // The elevators shift the start pose (GroupStartPose.Shift): the start pose of a plate voxel moves with it, so the move of a step neither gives the voxel a velocity nor takes the one that
        // the solve gave it, which is the airplane's. A plate that was reset instead would stand still in the velocity update, and the fuselage (flying at OrbitSpeed) would leave it behind; one
        // that kept the start would get a velocity of its own move and pull the rest of the airplane. The order of the drives in a step does not matter.
        // The toggle is the switch of all of them: off, the two absolute drives are disabled and the elevators are told to stay where they are (the driver stops listening to the solver).
        // The center of rotation of a plate is a point in the frame of one voxel of its root row (the row of the plate next to the fuselage: its voxels that are joined to a voxel outside the plate, at the span position nearest the master), the axis is fixed to that voxel's frame, and the joints between the plate
        // and the fuselage are patched with the rotation.
        const string MasterLabel = "master", LeftElevatorLabel = "left_elevator", RightElevatorLabel = "right_elevator";
        const float LeftElevatorHue = 0f, RightElevatorHue = 1f / 3f, ElevatorSaturation = 0.85f;
        static readonly Vector3 ElevatorAxisLocal = new Vector3(0f, 0f, 1f); // the span axis, in the frame of the pivot voxel (the voxels start unrotated, so it is the world z axis then)
        const float ElevatorPivotChord = 1f / 3f; // the axis is this far from the leading edge, as a fraction of the chord
        // The flight, hard-coded (not in the panel).
        const float OrbitRadius = 40f;                 // m: the radius of the circle
        const float OrbitHeight = 20f;                 // m above where the airplane stands
        const float OrbitSpeed = 30f;                  // m/s along the circle
        const float ClimbSpeed = 10f;                  // m/s up to the height
        const float ElevatorMaxDegrees = 45f;          // the elevators sweep between + and - this angle
        const float ElevatorDegreesPerSecond = 30f;
        const float MaxFlightSpeed = 60f;              // m/s: the most that the airplane moves towards its target (twice OrbitSpeed: it can catch up with it)
        const float MaxTurnRate = 2f;                  // rad/s: the most that it turns towards the target orientation
        static readonly float3 NoseDirection = new float3(-1f, 0f, 0f); // the nose of f18.json in the world (the voxels start unrotated)
        AvbdGroupRotator rotator;
        AvbdConnectivity connectivity;                       // which voxels of the flying airplane are joined to its master voxel
        AvbdVoxelSurface surface;                            // the shared corners of the voxel objects, for drawing
        BodyHandle masterHandle = BodyHandle.Invalid;        // the master voxel of the flying airplane
        readonly BodySelection[] plateSelection = new BodySelection[2]; // the voxels of each plate: the candidates of its rotation
        readonly GroupRotateSet[] plateSets = new GroupRotateSet[2];    // the candidates and the joints to patch of each plate, on the GPU: uploaded once, when the model is built
        GroupRotateSet bodySet;                                         // every voxel of the flying airplane (no joint crosses its border), on the GPU
        readonly BodyHandle[] elevatorPivot = new BodyHandle[2];
        readonly float3[] elevatorPivotLocal = new float3[2];
        readonly List<int>[] elevatorJoints = { new List<int>(), new List<int>() };      // the joints between the plate and the fuselage: patched
        float3 yawPivotLocal;                                           // the middle of the airplane in the frame of the master voxel
        bool hasFlyer;                                                  // there is an F-18 with a master voxel: the toggle is shown
        bool orbitOn;                                                   // the toggle
        bool flying;                                                    // the drives of the flight are running (the toggle was on at the last step)
        bool elevatorsUp;                                               // the sweep of the elevators goes up (towards +ElevatorMaxDegrees)
        float climb;                                                    // how far up the flight has climbed, m (up to OrbitHeight)
        float orbitAngle;                                               // how far round the circle, radians
        float3 flightMiddle;                                            // the middle of the airplane when the model was built, in the world
        AvbdGroupRotationDriver flightDriver;                           // moves the airplane and the plates a little in every step, inside the step
        GroupMoveToDrive moveDrive;                                     // the airplane (the point in its middle) to the target position
        GroupRotateToDrive turnDrive;                                   // the airplane to the target orientation
        readonly GroupRotationDrive[] elevatorDrives = new GroupRotationDrive[2];

        // 0 for a voxel of the left elevator, 1 for the right one, -1 for any other voxel, by voxel number, from the labels of the file; null for a file with neither elevator label.
        // (The color of a plate; the root row is found by MarkRootRows.)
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

        // The number of the master voxel of a file that can fly (the master label names exactly one voxel, and both elevator labels name at least one), else -1.
        static int FlyerMaster(VoxelMeshData data)
        {
            int[] master = data.FindLabel(MasterLabel);
            int[] left = data.FindLabel(LeftElevatorLabel);
            int[] right = data.FindLabel(RightElevatorLabel);
            if (master == null || master.Length != 1 || left == null || left.Length == 0 || right == null || right.Length == 0)
                return -1;
            return master[0];
        }

        // The root row of each plate of the flying airplane (rootRow[first + n] = true): the voxels of the plate that are joined to a voxel that is not in it (the fuselage), and of those
        // the ones at the span position (z) nearest the master voxel: the row of the plate next to the fuselage. `positions` are the voxels' world positions in the scene's numbering.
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

        // The hinges of a file: the points of each axis (in the frame of the file, moved by the object's offset) go to `axes`, and each pair of voxels of the hinge (scene numbers: `first` + the
        // file's number) to `pairs`, with the index of its axis and the hinge. A pair that two hinges list belongs to the first (the file's check refuses that).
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

        // A hinge between two voxels about an axis (AvbdConstraintBuffers.AddHinge): the voxels are unrotated at the start, and the axis is given in the world. True if the two joints were made.
        bool AddHingeJoints(BodyHandle bodyA, float3 positionA, BodyHandle bodyB, float3 positionB, (float3 p1, float3 p2) axis, JointParameters parameters, float friction = 0f)
        {
            if (!bodyA.IsValid || !bodyB.IsValid)
                return false;
            // The linear options of the joint (the angular fracture, yield and bend limit of the demo do not apply to a hinge, and a soft hinge has no multiplier to test), and the friction.
            HingeJoints hinge = constraints.AddHinge(bodyA, positionA, quaternion.identity, bodyB, positionB, quaternion.identity, axis.p1, axis.p2,
                parameters.stiffness, parameters.fractureLinear, parameters.yieldLinear, parameters.stretchLimit, friction);
            return hinge.IsValid;
        }

        // The hinge of each plate of an airplane that does not fly (the plate swings free about its axis): the axis is the line along the span (z) through the plate's layer at ElevatorPivotChord of the
        // chord from its leading edge (the smaller x). Its two points are at the two ends of the plate's span, as far apart as the plate is long (at least one voxel), so that the hinge is stiff about
        // the other axes. hingeOf[first + n] = the index of the axis in `axes` for every voxel of a plate (the pairs between the plate and the fuselage then become hinges, in the pair loop).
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

        int requestGrabDirect = -1;    // 1 or 0 to switch the grab style, or -1 (applied in Update, like the mode)
        bool grabIsDirect;             // the style of the grab that is active (the setting can change while it is held: it ends the grab)
        float3 grabLastTarget;         // direct grab: where the held point was at the last frame
        bool grabFirstMove;            // direct grab: the next UpdateGrab only begins the hold (remembers where each block is relative to the held point)
        bool grabHeld;                 // the button is down (set in OnGUI)
        bool grabActive;               // the bodies are labelled and the field exists
        int grabToken;                 // changes at every start and end, so that the answer of a ray cast of a grab that is over is dropped
        float grabDistance;            // meters from the camera to the point that is held
        ForceFieldHandle grabField;
        string grabStatus = "";
        ForceFieldHandle dragField;    // the air drag field, while airDrag is on
        float dragFieldCoefficient;    // what the field has now
        bool dragFieldShielded;

        // Throw: in Throw mode the first left click casts a ray on the GPU (like an explosion) and selects the voxel it hits and every voxel that is joined to
        // it by a joint that has not fractured (the whole object while it is whole, one piece of it after it broke); the selection is drawn in SelectedColor. The
        // next click puts the selection in front of the camera, the way a shot is placed, with the velocity of the Throw speed. Which joints are intact is read
        // back once, at the first click (AvbdConstraintBuffers.ReadIntactJointLinks).
        static readonly Color SelectedColor = new Color(0.2f, 0.95f, 0.35f);
        int[] staticIndexOfSlot = new int[0];            // body slot -> index into the static instances, or -1
        readonly List<BodyHandle> staticHandleList = new List<BodyHandle>(); // the body of every static instance (the ground, the voxels)
        readonly List<float3> staticSizeList = new List<float3>();           // the size of the box of every static instance (the cube instance has size 0 for a block drawn as a chunk)
        readonly List<bool> staticImmobileList = new List<bool>();           // true for a static instance without mass (the ground)
        readonly List<int> selectedStatic = new List<int>(); // indices of the selected voxels
        BodyHandle selectedShot;                         // a selected shot (shots have no joints: it is selected alone)
        bool selectionAnchored;                          // the selection is joined to an immobile body (not with this demo's files; kept for the shared code)
        bool castingSelection;                           // the ray of a selection is on its way
        string throwStatus = "";

        Rect panelScreenRect;
        Rect objectsPanelScreenRect;   // the panel of the objects, top right
        GUIStyle boldLabel;
        GUIStyle foldoutStyle;

        // The categories of the panels that fold away. A click on a header only asks (requestFold); the section opens or closes in Update, like the other
        // requests, because a section that comes or goes in the middle of an event changes the IMGUI control count between its Layout and its Repaint.
        const string FolderControl = "JsonMeshImportObjectFolder";
        bool typingInText;            // the text field of the folder has the keyboard: the keys are not controls

        enum Fold
        {
            ClickOptions, Blocks, Joints, Plastic, Linear, Help,     // the left panel
            Objects, Stepping, Stabilization, Gravity                // the right panel
        }

        // One entry per category, in the order of Fold. Open at the start: what the first minutes need (the click mode, the blocks, the controls, the objects and the time step). The rest is a click away.
        readonly bool[] foldOpen = { true, true, false, false, false, true, true, true, false, false };
        int requestFold = -1;          // the section whose header was clicked, or -1

        // ---- lifecycle ---------------------------------------------------------------------------------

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

            // Optional: without the chunk shader (or where it is not supported) every block is a cube.
            Shader chunkShader = AvbdShaderSet.Load()?.BlockChunks;
            if (chunkShader != null && chunkShader.isSupported)
                chunkMaterial = new Material(chunkShader) { hideFlags = HideFlags.HideAndDontSave };
            else
                Debug.LogWarning("JSON Mesh Import Demo: the package's block chunk shader is missing or not supported on this device, so every block is drawn as a cube.");

            // The cube mesh comes from a primitive that is destroyed again: it keeps the demo free of mesh assets.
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

            if (createdLight != null) Destroy(createdLight);
            createdLight = null;
            if (cam != null)
            {
                if (createdCamera) Destroy(cam.gameObject);
                else
                {
                    cam.enabled = true; // it may have been left to the step to render (RenderFrameNow)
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
                held.Clear(); // a key released while the window had no focus never sends its KeyUp
                grabHeld = false; // nor does the button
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
                ClearSelection(); // the shot was removed
            if (requestThrowClick)
            {
                if (clickMode == ClickMode.Throw)
                    ThrowClick();
                requestThrowClick = false;
            }
            if (requestGrabDirect >= 0)
            {
                EndGrab(); // a grab keeps the style it started with; the next click uses the new one
                grabToken++; // and the answer of a ray cast that is on its way, made for the old style, is dropped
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

            // The settings (the panel at the right) take effect at the next step.
            solver.Settings = CurrentSettings();
            solver.FuseDualUpdate = fuseDualUpdate;

            UpdateAirDrag();

            // Make spawns and removals visible to the readback below, also while paused.
            bodies.ApplyEdits();

            // Which voxels are still joined, as of the steps before this frame: before the steps below (it waits for the end of the last one).
            if (surface != null && continuousSurface)
            {
                surface.HideCoveredFaces = hideCoveredFaces;
                surface.Refresh();
            }

            // With asyncPhysics the camera is rendered by hand, from inside the step (RenderFrameNow), so it must not render by itself as well.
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
                RenderFrameNow(); // a frame without a step (paused), or a step that did not get as far as the hook, still has to be drawn
            else
                DrawBodies();
        }

        void LateUpdate()
        {
            if (!controlCamera || cam == null)
                return;
            cam.transform.SetPositionAndRotation(camPosition, Quaternion.Euler(pitch, yaw, 0f));
        }

        // ---- loading -----------------------------------------------------------------------------------

        // One voxel file to spawn: the name of the file without its extension, its text, and where it was read from (for the messages).
        struct VoxelSource
        {
            public string name, text, location;
        }

        // The folder on disk that a built player reads by default: "Objects" next to the application (next to the .app on macOS), or in the persistent data folder on platforms
        // where the application's own folder cannot be written.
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

        // The folder on disk that the objects are read from, or null for the files that are built in: the one typed in the panel (quotes around a pasted path are dropped), else
        // the default folder of a built player (the editor has none: it reads the Resources folder).
        string ChosenFolder(out bool typed)
        {
            string text = objectFolder == null ? "" : objectFolder.Trim().Trim('"').Trim();
            typed = text.Length > 0;
            if (typed)
                return text;
            return Application.isEditor ? null : DefaultPlayerFolder();
        }

        // The text assets of the Resources folder VoxelFolder (the files that come with the sample), in the order of their names.
        static TextAsset[] BundledFiles()
        {
            TextAsset[] files = Resources.LoadAll<TextAsset>(VoxelFolder);
            System.Array.Sort(files, (a, b) => string.CompareOrdinal(a.name, b.name));
            return files;
        }

        // Writes the files that were built in into a folder that was just made, so that a player starts with them there. Returns how many were written; a file that cannot be written
        // is reported and skipped.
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

        // The voxel files to spawn, in the order of their names. A built player reads the .json files of a folder on disk and nothing else: an empty folder is an empty scene. The folder
        // that is made at the first start gets the files that were built in; one that exists is never filled again, so a file that is deleted stays deleted. The editor with no folder
        // typed reads the sample's own Resources files instead. A file that cannot be read is reported (log and panel) and left out.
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

        // Reads every voxel file that GatherSources finds, in the order of their names. A file that cannot be parsed is reported (log and panel) and left out; the rest is still spawned.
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

                // The bounding box of the voxels that are there (the grid of the file can be larger), in the file's frame.
                float3 min = new float3(float.MaxValue), max = new float3(float.MinValue); // in cells, with the offsets of voxels off the grid
                for (int n = 0; n < data.voxelCount; n++)
                {
                    float3 at = data.VoxelPosition(n);
                    min = math.min(min, at);
                    max = math.max(max, at);
                }
                float3 origin = new float3(data.origin[0], data.origin[1], data.origin[2]);
                float3 boxMin = origin + min * data.voxelSize;
                float3 boxMax = origin + (max + 1f) * data.voxelSize;

                // Object i of n stands at x = (i - (n - 1) / 2) * spacing from the middle of the ground, with the middle of its bounding box on that spot in x and z and its
                // lowest face on the ground. The count n is not known yet, so the offsets get their x in the pass below.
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

            float3 middle = GroundMiddle();
            for (int i = 0; i < objects.Count; i++)
            {
                objects[i].offset.x += middle.x + (i - (objects.Count - 1) * 0.5f) * ObjectSpacing;
                objects[i].offset.z += middle.z;
            }

            // Every object stands on the highest point of the ground under its footprint (its bounding box in x and z), with its lowest face there.
            foreach (VoxelObject o in objects)
                o.offset.y += GroundTop(o.boxMin.x + o.offset.x, o.boxMax.x + o.offset.x, o.boxMin.z + o.offset.z, o.boxMax.z + o.offset.z);
        }

        // The terrain the demo stands on: the one of the component, else the active one of the scene, else one that the demo makes.
        Terrain FindGround()
        {
            Terrain found = groundTerrain != null ? groundTerrain : Terrain.activeTerrain;
            if (found == null || found.terrainData == null)
                return CreateTerrain();
            if (Terrain.activeTerrains.Length > 1)
                Debug.LogWarning("JSON Mesh Import Demo: the solver has one heightfield, so only the terrain \"" + found.name + "\" is solid. Bodies fall through the other terrains.");
            return found;
        }

        // A Unity terrain centered on the origin: flat at y = 0 without a height map, else the red channel of the texture over groundSize meters.
        Terrain CreateTerrain()
        {
            float size = Mathf.Max(groundSize, 10f);
            int count = 33; // the smallest heightmap of a Unity terrain
            float bottom = 0f, range = 1f;
            float[,] heights = null; // [z, x], 0 to 1
            if (heightMap != null)
            {
                try
                {
                    int wanted = Mathf.CeilToInt(size / Mathf.Max(groundCellSize, 0.05f)) + 1;
                    int n = count;
                    while (n < wanted && n < 1025)
                        n = 2 * n - 1;
                    var values = new float[n, n];
                    for (int j = 0; j < n; j++)
                        for (int i = 0; i < n; i++)
                        {
                            float red = Mathf.Clamp01(heightMap.GetPixelBilinear(i / (float)(n - 1), j / (float)(n - 1)).r);
                            values[j, i] = groundHeightScale >= 0f ? red : 1f - red; // a terrain's heights go up from its base
                        }
                    heights = values;
                    count = n;
                    bottom = groundHeightOffset + Mathf.Min(groundHeightScale, 0f);
                    range = Mathf.Max(Mathf.Abs(groundHeightScale), 0.01f);
                }
                catch (UnityException ex)
                {
                    Debug.LogError("JSON Mesh Import Demo: the height map \"" + heightMap.name + "\" cannot be read (turn on Read/Write Enabled in its import settings), so the ground is flat: " + ex.Message);
                }
            }

            madeTerrainData = new TerrainData { name = "AVBD demo ground", hideFlags = HideFlags.HideAndDontSave };
            madeTerrainData.heightmapResolution = count; // before the size: setting it changes the size
            madeTerrainData.size = new Vector3(size, range, size);
            if (heights != null)
                madeTerrainData.SetHeights(0, 0, heights);

            // One layer of one color.
            madeTerrainTexture = new Texture2D(1, 1, TextureFormat.RGB24, false) { hideFlags = HideFlags.HideAndDontSave };
            madeTerrainTexture.SetPixel(0, 0, new Color(0.30f, 0.33f, 0.36f));
            madeTerrainTexture.Apply();
            madeTerrainLayer = new TerrainLayer { diffuseTexture = madeTerrainTexture, tileSize = new Vector2(16f, 16f), smoothness = 0f, metallic = 0f, hideFlags = HideFlags.HideAndDontSave };
            madeTerrainData.terrainLayers = new[] { madeTerrainLayer };

            GameObject go = Terrain.CreateTerrainGameObject(madeTerrainData); // with a TerrainCollider, and the terrain material of the render pipeline
            go.name = "AVBD Demo Ground";
            go.layer = gameObject.layer;
            go.transform.position = new Vector3(-size * 0.5f, bottom, -size * 0.5f);
            madeTerrain = go.GetComponent<Terrain>();
            if (heights == null)
                madeTerrain.shadowCastingMode = ShadowCastingMode.Off; // a flat ground has nothing to cast a shadow on
            return madeTerrain;
        }

        void DestroyMadeTerrain()
        {
            if (madeTerrain != null)
            {
                madeTerrain.gameObject.SetActive(false); // at once out of Terrain.activeTerrains; Destroy waits for the end of the frame
                Destroy(madeTerrain.gameObject);
            }
            if (madeTerrainData != null) Destroy(madeTerrainData);
            if (madeTerrainLayer != null) Destroy(madeTerrainLayer);
            if (madeTerrainTexture != null) Destroy(madeTerrainTexture);
            madeTerrain = null;
            madeTerrainData = null;
            madeTerrainLayer = null;
            madeTerrainTexture = null;
        }

        // The middle of the ground in x and z (y = 0).
        float3 GroundMiddle()
        {
            Vector3 corner = ground.GetPosition();
            Vector3 size = ground.terrainData.size;
            return new float3(corner.x + 0.5f * size.x, 0f, corner.z + 0.5f * size.z);
        }

        // The height of the ground at (x, z) in the world; beyond the terrain, that of its nearest edge.
        float GroundHeight(float x, float z) => ground.GetPosition().y + ground.SampleHeight(new Vector3(x, 0f, z));

        // The highest point of the ground over the rectangle [xMin, xMax] x [zMin, zMax] (world): the vertices inside it, and the surface sampled at a quarter of a cell.
        // (The surface is flat triangles, so its highest point over a rectangle is at a vertex inside it or on its border.)
        float GroundTop(float xMin, float xMax, float zMin, float zMax)
        {
            TerrainData data = ground.terrainData;
            Vector3 corner = ground.GetPosition();
            int last = data.heightmapResolution - 1;
            float cellX = data.size.x / last;
            float cellZ = data.size.z / last;
            if (xMin < corner.x || xMax > corner.x + data.size.x || zMin < corner.z || zMax > corner.z + data.size.z)
                Debug.LogWarning("JSON Mesh Import Demo: an object stands partly beyond the edge of the terrain, where there is no ground.");

            float top = float.NegativeInfinity;
            int i0 = Mathf.Max(0, Mathf.CeilToInt((xMin - corner.x) / cellX));
            int i1 = Mathf.Min(last, Mathf.FloorToInt((xMax - corner.x) / cellX));
            int j0 = Mathf.Max(0, Mathf.CeilToInt((zMin - corner.z) / cellZ));
            int j1 = Mathf.Min(last, Mathf.FloorToInt((zMax - corner.z) / cellZ));
            for (int j = j0; j <= j1; j++)
                for (int i = i0; i <= i1; i++)
                    top = Mathf.Max(top, corner.y + data.GetHeight(i, j));

            int nx = Mathf.Clamp(Mathf.CeilToInt((xMax - xMin) / (cellX * 0.25f)), 1, 256);
            int nz = Mathf.Clamp(Mathf.CeilToInt((zMax - zMin) / (cellZ * 0.25f)), 1, 256);
            for (int j = 0; j <= nz; j++)
                for (int i = 0; i <= nx; i++)
                    top = Mathf.Max(top, GroundHeight(Mathf.Lerp(xMin, xMax, i / (float)nx), Mathf.Lerp(zMin, zMax, j / (float)nz)));
            return top;
        }

        // The mesh of the demo's own ground drawing: a vertex for every grid point (world space; the ground does not move) and the two triangles of each cell, split as the
        // terrain and the heightfield split them. The normals are smoothed over the neighboring vertices.
        void CreateGroundMesh()
        {
            if (!demoGroundRendering)
                return;
            int nx = groundHeights.CountX;
            int nz = groundHeights.CountZ;
            Shader shader = Resources.Load<Shader>(GroundShaderResource);
            if (shader == null || !shader.isSupported || nx > 1025 || nz > 1025)
            {
                Debug.LogWarning("JSON Mesh Import Demo: the ground cannot be drawn by the demo (the shader Resources/" + GroundShaderResource + " is missing or not supported, or there are more than 1025 heightmap vertices along a side), so Unity draws the terrain.");
                return;
            }

            float2 cell = groundHeights.CellSize;
            float3 corner = ground.GetPosition();
            var vertices = new Vector3[nx * nz];
            var normals = new Vector3[nx * nz];
            for (int j = 0; j < nz; j++)
                for (int i = 0; i < nx; i++)
                {
                    int iLow = Mathf.Max(i - 1, 0), iHigh = Mathf.Min(i + 1, nx - 1);
                    int jLow = Mathf.Max(j - 1, 0), jHigh = Mathf.Min(j + 1, nz - 1);
                    float slopeX = (groundHeights.Height(iHigh, j) - groundHeights.Height(iLow, j)) / ((iHigh - iLow) * cell.x);
                    float slopeZ = (groundHeights.Height(i, jHigh) - groundHeights.Height(i, jLow)) / ((jHigh - jLow) * cell.y);
                    vertices[j * nx + i] = corner + groundHeights.Vertex(i, j);
                    normals[j * nx + i] = math.normalize(new float3(-slopeX, 1f, -slopeZ));
                }
            var indices = new int[(nx - 1) * (nz - 1) * 6];
            int n = 0;
            for (int j = 0; j < nz - 1; j++)
                for (int i = 0; i < nx - 1; i++)
                {
                    int v00 = j * nx + i, v10 = v00 + 1, v01 = v00 + nx, v11 = v01 + 1;
                    indices[n++] = v00; indices[n++] = v01; indices[n++] = v11; // clockwise seen from above, which is the front side in Unity
                    indices[n++] = v00; indices[n++] = v11; indices[n++] = v10;
                }

            groundMesh = new Mesh { name = "AVBD ground", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.HideAndDontSave };
            groundMesh.vertices = vertices;
            groundMesh.normals = normals;
            groundMesh.SetIndices(indices, MeshTopology.Triangles, 0);
            groundMaterial = CreateGroundMaterial(shader, ground);

            terrainDrewHeightmap = ground.drawHeightmap;
            ground.drawHeightmap = false;
        }

        // The layers of the terrain for the ground shader: the alphamaps, and each layer's textures, tiling and tint. A terrain without layers is drawn in one color.
        static Material CreateGroundMaterial(Shader shader, Terrain terrain)
        {
            var material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };
            TerrainData data = terrain.terrainData;
            TerrainLayer[] layers = data.terrainLayers;
            Texture2D[] controls = data.alphamapTextures;
            if (layers.Length > MaxGroundLayers)
                Debug.LogWarning("JSON Mesh Import Demo: the terrain has " + layers.Length + " layers; the demo's ground drawing shows the first " + MaxGroundLayers + ".");
            int count = Mathf.Min(layers.Length, MaxGroundLayers, controls.Length * 4);

            var tiling = new Vector4[MaxGroundLayers];
            var tint = new Vector4[MaxGroundLayers];
            for (int i = 0; i < MaxGroundLayers; i++)
            {
                TerrainLayer layer = i < count ? layers[i] : null;
                Texture2D diffuse = layer != null ? layer.diffuseTexture : null;
                Texture2D normalMap = layer != null ? layer.normalMapTexture : null;
                material.SetTexture("_Diffuse" + i, diffuse != null ? diffuse : Texture2D.whiteTexture);
                material.SetTexture("_Normal" + i, normalMap != null ? normalMap : Texture2D.whiteTexture);
                if (layer == null)
                    continue;
                float x = 1f / Mathf.Max(layer.tileSize.x, 0.001f), z = 1f / Mathf.Max(layer.tileSize.y, 0.001f);
                tiling[i] = new Vector4(x, z, layer.tileOffset.x * x, layer.tileOffset.y * z);
                Vector4 color = layer.diffuseRemapMax;
                tint[i] = new Vector4(color.x, color.y, color.z, normalMap != null ? layer.normalScale : 0f);
            }
            if (count == 0)
            {
                Color color = new Color(0.30f, 0.33f, 0.36f);
                if (QualitySettings.activeColorSpace == ColorSpace.Linear)
                    color = color.linear;
                tiling[0] = new Vector4(1f, 1f, 0f, 0f);
                tint[0] = new Vector4(color.r, color.g, color.b, 0f);
            }

            material.SetTexture("_Control0", count > 0 ? controls[0] : Texture2D.redTexture);
            material.SetTexture("_Control1", count > 4 ? controls[1] : Texture2D.redTexture); // not read without a fifth layer
            if (count > 4)
                material.EnableKeyword("AVBD_GROUND_8_LAYERS");
            material.SetFloat("_LayerCount", Mathf.Max(count, 1));
            material.SetVectorArray("_LayerTiling", tiling);
            material.SetVectorArray("_LayerTint", tint);
            material.SetVector("_GroundPosition", terrain.GetPosition());
            float resolution = data.alphamapResolution;
            material.SetVector("_ControlTiling", new Vector4((resolution - 1f) / (resolution * data.size.x), (resolution - 1f) / (resolution * data.size.z), 0.5f / resolution, 0.5f / resolution));
            return material;
        }

        // Removes the demo's own ground drawing and lets Unity draw the terrain again. Call it while `ground` is still set.
        void DestroyGroundMesh()
        {
            if (groundMesh != null)
            {
                if (ground != null)
                    ground.drawHeightmap = terrainDrewHeightmap;
                Destroy(groundMesh);
            }
            groundMesh = null;
            if (groundMaterial != null) Destroy(groundMaterial);
            groundMaterial = null;
        }

        // The name shown in the panel: the asset name (Unity leaves out the ".json" of the file) without a ".voxels" from "engine.voxels.json".
        static string DisplayName(string assetName)
        {
            string name = assetName;
            if (name.EndsWith(".json", System.StringComparison.OrdinalIgnoreCase))
                name = name.Substring(0, name.Length - ".json".Length);
            if (name.EndsWith(".voxels", System.StringComparison.OrdinalIgnoreCase))
                name = name.Substring(0, name.Length - ".voxels".Length);
            return name;
        }

        // ---- simulation --------------------------------------------------------------------------------

        void BuildSimulation()
        {
            DestroySimulation();
            ground = FindGround();
            groundHeights = HeightfieldData.FromTerrain(ground.terrainData);
            LoadObjects();

            int jointsInFiles = 0;
            foreach (VoxelObject o in objects)
                jointsInFiles += o.data.jointCount;

            // Bodies: the ground, the voxels and the shots.
            maxShots = Mathf.Max(maxShots, 1);
            int capacity = 1 + voxelTotal + maxShots + 8;
            bodies = new AvbdBodyBuffers(capacity);
            if (bodies.State.stride != UnsafeUtility.SizeOf<BodyStateRecord>())
                throw new System.InvalidOperationException("The package's body state record changed; update BodyStateRecord in JsonMeshImportDemo.");
            staticInstances.Clear();

            AvbdSolverSettings settings = AvbdSolverSettings.Default; // 60 Hz, gravity (0, -10, 0): Unity's y-up
            settings.penaltyMin = 2000f;
            settings.iterations = iterations;
            // Manifold slots: a voxel touches up to 26 others, but at rest only the joined ones (which make no manifold) and a few more; a shot can lie on or
            // inside a dozen. A pair that finds no slot just gets no contacts until one is free.
            int manifoldSlots = Mathf.Min(voxelTotal * 8 + maxShots * 16 + 256, AvbdConstraintBuffers.MaxContactManifolds);
            // The plastic array only exists if the joints can be plastic: without it the solver runs the joint kernels with no plastic code at all.
            // A plate that is hinged (every F-18 after the first) has two joints where the file has one between the plate and the fuselage: room for one more for each such pair.
            // (Counted for every file with elevators, the flying one too: a few more records than needed.)
            int hingeExtra = 0;
            bool setsPlastic = false; // a joint property set or a hinge of a file lets its joints yield
            foreach (VoxelObject o in objects)
            {
                hingeExtra += o.data.CountHingeJoints(); // a hinge pair of a file is two joints where the file has one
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
            // With spheres for voxels the rays (the explosion, the selection of a throw and the grab) hit the cube that is drawn around each sphere: a ray that goes
            // through the gaps between the spheres would hit something far behind the surface that is on the screen. The only spheres of the demo are the voxels.
            raycaster = new AvbdRaycaster(bodies) { SpheresAsBoxes = sphereVoxels };
            labeler = new AvbdGroupLabeler(bodies);
            mover = new AvbdGroupMover(bodies);
            simulationVersion++;

            // The ground and every voxel go in one batch (the ground is element 0, then the voxels object by object, in the order of the file), so that the bodies
            // can be placed in Z-curve order. The handles come back in the order of the list; the joints and the instances use them.
            var descriptors = new List<BodyDescriptor>(1 + voxelTotal);
            var instanceSizes = new List<float3>(1 + voxelTotal);
            var instanceColors = new List<Color>(1 + voxelTotal);
            staticHandleList.Clear();
            staticImmobileList.Clear();
            var positions = new float3[voxelTotal]; // world position of every voxel, in the same order
            var elevatorSide = new sbyte[voxelTotal]; // 0 or 1 for the voxels of an elevator, else -1
            var rootRow = new bool[voxelTotal];       // true for the voxels of the root row of an elevator (the row next to the fuselage): the pivot voxel is one of them
            var hingeOf = new int[voxelTotal];        // for the voxels of a plate that hangs on a hinge: the index of its axis in hingeAxes, else -1
            for (int n = 0; n < hingeOf.Length; n++)
                hingeOf[n] = -1;
            var hingeAxes = new List<(float3 p1, float3 p2)>();
            // The hinges of the files (the hinges key, written by the Voxel Object Editor Demo): the pair of two voxels (scene numbers, smaller first) -> the index of its axis in hingeAxes. A hinge
            // joint is a joint of the file that is made as a hinge. The flying airplane's own hinges are not used (its plates are driven by the group rotation, which patches ordinary joints).
            var fileHingePairs = new Dictionary<long, (int axis, VoxelHingeData hinge)>();
            // The joint property sets of the files: the pair of two voxels (scene numbers, smaller first) -> the index of its parameters in jointSetParameters (resolved against the demo's settings).
            var jointSetOfPair = new Dictionary<long, int>();
            var jointSetParameters = new List<JointParameters>();

            // Ground: the heightfield body, the physics copy of the terrain, at the terrain's position. Unity or CreateGroundMesh draws it, so its instance (element 0) is empty.
            BodyDescriptor groundBody = BodyDescriptor.Heightfield(groundHeights, ground.GetPosition());
            groundBody.groupMask = DemoGroup;
            descriptors.Add(groundBody);
            instanceSizes.Add(float3.zero);
            instanceColors.Add(Color.black);

            int first = 0; // index in positions of the first voxel of the object
            int masterVoxel = -1, masterObjectFirst = 0, masterObjectCount = 0; // the master voxel of the F-18 (the voxel of the label master) and the range of the voxels of that object
            for (int i = 0; i < objects.Count; i++)
            {
                VoxelObject o = objects[i];
                VoxelMeshData data = o.data;
                sbyte[] sides = ElevatorSides(data); // null: no elevators in this file
                int flyerMaster = masterVoxel < 0 ? FlyerMaster(data) : -1; // the first F-18 is the one that can fly
                if (flyerMaster >= 0)
                {
                    masterVoxel = first + flyerMaster;
                    masterObjectFirst = first;
                    masterObjectCount = data.voxelCount;
                }
                // The box is a little smaller than the cell: neighbors that are not joined (those that touch along an edge or at a corner) start apart.
                float edge = data.voxelSize - Mathf.Min(VoxelGap, MaxGapFraction * data.voxelSize);
                var size = new float3(edge);
                // A sphere has the edge as its diameter and the same mass: the density follows from the volume. It is drawn as the box of that edge is.
                float volume = sphereVoxels ? Mathf.PI / 6f * edge * edge * edge : edge * edge * edge;
                float density = voxelMass / volume;
                int[] voxelSetOf = VoxelSetIndices(data); // the voxel property set of each voxel of the file, or -1; null when the file has none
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
                    AddFileHinges(data, o.offset, first, hingeAxes, fileHingePairs); // the file says where its hinges are
                if (flyerMaster >= 0)
                    MarkRootRows(data, sides, positions, first, flyerMaster, rootRow);
                else if (sides != null && !fileHinges)
                    AddHingeAxes(data, sides, positions, first, hingeOf, hingeAxes); // any other airplane: its elevators swing free
                first += data.voxelCount;
            }
            var spawned = new BodyHandle[descriptors.Count];
            bodies.SpawnBatch(descriptors, spawned, zCurveOrder);

            // The blocks that are drawn as chunks (those of a file with chunks, with the smooth surface on) are not cubes in the instance list: they get a record in
            // the chunk instance buffer instead. Index in the list of descriptors: 1 + the voxel's number in the whole scene.
            bool[] drawnAsChunk = new bool[spawned.Length];
            bool chunksWanted = smoothSurface && chunkMaterial != null; // the same for a sphere body as for a box: a piece moves with the pose of its block, whatever the shape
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
                AddStaticInstance(spawned[i], instanceSizes[i], instanceColors[i], i == 0, drawnAsChunk[i]); // element 0 is the ground
            CreateGroundMesh();
            // Per descriptor, the faces of its cell that its drawing fills: all of a box, and for a block drawn as a chunk what the chunk's cut faces fill.
            var filledFaces = new byte[spawned.Length];
            for (int i = 0; i < filledFaces.Length; i++)
                filledFaces[i] = AvbdVoxelSurface.AllFaces;
            if (chunksWanted)
                CreateChunkMesh(spawned, drawnAsChunk, instanceColors, filledFaces);

            // Joints: one for every pair of the file. The records are added in the order of the bodies' slots (the lower slot of the pair first, then the higher), not
            // in the order of the file: the bodies sit in Z-curve order, so the ~14 records of one body, and those of its neighbors, end up in neighboring memory,
            // and the primal sweep and the dual update read them with fewer cache misses. The solver computes the same thing in either order.
            int pairCount = 0;
            foreach (VoxelObject o in objects)
                pairCount += o.data.jointCount;
            var pairKeys = new ulong[pairCount];
            var pairIds = new int[pairCount]; // the pair's index in the list of all pairs: file by file, in the order of the file
            var pairA = new int[pairCount];   // voxel numbers in the whole scene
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
                    ulong key = ulong.MaxValue; // a pair with a body that was not spawned makes no joint (Join skips it): last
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
            var surfaceJoints = new List<int>(); // the joints across which the drawn surface is one piece
            JointParameters demoParameters = DemoJointParameters();
            for (int m = 0; m < pairCount; m++)
            {
                int a = pairA[pairIds[m]];
                int b = pairB[pairIds[m]];
                // The properties of this joint: those of its property set if it has one, else the demo's settings.
                JointParameters parameters = demoParameters;
                if (jointSetOfPair.Count > 0 && jointSetOfPair.TryGetValue(HingePairKey(a, b), out int parameterSet))
                    parameters = jointSetParameters[parameterSet];
                // A pair that a hinge of the file lists: the hinge takes the place of the joint (two ball joints on the axis, between the same two voxels).
                if (fileHingePairs.Count > 0 && fileHingePairs.TryGetValue(HingePairKey(a, b), out (int axis, VoxelHingeData hinge) fileHinge))
                {
                    if (AddHingeJoints(spawned[1 + a], positions[a], spawned[1 + b], positions[b], hingeAxes[fileHinge.axis], ResolveFileHinge(fileHinge.hinge, parameters), Overridden(fileHinge.hinge.friction, 0f)))
                        jointCount += 2;
                    continue;
                }
                // A pair of a hinged plate and the fuselage is not a joint of its own: the hinge takes its place (two ball joints on the axis of the plate, between the same two voxels).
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
                // Not the joints between an elevator and the rest: the plate turns against the fuselage, so the two are not one surface. (Hinges are not Join's.)
                if (elevatorSide[a] == elevatorSide[b])
                    surfaceJoints.Add(joint);
                // The joints between a plate and the fuselage (a voxel that is in no elevator) are the ones the plate's rotation patches: the plate is the group, so they cross its border.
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

        // The shared corners of every object, from the cells of its file. The voxels are spawned unrotated, so the axes of the file's lattice are the axes of the boxes.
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

            // The meshes that the surface deforms once per frame.
            surface.SetBoxMesh(cubeMesh);
            if (chunkPositions.Count > 0)
                surface.SetChunkVertices(chunkPositions, chunkNormals, chunkBlocks, chunkInstanceBuffer);
        }

        // The flying airplane: the first F-18 (its voxels are bodyFirst to bodyFirst + bodyCount - 1 in the scene's numbering). Its master voxel, the candidates (all of its voxels, and the voxels of each
        // plate), the middle of the airplane for the yaw, and the pivot voxel and pivot point of each elevator. The axis of an elevator goes through the root row (the row of the plate that borders
        // the fuselage) at ElevatorPivotChord of the chord from the leading edge (the smaller i); the pivot voxel is the voxel of the root row nearest to that point, and the point is given in its frame.
        // Everything that the drives need goes to the GPU now, not in a step: the joints are built (that reads the shapes and states of the bodies back, once, which waits for the GPU), the object of the
        // connectivity is set, and the candidates and joints to patch are uploaded as sets that the steps then use as they are.
        void BuildFlight(BodyHandle[] spawned, float3[] positions, sbyte[] side, bool[] rootRow, int masterVoxel, int bodyFirst, int bodyCount)
        {
            hasFlyer = false;
            flying = false;
            climb = 0f;
            elevatorsUp = true; // the first sweep goes up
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
            // The yaw turns the airplane about the vertical through its middle; the point is fixed to the master voxel (the voxels start unrotated, so the offset in the world is the offset in its frame).
            float3 middle = (airplaneMin + airplaneMax) * 0.5f;
            yawPivotLocal = middle - positions[masterVoxel];
            flightMiddle = middle;

            for (int s = 0; s < 2; s++)
            {
                elevatorPivot[s] = BodyHandle.Invalid;
                plateSelection[s] = new BodySelection(bodies.Capacity);
                float3 min = new float3(float.MaxValue), max = new float3(float.MinValue);
                float rootZ = 0f; // the span position of the root row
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

                // The axis goes through the root row, at ElevatorPivotChord of the chord of the plate from its leading edge.
                float3 target = (min + max) * 0.5f;
                target.x = math.lerp(min.x, max.x, ElevatorPivotChord);
                target.z = rootZ;
                int best = -1;
                float bestDistance = float.MaxValue;
                for (int g = bodyFirst; g < bodyFirst + bodyCount; g++)
                {
                    if (side[g] != s || !rootRow[g] || !spawned[1 + g].IsValid) // the pivot voxel is one of the row that borders the fuselage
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
                elevatorPivotLocal[s] = target - positions[best]; // the voxels start unrotated, so the offset in the world is the offset in the voxel's frame
            }

            rotator = new AvbdGroupRotator(bodies, constraints);
            connectivity = new AvbdConnectivity(bodies, constraints);
            if (constraints.HasPendingChanges)
                constraints.Rebuild();
            if (!bodies.IsAlive(masterHandle))
                return;
            connectivity.SetObject(masterHandle); // the voxels of the island of the master (the file's joints never join two objects)

            // The drives, in the order in which they are applied in a step (with the start poses as they are set here the order does not matter: see the comment at the fields). No joint crosses the border of the whole airplane (the file's joints never join two objects), so its set has no joints to patch.
            flightDriver = new AvbdGroupRotationDriver(solver, rotator);
            bodySet = rotator.CreateSet(airplane);
            for (int s = 0; s < 2; s++)
            {
                if (!elevatorPivot[s].IsValid)
                    continue;
                plateSets[s] = rotator.CreateSet(plateSelection[s], elevatorJoints[s]);
                elevatorDrives[s] = flightDriver.AddDrive(connectivity, plateSets[s], elevatorPivot[s], elevatorPivotLocal[s], ElevatorAxisLocal, ElevatorDegreesPerSecond * Mathf.Deg2Rad, startPose: GroupStartPose.Shift);
            }
            // Absolute drives: they start disabled (UpdateFlight enables them) and have no IsDone. Both refer to the master voxel; the point and the pivot are the middle of the airplane. The targets start where the airplane is.
            moveDrive = flightDriver.AddMoveToDrive(connectivity, bodySet, masterHandle, yawPivotLocal, MaxFlightSpeed, GroupStartPose.Keep);
            turnDrive = flightDriver.AddRotateToDrive(connectivity, bodySet, masterHandle, yawPivotLocal, MaxTurnRate, GroupStartPose.Keep);
            moveDrive.TargetPosition = flightMiddle;
            turnDrive.TargetRotation = quaternion.identity; // the voxels start unrotated
            hasFlyer = true;
        }

        // Called before every step. The toggle switches the absolute drives; while it is on, the targets of this step are computed from how long the flight has run. Nothing is read back.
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
                    // The elevators stop where they are.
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
            // The climb goes first (at ClimbSpeed up to OrbitHeight), then the circle (at OrbitSpeed along it).
            float3 up = new float3(0f, 1f, 0f);
            if (climb < OrbitHeight)
                climb = math.min(OrbitHeight, climb + ClimbSpeed * dt);
            else
                orbitAngle += OrbitSpeed / OrbitRadius * dt;
            // The airplane turns about the center of the circle, which is a radius to the side of the middle of the airplane (the nose points along the tangent): the middle of the airplane is at
            // center + yaw * r0, with r0 the vector from the center to the middle when the flight began, and the airplane is turned by the yaw itself. (up x (nose x up) = nose.)
            float3 fromCenter = OrbitRadius * math.cross(NoseDirection, up);
            quaternion yaw = quaternion.AxisAngle(up, orbitAngle);
            moveDrive.TargetPosition = flightMiddle - fromCenter + math.mul(yaw, fromCenter) + up * climb;
            turnDrive.TargetRotation = yaw;

            // The elevators sweep between the two limits (both plates have the same angle): the direction turns round at a limit, and is kept in between, also when the flight starts again.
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

        // The mesh of all chunks, and the record of each (the body slot and the color of its block). The chunks of a file are stored one after the other, so the
        // vertices of chunk c of an object are the file's vertices chunkVertexStart[c] up to chunkVertexStart[c + 1] - 1, and the vertex number of a triangle's
        // corner is counted from the first of them. Positions and normals are relative to the block: the vertex shader moves them with the block's pose.
        // The vertices of cut faces also carry the face (the continuous surface leaves them out while the voxel across is joined); a vertex that a cut face shares
        // with another triangle is there twice. filledFaces gets, for each block that is drawn as a chunk, the faces of its cell that its cut faces fill.
        void CreateChunkMesh(BodyHandle[] spawned, bool[] drawnAsChunk, List<Color> colors, byte[] filledFaces)
        {
            var blocks = new List<InstanceData>();
            var vertices = new List<ChunkVertex>();
            chunkPositions.Clear();
            chunkNormals.Clear();
            chunkBlocks.Clear();
            var indices = new List<int>();
            var positions = new List<float3>();               // of the chunk at hand
            var normals = new List<float3>();
            var triangles = new List<int>();
            var emitted = new Dictionary<int, int>();         // vertex of the chunk and face tag -> vertex of the mesh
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
                        int key = v * 7 + face + 1; // one vertex for each face tag it is used with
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
            chunkMesh.bounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f)); // the blocks move on the GPU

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

        // A ball-socket joint at the middle between the two voxels (the middle of the face they share, for neighbors by a face; for two voxels that are far apart
        // the middle of the line between them), with a rigid angle lock.
        // Both anchors are that point, so the joint starts satisfied.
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

        // What AddJoint takes for a joint: the demo's settings (the sliders), or those of a joint property set of the file on top of them.
        struct JointParameters
        {
            public float stiffness, fracture, yield, bendLimit, fractureLinear, yieldLinear, stretchLimit;
        }

        JointParameters DemoJointParameters()
        {
            // The linear options need a hard linear row (AddJoint throws otherwise), so they apply to rigid joints only.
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

        // A property of a set on top of the demo's value: mode 0 or none leaves it, 1 is infinite, 2 is the number (times `scale`, for the bend limit's degrees).
        static float Overridden(VoxelPropertyData property, float demoValue, float scale = 1f)
        {
            if (property == null || property.mode == 0)
                return demoValue;
            return property.mode == 1 ? float.PositiveInfinity : property.value * scale;
        }

        // The parameters of a joint property set. The rules of AddJoint are kept whatever the set and the sliders say: a soft joint has no linear fracture, yield or stretch limit, a bend limit needs a
        // yield limit, and a stretch limit needs a linear yield limit (the one that is missing wins).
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

        // The parameters of a hinge of a file: what the hinge sets itself on top of `p`, what the joint would get.
        static JointParameters ResolveFileHinge(VoxelHingeData hinge, JointParameters p)
        {
            p.stiffness = Overridden(hinge.stiffness, p.stiffness);
            p.fractureLinear = Overridden(hinge.linearFracture, p.fractureLinear);
            p.yieldLinear = Overridden(hinge.linearYield, p.yieldLinear);
            p.stretchLimit = Overridden(hinge.stretchLimit, p.stretchLimit);
            return KeepLinearRules(p);
        }

        // A soft joint has no linear fracture, yield or stretch limit, and a stretch limit needs a linear yield limit (AddJoint throws otherwise).
        static JointParameters KeepLinearRules(JointParameters p)
        {
            if (!float.IsPositiveInfinity(p.stiffness))
                p.fractureLinear = p.yieldLinear = p.stretchLimit = float.PositiveInfinity;
            if (float.IsPositiveInfinity(p.yieldLinear))
                p.stretchLimit = float.PositiveInfinity;
            return p;
        }

        // The index in data.voxelSets of the set of each voxel (-1: none), or null for a file without voxel sets.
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

        // The joint property sets of a file: the parameters of each go to `parameters`, and each pair of voxels of the set (scene numbers: `first` + the file's number) to `pairs`, with the index of its parameters.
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

        // Brightness of a block on the surface of an object, and of the blocks deepest inside it (an object that is one block thick is all surface).
        const float SurfaceBrightness = 0.92f;
        const float CoreBrightness = 0.12f;

        // Each object has its own hue, and a block is darker the deeper it is inside the object: depth 0 is a block with an empty cell next to it (also across an
        // edge or a corner), and the brightness falls in a line from SurfaceBrightness to CoreBrightness at the deepest block of the object.
        static Color VoxelColor(int objectIndex, int depth, int deepest)
        {
            float hue = Mathf.Repeat(0.02f + 0.17f * objectIndex, 1f);
            float t = deepest > 0 ? (float)depth / deepest : 0f;
            return Color.HSVToRGB(hue, 0.55f, Mathf.Lerp(SurfaceBrightness, CoreBrightness, t));
        }

        // The depth of every voxel of the file: the number of blocks between it and the nearest empty cell. A breadth-first sweep from the blocks that have an empty
        // cell among their 26 neighbors (depth 0); each step inward is 1 more, so it is the distance in cells counted with the largest coordinate difference. The
        // grid is padded by one cell on each side, so that every voxel has all 26 neighbors in it.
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
            // cell (i, j, k) is at ((i - minI + 1) * sizeJ + (j - minJ + 1)) * sizeK + (k - minK + 1)
            var voxelAt = new int[sizeI * sizeJ * sizeK]; // 0 = empty, else the voxel's number + 1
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

        // A block that is drawn as a chunk stays in the list of static instances (the selection of Throw works on it), but its cube has size 0: the cube shader
        // draws nothing for it. Its real size is in staticSizeList.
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
            // The shader outputs the color as it is, so a project in the linear color space needs the linear value.
            if (QualitySettings.activeColorSpace == ColorSpace.Linear)
                color = color.linear;
            return new InstanceData { slot = (uint)handle.Slot, sizeX = size.x, sizeY = size.y, sizeZ = size.z, color = ShaderColor(color) };
        }

        // The shader outputs the color as it is, so a project in the linear color space needs the linear value.
        static float4 ShaderColor(Color color)
        {
            if (QualitySettings.activeColorSpace == ColorSpace.Linear)
                color = color.linear;
            return new float4(color.r, color.g, color.b, 1f);
        }

        // The buffer holds the static instances (written now) and room for the most shots that can exist; the shots are written when they change.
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

        // The solver's constants as the panel has them. A value that would not pass the solver's check is brought into range (the highest penalty is not below the lowest).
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
                sphereRollingResistance = Mathf.Max(sphereRollingResistance, 0f),
                // The other sleeping values are the solver's defaults: this struct is built from zeros, so every field has to be given.
                enableSleeping = enableSleeping,
                sleepMinSteps = Mathf.Max(sleepMinSteps, 1),
                sleepDistance = Mathf.Max(sleepDistance, 0f),
                sleepForce = Mathf.Max(sleepForce, 0f),
                sleepCheckInterval = AvbdSolverSettings.Default.sleepCheckInterval,
                sleepWakeRounds = AvbdSolverSettings.Default.sleepWakeRounds,
                islandIterations = AvbdSolverSettings.Default.islandIterations,
            };
        }

        // A sphere of the demo: in DemoGroup only.
        static BodyDescriptor DemoSphere(float radius, float density, float3 position)
        {
            BodyDescriptor d = BodyDescriptor.Sphere(radius, density, position);
            d.groupMask = DemoGroup;
            return d;
        }

        // A box of the demo: in DemoGroup only.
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
            DestroyGroundMesh();
            ground = null;
            groundHeights = null;
            DestroyMadeTerrain();
            grabActive = false;
            grabHeld = false;
            grabToken++;
            grabField = ForceFieldHandle.Invalid;
            dragField = ForceFieldHandle.Invalid; // the solver that held it is disposed below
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

        // ---- Throw -------------------------------------------------------------------------------------

        // The click of Throw mode: select what the ray meets, or, with a selection, throw it.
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
            int version = simulationVersion; // a Reset before the answer arrives makes it stale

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

        // Selects the body whose box contains the point where the ray met the scene (the point is on its surface, so the nearest box within a small distance),
        // and, for a block, every block that can be reached from it through intact joints without passing through an immobile block.
        void SelectAt(float3 point)
        {
            var state = new BodyStateRecord[bodies.Capacity];
            bodies.WaitForAsyncWork(); // the step may be running on the compute queue
            bodies.State.GetData(state); // the poses of the last step; waits for the GPU once

            const float tolerance = 0.1f;
            float best = tolerance;
            int bestStatic = -1;
            BodyHandle bestShot = BodyHandle.Invalid;
            for (int i = 0; i < staticCount; i++)
            {
                if (staticImmobileList[i])
                    continue; // the ground: a terrain, not a box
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
                shotsChanged = true; // the shot is drawn in the color of the selection
                selectionAnchored = false;
                throwStatus = "Selected a shot.";
                return;
            }
            if (bestStatic < 0)
            {
                throwStatus = "Nothing selected: no body at the place the ray hit.";
                return;
            }
            // The joints that are intact now (read back from the GPU), as a graph over the body slots.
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
            int heldByImmobile = 0; // joints from the selection to immobile blocks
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

        // The chunks of the selected blocks get the color of the selection (or their own again): the cube of such a block is not drawn.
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

        // Puts the selection in front of the camera, the way a shot is placed (clear of the near plane: its farthest block is 0.6 m ahead), keeping the arrangement
        // and the rotation of every block, and gives each block the velocity of the throw. The bodies are set from the CPU: the poses were read just now.
        void ThrowSelection()
        {
            if (selectionAnchored)
            {
                throwStatus = "Cannot throw: the selection is still held to the ground by joints.";
                return;
            }

            var handles = new List<BodyHandle>();
            var sizes = new List<float>(); // the radius of the sphere around each box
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
            bodies.WaitForAsyncWork(); // the step may be running on the compute queue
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
            int shotLimit = Mathf.Min(maxShots, instances.Length - staticCount); // what the instance buffer was made for
            while (shots.Count >= shotLimit)
                RemoveShot(0);

            Transform t = cam.transform;
            float3 direction = t.forward;
            float size = shotSize;

            // Start just in front of the camera, clear of the near plane, and fly the way the camera looks.
            BodyDescriptor descriptor = DemoBox(new float3(size), shotMass / (size * size * size), (float3)t.position + direction * (size + 0.6f));
            descriptor.rotation = t.rotation;
            descriptor.linearVelocity = direction * shotSpeed;

            BodyHandle handle = bodies.Spawn(descriptor);
            if (!handle.IsValid)
                return;

            shots.Add(new Shot { handle = handle, size = size });
            shotsChanged = true;
        }

        // An explosion where the ray from the center of the camera meets a body, pushed explosionDepth meters further along the ray. The ray is cast on the GPU
        // (AvbdRaycaster) against the poses where they are, so the CPU never reads them: the answer (the nearest body, and the hit point and the direction of the ray in
        // the frame of that body) comes back a few frames later, and then the explosion is queued (AvbdSolver.Explode). The answer is late and the blocks move in the
        // meantime, so the explosion is queued relative to the block: the package turns it into a world position at the start of the step that applies it, from the
        // pose of the block then, so it goes off at the point of the block that was clicked, where that point is now. The package applies it in the predict stage of
        // the next step, so while the simulation is paused it waits for the next Step. The radius, force and depth of the click are the ones in the panel when it is clicked.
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
            int version = simulationVersion; // a Reset before the answer arrives makes it stale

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
                    // Depth goes along the ray in the frame of the block, so the center is a fixed point of the block, inside it, however the block turns.
                    float3 local = hit.localPoint + math.normalizesafe(hit.localDirection) * depth;
                    explosionStatus = solver.Explode(hit.body, local, radius, force)
                        ? "Explosion on block " + hit.body.Slot + ", " + hit.distance.ToString("0.0") + " m to the surface" + waits
                        : "Not queued: too many explosions for one step.";
                    return;
                }

                // The block was removed before the answer arrived (or the ray hit nothing that has a handle): the explosion goes where the ray met it.
                float3 center = origin + math.normalizesafe(direction) * (hit.distance + depth);
                explosionStatus = solver.Explode(center, radius, force)
                    ? "Explosion at (" + center.x.ToString("0.0") + ", " + center.y.ToString("0.0") + ", " + center.z.ToString("0.0") + "), "
                        + hit.distance.ToString("0.0") + " m to the surface" + waits
                    : "Not queued: too many explosions for one step.";
            });
        }

        // Where the camera is and which way it looks: the pose of this frame (the camera object gets it in LateUpdate).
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

        // The spring of the grab: the held point is on the line of sight at grabDistance, and the stiffness grows with how far the grabbed blocks are from that line,
        // that is, from the center of the screen (the field does it on the GPU, from the centroid of the blocks).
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
                    return; // the button was released, the mode changed or the simulation was rebuilt while the ray was on its way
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
                    // No field: the next UpdateGrab begins the hold and takes the point the camera holds then as the start, so the blocks do not jump by the way the
                    // camera moved while the ray was on its way.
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

        // Every frame while a grab is held: the target is the point the camera looks at, at the distance of the grab, and the sliders of the panel apply.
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

            // Direct: the held point is where the camera looks, at the distance of the grab. The first frame remembers where every block is relative to it. Every later
            // frame puts every block at the point plus its own offset, with the velocity of the point (its move over the time of the frame): the blocks follow the camera
            // exactly, and a block that is let go keeps that velocity. Paused, they follow the camera at rest. A very short frame is taken as 4 ms.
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

        // The air drag field: added when airDrag is turned on, changed when its settings change, removed when it is turned off (at most one table upload per change).
        // The voxels of a chunk have 18 joints inside it and 13 on a flat face (18-neighborhood), which the shielding turns into an exposure; the rest of the demo
        // does not depend on it.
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

        // The frame is rendered from inside the step (AvbdSolver.RenderStateReady), right after the copy of the poses and before the step's commands are recorded, so the GPU
        // starts on the shadow pass and the drawing while the CPU records the step, which runs on the compute queue beside them. The camera does not render by itself then.
        bool RenderFromStep => asyncPhysics && SolverSupportsAsync && cam != null;
        int renderedFrame = -1;

        void RenderFrameNow()
        {
            if (renderedFrame == Time.frameCount)
                return; // more than one step in a frame: the first one has rendered it
            renderedFrame = Time.frameCount;
            DrawBodies();
            cam.Render();
        }

        void StepOnce()
        {
            var watch = System.Diagnostics.Stopwatch.StartNew();
            solver.OverlapTailWithRendering = shadows; // the tail of the step overlaps the shadow pass
            solver.OverlapStepWithRendering = asyncPhysics; // or the whole step overlaps the drawing of the step before
            UpdateFlight(); // the targets of the drives that move the F-18 in this step
            solver.RenderStateReady = RenderFromStep ? RenderFrameNow : null;
            solver.Step();
            watch.Stop();
            float ms = (float)watch.Elapsed.TotalMilliseconds;
            stepMs = stepMs <= 0f ? ms : Mathf.Lerp(stepMs, ms, 0.1f);
        }

        // One instanced draw of every body. The poses stay in the solver's buffer; the only data that goes to the GPU is the list of shots, and only
        // when a shot was fired or removed.
        void DrawBodies()
        {
            // The poses to draw: the solver's copy from before the last step when the physics runs on the compute queue (one frame behind), else the live ones.
            boxMaterial.SetBuffer("_Poses", bodies.RenderState);
            if (chunkMaterial != null)
                chunkMaterial.SetBuffer("_Poses", bodies.RenderState);

            // The corners of the surface from the poses that are drawn; off, the materials draw every body rigidly.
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

            // The light is the scene's sun if there is one (the direction towards it), else a fixed direction.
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
                // The bodies move on the GPU, so the CPU does not know where they are: a bounds that contains the scene keeps them from being culled.
                worldBounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f)),
                shadowCastingMode = shadows ? UnityEngine.Rendering.ShadowCastingMode.On : UnityEngine.Rendering.ShadowCastingMode.Off,
                receiveShadows = shadows,
                layer = gameObject.layer,
            };
            Graphics.RenderMeshPrimitives(renderParams, cubeMesh, 0, staticCount + shots.Count);

            // The demo's own ground drawing (demoGroundRendering), lit like the chunks.
            if (groundMesh != null)
            {
                SetLight(groundMaterial, toLight, lightColor, ambient);
                renderParams.material = groundMaterial;
                Graphics.RenderMeshPrimitives(renderParams, groundMesh, 0, 1);
            }

            // The smooth pieces of the blocks on the surface: the same light, one more draw call for all of them.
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

        // ---- camera and light --------------------------------------------------------------------------

        // In front of the row of objects, far enough back to see all of it, at about half the height of the tallest. Reset leaves the camera where it is.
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
            float3 middle = GroundMiddle();
            float back = 0.6f * width + 0.5f * depth + 3f;
            float floor = Mathf.Max(GroundHeight(middle.x, middle.z), GroundHeight(middle.x, middle.z - back));
            camPosition = new Vector3(middle.x, floor + 1.5f + 0.4f * height, middle.z - back);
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

        // ---- IMGUI -------------------------------------------------------------------------------------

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
            // The release of the button ends a grab wherever it happens, also over a panel, where a control may use the event (rawType is the original).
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

            // What a left click does. The buttons only ask: the mode changes in Update, so the controls below never change in the middle of an event.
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

            // Mass, stiffness and the threshold on log scales. A category is folded away with its header.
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

        // The objects and, below them, the solver's settings, in a panel of their own at the top right of the screen.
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

            // Below it, the solver's settings (AvbdSolverSettings). The controls never come and go, and none of them needs a Reset.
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
                penaltyMin = 2000f; // the demo's own lowest penalty
                penaltyMax = d.penaltyMax;
                sphereRollingResistance = 0.05f; // the demo's own default (the solver's is off)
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

        // The options of the click mode that is on.
        void DrawClickModeOptions()
        {
            if (clickMode == ClickMode.Shoot)
            {
                GUILayout.Label("Speed: " + shotSpeed.ToString("0") + " m/s");
                shotSpeed = GUILayout.HorizontalSlider(shotSpeed, 5f, 80f);

                GUILayout.Label("Size: " + shotSize.ToString("0.00") + " m");
                shotSize = GUILayout.HorizontalSlider(shotSize, 0.2f, 2f);

                // Mass on a log scale: 0.1 to 200.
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

                // Force on a log scale: 0.1 to 1000 N s. A voxel at the center gets force / mass.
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

                // How the blocks are grabbed. The toggle only asks (the style changes in Update). The sliders of the force are always drawn and greyed out in the
                // direct style: a control that comes and goes while the panel is drawn is an IMGUI error.
                bool grabEnabled = GUI.enabled;
                if (GUILayout.Toggle(grabDirect, "Direct: move the blocks, no force (mass and inertia unchanged)") != grabDirect)
                    requestGrabDirect = grabDirect ? 0 : 1;
                GUI.enabled = grabEnabled && !grabDirect;

                // Stiffness on a log scale: 10 to 2000 N/m. Each block gets this times the distance of the group from the held point, in newtons.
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

        // The blocks of the objects (the voxels).
        void DrawBlockSettings()
        {
            smoothSurface = GUILayout.Toggle(smoothSurface, "Smooth surface (needs chunks in the file, see the objects panel)");
            continuousSurface = GUILayout.Toggle(continuousSurface, "Continuous surface (joined voxels share corners)");
            // Always drawn, greyed out without the surface: a control that comes and goes while the panel is drawn is an IMGUI error.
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

        // The joints between the blocks and the fracture threshold.
        void DrawJointSettings()
        {
            rigidJoints = GUILayout.Toggle(rigidJoints, "Rigid joints");
            GUILayout.Label("Joint stiffness: " + (rigidJoints ? "rigid (the slider is not used)" : jointStiffness.ToString("0.0e+0")));
            jointStiffness = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(jointStiffness), 2f, 8f)), 1e2f, 1e8f);

            GUILayout.Label("Fracture threshold: " + fractureThreshold.ToString(fractureThreshold < 10f ? "0.0" : "0"));
            fractureThreshold = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(fractureThreshold), 0f, 4f)), 1f, 1e4f);
        }

        // Plastic joints. The controls are always drawn (greyed out when plastic joints are off): a control that comes and goes while the panel
        // is being laid out is an IMGUI error, and a click on the toggle changes the state in the middle of an event.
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

        // Linear fracture and plasticity: only for rigid joints (greyed out otherwise).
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

        // Time step, iterations and the cost of a frame.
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

        // Stabilization and the penalties.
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

        // Gravity, the rolling resistance of spheres and the air drag. The controls are always drawn (greyed out when a force is off).
        void DrawGravityAndForces()
        {
            GUILayout.Label("Gravity: (" + gravity.x.ToString("0.0") + ", " + gravity.y.ToString("0.0") + ", " + gravity.z.ToString("0.0") + ") m/s^2");
            gravity.x = GUILayout.HorizontalSlider(gravity.x, -30f, 30f);
            gravity.y = GUILayout.HorizontalSlider(gravity.y, -30f, 30f);
            gravity.z = GUILayout.HorizontalSlider(gravity.z, -30f, 30f);

            GUILayout.Label("Sphere rolling resistance: " + sphereRollingResistance.ToString("0.00") + "   (slows and stops a sphere on the ground; 0 is off)");
            sphereRollingResistance = GUILayout.HorizontalSlider(sphereRollingResistance, 0f, 0.5f);

            // Sleeping: the thresholds are on a log scale (the distance 0.0001 to 10 m, the force 0.001 to 1,000,000).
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

            // Air drag: the controls are always drawn (greyed out when it is off).
            GUILayout.Space(4f);
            airDrag = GUILayout.Toggle(airDrag, "Air drag on the voxels");
            bool airEnabled = GUI.enabled;
            GUI.enabled = airEnabled && airDrag;
            GUILayout.Label("Drag k: " + dragCoefficient.ToString("0.000") + " N s^2/m^2   (terminal speed of a voxel ~ " + Mathf.Sqrt(voxelMass * 9.81f / dragCoefficient).ToString("0") + " m/s)");
            dragCoefficient = Mathf.Clamp(Mathf.Pow(10f, GUILayout.HorizontalSlider(Mathf.Log10(dragCoefficient), Mathf.Log10(0.0005f), 0f)), 0.0005f, 1f);
            GUI.enabled = airEnabled;
        }

        // The header of a category: a button that shows whether the category is open ("[-]") or folded away ("[+]"). Returns whether it is open, and the controls of
        // the category are drawn only then. The click only asks (see Fold).
        bool Foldout(Fold category, string title)
        {
            bool open = foldOpen[(int)category];
            if (GUILayout.Button((open ? "[-]  " : "[+]  ") + title, foldoutStyle))
                requestFold = (int)category;
            return open;
        }

        // A slider on a log scale (the value in [min, max]) with its label.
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
                        return; // the text field has it
                    held.Add(e.keyCode);
                    if (e.keyCode == KeyCode.Space) { paused = !paused; e.Use(); }
                    else if (e.keyCode == KeyCode.R) { requestReset = true; e.Use(); }
                    else if (e.keyCode == KeyCode.N) { paused = true; requestStep = true; e.Use(); }
                    return;

                case EventType.KeyUp:
                    held.Remove(e.keyCode);
                    return;
            }

            // Mouse events a panel control already used have the type Used and do not get here; the rest outside the panel are the scene's.
            if (panelScreenRect.Contains(e.mousePosition) || objectsPanelScreenRect.Contains(e.mousePosition))
                return;

            if (e.type == EventType.MouseDown && e.button == 0)
            {
                GUI.FocusControl(""); // a click on the scene takes the keyboard back from the text field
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
                // The wheel sets the speed of the camera: up is faster. IMGUI gives it as a delta of a few units per notch, negative when scrolled up.
                if (e.delta.y != 0f)
                    moveSpeed = Mathf.Clamp(moveSpeed * (e.delta.y < 0f ? 1.2f : 1f / 1.2f), 0.1f, 1000f);
                e.Use();
            }
        }

        // ---- helpers -----------------------------------------------------------------------------------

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
