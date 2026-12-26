using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;

namespace McKrill.Avbd.Samples
{
    /// <summary>
    /// An editor for voxel objects. It loads the JSON that <c>Tools/Voxelize/voxelize_stl.py</c> writes (the files of the JSON Mesh Import Demo), lets you add and remove voxels and
    /// joints with the mouse, and saves the result as a voxel file that the JSON Mesh Import Demo reads like any other. There is no simulation here: the voxels are only drawn.
    ///
    /// The edits are in <see cref="VoxelObjectModel"/> (the voxels, the joints, undo and redo, picking with a ray) and the file in <see cref="VoxelObjectFile"/>; this component is
    /// the view and the input: the camera, the tools, the panel. The object is drawn with the package's instanced box shader (<c>AvbdInstancedBoxes</c>) from a buffer of poses of
    /// its own, one box per voxel and one thin box per joint, in one draw call, so it works in the render pipelines that the other demos work in. Input is read through IMGUI
    /// events, so it works with the Input Manager and with the Input System package.
    /// </summary>
    [AddComponentMenu("McKrill AVBD/Voxel Object Editor Demo")]
    [DisallowMultipleComponent]
    public sealed class VoxelObjectEditorDemo : MonoBehaviour
    {
        [Tooltip("The folder inside any Resources folder whose text assets are listed in the panel as the objects to load.")]
        [SerializeField] string resourceFolder = "VoxelObjectEditorDemo";

        [Tooltip("The object (a file of the resource folder, without the extension) that is loaded when the scene starts. If it is not there, a new block is made.")]
        [SerializeField] string startObject = "Cube";

        // What the shader reads (mirrors AvbdPose and AvbdInstance in AvbdInstancedBoxes.shader): 64 B for a pose, 32 B for an instance.
        struct BoxPose
        {
            public Vector4 position;
            public Vector4 rotation; // x, y, z, w
            public Vector4 startPosition;
            public Vector4 startRotation;
        }

        struct BoxInstance
        {
            public uint slot;
            public float sizeX, sizeY, sizeZ;
            public Vector4 color;
        }

        enum Tool
        {
            AddVoxel,
            RemoveVoxel,
            Joint,
            CutJoint,
            Select,
            PaintLabel,
            Hinge,
            Properties,
        }

        // What a click or a drag does with the Select tool: paints the selection with a brush, selects what a rectangle on the screen covers, selects the part under the mouse,
        // selects what a box or a sphere that is drawn in the scene holds, selects a chain of joints between two voxels, or moves the selected voxels.
        enum SelectMode
        {
            Paint,
            Box,
            Part,
            Volume,
            Path,
            Move,
        }

        enum VolumeShape
        {
            Box,
            Sphere,
        }

        // What a drag of the mouse moves: the selected voxels, the volume (its center handle) or one of its faces.
        enum Drag
        {
            None,
            MoveSelection,
            VolumeCenter,
            VolumeHandle,
        }

        enum Fold
        {
            Selection,
            Mirror,
            Labels,
            Joints,
            View,
            File,
            Chunks,
            Help,
        }

        static readonly string[] ToolNames = { "1 Add voxel", "2 Remove voxel", "3 Joint", "4 Cut joint", "5 Select", "6 Label paint", "7 Hinge", "8 Properties" };
        static readonly string[] SelectModeNames = { "Paint", "Rectangle", "Part", "Volume", "Path", "Move" };

        const string PathControl = "VoxelObjectEditorPath";
        const string LabelControl = "VoxelObjectEditorLabel";
        const string MeshPathControl = "VoxelObjectEditorMeshPath";
        const string MeshScaleControl = "VoxelObjectEditorMeshScale";
        const string CreaseControl = "VoxelObjectEditorCrease";
        const string ReachControl = "VoxelObjectEditorReach";
        const string ThreadsControl = "VoxelObjectEditorThreads";
        const string HingeNameControl = "VoxelObjectEditorHingeName";
        const string HingeAxisControl = "VoxelObjectEditorHingeAxis"; // + 0, 1, 2
        const string PropNameControl = "VoxelObjectEditorPropName";
        const string PropFieldControl = "VoxelObjectEditorPropField"; // + the number of the property
        const int HingeFieldNumber = 20;                              // the numbers of the Hinge tool's property fields, after those of the Properties tool
        const string SaveFolderName = "VoxelObjectEditorDemo";

        // The room in the buffers for what is drawn besides the model (the grid, the highlights), and the most joints that are drawn (a joint is a box).
        const int OverlayMax = 16384;
        // Of the voxels inside the volume and of the ghosts of a move, at most this many are drawn (the rest are selected or moved all the same).
        const int PreviewMax = 6000;
        // The most voxels of an object for which the route is previewed under the mouse every time the mouse moves to another voxel (a search can look at every voxel).
        const int PathPreviewMaxVoxels = 20000;
        // The distance on the screen, in IMGUI pixels, within which the mouse picks a handle of the volume.
        const float HandlePickPixels = 13f;
        const float MinMoveSpeed = 0.1f, MaxMoveSpeed = 1000f;
        const int MaxDrawnLinks = 300000;
        // With at most this many joints, the one under the mouse is looked for every frame in the cut joint tool; with more it is looked for at the click.
        const int HoverLinkMax = 20000;
        const float JointThickness = 0.14f; // of the voxel size

        static readonly Color VoxelColorA = new Color(0.62f, 0.70f, 0.82f);
        static readonly Color VoxelColorB = new Color(0.55f, 0.64f, 0.78f);
        static readonly Color JointColor = new Color(0.95f, 0.60f, 0.12f);
        static readonly Color LongJointColor = new Color(0.15f, 0.85f, 0.90f); // a joint between voxels that are not neighbors
        static readonly Color HingeJointColor = new Color(0.60f, 0.95f, 0.15f); // a joint of a hinge (it crosses the frontier of the rotating piece)
        static readonly Color PropertyJointColor = new Color(0.62f, 0.40f, 0.95f); // a joint that a joint property set changes
        static readonly Color HingeAxisColor = new Color(0.95f, 0.95f, 0.30f);
        static readonly Color GridColor = new Color(0.20f, 0.22f, 0.26f);
        static readonly Color GhostColor = new Color(0.25f, 0.90f, 0.35f);
        static readonly Color RemoveColor = new Color(0.95f, 0.25f, 0.20f);
        static readonly Color AnchorColor = new Color(0.95f, 0.25f, 0.85f);
        static readonly Color HoverColor = new Color(1.0f, 0.92f, 0.25f);
        static readonly Color SelectedColor = new Color(0.25f, 0.85f, 0.95f);
        static readonly Color VolumeColor = new Color(0.78f, 0.55f, 1.0f);
        static readonly Color MirrorColor = new Color(1.0f, 0.78f, 0.20f);
        static readonly Color PathColor = new Color(1.0f, 0.45f, 0.62f);

        // ---- state -------------------------------------------------------------------------------------

        VoxelObjectModel model;
        string loadedPath;            // the file that the object was loaded from or saved to; null for a resource or a new object
        string pathField = "";        // the path in the text field of the panel
        string saveFolder;
        string status = "";
        string[] resourceNames = new string[0];
        string[] savedNames = new string[0];

        Tool tool = Tool.AddVoxel;
        int brush = 1;
        bool joinNewVoxels = true;
        SelectMode selectMode = SelectMode.Paint;
        string labelField = "";       // the name in the text field of the Labels group
        string activeLabel;           // the label that Label paint, "Label new voxels" and the buttons of the Labels group work on; null for none
        bool labelNewVoxels = true;
        bool showLabels = true;
        readonly List<string> labelScratch = new List<string>();
        readonly List<VoxelCell> brushScratch = new List<VoxelCell>();
        int layer;                    // the layer (j) of the grid that clicks in empty space add voxels on
        VoxelObjectModel longLinkModel;
        int longLinkVersion, longLinkCount, chunkVoxelCount;
        bool keepLongJoints = true;   // Rebuild all joints leaves the joints between voxels that are not neighbors alone
        VoxelCell anchor;             // the first voxel of a joint
        bool anchorSet;
        string partsText = "";
        int partsVersion = -1;

        // The Hinge tool: the fields of the hinge that is being made (the labels are picked from the list of the labels), what they mean in the object now (found again when the object or a field
        // changes), and the geometry of the hinges that the object has (for the axis lines in the scene).
        // The Properties tool: a property set is a label that carries properties (see VoxelObjectModel). The fields are the definition of the set that the button gives to the label; a property
        // that is "as the demo" is not changed by the set.
        sealed class PropertyField
        {
            public int mode;   // PropertyValue.AsDemo, Off or Number
            public string text;
            public PropertyField(string text) { this.text = text; }
        }

        string propSet = "";                 // the name of the set (a label) in the text field
        bool propVoxels = true, propJoints;  // which kinds of properties the set has
        JointScope propScope = JointScope.Inside;
        readonly PropertyField propDensity = new PropertyField("1"), propFriction = new PropertyField("0.5"), propStiffness = new PropertyField("5000"), propFracture = new PropertyField("600"),
            propYield = new PropertyField("400"), propBend = new PropertyField("30"), propLinearFracture = new PropertyField("900"), propLinearYield = new PropertyField("400"), propStretch = new PropertyField("0.09");
        string propPreviewKey;
        string propPreviewText = "";

        string hingeName = "hinge";
        string hingePiece;            // the label of the rotating piece; null for none
        string hingeCenter;           // the label of the voxel that the axis goes through; null for none
        readonly string[] hingeAxisText = { "0", "0", "1" };
        // What the hinge joints get; "demo" leaves it to the settings of the JSON Mesh Import Demo.
        readonly PropertyField hingeStiffness = new PropertyField("5000"), hingeLinearFracture = new PropertyField("900"), hingeLinearYield = new PropertyField("400"), hingeStretch = new PropertyField("0.09"), hingeFriction = new PropertyField("100");
        string hingePreviewKey;
        string hingePreviewText = "";
        bool hingeReady;
        VoxelObjectModel hingeGizmoModel;
        int hingeGizmoVersion = -1;
        readonly List<KeyValuePair<VoxelHinge, VoxelObjectModel.HingeGeometry>> hingeGizmo = new List<KeyValuePair<VoxelHinge, VoxelObjectModel.HingeGeometry>>();
        readonly List<string> hingeProblemScratch = new List<string>();

        // The volume of the Volume mode, in cell units (see VoxelObjectModel.CollectInBox): a box from volumeMin to volumeMax, or a sphere around volumeCenter. Made visible with lines and handles.
        VolumeShape volumeShape = VolumeShape.Box;
        bool volumeSet;
        Vector3 volumeMin, volumeMax;
        Vector3 volumeCenter;
        float volumeRadius;
        bool snapVolume = true;       // the faces and the radius move in whole cells (half cells for a radius), the volume moves by whole cells
        int hoverHandle = -1;         // 0 to 5: the faces (-x, +x, -y, +y, -z, +z; for a sphere the points of the axes), 6: the center
        readonly List<VoxelCell> volumeInside = new List<VoxelCell>();
        int volumeStamp, insideStamp = -1, insideVersion = -1;

        // A drag of the mouse that moves something (set at the press, used until the button goes up).
        Drag drag;
        bool dragVertical;            // Shift at the press: up and down instead of along the ground
        Vector3 dragAnchor, dragGrab; // the point of the thing that was grabbed and the point of the drag plane (or axis) that the mouse ray met at the press
        Vector3 dragAxis;
        float dragS0;
        Vector3 dragMin, dragMax, dragCenter;
        float dragRadius;
        int dragHandle;
        bool moveSnap = true;         // Snap to grid: the selected voxels move by whole cells; off, by any distance
        Vector3 moveDelta;            // where the selected voxels would go, in cells
        bool moveBlocked;             // some target cell has a voxel that does not move
        readonly List<VoxelCell> ghostCells = new List<VoxelCell>();
        bool moveKeepJoints;          // the joints between a moved voxel and one left behind stay (stretched) instead of being cut
        bool moveJoinAtTarget;        // the moved voxels are joined to the voxels they land next to
        bool volumeFollows = true;    // the volume moves with the selected voxels

        // Mirroring the selected voxels (the Mirror group): the axis (0 = x, 1 = y, 2 = z) and the plane, in half cells from the grid's zero (VoxelObjectModel.MirrorCell).
        int mirrorAxis;
        int mirrorPlane;
        bool mirrorPlaneSet;
        bool mirrorJoin = true;
        readonly List<VoxelCell> mirrorCells = new List<VoxelCell>();

        // Merging: the object lists and Load this path add an object to the current one instead of replacing it.
        bool mergeMode;
        VoxelObjectModel.MergePlacement mergePlacement = VoxelObjectModel.MergePlacement.Beside;
        bool mergeJoin;
        readonly List<VoxelCell> mergedCells = new List<VoxelCell>();

        // The route of the Path mode.
        PathRoute pathRoute = PathRoute.Shortest;
        bool pathStartSet;
        VoxelCell pathStart;
        readonly List<VoxelCell> pathCells = new List<VoxelCell>();   // the route that was found at the last click, drawn until the object changes
        int pathVersion = -1;
        readonly List<VoxelCell> previewCells = new List<VoxelCell>(); // the route to the voxel under the mouse
        bool previewValid;
        VoxelCell previewFrom, previewTo;
        PathRoute previewRoute;
        int previewVersion = -1;

        float voxelScale = 0.8f;      // the drawn edge of a voxel as a fraction of its cell, so that the joints between them can be seen
        bool showJoints = true;
        bool showGrid = true;
        bool shadows = true;

        // What the mouse points at (set in Update).
        bool hoverVoxel;
        VoxelCell hoverHit, hoverBefore;
        bool hoverPlane;
        VoxelCell hoverPlaneCell;
        bool hoverLink;
        VoxelLink hoverLinkValue;
        string hoverText = "";

        // A stroke of the mouse (one undo step): the cells added in it are skipped by the ray, so a stroke does not grow towards the camera.
        bool strokeOpen;
        readonly HashSet<VoxelCell> strokeCells = new HashSet<VoxelCell>();
        int strokeAdded, strokeRemoved, strokeLabeled, strokeUnlabeled;
        bool strokeShift, strokeControl; // the modifier keys when the stroke began: Ctrl takes voxels from the selection; with Label paint, either takes the label away
        bool boxActive;                  // a rectangle of the Select tool is being dragged
        Vector2 boxStart;
        bool boxClickValid;              // a click without a drag in Box mode selects the voxel that was under the mouse at the press
        VoxelCell boxClickCell;
        Vector2 lastProcessedMouse;

        // Input, set in OnGUI and used in Update.
        Vector2 mouse;                // IMGUI coordinates: y down
        bool leftHeld, leftPressed, looking;
        bool typingInText;            // a text field of the panel has the keyboard focus (set in OnGUI)
        bool pressShift, pressControl; // the modifier keys at the press of the left button
        bool selectTake;              // the selection tools take voxels out of the selection instead of adding to it (Ctrl at the press does the opposite of this)
        readonly HashSet<KeyCode> held = new HashSet<KeyCode>();
        // The three pieces of the interface, in screen pixels (set when the GUI is drawn; the mouse over any of them is not over the scene): the panel on the left, the tool options on the
        // right and the row of tool buttons at the bottom.
        Rect panelRect, optionsRect, toolbarRect;
        Vector2 panelScroll, optionsScroll;
        readonly bool[] foldOpen = { true, true, true, false, false, true, false, false };
        readonly Queue<Action> requests = new Queue<Action>(); // what the panel asks for; done in Update, so the controls never change between Layout and Repaint
        string discardKey, overwriteKey;
        GUIStyle boldLabel, foldoutStyle, wrapLabel;

        // Camera.
        Camera cam;
        bool createdCamera;
        Vector3 savedCameraPosition;
        Quaternion savedCameraRotation;
        GameObject createdLight;
        Vector3 camPosition;
        float yaw, pitch;
        float moveSpeed = 4f;
        bool speedChosen;             // the speed was set by the user: framing the object leaves it alone

        // One vertex of the mesh of the smooth pieces (mirrors the vertex shader of AvbdBlockChunks.shader): position and normal relative to the center of the voxel, and the
        // number of the voxel's record in the instance buffer (the shader takes the voxel's pose and color from it, as the boxes do).
        struct ChunkVertex
        {
            public Vector3 position;
            public Vector3 normal;
            public uint block;
        }

        // Drawing.
        Material boxMaterial;
        Mesh cubeMesh;
        Material chunkMaterial;       // optional: without the chunk shader there is no smooth surface option
        Mesh chunkMesh;
        // Re-baking the chunks (see SmoothChunkBaker).
        string meshPathField = "";
        string meshScaleField = "1";
        bool meshZUp;
        string creaseField = "50";
        string reachField = "0";
        string threadsField = "0";
        RebakeJob rebake;             // the re-bake that is running on other threads, or null
        bool keepOtherChunks;
        bool smoothSurface;           // the voxels that have a chunk are drawn as the chunk (the smooth surface of the file), not as a box
        bool builtSmooth;
        int chunkMeshVersion = -1, chunkIndexCount;
        readonly List<ChunkVertex> chunkVertices = new List<ChunkVertex>();
        readonly List<int> chunkIndices = new List<int>();
        readonly List<int> chunkSlots = new List<int>();          // the number of the record of each voxel that is drawn as a chunk...
        readonly List<VoxelCell> chunkCells = new List<VoxelCell>(); // ...and its cell
        GameObject meshSource;
        GraphicsBuffer poseBuffer, instanceBuffer;
        BoxPose[] poses;
        BoxInstance[] instances;
        int modelCount, overlayCount;
        int builtVersion = -1;
        int builtSelectionVersion = -1;
        bool builtShowLabels;
        float builtScale;
        bool builtJoints;
        bool forceRebuild;
        bool jointsHidden;

        // ---- lifecycle ---------------------------------------------------------------------------------

        void OnEnable()
        {
            Shader boxShader = AvbdShaderSet.Load()?.InstancedBoxes;
            if (boxShader == null || !boxShader.isSupported)
            {
                Debug.LogError("Voxel Object Editor Demo: the package's instanced box shader is missing or not supported on this device (it needs compute buffers in the vertex shader, shader model 4.5).");
                enabled = false;
                return;
            }
            boxMaterial = new Material(boxShader) { hideFlags = HideFlags.HideAndDontSave };

            // Optional: without the chunk shader (or where it is not supported) the smooth surface cannot be drawn.
            Shader chunkShader = AvbdShaderSet.Load()?.BlockChunks;
            if (chunkShader != null && chunkShader.isSupported)
                chunkMaterial = new Material(chunkShader) { hideFlags = HideFlags.HideAndDontSave };

            // The cube mesh comes from a primitive that is destroyed again: it keeps the demo free of mesh assets.
            meshSource = GameObject.CreatePrimitive(PrimitiveType.Cube);
            cubeMesh = meshSource.GetComponent<MeshFilter>().sharedMesh;
            meshSource.SetActive(false);

            saveFolder = Path.Combine(Application.persistentDataPath, SaveFolderName);
            SetUpCameraAndLight();
            RefreshLists();

            model = null;
            if (!string.IsNullOrEmpty(startObject))
                LoadResource(startObject);
            if (model == null)
                NewBlock();
        }

        void OnDisable()
        {
            if (rebake != null)
                rebake.cancel.Cancel();   // the thread stops at its next check; its result is dropped
            if (model != null && model.IsModified)
                Debug.LogWarning("Voxel Object Editor Demo: the object \"" + model.name + "\" has edits that were not saved.");
            EndStroke();
            ReleaseBuffers();
            if (meshSource != null) Destroy(meshSource);
            meshSource = null;
            cubeMesh = null;
            if (boxMaterial != null) Destroy(boxMaterial);
            boxMaterial = null;
            if (chunkMaterial != null) Destroy(chunkMaterial);
            chunkMaterial = null;
            if (chunkMesh != null) Destroy(chunkMesh);
            chunkMesh = null;
            if (createdLight != null) Destroy(createdLight);
            createdLight = null;
            if (cam != null)
            {
                if (createdCamera)
                    Destroy(cam.gameObject);
                else
                    cam.transform.SetPositionAndRotation(savedCameraPosition, savedCameraRotation);
            }
            cam = null;
            createdCamera = false;
            held.Clear();
            requests.Clear();
        }

        void OnApplicationFocus(bool focused)
        {
            if (!focused)
            {
                held.Clear();
                leftHeld = false;
                looking = false;
            }
        }

        void ReleaseBuffers()
        {
            if (poseBuffer != null) poseBuffer.Release();
            if (instanceBuffer != null) instanceBuffer.Release();
            poseBuffer = null;
            instanceBuffer = null;
            poses = null;
            instances = null;
            modelCount = 0;
            builtVersion = -1;
            chunkMeshVersion = -1;
            chunkIndexCount = 0;
        }

        void Update()
        {
            if (model == null)
                return;

            while (requests.Count > 0)
                requests.Dequeue()();
            if (rebake != null && rebake.task.IsCompleted)
                FinishRebake();

            if (partsVersion != model.Version)
                partsText = "";
            if (activeLabel != null && !model.HasLabel(activeLabel))
                activeLabel = null;

            MoveCamera();
            ApplyCamera();
            UpdateEditing();
            Render();
        }

        void Request(Action action) => requests.Enqueue(action);

        // ---- loading, saving ---------------------------------------------------------------------------

        void RefreshLists()
        {
            var names = new List<string>();
            foreach (TextAsset asset in Resources.LoadAll<TextAsset>(resourceFolder))
                names.Add(asset.name);
            names.Sort(StringComparer.Ordinal);
            resourceNames = names.ToArray();

            var files = new List<string>();
            try
            {
                if (Directory.Exists(saveFolder))
                    foreach (string file in Directory.GetFiles(saveFolder, "*.json"))
                        files.Add(Path.GetFileName(file));
            }
            catch (Exception e)
            {
                Debug.LogWarning("Voxel Object Editor Demo: cannot list " + saveFolder + ": " + e.Message);
            }
            files.Sort(StringComparer.Ordinal);
            savedNames = files.ToArray();
        }

        // True when it is fine to replace the object: it has no unsaved edits, or the same request was made twice in a row.
        bool ConfirmDiscard(string key)
        {
            if (model == null || !model.IsModified)
                return true;
            if (discardKey == key)
            {
                discardKey = null;
                return true;
            }
            discardKey = key;
            status = "\"" + model.name + "\" has unsaved edits: press the same button again to discard them.";
            return false;
        }

        void LoadResource(string objectName)
        {
            TextAsset asset = Resources.Load<TextAsset>(resourceFolder + "/" + objectName);
            if (asset == null)
            {
                status = "there is no object \"" + objectName + "\" in Resources/" + resourceFolder;
                return;
            }
            Adopt(asset.text, objectName, null, "\"" + objectName + "\"");
        }

        void LoadFile(string path)
        {
            string text;
            try
            {
                text = File.ReadAllText(path);
            }
            catch (Exception e)
            {
                status = "could not read " + path + ": " + e.Message;
                return;
            }
            Adopt(text, Path.GetFileNameWithoutExtension(path), path, path);
        }

        void Adopt(string json, string objectName, string fromPath, string label)
        {
            if (!VoxelObjectFile.TryParse(json, objectName, out VoxelObjectModel loaded, out string message))
            {
                status = "could not load " + label + ": " + message;
                return;
            }
            if (mergeMode && model != null)
            {
                MergeLoaded(loaded, label, message);
                return;
            }
            EndStroke();
            model = loaded;
            loadedPath = fromPath;
            pathField = fromPath ?? Path.Combine(saveFolder, objectName + ".json");
            overwriteKey = discardKey = null;
            ResetViewOfModel();
            status = "loaded " + label + ": " + model.VoxelCount + " voxels, " + model.LinkCount + " joints" + (message != null ? " (" + message + ")" : "");
        }

        // Adds the object that was loaded to the current one (one undo step) and selects its voxels, so that the Move mode can place them.
        void MergeLoaded(VoxelObjectModel other, string label, string loadNote)
        {
            EndStroke();
            int count = model.MergeIn(other, mergePlacement, mergeJoin, mergedCells, out string note);
            if (count < 0)
            {
                status = "could not merge " + label + ": " + note;
                return;
            }
            model.ApplySelection(mergedCells, SelectionOp.Replace);
            partsText = "";
            status = "merged " + label + ": " + count + " voxels added (" + model.VoxelCount + " voxels, " + model.LinkCount + " joints); they are selected: press G and drag to place them, Ctrl+Z undoes the merge"
                + (note != null ? " (" + note + ")" : "") + (loadNote != null ? " (" + loadNote + ")" : "");
        }

        // True when it is fine to load: merging replaces nothing, so it needs no confirmation.
        bool MayLoad(string key) => mergeMode || ConfirmDiscard(key);

        void NewBlock()
        {
            EndStroke();
            model = VoxelObjectModel.CreateBox("new object", 4, 4, 4, 0.25f, 6);
            loadedPath = null;
            pathField = Path.Combine(saveFolder, "new object.json");
            overwriteKey = discardKey = null;
            ResetViewOfModel();
            status = "a new block of 4 x 4 x 4 voxels";
        }

        // After another object was adopted: the grid layer, the selection and the camera.
        void ResetViewOfModel()
        {
            anchorSet = false;
            activeLabel = null;
            hingePiece = hingeCenter = null;
            hingePreviewKey = null;
            propPreviewKey = null;
            boxActive = false;
            partsText = "";
            builtVersion = -1;
            layer = model.TryGetBounds(out VoxelCell min, out _) ? min.j : 0;
            FrameObject();
        }

        void SaveRequested()
        {
            string path = pathField.Trim();
            if (path.Length == 0)
            {
                status = "the path is empty";
                return;
            }
            if (model.VoxelCount == 0)
            {
                status = "nothing to save: the object has no voxels (a voxel file needs at least one)";
                return;
            }
            // A file that exists and is not the one this object came from is not overwritten by the first click.
            if (File.Exists(path) && !SamePath(path, loadedPath) && overwriteKey != path)
            {
                overwriteKey = path;
                status = "\"" + path + "\" exists: press Save again to overwrite it.";
                return;
            }
            if (VoxelObjectFile.TrySave(path, model, out string error))
            {
                model.MarkSaved();
                loadedPath = path;
                overwriteKey = null;
                status = "saved " + model.VoxelCount + " voxels and " + model.LinkCount + " joints to " + path;
                List<string> hingeProblems = VoxelObjectFile.HingeProblems(model);
                if (hingeProblems.Count > 0)
                    status += "; NOT written: " + string.Join("; ", hingeProblems);
                RefreshLists();
            }
            else
            {
                status = "not saved: " + error;
            }
        }

        static bool SamePath(string a, string b)
        {
            if (a == null || b == null)
                return false;
            try
            {
                return string.Equals(Path.GetFullPath(a), Path.GetFullPath(b), StringComparison.Ordinal);
            }
            catch (Exception)
            {
                return false;
            }
        }

        // ---- editing -----------------------------------------------------------------------------------

        void SetTool(Tool newTool)
        {
            if (tool == newTool)
                return;
            EndStroke();
            CancelDrag();
            tool = newTool;
            anchorSet = false;
            pathStartSet = false;
        }

        void SetSelectMode(SelectMode mode)
        {
            if (selectMode == mode)
                return;
            EndStroke();
            CancelDrag();
            boxActive = false;
            pathStartSet = false;
            selectMode = mode;
        }

        void BeginStroke()
        {
            if (strokeOpen)
                return;
            strokeOpen = true;
            model.BeginGroup();
            strokeCells.Clear();
            strokeAdded = strokeRemoved = strokeLabeled = strokeUnlabeled = 0;
        }

        void EndStroke()
        {
            if (!strokeOpen)
                return;
            strokeOpen = false;
            model.EndGroup();
            strokeCells.Clear();
            var done = new List<string>();
            if (strokeAdded > 0) done.Add("added " + strokeAdded + " voxels");
            if (strokeRemoved > 0) done.Add("removed " + strokeRemoved + " voxels");
            if (strokeLabeled > 0) done.Add("gave \"" + activeLabel + "\" to " + strokeLabeled + " voxels");
            if (strokeUnlabeled > 0) done.Add("took \"" + activeLabel + "\" from " + strokeUnlabeled + " voxels");
            if (done.Count > 0)
                status = string.Join(", ", done) + " (" + model.VoxelCount + " voxels, " + model.LinkCount + " joints)";
        }

        void UpdateEditing()
        {
            hoverVoxel = hoverPlane = hoverLink = false;
            hoverText = "";
            bool usable = cam != null && !looking && !OverInterface(mouse);
            Ray ray = default;
            hoverHandle = -1;
            if (usable)
            {
                ray = cam.ScreenPointToRay(new Vector3(mouse.x, Screen.height - mouse.y, 0f));
                ComputeHover(ray);
                if (drag == Drag.None && VolumeActive)
                {
                    hoverHandle = PickHandle();
                    if (hoverHandle >= 0)
                        hoverText = hoverHandle == 6 ? "volume: drag the center to move it (Shift: up and down)" : "volume: drag to resize";
                }
            }

            bool pressed = leftPressed;
            leftPressed = false;
            if (pressed && usable)
            {
                BeginStroke();
                strokeShift = pressShift;
                strokeControl = pressControl;
                if (tool == Tool.Select)
                    BeginSelect(ray);
                else
                    ApplyTool(true, ray);
                lastProcessedMouse = mouse;
            }
            else if (leftHeld && drag != Drag.None && cam != null)
            {
                // A drag goes on over the panel and outside the window too, so it uses the mouse whether or not it is "usable".
                UpdateDrag(cam.ScreenPointToRay(new Vector3(mouse.x, Screen.height - mouse.y, 0f)));
            }
            else if (leftHeld && strokeOpen && usable && IsDragTool() && (mouse - lastProcessedMouse).sqrMagnitude >= 9f)
            {
                ApplyTool(false, ray);
                lastProcessedMouse = mouse;
            }
            if (!leftHeld)
            {
                if (boxActive)
                    FinishBox();
                if (drag != Drag.None)
                    FinishDrag();
                EndStroke();
            }

            if (VolumeActive)
                EnsureInside();
        }

        bool VolumeActive => tool == Tool.Select && selectMode == SelectMode.Volume && volumeSet;

        // The tools whose drag goes on working as the mouse moves.
        bool IsDragTool() => tool == Tool.AddVoxel || tool == Tool.RemoveVoxel || tool == Tool.PaintLabel || (tool == Tool.Select && selectMode == SelectMode.Paint);

        // What a stroke of the selection tools does: add to the selection or take from it. The switch in the panel sets it, Ctrl at the press does the opposite.
        SelectionOp StrokeSelectionOp() => selectTake != strokeControl ? SelectionOp.Remove : SelectionOp.Add;

        // The same for the preview under the mouse, with the keys as they are held now.
        bool TakingNow() => selectTake != (held.Contains(KeyCode.LeftControl) || held.Contains(KeyCode.RightControl) || held.Contains(KeyCode.LeftCommand) || held.Contains(KeyCode.RightCommand));

        // A click with the Select tool. The selection stays until it is cleared (the Clear button or Esc): a click or a drag adds to it or takes from it (the Add / Remove switch of the tool; Ctrl does the opposite).
        void BeginSelect(Ray ray)
        {
            switch (selectMode)
            {
                case SelectMode.Box:
                    boxActive = true;
                    boxStart = mouse;
                    boxClickValid = hoverVoxel;
                    boxClickCell = hoverHit;
                    break;
                case SelectMode.Volume:
                    BeginVolume(ray);
                    break;
                case SelectMode.Path:
                    ClickForPath();
                    break;
                case SelectMode.Move:
                    BeginMoveSelection(ray);
                    break;
                default:
                    ApplyTool(true, default);
                    break;
            }
        }

        // The mouse button of a rectangle went up: select the voxels whose centers are inside it, also those behind others. A rectangle smaller than a few pixels is a click.
        void FinishBox()
        {
            boxActive = false;
            SelectionOp op = StrokeSelectionOp();
            if ((mouse - boxStart).magnitude < 4f)
            {
                if (boxClickValid)
                    model.ApplySelection(new[] { boxClickCell }, op);
                return;
            }
            if (cam == null)
                return;
            float x0 = Mathf.Min(boxStart.x, mouse.x), x1 = Mathf.Max(boxStart.x, mouse.x);
            float y0 = Mathf.Min(boxStart.y, mouse.y), y1 = Mathf.Max(boxStart.y, mouse.y); // IMGUI coordinates: y down
            var inside = new List<VoxelCell>();
            foreach (VoxelCell cell in model.Voxels)
            {
                Vector3 screen = cam.WorldToScreenPoint(CellCenter(cell));
                float y = Screen.height - screen.y;
                if (screen.z > 0f && screen.x >= x0 && screen.x <= x1 && y >= y0 && y <= y1)
                    inside.Add(cell);
            }
            int changed = model.ApplySelection(inside, op);
            status = (op == SelectionOp.Remove ? "took " : "selected ") + changed + " voxels " + (op == SelectionOp.Remove ? "out of the selection" : "(" + model.SelectedCount + " selected)");
        }

        void ComputeHover(Ray ray)
        {
            Vector3 o = ray.origin, d = ray.direction;
            hoverVoxel = model.Raycast(o.x, o.y, o.z, d.x, d.y, d.z, 10000f, tool == Tool.AddVoxel ? strokeCells : null, out hoverHit, out hoverBefore, SmoothDrawn ? 1f : voxelScale);

            if (tool == Tool.AddVoxel && !hoverVoxel && Mathf.Abs(d.y) > 1e-6f)
            {
                // Empty space: the plane of the grid, at the bottom of the layer.
                float planeY = model.originY + layer * model.voxelSize;
                float t = (planeY - o.y) / d.y;
                if (t > 0f && t < 10000f)
                {
                    Vector3 p = o + d * t;
                    hoverPlaneCell = new VoxelCell(Mathf.FloorToInt((p.x - model.originX) / model.voxelSize), layer, Mathf.FloorToInt((p.z - model.originZ) / model.voxelSize));
                    hoverPlane = true;
                }
            }

            if (tool == Tool.CutJoint && model.LinkCount <= HoverLinkMax)
                hoverLink = model.PickLink(o.x, o.y, o.z, d.x, d.y, d.z, JointPickRadius(), out hoverLinkValue);

            if (hoverVoxel)
            {
                model.GetLabelsOf(hoverHit, labelScratch);
                hoverText = "voxel " + hoverHit + ", " + CountLinksOf(hoverHit) + " joints" + (labelScratch.Count > 0 ? ", labels: " + string.Join(", ", labelScratch) : "");
            }
            else if (hoverPlane)
                hoverText = "empty cell " + hoverPlaneCell;
            if (hoverLink)
                hoverText = "joint " + hoverLinkValue;
        }

        float JointPickRadius() => 0.12f * model.voxelSize;

        int CountLinksOf(VoxelCell cell) => model.LinkCountOf(cell);

        // The cell that a click adds a voxel at, and how far off the middle of it: flush with the voxel that was clicked, which may be off the grid.
        bool TryGetAddTarget(out VoxelCell target, out CellOffset offset)
        {
            offset = default;
            if (hoverVoxel)
            {
                target = hoverBefore;
                offset = model.OffsetOf(hoverHit);
                return !hoverBefore.Equals(hoverHit); // a ray that starts inside a voxel has no face to add on
            }
            target = hoverPlaneCell;
            return hoverPlane;
        }

        // The cells of the brush around a cell: a cube of brush * brush * brush cells, the cell at its middle (or just above it for an even size).
        static void BrushRange(int size, out int low, out int high)
        {
            low = -((size - 1) / 2);
            high = size / 2;
        }

        void ApplyTool(bool press, Ray ray)
        {
            switch (tool)
            {
                case Tool.AddVoxel:
                {
                    if (!TryGetAddTarget(out VoxelCell target, out CellOffset offset))
                        return;
                    BrushRange(brush, out int low, out int high);
                    for (int i = low; i <= high; i++)
                        for (int j = low; j <= high; j++)
                            for (int k = low; k <= high; k++)
                            {
                                var cell = new VoxelCell(target.i + i, target.j + j, target.k + k);
                                if (model.AddVoxel(cell, joinNewVoxels, offset))
                                {
                                    strokeCells.Add(cell);
                                    strokeAdded++;
                                    if (labelNewVoxels && model.HasLabel(activeLabel))
                                        model.AssignLabel(activeLabel, new[] { cell });
                                }
                            }
                    break;
                }
                case Tool.RemoveVoxel:
                {
                    if (!hoverVoxel)
                        return;
                    VoxelCell center = hoverHit;
                    BrushRange(brush, out int low, out int high);
                    for (int i = low; i <= high; i++)
                        for (int j = low; j <= high; j++)
                            for (int k = low; k <= high; k++)
                                if (model.RemoveVoxel(new VoxelCell(center.i + i, center.j + j, center.k + k)) >= 0)
                                    strokeRemoved++;
                    break;
                }
                case Tool.Joint:
                    if (press)
                        ClickForJoint();
                    break;
                case Tool.CutJoint:
                    if (press)
                        ClickToCutJoint(ray);
                    break;
                case Tool.Select:
                {
                    if (!hoverVoxel || (selectMode != SelectMode.Paint && selectMode != SelectMode.Part))
                        return;
                    SelectionOp op = StrokeSelectionOp();
                    if (selectMode == SelectMode.Part)
                    {
                        if (press)
                            model.SelectConnected(hoverHit, op);
                        return;
                    }
                    CollectBrush(hoverHit, brushScratch);
                    model.ApplySelection(brushScratch, op);
                    break;
                }
                case Tool.PaintLabel:
                {
                    if (!model.HasLabel(activeLabel))
                    {
                        if (press)
                            status = "label paint: pick a label or make one first (the Labels group)";
                        return;
                    }
                    if (!hoverVoxel)
                        return;
                    CollectBrush(hoverHit, brushScratch);
                    if (strokeShift || strokeControl)
                        strokeUnlabeled += Mathf.Max(0, model.UnassignLabel(activeLabel, brushScratch));
                    else
                        strokeLabeled += Mathf.Max(0, model.AssignLabel(activeLabel, brushScratch));
                    break;
                }
            }
        }

        // The voxels of the brush around a cell (the cells that have a voxel).
        void CollectBrush(VoxelCell center, List<VoxelCell> into)
        {
            into.Clear();
            BrushRange(brush, out int low, out int high);
            for (int i = low; i <= high; i++)
                for (int j = low; j <= high; j++)
                    for (int k = low; k <= high; k++)
                    {
                        var cell = new VoxelCell(center.i + i, center.j + j, center.k + k);
                        if (model.Contains(cell))
                            into.Add(cell);
                    }
        }

        // A color for a label that does not change when other labels come and go: the hue comes from a hash of the name.
        static Color LabelColor(string label)
        {
            uint hash = 2166136261u;
            foreach (char c in label)
                hash = (hash ^ c) * 16777619u;
            return Color.HSVToRGB((hash % 360u) / 360f, 0.65f, 0.92f);
        }

        // The first click picks a voxel, the second one any other voxel (a neighbor or one far away): the joint between them is added, or removed if there is one. The second voxel is then the first of the next.
        void ClickForJoint()
        {
            if (!hoverVoxel)
            {
                anchorSet = false;
                status = "joint: nothing under the mouse, the selection is cleared";
                return;
            }
            VoxelCell clicked = hoverHit;
            if (!anchorSet)
            {
                anchor = clicked;
                anchorSet = true;
                status = "joint: now click another voxel, next to " + clicked + " or far from it, to join the two, or to cut the joint they have";
                return;
            }
            if (clicked.Equals(anchor))
            {
                anchorSet = false;
                status = "joint: selection cleared";
                return;
            }
            if (model.HasLink(anchor, clicked))
            {
                model.RemoveLink(anchor, clicked);
                status = "joint removed between " + anchor + " and " + clicked;
                anchor = clicked;
                return;
            }
            switch (model.AddLink(anchor, clicked))
            {
                case LinkResult.Added:
                    status = "joint added between " + anchor + " and " + clicked + (model.AreNeighbors(anchor, clicked) ? "" : " (not neighbors: drawn in cyan)");
                    anchor = clicked;
                    break;
                default:
                    anchor = clicked;
                    break;
            }
        }

        void ClickToCutJoint(Ray ray)
        {
            VoxelLink link = hoverLinkValue;
            bool found = hoverLink;
            if (!found)
                found = model.PickLink(ray.origin.x, ray.origin.y, ray.origin.z, ray.direction.x, ray.direction.y, ray.direction.z, JointPickRadius(), out link);
            if (!found)
            {
                status = "cut joint: no joint under the mouse (show the voxels smaller, in View, to see the joints)";
                return;
            }
            model.RemoveLink(link.a, link.b);
            status = "joint removed between " + link.a + " and " + link.b;
        }


        // ---- volume: a box or a sphere that is drawn in the scene -------------------------------------------

        Vector3 CellToWorld(Vector3 cells) => new Vector3(model.originX + cells.x * model.voxelSize, model.originY + cells.y * model.voxelSize, model.originZ + cells.z * model.voxelSize);

        Vector3 VolumeMiddle() => volumeShape == VolumeShape.Box ? (volumeMin + volumeMax) * 0.5f : volumeCenter;

        // The handles: 0 to 5 are the faces of the box (or the points of the sphere on the axes): -x, +x, -y, +y, -z, +z. 6 is the center.
        Vector3 HandleCells(int handle)
        {
            Vector3 at = VolumeMiddle();
            if (handle == 6)
                return at;
            int axis = handle / 2;
            float sign = (handle & 1) == 0 ? -1f : 1f;
            float reach = volumeShape == VolumeShape.Box ? (volumeMax[axis] - volumeMin[axis]) * 0.5f : volumeRadius;
            at[axis] += sign * reach;
            return at;
        }

        int PickHandle()
        {
            int best = -1;
            float bestDistance = HandlePickPixels;
            for (int h = 6; h >= 0; h--) // the center first, so it wins a tie with a handle of a small volume
            {
                if (!ToGui(CellToWorld(HandleCells(h)), out Vector2 at))
                    continue;
                float distance = Vector2.Distance(at, mouse);
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    best = h;
                }
            }
            return best;
        }

        bool ToGui(Vector3 world, out Vector2 at)
        {
            Vector3 screen = cam.WorldToScreenPoint(world);
            at = new Vector2(screen.x, Screen.height - screen.y);
            return screen.z > 0.01f;
        }

        void CreateVolumeAt(Vector3 middle)
        {
            if (volumeShape == VolumeShape.Box)
            {
                volumeMin = middle - Vector3.one * 1.5f;
                volumeMax = middle + Vector3.one * 1.5f;
            }
            else
            {
                volumeCenter = middle;
                volumeRadius = 2f;
            }
            volumeSet = true;
            volumeStamp++;
        }

        void ShiftVolume(Vector3 delta)
        {
            volumeMin += delta;
            volumeMax += delta;
            volumeCenter += delta;
            volumeStamp++;
        }

        void SetVolumeShape(VolumeShape shape)
        {
            if (shape == volumeShape)
                return;
            if (volumeSet)
            {
                if (shape == VolumeShape.Sphere)
                {
                    volumeCenter = (volumeMin + volumeMax) * 0.5f;
                    Vector3 half = (volumeMax - volumeMin) * 0.5f;
                    volumeRadius = Mathf.Max(0.5f, Mathf.Max(half.x, Mathf.Max(half.y, half.z)));
                }
                else
                {
                    volumeMin = volumeCenter - Vector3.one * volumeRadius;
                    volumeMax = volumeCenter + Vector3.one * volumeRadius;
                }
            }
            volumeShape = shape;
            volumeStamp++;
        }

        // The middle of the object, for a volume without a click on a voxel.
        void CreateVolumeInMiddle()
        {
            Vector3 middle = new Vector3(0.5f, 0.5f, 0.5f);
            if (model.TryGetBounds(out VoxelCell min, out VoxelCell max))
                middle = new Vector3((min.i + max.i + 1) * 0.5f, (min.j + max.j + 1) * 0.5f, (min.k + max.k + 1) * 0.5f);
            if (snapVolume)
                middle = new Vector3(Mathf.Floor(middle.x) + 0.5f, Mathf.Floor(middle.y) + 0.5f, Mathf.Floor(middle.z) + 0.5f);
            CreateVolumeAt(middle);
            status = "volume made in the middle of the object: drag its handles, then Select inside";
        }

        void EnsureInside()
        {
            if (insideStamp == volumeStamp && insideVersion == model.Version)
                return;
            if (volumeShape == VolumeShape.Box)
                model.CollectInBox(volumeMin.x, volumeMin.y, volumeMin.z, volumeMax.x, volumeMax.y, volumeMax.z, volumeInside);
            else
                model.CollectInSphere(volumeCenter.x, volumeCenter.y, volumeCenter.z, volumeRadius, volumeInside);
            insideStamp = volumeStamp;
            insideVersion = model.Version;
        }

        void SelectInsideVolume(SelectionOp op)
        {
            if (!volumeSet)
            {
                status = "volume: make one first (click a voxel in Volume mode)";
                return;
            }
            EnsureInside();
            int changed = model.ApplySelection(volumeInside, op);
            status = (op == SelectionOp.Remove ? "took " + changed + " voxels out of the selection" : "selected " + changed + " voxels of the " + volumeInside.Count + " inside the volume") + " (" + model.SelectedCount + " selected)";
        }

        // A press with the Volume mode: on a handle it starts a drag; on a voxel it makes the volume there, or moves the one there to it.
        void BeginVolume(Ray ray)
        {
            if (volumeSet && hoverHandle >= 0)
            {
                StartVolumeDrag(ray, hoverHandle);
                return;
            }
            if (!hoverVoxel)
            {
                status = volumeSet ? "volume: drag a handle, or click a voxel to put the volume there" : "volume: click a voxel to make a " + (volumeShape == VolumeShape.Box ? "box" : "sphere") + " around it";
                return;
            }
            CellOffset off = model.OffsetOf(hoverHit);
            var voxelCenter = new Vector3(hoverHit.i + 0.5f + off.i, hoverHit.j + 0.5f + off.j, hoverHit.k + 0.5f + off.k);
            if (!volumeSet)
                CreateVolumeAt(voxelCenter);
            else
                ShiftVolume(voxelCenter - VolumeMiddle());
        }

        void StartVolumeDrag(Ray ray, int handle)
        {
            dragHandle = handle;
            dragMin = volumeMin;
            dragMax = volumeMax;
            dragCenter = volumeCenter;
            dragRadius = volumeRadius;
            dragAnchor = CellToWorld(HandleCells(handle));
            if (handle == 6)
            {
                dragVertical = pressShift;
                if (!DragPoint(ray, dragAnchor, dragVertical, out dragGrab))
                {
                    status = "volume: look down on the ground a little more to drag it along the ground, or hold Shift to drag it up and down";
                    return;
                }
                drag = Drag.VolumeCenter;
                return;
            }
            int axis = handle / 2;
            Vector3 direction = Vector3.zero;
            direction[axis] = (handle & 1) == 0 ? -1f : 1f; // outwards
            dragAxis = direction;
            if (!ClosestOnLine(ray, dragAnchor, dragAxis, out dragS0))
                return;
            drag = Drag.VolumeHandle;
        }

        // ---- moving the selected voxels with the mouse -----------------------------------------------------

        void BeginMoveSelection(Ray ray)
        {
            if (model.SelectedCount == 0)
            {
                status = "move: there is no selection (select voxels first, for example with the Volume mode)";
                return;
            }
            if (!hoverVoxel || !model.IsSelected(hoverHit))
            {
                status = "move: press on a selected voxel (shown in cyan) and drag";
                return;
            }
            dragVertical = pressShift;
            dragAnchor = CellCenter(hoverHit);
            if (!DragPoint(ray, dragAnchor, dragVertical, out dragGrab))
            {
                status = "move: look down on the ground a little more to drag along the ground, or hold Shift to drag up and down";
                return;
            }
            drag = Drag.MoveSelection;
            moveDelta = Vector3.zero;
            moveBlocked = false;

            // The ghosts: the selected voxels that have an unselected neighbor (the skin of the selection), as many as can be drawn.
            ghostCells.Clear();
            VoxelCell[] faces = VoxelObjectModel.AllOffsets(6);
            int skin = 0;
            foreach (VoxelCell cell in model.Selection)
                if (IsSkin(cell, faces))
                    skin++;
            int stride = Mathf.Max(1, (skin + PreviewMax - 1) / PreviewMax);
            int n = 0;
            foreach (VoxelCell cell in model.Selection)
                if (IsSkin(cell, faces) && n++ % stride == 0)
                    ghostCells.Add(cell);
        }

        bool IsSkin(VoxelCell cell, VoxelCell[] faces)
        {
            foreach (VoxelCell offset in faces)
                if (!model.IsSelected(cell + offset))
                    return true;
            return false;
        }

        // ---- the drag ---------------------------------------------------------------------------------------

        void CancelDrag()
        {
            drag = Drag.None;
            moveDelta = Vector3.zero;
            moveBlocked = false;
            ghostCells.Clear();
        }

        // The point where the mouse ray meets the plane of the ground through the anchor, or with vertical the point of the vertical line through the anchor that is closest to the ray.
        static bool DragPoint(Ray ray, Vector3 anchor, bool vertical, out Vector3 point)
        {
            point = anchor;
            if (vertical)
            {
                if (!ClosestOnLine(ray, anchor, Vector3.up, out float along))
                    return false;
                point = anchor + Vector3.up * along;
                return true;
            }
            Vector3 d = ray.direction;
            if (Mathf.Abs(d.y) < 0.05f)
                return false; // the ray is nearly parallel to the ground: the point would jump far away
            float t = (anchor.y - ray.origin.y) / d.y;
            if (t <= 0f)
                return false;
            point = ray.origin + d * t;
            return true;
        }

        // The parameter s of the point origin + s * direction (direction is a unit vector) of the line that is closest to the ray. False when the two are nearly parallel.
        static bool ClosestOnLine(Ray ray, Vector3 origin, Vector3 direction, out float s)
        {
            Vector3 v = ray.direction.normalized;
            Vector3 w0 = origin - ray.origin;
            float b = Vector3.Dot(direction, v), d = Vector3.Dot(direction, w0), e = Vector3.Dot(v, w0);
            float denominator = 1f - b * b;
            s = 0f;
            if (denominator < 1e-3f)
                return false;
            s = (b * e - d) / denominator;
            return true;
        }

        void UpdateDrag(Ray ray)
        {
            float size = model.voxelSize;
            switch (drag)
            {
                case Drag.MoveSelection:
                case Drag.VolumeCenter:
                {
                    if (!DragPoint(ray, dragAnchor, dragVertical, out Vector3 point))
                        return;
                    Vector3 delta = (point - dragGrab) / size;
                    if (drag == Drag.MoveSelection)
                    {
                        // With Snap to grid by whole cells, else by the small steps that the model keeps positions in.
                        Vector3 move = moveSnap ? new Vector3(Mathf.Round(delta.x), Mathf.Round(delta.y), Mathf.Round(delta.z))
                            : new Vector3((float)CellOffset.Quantize(delta.x), (float)CellOffset.Quantize(delta.y), (float)CellOffset.Quantize(delta.z));
                        if (move != moveDelta)
                        {
                            moveDelta = move;
                            moveBlocked = !model.CanMove(model.Selection, move.x, move.y, move.z);
                        }
                    }
                    else
                    {
                        if (snapVolume)
                            delta = new Vector3(Mathf.Round(delta.x), Mathf.Round(delta.y), Mathf.Round(delta.z));
                        volumeMin = dragMin;
                        volumeMax = dragMax;
                        volumeCenter = dragCenter;
                        ShiftVolume(delta);
                    }
                    break;
                }
                case Drag.VolumeHandle:
                {
                    if (!ClosestOnLine(ray, dragAnchor, dragAxis, out float s))
                        return;
                    float outward = (s - dragS0) / size; // in cells, positive away from the middle
                    int axis = dragHandle / 2;
                    bool upper = (dragHandle & 1) == 1;
                    if (volumeShape == VolumeShape.Box)
                    {
                        float minExtent = snapVolume ? 1f : 0.25f;
                        Vector3 mn = dragMin, mx = dragMax;
                        float face = (upper ? dragMax[axis] : dragMin[axis]) + (upper ? outward : -outward);
                        if (snapVolume)
                            face = Mathf.Round(face);
                        if (upper)
                            mx[axis] = Mathf.Max(face, mn[axis] + minExtent);
                        else
                            mn[axis] = Mathf.Min(face, mx[axis] - minExtent);
                        volumeMin = mn;
                        volumeMax = mx;
                    }
                    else
                    {
                        float radius = dragRadius + outward;
                        if (snapVolume)
                            radius = Mathf.Round(radius * 2f) * 0.5f;
                        volumeRadius = Mathf.Max(0.5f, radius);
                    }
                    volumeStamp++;
                    break;
                }
            }
        }

        void FinishDrag()
        {
            Drag was = drag;
            drag = Drag.None;
            if (was != Drag.MoveSelection)
                return;
            Vector3 move = moveDelta;
            bool blocked = moveBlocked;
            ghostCells.Clear();
            moveDelta = Vector3.zero;
            moveBlocked = false;
            if (move == Vector3.zero)
                return;
            if (blocked)
            {
                status = "move cancelled: a voxel that stays is in the way at " + MoveText(move);
                return;
            }
            int moved = model.MoveSelection(move.x, move.y, move.z, moveKeepJoints, moveJoinAtTarget);
            if (moved > 0)
            {
                if (volumeFollows && volumeSet)
                    ShiftVolume(move);
                status = "moved " + moved + " voxels by " + MoveText(move) + " cells (" + model.LinkCount + " joints; Ctrl+Z undoes it)";
            }
        }

        // A move in cells as "(1, 0, -0.5)"; adding 0 turns a -0 into 0.
        static string MoveText(Vector3 move) =>
            "(" + (move.x + 0f).ToString("0.###", CultureInfo.InvariantCulture) + ", " + (move.y + 0f).ToString("0.###", CultureInfo.InvariantCulture) + ", " + (move.z + 0f).ToString("0.###", CultureInfo.InvariantCulture) + ")";

        // ---- path: a chain of joints between two voxels ------------------------------------------------------

        static string RouteName(PathRoute route) => route == PathRoute.Shortest ? "shortest" : "most protected";

        string DescribePath(PathInfo info) =>
            info.voxels + " voxels, " + info.hops + " joints, " + (info.length * model.voxelSize).ToString("0.##") + " m long, depth min " + info.minDepth + " mean " + info.meanDepth.ToString("0.0");

        // The first click picks the start, the second the end: the voxels of the route between them are selected (added to the selection, or taken out of it with the Remove switch; Ctrl does the opposite).
        void ClickForPath()
        {
            if (!hoverVoxel)
            {
                pathStartSet = false;
                status = "path: click a voxel";
                return;
            }
            if (!pathStartSet)
            {
                pathStart = hoverHit;
                pathStartSet = true;
                pathCells.Clear();
                status = "path: now click the voxel at the other end (" + RouteName(pathRoute) + " route)";
                return;
            }
            VoxelCell end = hoverHit;
            pathStartSet = false;
            if (!model.FindPath(pathStart, end, pathRoute, pathCells, out PathInfo info))
            {
                pathCells.Clear();
                status = "path: no chain of joints joins " + pathStart + " and " + end + " (they are in different parts)";
                return;
            }
            pathVersion = model.Version;
            bool takeRoute = StrokeSelectionOp() == SelectionOp.Remove;
            int changed = model.ApplySelection(pathCells, takeRoute ? SelectionOp.Remove : SelectionOp.Add);
            status = RouteName(pathRoute) + " route: " + DescribePath(info) + (takeRoute ? "; took " : "; selected ") + changed + " voxels " + (takeRoute ? "out of the selection" : "(" + model.SelectedCount + " selected)");
        }

        // The route from the start to the voxel under the mouse, found again only when the voxel, the route or the object changes. Not for a big object: a search can take long.
        void UpdatePathPreview()
        {
            previewValid = false;
            if (!pathStartSet || !hoverVoxel || model.VoxelCount > PathPreviewMaxVoxels)
                return;
            if (previewVersion == model.Version && previewRoute == pathRoute && previewFrom.Equals(pathStart) && previewTo.Equals(hoverHit))
            {
                previewValid = previewCells.Count > 0;
                return;
            }
            previewVersion = model.Version;
            previewRoute = pathRoute;
            previewFrom = pathStart;
            previewTo = hoverHit;
            previewValid = model.FindPath(pathStart, hoverHit, pathRoute, previewCells, out _);
        }

        void AddPathOverlay(List<VoxelCell> cells, Color color)
        {
            float size = model.voxelSize;
            float thickness = size * JointThickness * 2.4f;
            for (int n = 1; n < cells.Count; n++)
            {
                Vector3 a = CellCenter(cells[n - 1]), b = CellCenter(cells[n]);
                Vector3 delta = b - a;
                AddOverlay((a + b) * 0.5f, Quaternion.FromToRotation(Vector3.right, delta), new Vector3(delta.magnitude, thickness, thickness), color);
            }
            Vector3 enlarged = Vector3.one * (size * voxelScale * 1.08f);
            foreach (VoxelCell cell in cells)
                AddOverlay(CellCenter(cell), Quaternion.identity, enlarged, color);
        }

        // ---- the volume and its handles, drawn with IMGUI so that they show through the voxels ---------------------

        static void DrawGuiLine(Vector2 a, Vector2 b, float width, Color color)
        {
            Vector2 d = b - a;
            float length = d.magnitude;
            if (length < 0.5f)
                return;
            Matrix4x4 saved = GUI.matrix;
            Color old = GUI.color;
            GUI.color = color;
            GUIUtility.RotateAroundPivot(Mathf.Atan2(d.y, d.x) * Mathf.Rad2Deg, a);
            GUI.DrawTexture(new Rect(a.x, a.y - width * 0.5f, length, width), Texture2D.whiteTexture);
            GUI.matrix = saved;
            GUI.color = old;
        }

        // A line between two points of the world; the part behind the camera is cut off.
        void DrawWorldLine(Vector3 a, Vector3 b, Color color, float width)
        {
            Transform t = cam.transform;
            const float near = 0.05f;
            float za = t.InverseTransformPoint(a).z, zb = t.InverseTransformPoint(b).z;
            if (za < near && zb < near)
                return;
            if (za < near)
                a = Vector3.Lerp(a, b, (near - za) / (zb - za));
            else if (zb < near)
                b = Vector3.Lerp(b, a, (near - zb) / (za - zb));
            if (ToGui(a, out Vector2 pa) && ToGui(b, out Vector2 pb))
                DrawGuiLine(pa, pb, width, color);
        }

        void DrawVolumeGizmo()
        {
            Color line = new Color(VolumeColor.r, VolumeColor.g, VolumeColor.b, 0.95f);
            if (volumeShape == VolumeShape.Box)
            {
                Vector3[] corner = new Vector3[8];
                for (int n = 0; n < 8; n++)
                    corner[n] = CellToWorld(new Vector3((n & 1) == 0 ? volumeMin.x : volumeMax.x, (n & 2) == 0 ? volumeMin.y : volumeMax.y, (n & 4) == 0 ? volumeMin.z : volumeMax.z));
                for (int n = 0; n < 8; n++)
                    for (int bit = 1; bit <= 4; bit <<= 1)
                        if ((n & bit) == 0)
                            DrawWorldLine(corner[n], corner[n | bit], line, 2f);
            }
            else
            {
                const int segments = 48;
                Vector3 middle = CellToWorld(volumeCenter);
                float radius = volumeRadius * model.voxelSize;
                for (int ring = 0; ring < 3; ring++)
                {
                    Vector3 previous = default;
                    for (int n = 0; n <= segments; n++)
                    {
                        float angle = n * (Mathf.PI * 2f / segments);
                        float c = Mathf.Cos(angle) * radius, sn = Mathf.Sin(angle) * radius;
                        Vector3 point = middle + (ring == 0 ? new Vector3(c, sn, 0f) : ring == 1 ? new Vector3(0f, c, sn) : new Vector3(c, 0f, sn));
                        if (n > 0)
                            DrawWorldLine(previous, point, line, 2f);
                        previous = point;
                    }
                }
            }

            for (int h = 0; h <= 6; h++)
            {
                if (!ToGui(CellToWorld(HandleCells(h)), out Vector2 at))
                    continue;
                bool active = h == hoverHandle || (drag != Drag.None && drag != Drag.MoveSelection && h == dragHandle);
                float half = h == 6 ? 7f : 5f;
                Color old = GUI.color;
                GUI.color = Color.black;
                GUI.DrawTexture(new Rect(at.x - half - 1f, at.y - half - 1f, 2f * half + 2f, 2f * half + 2f), Texture2D.whiteTexture);
                GUI.color = active ? HoverColor : h == 6 ? AnchorColor : VolumeColor;
                GUI.DrawTexture(new Rect(at.x - half, at.y - half, 2f * half, 2f * half), Texture2D.whiteTexture);
                GUI.color = old;
            }
        }

        // ---- camera speed ------------------------------------------------------------------------------------

        void ChangeSpeed(float factor)
        {
            moveSpeed = Mathf.Clamp(moveSpeed * factor, MinMoveSpeed, MaxMoveSpeed);
            speedChosen = true;
            status = "camera speed " + moveSpeed.ToString("0.##") + " m/s";
        }

        // ---- camera and light --------------------------------------------------------------------------

        void SetUpCameraAndLight()
        {
            cam = Camera.main;
            if (cam == null)
                cam = FindFirstObjectByType<Camera>();
            if (cam == null)
            {
                var go = new GameObject("Voxel Editor Camera");
                go.tag = "MainCamera";
                cam = go.AddComponent<Camera>();
                cam.nearClipPlane = 0.05f;
                cam.farClipPlane = 1000f;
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
                createdLight = new GameObject("Voxel Editor Light");
                Light light = createdLight.AddComponent<Light>();
                light.type = LightType.Directional;
                light.shadows = LightShadows.Soft;
                light.transform.rotation = Quaternion.Euler(50f, -30f, 0f);
            }
        }

        // In front of the object, far enough back to see all of it, looking at its middle from the front, a little from above and the side.
        // Draws the voxels that have a chunk with it, or as boxes (the F key and the toggle of the View group).
        void ToggleSmoothSurface()
        {
            if (chunkMaterial == null)
            {
                status = "the smooth surface is not available (the package's block chunk shader is missing or not supported on this device)";
                return;
            }
            smoothSurface = !smoothSurface;
            status = smoothSurface ? "smooth surface on" : "smooth surface off";
        }

        void FrameObject()
        {
            Vector3 center = Vector3.zero;
            float radius = model.voxelSize * 4f;
            if (model.TryGetBounds(out VoxelCell min, out VoxelCell max))
            {
                Vector3 low = CellCorner(min.i, min.j, min.k);
                Vector3 high = CellCorner(max.i + 1, max.j + 1, max.k + 1);
                center = (low + high) * 0.5f;
                radius = Mathf.Max((high - low).magnitude * 0.5f, model.voxelSize * 2f);
            }
            yaw = 30f;
            pitch = 25f;
            camPosition = center - Quaternion.Euler(pitch, yaw, 0f) * Vector3.forward * (radius * 2.4f);
            if (!speedChosen)
                moveSpeed = Mathf.Clamp(radius * 1.5f, 1f, MaxMoveSpeed);
            ApplyCamera();
        }

        Vector3 CellCorner(int i, int j, int k) => new Vector3(model.originX + i * model.voxelSize, model.originY + j * model.voxelSize, model.originZ + k * model.voxelSize);

        // Where the voxel of a cell is (the middle of the cell, or off it for a voxel that was moved off the grid).
        Vector3 CellCenter(VoxelCell cell) => PlaceCenter(cell, model.OffsetOf(cell));

        Vector3 PlaceCenter(VoxelCell cell, CellOffset offset) => new Vector3(
            model.originX + (cell.i + 0.5f + offset.i) * model.voxelSize,
            model.originY + (cell.j + 0.5f + offset.j) * model.voxelSize,
            model.originZ + (cell.k + 0.5f + offset.k) * model.voxelSize);

        void MoveCamera()
        {
            if (cam == null || typingInText)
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

        void ApplyCamera()
        {
            if (cam != null)
                cam.transform.SetPositionAndRotation(camPosition, Quaternion.Euler(pitch, yaw, 0f));
        }

        // ---- drawing -----------------------------------------------------------------------------------

        // The shader outputs the color as it is, so a project in the linear color space needs the linear value.
        static Vector4 ShaderColor(Color color)
        {
            if (QualitySettings.activeColorSpace == ColorSpace.Linear)
                color = color.linear;
            return new Vector4(color.r, color.g, color.b, 1f);
        }

        void Put(int n, Vector3 position, Quaternion rotation, Vector3 size, Color color)
        {
            var p = new Vector4(position.x, position.y, position.z, 0f);
            var q = new Vector4(rotation.x, rotation.y, rotation.z, rotation.w);
            poses[n] = new BoxPose { position = p, rotation = q, startPosition = p, startRotation = q };
            instances[n] = new BoxInstance { slot = (uint)n, sizeX = size.x, sizeY = size.y, sizeZ = size.z, color = ShaderColor(color) };
        }

        void EnsureCapacity(int needed)
        {
            if (poses != null && poses.Length >= needed && poseBuffer != null)
                return;
            ReleaseBuffers();
            int capacity = needed + needed / 4 + 16;
            poses = new BoxPose[capacity];
            instances = new BoxInstance[capacity];
            poseBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, UnsafeUtility.SizeOf<BoxPose>());
            instanceBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, UnsafeUtility.SizeOf<BoxInstance>());
            boxMaterial.SetBuffer("_Poses", poseBuffer);
            boxMaterial.SetBuffer("_Instances", instanceBuffer);
            if (chunkMaterial != null)
            {
                // The same buffers: the record of a voxel (its slot and color) is also the record of its chunk, and the pose is the voxel's.
                chunkMaterial.SetBuffer("_Poses", poseBuffer);
                chunkMaterial.SetBuffer("_Instances", instanceBuffer);
            }
        }

        // Writes a box for every voxel and, if they are shown, for every joint. Runs when the object or the way it is shown changed.
        void RebuildModelSection()
        {
            int linkCount = 0;
            jointsHidden = false;
            if (showJoints)
            {
                if (model.LinkCount <= MaxDrawnLinks)
                    linkCount = model.LinkCount;
                else
                    jointsHidden = true;
            }
            EnsureCapacity(model.VoxelCount + linkCount + OverlayMax);

            float size = model.voxelSize;
            Vector3 voxelBox = Vector3.one * (size * voxelScale);
            // Voxels with a label take the color of their first label; the selection is drawn over it.
            Dictionary<VoxelCell, Color> labeled = null;
            if (showLabels && model.LabelNames.Count > 0)
            {
                labeled = new Dictionary<VoxelCell, Color>();
                for (int l = model.LabelNames.Count - 1; l >= 0; l--)
                {
                    Color labelColor = LabelColor(model.LabelNames[l]);
                    foreach (VoxelCell cell in model.LabelVoxels(model.LabelNames[l]))
                        labeled[cell] = labelColor;
                }
            }

            bool smooth = SmoothDrawn;
            chunkSlots.Clear();
            chunkCells.Clear();
            int n = 0;
            foreach (VoxelCell cell in model.Voxels)
            {
                Color color = ((cell.i + cell.j + cell.k) & 1) == 0 ? VoxelColorA : VoxelColorB;
                if (labeled != null && labeled.TryGetValue(cell, out Color labelColor))
                    color = labelColor;
                if (model.IsSelected(cell))
                    color = SelectedColor;
                // A voxel with a chunk is drawn as the chunk: its box has no size (as in the demos), and the chunk takes the same record.
                bool asChunk = smooth && model.ChunkOf(cell) != null;
                if (asChunk)
                {
                    chunkSlots.Add(n);
                    chunkCells.Add(cell);
                }
                Put(n++, CellCenter(cell), Quaternion.identity, asChunk ? Vector3.zero : voxelBox, color);
            }

            if (linkCount > 0)
            {
                float thickness = size * JointThickness;
                HashSet<VoxelLink> hingeLinks = model.HingeCount > 0 ? model.HingeLinks() : null; // the joints of the hinges are drawn in their own color
                model.CountPropertySets(out _, out int jointSetCount);
                HashSet<VoxelLink> propertyLinks = jointSetCount > 0 ? model.LinksWithProperties() : null; // and the joints that a property set changes
                foreach (VoxelLink link in model.Links)
                {
                    Vector3 a = CellCenter(link.a), b = CellCenter(link.b);
                    Vector3 delta = b - a;
                    Put(n++, (a + b) * 0.5f, Quaternion.FromToRotation(Vector3.right, delta), new Vector3(delta.magnitude, thickness, thickness),
                        hingeLinks != null && hingeLinks.Contains(link) ? HingeJointColor : propertyLinks != null && propertyLinks.Contains(link) ? PropertyJointColor
                        : model.AreNeighbors(link.a, link.b) ? JointColor : LongJointColor);
                }
            }

            modelCount = n;
            if (n > 0)
            {
                poseBuffer.SetData(poses, 0, 0, n);
                instanceBuffer.SetData(instances, 0, 0, n);
            }
            // The mesh of the chunks holds the number of each voxel's record, which changes with the voxels: it is made again when they change (a selection or a color changes only the records).
            if (!smooth)
            {
                chunkMeshVersion = -1;
                chunkIndexCount = 0;
            }
            else if (chunkMeshVersion != model.Version)
            {
                BuildChunkMesh();
            }
            builtSmooth = smooth;
            builtVersion = model.Version;
            builtSelectionVersion = model.SelectionVersion;
            builtShowLabels = showLabels;
            builtScale = voxelScale;
            builtJoints = showJoints;
            forceRebuild = false;
        }

        // True when the voxels that have a chunk are drawn with it.
        bool SmoothDrawn => smoothSurface && chunkMaterial != null;

        // The mesh of the chunks of the voxels in chunkCells; the vertices of a voxel's chunk carry the number of its record (chunkSlots).
        void BuildChunkMesh()
        {
            chunkVertices.Clear();
            chunkIndices.Clear();
            for (int i = 0; i < chunkCells.Count; i++)
            {
                VoxelChunk chunk = model.ChunkOf(chunkCells[i]);
                if (chunk == null)
                    continue;
                uint block = (uint)chunkSlots[i];
                int first = chunkVertices.Count;
                for (int v = 0; v < chunk.VertexCount; v++)
                    chunkVertices.Add(new ChunkVertex
                    {
                        position = new Vector3(chunk.positions[3 * v], chunk.positions[3 * v + 1], chunk.positions[3 * v + 2]),
                        normal = new Vector3(chunk.normals[3 * v], chunk.normals[3 * v + 1], chunk.normals[3 * v + 2]),
                        block = block,
                    });
                foreach (int corner in chunk.triangles)
                    chunkIndices.Add(first + corner);
            }
            chunkMeshVersion = model.Version;
            chunkIndexCount = chunkIndices.Count;
            if (chunkIndexCount == 0)
                return;

            if (chunkMesh == null)
                chunkMesh = new Mesh { name = "Voxel Object Editor chunks", indexFormat = UnityEngine.Rendering.IndexFormat.UInt32, hideFlags = HideFlags.HideAndDontSave };
            chunkMesh.Clear();
            chunkMesh.SetVertexBufferParams(chunkVertices.Count,
                new UnityEngine.Rendering.VertexAttributeDescriptor(UnityEngine.Rendering.VertexAttribute.Position, UnityEngine.Rendering.VertexAttributeFormat.Float32, 3),
                new UnityEngine.Rendering.VertexAttributeDescriptor(UnityEngine.Rendering.VertexAttribute.Normal, UnityEngine.Rendering.VertexAttributeFormat.Float32, 3),
                new UnityEngine.Rendering.VertexAttributeDescriptor(UnityEngine.Rendering.VertexAttribute.TexCoord0, UnityEngine.Rendering.VertexAttributeFormat.UInt32, 1));
            chunkMesh.SetVertexBufferData(chunkVertices, 0, 0, chunkVertices.Count, 0, UnityEngine.Rendering.MeshUpdateFlags.DontRecalculateBounds);
            chunkMesh.SetIndexBufferParams(chunkIndices.Count, UnityEngine.Rendering.IndexFormat.UInt32);
            chunkMesh.SetIndexBufferData(chunkIndices, 0, 0, chunkIndices.Count, UnityEngine.Rendering.MeshUpdateFlags.DontRecalculateBounds);
            chunkMesh.SetSubMesh(0, new UnityEngine.Rendering.SubMeshDescriptor(0, chunkIndices.Count), UnityEngine.Rendering.MeshUpdateFlags.DontRecalculateBounds);
            chunkMesh.bounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f)); // placed by the vertex shader
        }

        void AddOverlay(Vector3 position, Quaternion rotation, Vector3 size, Color color)
        {
            if (overlayCount >= OverlayMax)
                return;
            Put(modelCount + overlayCount, position, rotation, size, color);
            overlayCount++;
        }

        // The grid of the layer, the cells a click would add, the voxel a click would remove, the selected voxel of a joint.
        void BuildOverlay()
        {
            float size = model.voxelSize;
            Vector3 drawn = Vector3.one * (size * voxelScale);
            Vector3 enlarged = drawn * 1.08f;

            if (MirrorPreviewActive)
                AddMirrorOverlay(enlarged);

            if (tool == Tool.AddVoxel)
            {
                if (showGrid)
                {
                    VoxelCell min = default, max = default;
                    model.TryGetBounds(out min, out max);
                    int pad = 3;
                    int i0 = min.i - pad, i1 = max.i + 1 + pad, k0 = min.k - pad, k1 = max.k + 1 + pad; // the numbers of the lines
                    if (i1 - i0 > 80) { int mid = (i0 + i1) / 2; i0 = mid - 40; i1 = mid + 40; }
                    if (k1 - k0 > 80) { int mid = (k0 + k1) / 2; k0 = mid - 40; k1 = mid + 40; }
                    float y = model.originY + layer * size;
                    float x0 = model.originX + i0 * size, x1 = model.originX + i1 * size, z0 = model.originZ + k0 * size, z1 = model.originZ + k1 * size;
                    float thick = size * 0.02f;
                    for (int i = i0; i <= i1; i++)
                        AddOverlay(new Vector3(model.originX + i * size, y, (z0 + z1) * 0.5f), Quaternion.identity, new Vector3(thick, thick, z1 - z0), GridColor);
                    for (int k = k0; k <= k1; k++)
                        AddOverlay(new Vector3((x0 + x1) * 0.5f, y, model.originZ + k * size), Quaternion.identity, new Vector3(x1 - x0, thick, thick), GridColor);
                }

                if (TryGetAddTarget(out VoxelCell target, out CellOffset offset))
                {
                    BrushRange(brush, out int low, out int high);
                    for (int i = low; i <= high; i++)
                        for (int j = low; j <= high; j++)
                            for (int k = low; k <= high; k++)
                            {
                                var cell = new VoxelCell(target.i + i, target.j + j, target.k + k);
                                if (!model.Overlaps(cell, offset))
                                    AddOverlay(PlaceCenter(cell, offset), Quaternion.identity, enlarged, GhostColor);
                            }
                }
            }
            else if (tool == Tool.RemoveVoxel)
            {
                if (hoverVoxel)
                {
                    BrushRange(brush, out int low, out int high);
                    for (int i = low; i <= high; i++)
                        for (int j = low; j <= high; j++)
                            for (int k = low; k <= high; k++)
                            {
                                var cell = new VoxelCell(hoverHit.i + i, hoverHit.j + j, hoverHit.k + k);
                                if (model.Contains(cell))
                                    AddOverlay(CellCenter(cell), Quaternion.identity, enlarged, RemoveColor);
                            }
                }
            }
            else if (tool == Tool.Joint)
            {
                if (hoverVoxel && (!anchorSet || !hoverHit.Equals(anchor)))
                    AddOverlay(CellCenter(hoverHit), Quaternion.identity, enlarged, HoverColor);
                if (anchorSet && model.Contains(anchor))
                    AddOverlay(CellCenter(anchor), Quaternion.identity, enlarged, AnchorColor);
            }
            else if (tool == Tool.Select)
            {
                if (hoverVoxel && selectMode == SelectMode.Paint)
                {
                    CollectBrush(hoverHit, brushScratch);
                    Color brushColor = TakingNow() ? RemoveColor : HoverColor;
                    foreach (VoxelCell cell in brushScratch)
                        AddOverlay(CellCenter(cell), Quaternion.identity, enlarged, brushColor);
                }
                else if (hoverVoxel && selectMode == SelectMode.Part)
                {
                    AddOverlay(CellCenter(hoverHit), Quaternion.identity, enlarged, TakingNow() ? RemoveColor : HoverColor);
                }
                else if (selectMode == SelectMode.Volume && volumeSet)
                {
                    // The voxels that Select inside would select.
                    int shown = Mathf.Min(volumeInside.Count, PreviewMax);
                    Color insideColor = selectTake ? RemoveColor : HoverColor;
                    for (int n = 0; n < shown; n++)
                        AddOverlay(CellCenter(volumeInside[n]), Quaternion.identity, enlarged, insideColor);
                }
                else if (selectMode == SelectMode.Path)
                {
                    if (pathVersion == model.Version && pathCells.Count > 0)
                        AddPathOverlay(pathCells, PathColor);
                    UpdatePathPreview();
                    if (previewValid)
                        AddPathOverlay(previewCells, HoverColor);
                    if (hoverVoxel)
                        AddOverlay(CellCenter(hoverHit), Quaternion.identity, enlarged, HoverColor);
                    if (pathStartSet && model.Contains(pathStart))
                        AddOverlay(CellCenter(pathStart), Quaternion.identity, enlarged, AnchorColor);
                }
                else if (selectMode == SelectMode.Move)
                {
                    if (drag == Drag.MoveSelection)
                    {
                        Color ghost = moveBlocked ? RemoveColor : GhostColor;
                        foreach (VoxelCell cell in ghostCells)
                            AddOverlay(CellCenter(cell) + moveDelta * size, Quaternion.identity, enlarged, ghost);
                    }
                    else if (hoverVoxel && model.IsSelected(hoverHit))
                    {
                        AddOverlay(CellCenter(hoverHit), Quaternion.identity, enlarged, HoverColor);
                    }
                }
            }
            else if (tool == Tool.PaintLabel)
            {
                if (hoverVoxel)
                {
                    bool taking = held.Contains(KeyCode.LeftShift) || held.Contains(KeyCode.RightShift);
                    Color previewColor = taking || !model.HasLabel(activeLabel) ? RemoveColor : LabelColor(activeLabel);
                    CollectBrush(hoverHit, brushScratch);
                    foreach (VoxelCell cell in brushScratch)
                        AddOverlay(CellCenter(cell), Quaternion.identity, enlarged, previewColor);
                }
            }
            else if (tool == Tool.CutJoint && hoverLink)
            {
                Vector3 a = CellCenter(hoverLinkValue.a), b = CellCenter(hoverLinkValue.b);
                Vector3 delta = b - a;
                float thickness = size * JointThickness * 2.2f;
                AddOverlay((a + b) * 0.5f, Quaternion.FromToRotation(Vector3.right, delta), new Vector3(delta.magnitude, thickness, thickness), RemoveColor);
            }
        }

        void Render()
        {
            if (boxMaterial == null || cubeMesh == null)
                return;

            if (poseBuffer == null || forceRebuild || model.Version != builtVersion || model.SelectionVersion != builtSelectionVersion || builtShowLabels != showLabels || !Mathf.Approximately(builtScale, voxelScale) || builtJoints != showJoints || builtSmooth != SmoothDrawn)
                RebuildModelSection();

            overlayCount = 0;
            if (poseBuffer != null)
                BuildOverlay();
            if (overlayCount > 0)
            {
                poseBuffer.SetData(poses, modelCount, modelCount, overlayCount);
                instanceBuffer.SetData(instances, modelCount, modelCount, overlayCount);
            }

            int total = modelCount + overlayCount;
            if (total == 0)
                return;

            // The light is the scene's sun if there is one (the direction towards it), else a fixed direction.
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
                // The boxes are placed by the vertex shader, so the CPU does not know where they are: a bounds that contains everything keeps them from being culled.
                worldBounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f)),
                shadowCastingMode = shadows ? UnityEngine.Rendering.ShadowCastingMode.On : UnityEngine.Rendering.ShadowCastingMode.Off,
                receiveShadows = shadows,
                layer = gameObject.layer,
            };
            Graphics.RenderMeshPrimitives(renderParams, cubeMesh, 0, total);

            if (SmoothDrawn && chunkMesh != null && chunkIndexCount > 0)
            {
                chunkMaterial.SetVector("_LightDirection", toLight);
                chunkMaterial.SetColor("_LightColor", lightColor);
                chunkMaterial.SetColor("_AmbientColor", new Color(0.35f, 0.37f, 0.40f));
                renderParams.material = chunkMaterial;
                Graphics.RenderMeshPrimitives(renderParams, chunkMesh, 0, 1);
            }
        }

        // ---- IMGUI -------------------------------------------------------------------------------------

        void OnGUI()
        {
            if (model == null)
                return;

            if (boldLabel == null)
                boldLabel = new GUIStyle(GUI.skin.label) { fontStyle = FontStyle.Bold };
            if (foldoutStyle == null)
                foldoutStyle = new GUIStyle(GUI.skin.button) { alignment = TextAnchor.MiddleLeft, fontStyle = FontStyle.Bold };
            if (wrapLabel == null)
                wrapLabel = new GUIStyle(GUI.skin.label) { wordWrap = true };

            Event e = Event.current;
            if (e.isMouse || e.type == EventType.Repaint || e.type == EventType.ScrollWheel)
                mouse = e.mousePosition;
            // The release of a button ends what it started wherever it happens, also over the panel, where a control may use the event (rawType is the original).
            if (e.rawType == EventType.MouseUp)
            {
                if (e.button == 0) leftHeld = false;
                if (e.button == 1) looking = false;
            }

            bool overPanel = OverInterface(e.mousePosition);
            if (e.type == EventType.Repaint && cam != null && VolumeActive)
                DrawVolumeGizmo(); // under the panel
            if (e.type == EventType.Repaint && cam != null && MirrorPreviewActive)
                DrawMirrorPlane();
            if (e.type == EventType.Repaint && cam != null && tool == Tool.Hinge)
                DrawHingeGizmos();
            DrawPanel();
            string focused = GUI.GetNameOfFocusedControl();
            typingInText = focused == PathControl || focused == LabelControl || focused == HingeNameControl || focused == PropNameControl || (focused != null && focused.StartsWith(PropFieldControl, StringComparison.Ordinal)) || (focused != null && focused.StartsWith(HingeAxisControl, StringComparison.Ordinal)) || focused == MeshPathControl || focused == MeshScaleControl || focused == CreaseControl || focused == ReachControl || focused == ThreadsControl;
            if (e.type == EventType.Repaint && boxActive && leftHeld)
                DrawBoxRectangle();
            if (typingInText)
                held.Clear();
            HandleInput(e, overPanel);
        }

        void HandleInput(Event e, bool overPanel)
        {
            if (e.type == EventType.MouseDown && !overPanel)
            {
                GUI.FocusControl(null); // a click on the scene ends the editing of the path
                if (e.button == 0)
                {
                    leftHeld = true;
                    leftPressed = true;
                    pressShift = e.shift;
                    pressControl = e.control || e.command;
                }
                else if (e.button == 1)
                {
                    looking = true;
                }
            }
            else if (e.type == EventType.MouseDrag && e.button == 1 && looking)
            {
                yaw += e.delta.x * 0.25f;
                pitch = Mathf.Clamp(pitch + e.delta.y * 0.25f, -89f, 89f);
            }
            else if (e.type == EventType.ScrollWheel && !overPanel && e.delta.y != 0f)
            {
                // The wheel sets the speed of the camera: up is faster. IMGUI gives it as a delta of a few units per notch, negative when scrolled up.
                ChangeSpeed(e.delta.y < 0f ? 1.2f : 1f / 1.2f);
            }
            else if (e.type == EventType.KeyDown && !typingInText)
            {
                bool control = e.control || e.command;
                switch (e.keyCode)
                {
                    case KeyCode.Alpha1: Request(() => SetTool(Tool.AddVoxel)); break;
                    case KeyCode.Alpha2: Request(() => SetTool(Tool.RemoveVoxel)); break;
                    case KeyCode.Alpha3: Request(() => SetTool(Tool.Joint)); break;
                    case KeyCode.Alpha4: Request(() => SetTool(Tool.CutJoint)); break;
                    case KeyCode.Alpha5: Request(() => SetTool(Tool.Select)); break;
                    case KeyCode.Alpha6: Request(() => SetTool(Tool.PaintLabel)); break;
                    case KeyCode.Alpha7: Request(() => SetTool(Tool.Hinge)); break;
                    case KeyCode.Alpha8: Request(() => SetTool(Tool.Properties)); break;
                    case KeyCode.G when !control:
                        Request(() =>
                        {
                            SetTool(Tool.Select);
                            SetSelectMode(SelectMode.Move);
                        });
                        break;
                    case KeyCode.Return:
                    case KeyCode.KeypadEnter:
                        if (tool == Tool.Select && selectMode == SelectMode.Volume)
                            Request(() => SelectInsideVolume(selectTake ? SelectionOp.Remove : SelectionOp.Add));
                        break;
                    case KeyCode.A when control: Request(() => model.SelectAll()); break;
                    case KeyCode.Delete:
                    case KeyCode.Backspace:
                        Request(RemoveSelected);
                        break;
                    case KeyCode.Z when control:
                        if (e.shift) Request(DoRedo); else Request(DoUndo);
                        break;
                    case KeyCode.Y when control: Request(DoRedo); break;
                    case KeyCode.S when control: Request(SaveRequested); break;
                    case KeyCode.LeftBracket:
                    case KeyCode.PageDown:
                        Request(() => layer--);
                        break;
                    case KeyCode.RightBracket:
                    case KeyCode.PageUp:
                        Request(() => layer++);
                        break;
                    case KeyCode.F when !control: Request(ToggleSmoothSurface); break;
                    case KeyCode.Home: Request(FrameObject); break;
                    case KeyCode.Escape:
                        Request(() =>
                        {
                            if (drag != Drag.None) CancelDrag();
                            else if (anchorSet) anchorSet = false;
                            else if (pathStartSet) pathStartSet = false;
                            else model.ClearSelection();
                        });
                        break;
                    default:
                        if (!control && IsMoveKey(e.keyCode))
                            held.Add(e.keyCode);
                        break;
                }
            }
            else if (e.type == EventType.KeyUp)
            {
                held.Remove(e.keyCode);
            }
        }

        static bool IsMoveKey(KeyCode key) =>
            key == KeyCode.W || key == KeyCode.A || key == KeyCode.S || key == KeyCode.D || key == KeyCode.Q || key == KeyCode.E || key == KeyCode.LeftShift || key == KeyCode.RightShift;

        void DrawBoxRectangle()
        {
            var rect = Rect.MinMaxRect(Mathf.Min(boxStart.x, mouse.x), Mathf.Min(boxStart.y, mouse.y), Mathf.Max(boxStart.x, mouse.x), Mathf.Max(boxStart.y, mouse.y));
            Color old = GUI.color;
            GUI.color = new Color(SelectedColor.r, SelectedColor.g, SelectedColor.b, 0.18f);
            GUI.DrawTexture(rect, Texture2D.whiteTexture);
            GUI.color = new Color(SelectedColor.r, SelectedColor.g, SelectedColor.b, 0.9f);
            GUI.DrawTexture(new Rect(rect.xMin, rect.yMin, rect.width, 1f), Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(rect.xMin, rect.yMax - 1f, rect.width, 1f), Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(rect.xMin, rect.yMin, 1f, rect.height), Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(rect.xMax - 1f, rect.yMin, 1f, rect.height), Texture2D.whiteTexture);
            GUI.color = old;
        }

        void RemoveSelected()
        {
            EndStroke();
            int removed = model.RemoveSelectedVoxels();
            status = removed > 0 ? "removed " + removed + " selected voxels (" + model.VoxelCount + " voxels left)" : "nothing is selected";
        }

        void DoUndo()
        {
            EndStroke();
            status = model.Undo() ? "undone" : "nothing to undo";
        }

        void DoRedo()
        {
            EndStroke();
            status = model.Redo() ? "redone" : "nothing to redo";
        }

        bool Foldout(Fold fold, string title)
        {
            bool isOpen = foldOpen[(int)fold];
            if (GUILayout.Button((isOpen ? "[-] " : "[+] ") + title, foldoutStyle))
            {
                Fold toggled = fold;
                Request(() => foldOpen[(int)toggled] = !foldOpen[(int)toggled]);
            }
            return isOpen;
        }

        bool OverInterface(Vector2 point) => panelRect.Contains(point) || optionsRect.Contains(point) || toolbarRect.Contains(point);

        const float PanelMargin = 8f;
        const float PanelWidth = 360f;        // the panel on the left
        const float OptionsWidth = 340f;      // the tool options on the right
        const float ToolbarHeight = 44f;      // the row of tool buttons at the bottom
        const float ToolButtonWidth = 112f;

        // The interface, drawn at one scale (it grows with the screen): the panel on the left, the options of the tool on the right and the tool buttons in a row at the bottom, between the two.
        void DrawPanel()
        {
            float scale = Mathf.Clamp(Screen.height / 800f, 1f, 2.5f);

            Matrix4x4 oldMatrix = GUI.matrix;
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));

            DrawLeftPanel(scale);
            DrawOptionsPanel(scale);
            DrawToolbar(scale);

            GUI.matrix = oldMatrix;
        }

        void DrawLeftPanel(float scale)
        {
            const float margin = PanelMargin;
            const float width = PanelWidth;

            GUILayout.BeginArea(new Rect(margin, margin, width, Screen.height / scale - 2f * margin));
            GUILayout.BeginVertical(GUI.skin.box);
            panelScroll = GUILayout.BeginScrollView(panelScroll);

            GUILayout.Label("Voxel object editor", boldLabel);
            GUILayout.Label(model.name + (model.IsModified ? "  (unsaved edits)" : ""), boldLabel);
            if (longLinkModel != model || longLinkVersion != model.Version)
            {
                longLinkCount = model.CountLongLinks(); // the joints between voxels that are not neighbors; counted again after a change only
                chunkVoxelCount = model.CountChunks();  // the voxels that still have the smooth surface of the file
                longLinkModel = model;
                longLinkVersion = model.Version;
            }
            GUILayout.Label(model.VoxelCount + " voxels, " + model.LinkCount + " joints" + (longLinkCount > 0 ? " (" + longLinkCount + " between voxels that are not neighbors)" : "") + (chunkVoxelCount > 0 ? ", smooth surface on " + chunkVoxelCount + " voxels" : "") + ", voxel " + model.voxelSize.ToString("0.###") + " m, connectivity " + model.connectivity);
            if (model.TryGetBounds(out VoxelCell min, out VoxelCell max))
                GUILayout.Label("size " + (max.i - min.i + 1) + " x " + (max.j - min.j + 1) + " x " + (max.k - min.k + 1) + " cells");
            else
                GUILayout.Label("the object is empty");
            GUILayout.Label(status, wrapLabel);
            GUILayout.Label(hoverText);

            GUILayout.Space(4f);
            GUILayout.BeginHorizontal();
            GUI.enabled = model.CanUndo;
            if (GUILayout.Button("Undo (Ctrl+Z)")) Request(DoUndo);
            GUI.enabled = model.CanRedo;
            if (GUILayout.Button("Redo (Ctrl+Y)")) Request(DoRedo);
            GUI.enabled = true;
            GUILayout.EndHorizontal();

            if (Foldout(Fold.Selection, "Selection"))
                DrawSelectionOptions();
            if (Foldout(Fold.Mirror, "Mirror the selected voxels"))
                DrawMirrorOptions();
            if (Foldout(Fold.Labels, "Labels"))
                DrawLabelOptions();
            if (Foldout(Fold.Joints, "Joints of the whole object"))
                DrawJointOptions();
            if (Foldout(Fold.View, "View"))
                DrawViewOptions();
            if (Foldout(Fold.File, "Files: load, save, new"))
                DrawFileOptions();
            if (Foldout(Fold.Chunks, "Smooth chunks: re-bake from the mesh"))
                DrawChunkOptions();
            if (Foldout(Fold.Help, "Controls"))
                GUILayout.Label("Left click or drag: use the tool\nRight drag: look   W A S D Q E: move relative to the view (Shift: faster)\nMouse wheel: camera speed\n1 2 3 4: tools   Ctrl+Z / Ctrl+Y: undo, redo   Ctrl+S: save\n[ and ] (or Page Down, Page Up): the layer of the grid   Home: frame the object   F: show or hide the smooth surface\nCtrl+A: select all   Delete: remove the selected voxels   Esc: cancel a drag, clear the joint or path start, or the selection\nG: move the selected voxels   Enter (Volume mode): select the voxels inside the volume", wrapLabel);

            GUILayout.EndScrollView();
            GUILayout.EndVertical();
            GUILayout.EndArea();

            if (Event.current.type == EventType.Repaint)
                panelRect = new Rect(0f, 0f, (width + 2f * margin) * scale, Screen.height);
        }

        // The options of the tool that is chosen (and of the mode of the Select tool), in a panel at the right edge of the screen.
        void DrawOptionsPanel(float scale)
        {
            float screenWidth = Screen.width / scale;
            var area = new Rect(screenWidth - PanelMargin - OptionsWidth, PanelMargin, OptionsWidth, Screen.height / scale - 2f * PanelMargin);
            GUILayout.BeginArea(area);
            GUILayout.BeginVertical(GUI.skin.box);
            GUILayout.Label("Tool options: " + ToolNames[(int)tool].Substring(2), boldLabel); // (the name without its key)
            optionsScroll = GUILayout.BeginScrollView(optionsScroll);
            DrawToolOptions();
            GUILayout.EndScrollView();
            GUILayout.EndVertical();
            GUILayout.EndArea();

            if (Event.current.type == EventType.Repaint)
                optionsRect = new Rect((area.xMin - PanelMargin) * scale, 0f, Screen.width - (area.xMin - PanelMargin) * scale, Screen.height);
        }

        // The tool buttons in a row at the bottom of the screen, in the space between the panel on the left and the options on the right.
        void DrawToolbar(float scale)
        {
            float screenWidth = Screen.width / scale;
            float left = 2f * PanelMargin + PanelWidth;
            float right = screenWidth - 2f * PanelMargin - OptionsWidth;
            float width = Mathf.Min(ToolNames.Length * ToolButtonWidth, Mathf.Max(right - left, 0f));
            var area = new Rect(0.5f * (left + right - width), Screen.height / scale - PanelMargin - ToolbarHeight, width, ToolbarHeight);
            GUILayout.BeginArea(area);
            GUILayout.BeginHorizontal(GUI.skin.box);
            for (int i = 0; i < ToolNames.Length; i++)
            {
                if (GUILayout.Toggle(tool == (Tool)i, ToolNames[i], GUI.skin.button, GUILayout.ExpandHeight(true)) && tool != (Tool)i)
                {
                    Tool chosen = (Tool)i;
                    Request(() => SetTool(chosen));
                }
            }
            GUILayout.EndHorizontal();
            GUILayout.EndArea();

            if (Event.current.type == EventType.Repaint)
                toolbarRect = new Rect(area.xMin * scale, area.yMin * scale, area.width * scale, area.height * scale);
        }

        void DrawToolOptions()
        {
            if (tool == Tool.AddVoxel || tool == Tool.RemoveVoxel || tool == Tool.PaintLabel || (tool == Tool.Select && selectMode == SelectMode.Paint))
            {
                GUILayout.Label("Brush: " + brush + " x " + brush + " x " + brush + " voxels");
                brush = Mathf.RoundToInt(GUILayout.HorizontalSlider(brush, 1, 5));
            }

            if (tool == Tool.AddVoxel)
            {
                joinNewVoxels = GUILayout.Toggle(joinNewVoxels, "Join a new voxel to its neighbors (connectivity " + model.connectivity + ")");
                GUILayout.Label("Click a face of a voxel to add next to it, or click empty space to add on the grid layer " + layer + ".", wrapLabel);
                GUILayout.BeginHorizontal();
                GUILayout.Label("Layer " + layer + "  (y = " + (model.originY + layer * model.voxelSize).ToString("0.###") + " m)");
                if (GUILayout.Button("-")) Request(() => layer--);
                if (GUILayout.Button("+")) Request(() => layer++);
                GUILayout.EndHorizontal();
            }
            else if (tool == Tool.RemoveVoxel)
            {
                GUILayout.Label("Click a voxel to remove it and its joints. Drag to remove more.", wrapLabel);
            }
            else if (tool == Tool.Joint)
            {
                GUILayout.Label("Click a voxel, then any other voxel, next to it or far away: the two are joined, or the joint between them is cut if there is one. A joint between voxels that are not neighbors is drawn in cyan. The second voxel is the start of the next joint. Esc or a click on the same voxel clears it.", wrapLabel);
            }
            else if (tool == Tool.Select)
            {
                GUILayout.BeginHorizontal();
                if (GUILayout.Toggle(!selectTake, "Add to selection", GUI.skin.button) && selectTake)
                    Request(() => selectTake = false);
                if (GUILayout.Toggle(selectTake, "Remove from selection", GUI.skin.button) && !selectTake)
                    Request(() => selectTake = true);
                GUILayout.EndHorizontal();
                GUILayout.Label(selectTake ? "Removing: clicks and drags take voxels out of the selection (Ctrl: add instead)." : "Adding: clicks and drags add voxels to the selection (Ctrl: take out instead).", wrapLabel);
                for (int row = 0; row < 2; row++)
                {
                    GUILayout.BeginHorizontal();
                    for (int i = 3 * row; i < 3 * row + 3; i++)
                    {
                        if (GUILayout.Toggle(selectMode == (SelectMode)i, SelectModeNames[i], GUI.skin.button) && selectMode != (SelectMode)i)
                        {
                            SelectMode chosen = (SelectMode)i;
                            Request(() => SetSelectMode(chosen));
                        }
                    }
                    GUILayout.EndHorizontal();
                }
                switch (selectMode)
                {
                    case SelectMode.Paint:
                        GUILayout.Label("Click or drag over voxels to select them (the brush sets how many).", wrapLabel);
                        break;
                    case SelectMode.Box:
                        GUILayout.Label("Drag a rectangle on the screen: every voxel whose center is inside it is selected, also those behind others. A click selects one voxel.", wrapLabel);
                        break;
                    case SelectMode.Part:
                        GUILayout.Label("Click a voxel to select its part: every voxel joined to it, directly or through others.", wrapLabel);
                        break;
                    case SelectMode.Volume:
                        DrawVolumeOptions();
                        break;
                    case SelectMode.Path:
                        DrawPathOptions();
                        break;
                    case SelectMode.Move:
                        DrawMoveOptions();
                        break;
                }
                GUILayout.Label("The selection stays until you press Clear (Selection group) or Esc: every click or drag adds to it. Hold Ctrl to take voxels from it.", wrapLabel);
            }
            else if (tool == Tool.PaintLabel)
            {
                GUILayout.Label(model.HasLabel(activeLabel)
                    ? "Click or drag over voxels to give them the label \"" + activeLabel + "\". Hold Shift to take the label away."
                    : "Pick a label, or make one, in the Labels group first.", wrapLabel);
            }
            else if (tool == Tool.Hinge)
            {
                DrawHingeOptions();
            }
            else if (tool == Tool.Properties)
            {
                DrawPropertyOptions();
            }
            else
            {
                GUILayout.Label("Click a joint to remove it. Joints are the orange bars between the voxels: draw the voxels smaller (View) to see them.", wrapLabel);
            }
        }

        void DrawVolumeOptions()
        {
            GUILayout.BeginHorizontal();
            if (GUILayout.Toggle(volumeShape == VolumeShape.Box, "Box", GUI.skin.button) && volumeShape != VolumeShape.Box)
                Request(() => SetVolumeShape(VolumeShape.Box));
            if (GUILayout.Toggle(volumeShape == VolumeShape.Sphere, "Sphere", GUI.skin.button) && volumeShape != VolumeShape.Sphere)
                Request(() => SetVolumeShape(VolumeShape.Sphere));
            GUILayout.EndHorizontal();
            snapVolume = GUILayout.Toggle(snapVolume, "Snap to whole cells");

            if (!volumeSet)
            {
                GUILayout.Label("Click a voxel to make a " + (volumeShape == VolumeShape.Box ? "box" : "sphere") + " around it, or:", wrapLabel);
                if (GUILayout.Button("Make it in the middle of the object")) Request(CreateVolumeInMiddle);
                return;
            }

            if (volumeShape == VolumeShape.Box)
            {
                Vector3 extent = volumeMax - volumeMin;
                GUILayout.Label("Box " + extent.x.ToString("0.##") + " x " + extent.y.ToString("0.##") + " x " + extent.z.ToString("0.##") + " cells (" + (extent.x * model.voxelSize).ToString("0.##") + " x " + (extent.y * model.voxelSize).ToString("0.##") + " x " + (extent.z * model.voxelSize).ToString("0.##") + " m)");
            }
            else
            {
                GUILayout.Label("Sphere of radius " + volumeRadius.ToString("0.##") + " cells (" + (volumeRadius * model.voxelSize).ToString("0.##") + " m)");
            }
            GUILayout.Label(volumeInside.Count + " voxels inside (shown in yellow)", boldLabel);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button(selectTake ? "Take inside out (Enter)" : "Select inside (Enter)")) Request(() => SelectInsideVolume(selectTake ? SelectionOp.Remove : SelectionOp.Add));
            if (GUILayout.Button("Replace selection")) Request(() => SelectInsideVolume(SelectionOp.Replace));
            if (GUILayout.Button("Take out")) Request(() => SelectInsideVolume(SelectionOp.Remove));
            GUILayout.EndHorizontal();
            if (GUILayout.Button("Forget the volume")) Request(() => { volumeSet = false; CancelDrag(); });
            GUILayout.Label("The volume is drawn in violet. Drag a square handle to resize it, the large pink one in the middle to move it along the ground (hold Shift at the press to move it up and down). A click on a voxel puts the middle of the volume there. A voxel is inside when its center is. Then select inside, and use the Move mode to move the selected voxels.", wrapLabel);
        }

        void DrawMoveOptions()
        {
            GUILayout.Label(model.SelectedCount + " voxels selected. Press on a selected voxel and drag: the voxels move along the ground, and a green ghost shows where they would land (red when a voxel that stays is in the way). Hold Shift at the press to move up and down. Release to move them (one undo step), Esc to cancel.", wrapLabel);
            moveSnap = GUILayout.Toggle(moveSnap, "Snap to grid (off: move smoothly)");
            moveKeepJoints = GUILayout.Toggle(moveKeepJoints, "Keep the joints to the voxels left behind (they stretch)");
            moveJoinAtTarget = GUILayout.Toggle(moveJoinAtTarget, "Join the moved voxels to the voxels they land next to (connectivity " + model.connectivity + ")");
            volumeFollows = GUILayout.Toggle(volumeFollows, "The volume moves with the voxels");
            GUILayout.Label("The voxels keep the joints between them, their labels and their smooth surface. Joints to the voxels left behind are cut unless kept.", wrapLabel);
        }

        void DrawPathOptions()
        {
            GUILayout.BeginHorizontal();
            if (GUILayout.Toggle(pathRoute == PathRoute.Shortest, "Shortest", GUI.skin.button) && pathRoute != PathRoute.Shortest)
                Request(() => pathRoute = PathRoute.Shortest);
            if (GUILayout.Toggle(pathRoute == PathRoute.MostProtected, "Most protected", GUI.skin.button) && pathRoute != PathRoute.MostProtected)
                Request(() => pathRoute = PathRoute.MostProtected);
            GUILayout.EndHorizontal();
            GUILayout.Label(pathRoute == PathRoute.Shortest
                ? "The chain of joints with the least total length."
                : "The chain that stays deepest inside the object, away from the surface: the depth of a voxel is the number of layers of voxels between it and the outside, and a joint costs its length divided by the square of the depth of its voxels, so the route takes a longer way when that keeps it inside.", wrapLabel);
            GUILayout.Label(pathStartSet ? "Click the voxel at the other end (Esc: start again)." : "Click a voxel for the start, then another one for the end. The voxels of the route are selected (Ctrl: taken out of the selection); the route is drawn in pink, and in yellow as you move the mouse (objects of up to " + PathPreviewMaxVoxels + " voxels).", wrapLabel);
            GUILayout.Label("Only joints are followed, so both voxels must be in the same part (Joints group: Count parts).", wrapLabel);
        }

        void DrawSelectionOptions()
        {
            GUILayout.Label(model.SelectedCount + " of " + model.VoxelCount + " voxels selected (shown in cyan)");
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Select all (Ctrl+A)")) Request(() => model.SelectAll());
            GUI.enabled = model.SelectedCount > 0;
            if (GUILayout.Button("Clear (Esc)")) Request(() => model.ClearSelection());
            GUI.enabled = true;
            if (GUILayout.Button("Invert")) Request(() => model.InvertSelection());
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            GUI.enabled = model.SelectedCount > 0;
            if (GUILayout.Button("Grow")) Request(() => model.GrowSelection());
            if (GUILayout.Button("Shrink")) Request(() => model.ShrinkSelection());
            GUI.enabled = true;
            if (GUILayout.Button("Select loose"))
                Request(() => status = "added " + model.SelectLoose() + " voxels without a joint (" + model.SelectedCount + " selected)");
            GUILayout.EndHorizontal();

            GUI.enabled = model.SelectedCount > 0;
            if (GUILayout.Button("Remove the selected voxels (Delete)")) Request(RemoveSelected);
            GUI.enabled = true;
            GUILayout.Label("Grow adds the voxels that share a face with the selection, Shrink takes out those on its edge. The selection is not saved and undo does not change it; removing the selected voxels can be undone.", wrapLabel);
        }

        // ---- mirroring the selected voxels ------------------------------------------------------------------

        // The plane and the copies are drawn while the Mirror group is open and something is selected.
        bool MirrorPreviewActive => model != null && foldOpen[(int)Fold.Mirror] && mirrorPlaneSet && model.SelectedCount > 0;

        static readonly string[] AxisNames = { "X", "Y", "Z" };

        static int AxisOf(VoxelCell cell, int axis) => axis == 0 ? cell.i : axis == 1 ? cell.j : cell.k;

        float MirrorPlaneWorld() => (AxisOrigin(mirrorAxis)) + 0.5f * mirrorPlane * model.voxelSize;

        float AxisOrigin(int axis) => axis == 0 ? model.originX : axis == 1 ? model.originY : model.originZ;

        // Puts the plane at a face or the middle of the selection (or of the object when nothing is selected): 0 = the lowest face, 1 = the middle, 2 = the highest face.
        void SnapMirrorPlane(int where, bool wholeObject)
        {
            int lo = int.MaxValue, hi = int.MinValue;
            if (wholeObject || model.SelectedCount == 0)
            {
                if (model.TryGetBounds(out VoxelCell min, out VoxelCell max))
                {
                    lo = AxisOf(min, mirrorAxis);
                    hi = AxisOf(max, mirrorAxis);
                }
            }
            else
            {
                foreach (VoxelCell cell in model.Selection)
                {
                    int c = AxisOf(cell, mirrorAxis);
                    if (c < lo) lo = c;
                    if (c > hi) hi = c;
                }
            }
            if (lo > hi)
                return;
            mirrorPlane = where == 0 ? 2 * lo : where == 1 ? lo + hi + 1 : 2 * (hi + 1);
            mirrorPlaneSet = true;
        }

        void SetMirrorAxis(int axis)
        {
            mirrorAxis = axis;
            SnapMirrorPlane(2, false); // the coordinate of one axis means nothing on another: start at the far face of the selection
        }

        // The copies that Mirror would make (green) and the voxels that already sit on their cells (red: no copy is made there).
        void AddMirrorOverlay(Vector3 enlarged)
        {
            int shown = 0;
            foreach (VoxelCell cell in model.Selection)
            {
                if (shown++ >= PreviewMax)
                    break;
                model.MirrorPlace(cell, mirrorAxis, mirrorPlane, out VoxelCell target, out CellOffset offset);
                AddOverlay(PlaceCenter(target, offset), Quaternion.identity, enlarged, model.Contains(target) || model.Overlaps(target, offset) ? RemoveColor : GhostColor);
            }
        }

        // The mirror plane as a rectangle a cell wider than the object on both sides, with its diagonals.
        void DrawMirrorPlane()
        {
            if (!model.TryGetBounds(out VoxelCell min, out VoxelCell max))
                return;
            int a = (mirrorAxis + 1) % 3, b = (mirrorAxis + 2) % 3;
            float[] lo = new float[3], hi = new float[3];
            for (int axis = 0; axis < 3; axis++)
            {
                lo[axis] = AxisOrigin(axis) + (AxisOf(min, axis) - 1) * model.voxelSize;
                hi[axis] = AxisOrigin(axis) + (AxisOf(max, axis) + 2) * model.voxelSize;
            }
            float at = MirrorPlaneWorld();
            Vector3 Corner(float u, float v)
            {
                var point = new Vector3();
                point[mirrorAxis] = at;
                point[a] = u;
                point[b] = v;
                return point;
            }
            Vector3 c00 = Corner(lo[a], lo[b]), c10 = Corner(hi[a], lo[b]), c11 = Corner(hi[a], hi[b]), c01 = Corner(lo[a], hi[b]);
            Color line = new Color(MirrorColor.r, MirrorColor.g, MirrorColor.b, 0.95f);
            DrawWorldLine(c00, c10, line, 2f);
            DrawWorldLine(c10, c11, line, 2f);
            DrawWorldLine(c11, c01, line, 2f);
            DrawWorldLine(c01, c00, line, 2f);
            DrawWorldLine(c00, c11, line, 1f);
            DrawWorldLine(c10, c01, line, 1f);
        }

        void DoMirror()
        {
            EndStroke();
            if (model.SelectedCount == 0)
            {
                status = "mirror: nothing is selected";
                return;
            }
            var chosen = new List<VoxelCell>(model.Selection);
            int made = model.MirrorVoxels(chosen, mirrorAxis, mirrorPlane, mirrorJoin, mirrorCells, out int skipped);
            if (made == 0)
            {
                status = skipped > 0 ? "mirror: no copy was made, every target cell already has a voxel" : "mirror: nothing to copy";
                return;
            }
            model.ApplySelection(mirrorCells, SelectionOp.Replace);
            partsText = "";
            status = "mirrored " + made + " voxels in the " + AxisNames[mirrorAxis] + " plane at " + MirrorPlaneWorld().ToString("0.###") + " m; the copies are selected (" + model.VoxelCount + " voxels, " + model.LinkCount + " joints; Ctrl+Z undoes it)"
                + (skipped > 0 ? "; " + skipped + " voxels got no copy because their target cell already had a voxel" : "");
        }

        void DrawMirrorOptions()
        {
            GUILayout.Label(model.SelectedCount + " voxels selected. Mirror makes a copy of them on the other side of a plane (the originals stay), as one undo step.", wrapLabel);
            GUILayout.BeginHorizontal();
            GUILayout.Label("Axis (the plane is across it):");
            for (int axis = 0; axis < 3; axis++)
                if (GUILayout.Toggle(mirrorAxis == axis, AxisNames[axis], GUI.skin.button) && mirrorAxis != axis)
                {
                    int chosenAxis = axis;
                    Request(() => SetMirrorAxis(chosenAxis));
                }
            GUILayout.EndHorizontal();

            if (!mirrorPlaneSet && model.SelectedCount > 0)
                SnapMirrorPlane(2, false);
            if (!mirrorPlaneSet)
            {
                GUILayout.Label("Select some voxels to place the plane.", wrapLabel);
                return;
            }

            GUILayout.Label("Plane at " + AxisNames[mirrorAxis].ToLowerInvariant() + " = " + MirrorPlaneWorld().ToString("0.###") + " m  (" + (0.5f * mirrorPlane).ToString("0.#") + " cells)", boldLabel);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("-1")) Request(() => mirrorPlane -= 2);
            if (GUILayout.Button("-1/2")) Request(() => mirrorPlane -= 1);
            if (GUILayout.Button("+1/2")) Request(() => mirrorPlane += 1);
            if (GUILayout.Button("+1")) Request(() => mirrorPlane += 2);
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Low face")) Request(() => SnapMirrorPlane(0, false));
            if (GUILayout.Button("Middle")) Request(() => SnapMirrorPlane(1, false));
            if (GUILayout.Button("High face")) Request(() => SnapMirrorPlane(2, false));
            GUILayout.EndHorizontal();
            if (GUILayout.Button("Middle of the object")) Request(() => SnapMirrorPlane(1, true));

            mirrorJoin = GUILayout.Toggle(mirrorJoin, "Join the copies to the voxels they touch (connectivity " + model.connectivity + ")");
            GUI.enabled = model.SelectedCount > 0;
            if (GUILayout.Button("Mirror the selected voxels")) Request(DoMirror);
            GUI.enabled = true;
            GUILayout.Label("The plane is drawn in gold and the copies are shown in green (red where a voxel is already: no copy is made there). Low face and High face put the copies beside the selection, touching it. Middle mirrors the selection onto itself (only the cells that are free get a copy), and Middle of the object, with half of an object selected, fills in the other half. A plane through the middle of a row of cells (the half steps) leaves that row where it is. The copies are selected afterwards.", wrapLabel);
            GUILayout.Label("A copy keeps the joints between the copied voxels, their labels and a mirrored smooth surface; it is not joined to anything that was not copied unless the box above is on.", wrapLabel);
        }

        void DrawLabelOptions()
        {
            GUILayout.Label("Name:");
            GUI.SetNextControlName(LabelControl);
            labelField = GUILayout.TextField(labelField);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Create from selection")) Request(CreateLabelFromField);
            if (GUILayout.Button("Rename active")) Request(RenameActiveLabel);
            GUILayout.EndHorizontal();
            labelNewVoxels = GUILayout.Toggle(labelNewVoxels, "Give the active label to new voxels (Add voxel)");
            showLabels = GUILayout.Toggle(showLabels, "Color the voxels by label");

            if (model.LabelNames.Count == 0)
                GUILayout.Label("There are no labels. Select voxels, type a name and press Create from selection.", wrapLabel);
            Color oldColor = GUI.contentColor;
            for (int l = 0; l < model.LabelNames.Count; l++)
            {
                string label = model.LabelNames[l];
                GUI.contentColor = LabelColor(label);
                bool isActive = label == activeLabel;
                if (GUILayout.Toggle(isActive, label + "  (" + model.LabelVoxelCount(label) + ")", GUI.skin.button) && !isActive)
                    Request(() => activeLabel = label);
            }
            GUI.contentColor = oldColor;

            if (activeLabel != null)
            {
                GUILayout.Label("Active label: " + activeLabel, boldLabel);
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Select its voxels"))
                    Request(() => status = "added " + model.SelectLabel(activeLabel, SelectionOp.Add) + " voxels of \"" + activeLabel + "\" (" + model.SelectedCount + " selected)");
                if (GUILayout.Button("Delete label"))
                    Request(() =>
                    {
                        EndStroke();
                        model.DeleteLabel(activeLabel);
                        status = "label \"" + activeLabel + "\" deleted (the voxels stay)";
                        activeLabel = null;
                    });
                GUILayout.EndHorizontal();
                GUILayout.BeginHorizontal();
                GUI.enabled = model.SelectedCount > 0;
                if (GUILayout.Button("Give it to the selection"))
                    Request(() =>
                    {
                        EndStroke();
                        int changed = model.AssignLabel(activeLabel, new List<VoxelCell>(model.Selection));
                        status = "\"" + activeLabel + "\" given to " + changed + " voxels";
                    });
                if (GUILayout.Button("Take it from the selection"))
                    Request(() =>
                    {
                        EndStroke();
                        int changed = model.UnassignLabel(activeLabel, new List<VoxelCell>(model.Selection));
                        status = "\"" + activeLabel + "\" taken from " + changed + " voxels";
                    });
                GUI.enabled = true;
                GUILayout.EndHorizontal();
            }
            GUILayout.Label("A voxel can have several labels. The labels are saved in the file (the optional labels array) with the voxels' numbers; the JSON Mesh Import Demo ignores them.", wrapLabel);
        }

        // Makes the label of the name in the text field from the selected voxels (or gives them the label if there is one of that name already) and makes it the active label.
        void CreateLabelFromField()
        {
            EndStroke();
            string name = labelField.Trim();
            bool existed = model.HasLabel(name);
            model.BeginGroup();
            if (!existed && !model.CreateLabel(name, out string error))
            {
                model.EndGroup();
                status = "label not created: " + error;
                return;
            }
            int given = model.AssignLabel(name, new List<VoxelCell>(model.Selection));
            model.EndGroup();
            activeLabel = name;
            status = existed ? "\"" + name + "\" given to " + given + " more voxels" : "label \"" + name + "\" created with " + given + " voxels";
        }

        void RenameActiveLabel()
        {
            if (activeLabel == null)
            {
                status = "pick the label to rename first";
                return;
            }
            EndStroke();
            string name = labelField.Trim();
            if (model.RenameLabel(activeLabel, name, out string error))
            {
                status = "label \"" + activeLabel + "\" renamed to \"" + name + "\"";
                activeLabel = name;
            }
            else
            {
                status = "not renamed: " + error;
            }
        }

        // ---- properties --------------------------------------------------------------------------------

        static void SetPropertyField(PropertyField field, PropertyValue value)
        {
            field.mode = value.mode;
            if (value.mode == PropertyValue.Number)
                field.text = value.value.ToString("R", CultureInfo.InvariantCulture);
        }

        // Puts the properties of a label in the fields (a kind that the label does not have is switched off).
        void LoadPropertyFields(string label)
        {
            propSet = label;
            VoxelProps voxel = model.GetVoxelProps(label);
            JointProps joint = model.GetJointProps(label);
            propVoxels = voxel != null;
            propJoints = joint != null;
            if (voxel != null)
            {
                SetPropertyField(propDensity, voxel.density);
                SetPropertyField(propFriction, voxel.friction);
            }
            if (joint != null)
            {
                propScope = joint.scope;
                SetPropertyField(propStiffness, joint.stiffness);
                SetPropertyField(propFracture, joint.fracture);
                SetPropertyField(propYield, joint.yield);
                SetPropertyField(propBend, joint.bendLimit);
                SetPropertyField(propLinearFracture, joint.linearFracture);
                SetPropertyField(propLinearYield, joint.linearYield);
                SetPropertyField(propStretch, joint.stretchLimit);
            }
        }

        static bool ReadPropertyField(PropertyField field, string what, out PropertyValue value, out string error)
        {
            value = new PropertyValue { mode = field.mode };
            error = null;
            if (field.mode != PropertyValue.Number)
                return true;
            if (!float.TryParse(field.text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out value.value) || float.IsNaN(value.value) || float.IsInfinity(value.value))
            {
                error = "the " + what + " is not a number";
                return false;
            }
            return true;
        }

        // The voxel and joint properties in the fields (null for a kind that is switched off), or false with the reason.
        bool ReadPropertyFields(out VoxelProps voxel, out JointProps joint, out string error)
        {
            voxel = null;
            joint = null;
            error = null;
            if (propVoxels)
            {
                voxel = new VoxelProps();
                if (!ReadPropertyField(propDensity, "density", out voxel.density, out error) || !ReadPropertyField(propFriction, "friction", out voxel.friction, out error))
                    return false;
            }
            if (propJoints)
            {
                joint = new JointProps { scope = propScope };
                if (!ReadPropertyField(propStiffness, "stiffness", out joint.stiffness, out error) || !ReadPropertyField(propFracture, "fracture limit", out joint.fracture, out error)
                    || !ReadPropertyField(propYield, "yield limit", out joint.yield, out error) || !ReadPropertyField(propBend, "bend limit", out joint.bendLimit, out error)
                    || !ReadPropertyField(propLinearFracture, "linear fracture limit", out joint.linearFracture, out error)
                    || !ReadPropertyField(propLinearYield, "linear yield limit", out joint.linearYield, out error) || !ReadPropertyField(propStretch, "stretch limit", out joint.stretchLimit, out error))
                    return false;
            }
            error = voxel?.Check() ?? joint?.Check();
            return error == null;
        }

        // One property: its caption, the three choices (as the demo has it, off, a number) and the number.
        void DrawPropertyField(string caption, PropertyField field, int control, bool allowOff, string unit, string asDemo = "demo")
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label(caption, GUILayout.Width(120f));
            if (GUILayout.Toggle(field.mode == PropertyValue.AsDemo, asDemo, GUI.skin.button, GUILayout.Width(44f)) && field.mode != PropertyValue.AsDemo)
                Request(() => field.mode = PropertyValue.AsDemo);
            if (allowOff && GUILayout.Toggle(field.mode == PropertyValue.Off, "off", GUI.skin.button, GUILayout.Width(34f)) && field.mode != PropertyValue.Off)
                Request(() => field.mode = PropertyValue.Off);
            if (GUILayout.Toggle(field.mode == PropertyValue.Number, "set", GUI.skin.button, GUILayout.Width(34f)) && field.mode != PropertyValue.Number)
                Request(() => field.mode = PropertyValue.Number);
            if (field.mode == PropertyValue.Number)
            {
                GUI.SetNextControlName(PropFieldControl + control);
                field.text = GUILayout.TextField(field.text, GUILayout.MinWidth(50f));
                GUILayout.Label(unit, GUILayout.Width(36f));
            }
            GUILayout.EndHorizontal();
        }

        void DrawPropertyOptions()
        {
            GUILayout.Label("A property set is a label that carries properties. Select voxels, name the set, choose the properties and press Apply: the selected voxels get the label and the properties. A property left on \"demo\" is not changed: the JSON Mesh Import Demo's own settings apply to it. \"off\" means infinite: a rigid joint, a joint that never breaks, no limit.", wrapLabel);

            GUILayout.Label("Set name (a label):");
            GUI.SetNextControlName(PropNameControl);
            propSet = GUILayout.TextField(propSet);

            if (model.LabelNames.Count > 0)
            {
                GUILayout.Label("Labels (a star: it has properties)", boldLabel);
                Color oldColor = GUI.contentColor;
                for (int l = 0; l < model.LabelNames.Count; l++)
                {
                    string label = model.LabelNames[l];
                    GUI.contentColor = LabelColor(label);
                    bool has = model.GetVoxelProps(label) != null || model.GetJointProps(label) != null;
                    bool chosen = label == propSet.Trim();
                    if (GUILayout.Toggle(chosen, (has ? "* " : "") + label + "  (" + model.LabelVoxelCount(label) + ")", GUI.skin.button) && !chosen)
                        Request(() => LoadPropertyFields(label));
                }
                GUI.contentColor = oldColor;
            }

            propVoxels = GUILayout.Toggle(propVoxels, "Voxel properties");
            if (propVoxels)
            {
                DrawPropertyField("Density", propDensity, 0, false, "x");
                DrawPropertyField("Friction", propFriction, 1, false, "");
            }

            propJoints = GUILayout.Toggle(propJoints, "Joint properties");
            if (propJoints)
            {
                GUILayout.Label("Joints of the set's voxels that are:");
                GUILayout.BeginHorizontal();
                if (GUILayout.Toggle(propScope == JointScope.Inside, "inside", GUI.skin.button) && propScope != JointScope.Inside) Request(() => propScope = JointScope.Inside);
                if (GUILayout.Toggle(propScope == JointScope.Touching, "touching", GUI.skin.button) && propScope != JointScope.Touching) Request(() => propScope = JointScope.Touching);
                if (GUILayout.Toggle(propScope == JointScope.Border, "border", GUI.skin.button) && propScope != JointScope.Border) Request(() => propScope = JointScope.Border);
                GUILayout.EndHorizontal();
                GUILayout.Label(propScope == JointScope.Inside ? "Inside: both ends are voxels of the set." : propScope == JointScope.Touching ? "Touching: at least one end is a voxel of the set." : "Border: one end is a voxel of the set and the other is not.", wrapLabel);
                DrawPropertyField("Stiffness", propStiffness, 2, true, "N/m");
                GUILayout.Label("(off = a rigid joint; a number = a soft joint, which has no linear limits)", wrapLabel);
                DrawPropertyField("Fracture", propFracture, 3, true, "");
                DrawPropertyField("Yield", propYield, 4, true, "");
                DrawPropertyField("Bend limit", propBend, 5, true, "deg");
                DrawPropertyField("Lin. fracture", propLinearFracture, 6, true, "");
                DrawPropertyField("Lin. yield", propLinearYield, 7, true, "");
                DrawPropertyField("Stretch limit", propStretch, 8, true, "m");
            }

            RefreshPropertyPreview();
            GUILayout.Label(propPreviewText, wrapLabel);

            GUILayout.BeginHorizontal();
            GUI.enabled = model.SelectedCount > 0 && (propVoxels || propJoints);
            if (GUILayout.Button("Apply to the selection")) Request(() => ApplyProperties(true));
            GUI.enabled = propVoxels || propJoints;
            if (GUILayout.Button("Apply to the set")) Request(() => ApplyProperties(false));
            GUI.enabled = true;
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            bool exists = model.HasLabel(propSet.Trim());
            GUI.enabled = exists;
            if (GUILayout.Button("Select its voxels")) Request(() => model.SelectLabel(propSet.Trim(), SelectionOp.Replace));
            if (GUILayout.Button("Remove its properties"))
                Request(() =>
                {
                    EndStroke();
                    if (model.SetLabelProperties(propSet.Trim(), null, null, out string error))
                        status = "properties removed from \"" + propSet.Trim() + "\" (the label and its voxels stay)";
                    else
                        status = "nothing removed: " + error;
                });
            GUI.enabled = true;
            GUILayout.EndHorizontal();

            model.CountPropertySets(out int voxelSets, out int jointSets);
            GUILayout.Label("The object has " + voxelSets + " voxel property sets and " + jointSets + " joint property sets. Joints that a set changes are violet (hinge joints stay green).", wrapLabel);
            GUILayout.Label("Apply to the selection gives the selected voxels the label and sets its properties, as one undo step; Apply to the set changes the properties only. The fields are the whole definition: a kind that is not ticked is removed from the set. The sets follow the label (a voxel that is added, moved, mirrored or removed keeps its set with its label); a voxel or a joint that two sets claim takes the first set in the order of the labels. The file keeps each set with the voxels and the pairs of voxels it applies to, and the JSON Mesh Import Demo applies them when it builds the object (a soft joint has no linear limits; a joint that has a hinge pair keeps the stiffness and the linear limits, and what the hinge sets itself in the Hinge tool wins).", wrapLabel);
        }

        // What the name means now (found again when the object, the name or the scope changes: counting joints walks over all of them).
        void RefreshPropertyPreview()
        {
            string name = propSet.Trim();
            string key = model.Version + "|" + name + "|" + propScope + "|" + propJoints + "|" + model.SelectionVersion;
            if (key == propPreviewKey)
                return;
            propPreviewKey = key;
            if (!VoxelObjectModel.IsValidLabelName(name, out string error))
            {
                propPreviewText = "Name the set: " + error + ".";
                return;
            }
            string text = model.HasLabel(name) ? "The label \"" + name + "\" has " + model.LabelVoxelCount(name) + " voxels." : "There is no label \"" + name + "\": Apply to the selection makes it from the " + model.SelectedCount + " selected voxels.";
            if (model.HasLabel(name) && propJoints)
                text += " " + model.CountJointsOfScope(name, propScope) + " joints match the scope now.";
            propPreviewText = text + " " + model.SelectedCount + " voxels are selected.";
        }

        // Gives the label (made if it is not there) the properties of the fields, and the selected voxels if asked: one undo step.
        void ApplyProperties(bool giveSelection)
        {
            EndStroke();
            string name = propSet.Trim();
            if (!VoxelObjectModel.IsValidLabelName(name, out string nameError))
            {
                status = "properties not set: " + nameError;
                return;
            }
            if (!ReadPropertyFields(out VoxelProps voxel, out JointProps joint, out string error))
            {
                status = "properties not set: " + error;
                return;
            }
            if (voxel == null && joint == null)
            {
                status = "properties not set: tick voxel properties or joint properties";
                return;
            }
            if (giveSelection && model.SelectedCount == 0)
            {
                status = "properties not set: no voxel is selected";
                return;
            }
            model.BeginGroup();
            if (!model.HasLabel(name))
                model.CreateLabel(name, out _);
            int given = giveSelection ? model.AssignLabel(name, new List<VoxelCell>(model.Selection)) : 0;
            model.SetLabelProperties(name, voxel, joint, out _);
            model.EndGroup();
            activeLabel = name;
            status = "set \"" + name + "\": " + model.LabelVoxelCount(name) + " voxels" + (given > 0 ? " (" + given + " new in it)" : "") + (voxel != null ? ", voxel properties" : "")
                + (joint != null ? ", joint properties for the joints " + (propScope == JointScope.Inside ? "inside" : propScope == JointScope.Touching ? "touching" : "on the border of") + " it" : "") + "; Ctrl+Z undoes it";
            propPreviewKey = null;
        }

        // ---- hinges ------------------------------------------------------------------------------------

        // The definition in the fields of the tool, or null with the reason.
        VoxelHinge ReadHingeFields(out string error)
        {
            var hinge = new VoxelHinge { name = hingeName.Trim(), piece = hingePiece ?? "", center = hingeCenter ?? "" };
            var axis = new float[3];
            for (int c = 0; c < 3; c++)
                if (!float.TryParse(hingeAxisText[c].Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out axis[c]) || float.IsNaN(axis[c]) || float.IsInfinity(axis[c]))
                {
                    error = "the " + AxisNames[c] + " of the axis is not a number";
                    return null;
                }
            hinge.axisX = axis[0];
            hinge.axisY = axis[1];
            hinge.axisZ = axis[2];
            if (!ReadPropertyField(hingeStiffness, "stiffness", out hinge.stiffness, out error) || !ReadPropertyField(hingeLinearFracture, "linear fracture limit", out hinge.linearFracture, out error)
                || !ReadPropertyField(hingeLinearYield, "linear yield limit", out hinge.linearYield, out error) || !ReadPropertyField(hingeStretch, "stretch limit", out hinge.stretchLimit, out error)
                || !ReadPropertyField(hingeFriction, "friction", out hinge.friction, out error))
                return null;
            error = VoxelObjectModel.CheckHingeFields(hinge);
            return error == null ? hinge : null;
        }

        // What the fields mean in the object as it is: found again when the object or a field changes, not every frame (it walks over the piece).
        void RefreshHingePreview()
        {
            string key = model.Version + "|" + model.connectivity + "|" + hingeName + "|" + hingePiece + "|" + hingeCenter + "|" + hingeAxisText[0] + "|" + hingeAxisText[1] + "|" + hingeAxisText[2]
                + "|" + FieldKey(hingeStiffness) + "|" + FieldKey(hingeLinearFracture) + "|" + FieldKey(hingeLinearYield) + "|" + FieldKey(hingeStretch) + "|" + FieldKey(hingeFriction);
            if (key == hingePreviewKey)
                return;
            hingePreviewKey = key;
            hingeReady = false;
            VoxelHinge hinge = ReadHingeFields(out string error);
            if (hinge == null)
            {
                hingePreviewText = "Fill in: " + error + ".";
                return;
            }
            if (!model.ResolveHinge(hinge, null, out VoxelObjectModel.HingeGeometry g, out string problem))
            {
                hingePreviewText = "Not ready: " + problem + ".";
                return;
            }
            int missing = Mathf.Max(0, model.CountMissingFrontierLinks(hinge.piece));
            if (g.links.Count + missing == 0)
            {
                hingePreviewText = "Not ready: the piece (" + g.pieceVoxels + " voxels) has no neighbor that is outside it (connectivity " + model.connectivity + "): there is nothing for the hinge to join it to.";
                return;
            }
            hingeReady = true;
            hingePreviewText = "Piece: " + g.pieceVoxels + " voxels. Center voxel " + g.centerCell + ". The axis runs from (" + g.point1X.ToString("0.###") + ", " + g.point1Y.ToString("0.###") + ", " + g.point1Z.ToString("0.###")
                + ") to (" + g.point2X.ToString("0.###") + ", " + g.point2Y.ToString("0.###") + ", " + g.point2Z.ToString("0.###") + ") m. The frontier of the piece has " + g.links.Count + " joints"
                + (missing > 0 ? " and " + missing + " neighbor pairs without one (the button adds them)" : "") + ".";
        }

        static string FieldKey(PropertyField field) => field.mode + ":" + field.text;

        // What a hinge sets itself, for the list of the hinges ("" when it leaves everything to the demo).
        static string HingeSettings(VoxelHinge hinge)
        {
            var text = new StringBuilder();
            void Add(string what, PropertyValue value, string off, string unit)
            {
                if (value.mode == PropertyValue.AsDemo)
                    return;
                text.Append(text.Length == 0 ? "; " : ", ").Append(what).Append(' ')
                    .Append(value.mode == PropertyValue.Off ? off : value.value.ToString("0.###", CultureInfo.InvariantCulture) + unit);
            }
            Add("stiffness", hinge.stiffness, "rigid", " N/m");
            Add("lin. break above", hinge.linearFracture, "never", "");
            Add("lin. yield above", hinge.linearYield, "never", "");
            Add("stretch limit", hinge.stretchLimit, "none", " m");
            Add("friction", hinge.friction, "none", "");
            return text.ToString();
        }

        // The properties of the hinge joints that the next press of the button makes.
        void DrawHingeProperties()
        {
            GUILayout.Label("Hinge joints (\"demo\": as the demo's settings are)", boldLabel);
            DrawPropertyField("Stiffness", hingeStiffness, HingeFieldNumber, true, "N/m");
            DrawPropertyField("Lin. break force", hingeLinearFracture, HingeFieldNumber + 1, true, "");
            DrawPropertyField("Lin. yield force", hingeLinearYield, HingeFieldNumber + 2, true, "");
            DrawPropertyField("Stretch limit", hingeStretch, HingeFieldNumber + 3, true, "m");
            DrawPropertyField("Friction (ang. yield)", hingeFriction, HingeFieldNumber + 4, false, "", "off");
            GUILayout.Label("\"off\": a rigid hinge, one that never breaks or stretches, no stretch limit. Only a rigid hinge can break or stretch, and the stretch limit needs a lin. yield force. Friction resists turning, on soft hinges too: off turns freely.", wrapLabel);
            if (hingeStiffness.mode == PropertyValue.Number
                && (hingeLinearFracture.mode == PropertyValue.Number || hingeLinearYield.mode == PropertyValue.Number || hingeStretch.mode == PropertyValue.Number))
                GUILayout.Label("This hinge is soft (a stiffness is set): its lin. break force, lin. yield force and stretch limit are not used.", wrapLabel);
        }

        void DrawLabelPicker(string caption, string chosen, Action<string> choose)
        {
            GUILayout.Label(caption, boldLabel);
            if (model.LabelNames.Count == 0)
            {
                GUILayout.Label("There are no labels. Make them in the Labels group (select voxels, type a name, Create from selection).", wrapLabel);
                return;
            }
            Color oldColor = GUI.contentColor;
            for (int l = 0; l < model.LabelNames.Count; l++)
            {
                string label = model.LabelNames[l];
                GUI.contentColor = LabelColor(label);
                bool isChosen = label == chosen;
                if (GUILayout.Toggle(isChosen, label + "  (" + model.LabelVoxelCount(label) + ")", GUI.skin.button) && !isChosen)
                    Request(() => choose(label));
            }
            GUI.contentColor = oldColor;
        }

        void DrawHingeOptions()
        {
            GUILayout.Label("A hinge lets a piece of the object (the voxels of a label) turn about an axis through one voxel. Fill in the fields, then press the button: the joints across the frontier of the piece become hinge joints (green), and are saved as such.", wrapLabel);

            GUILayout.Label("Name:");
            GUI.SetNextControlName(HingeNameControl);
            hingeName = GUILayout.TextField(hingeName);

            DrawLabelPicker("Rotating piece (label)", hingePiece, label => hingePiece = label);
            DrawLabelPicker("Center of rotation (label of one voxel)", hingeCenter, label => hingeCenter = label);

            GUILayout.Label("Axis of rotation (direction, in the frame of the object)", boldLabel);
            GUILayout.BeginHorizontal();
            for (int c = 0; c < 3; c++)
            {
                GUILayout.Label(AxisNames[c], GUILayout.Width(14f));
                GUI.SetNextControlName(HingeAxisControl + c);
                hingeAxisText[c] = GUILayout.TextField(hingeAxisText[c], GUILayout.MinWidth(30f));
            }
            GUILayout.EndHorizontal();
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("X axis")) Request(() => SetHingeAxis(1f, 0f, 0f));
            if (GUILayout.Button("Y axis")) Request(() => SetHingeAxis(0f, 1f, 0f));
            if (GUILayout.Button("Z axis")) Request(() => SetHingeAxis(0f, 0f, 1f));
            GUILayout.EndHorizontal();

            DrawHingeProperties();

            RefreshHingePreview();
            GUILayout.Label(hingePreviewText, wrapLabel);

            bool existed = model.HasHinge(hingeName.Trim());
            GUI.enabled = hingeReady;
            if (GUILayout.Button(existed ? "Update the hinge and its joints" : "Create the hinge joints"))
                Request(MakeHinge);
            GUI.enabled = true;
            if (existed)
                GUILayout.Label("A hinge called \"" + hingeName.Trim() + "\" exists: the button replaces it.", wrapLabel);

            GUILayout.Label("Hinges of the object: " + model.HingeCount, boldLabel);
            for (int h = 0; h < model.HingeCount; h++)
            {
                VoxelHinge hinge = model.Hinges[h];
                GUILayout.Label(hinge.name + ": \"" + hinge.piece + "\" about (" + hinge.axisX.ToString("0.##") + ", " + hinge.axisY.ToString("0.##") + ", " + hinge.axisZ.ToString("0.##") + ") through \"" + hinge.center + "\"" + HingeSettings(hinge), wrapLabel);
                GUILayout.BeginHorizontal();
                string name = hinge.name;
                if (GUILayout.Button("Edit")) Request(() => EditHinge(name));
                if (GUILayout.Button("Select the piece")) Request(() => model.SelectLabel(model.FindHinge(name)?.piece, SelectionOp.Replace));
                if (GUILayout.Button("Delete"))
                    Request(() =>
                    {
                        EndStroke();
                        if (model.DeleteHinge(name))
                            status = "hinge \"" + name + "\" deleted (its joints stay, as ordinary joints)";
                    });
                GUILayout.EndHorizontal();
            }
            GUILayout.Label("The hinge joints are the joints with one end in the piece and one end outside it, so a joint that is added or cut there later is a hinge joint (or not) by itself; a joint across the frontier of two hinges belongs to the first one. The file keeps the hinge (labels, axis, the two points of the axis and the voxel pairs): the JSON Mesh Import Demo makes a hinge of each pair (two ball joints on the axis) instead of a rigid joint. Labels that are missing when the file is saved leave the hinge out of it, and the status line says so.", wrapLabel);
        }

        void SetHingeAxis(float x, float y, float z)
        {
            hingeAxisText[0] = x.ToString(CultureInfo.InvariantCulture);
            hingeAxisText[1] = y.ToString(CultureInfo.InvariantCulture);
            hingeAxisText[2] = z.ToString(CultureInfo.InvariantCulture);
        }

        // Puts the fields of an existing hinge in the tool.
        void EditHinge(string name)
        {
            VoxelHinge hinge = model.FindHinge(name);
            if (hinge == null)
                return;
            hingeName = hinge.name;
            hingePiece = hinge.piece;
            hingeCenter = hinge.center;
            hingeAxisText[0] = hinge.axisX.ToString("R", CultureInfo.InvariantCulture);
            hingeAxisText[1] = hinge.axisY.ToString("R", CultureInfo.InvariantCulture);
            hingeAxisText[2] = hinge.axisZ.ToString("R", CultureInfo.InvariantCulture);
            SetPropertyField(hingeStiffness, hinge.stiffness);
            SetPropertyField(hingeLinearFracture, hinge.linearFracture);
            SetPropertyField(hingeLinearYield, hinge.linearYield);
            SetPropertyField(hingeStretch, hinge.stretchLimit);
            SetPropertyField(hingeFriction, hinge.friction);
        }

        // Makes (or replaces) the hinge of the fields and joins the frontier of its piece where there is no joint yet: one undo step.
        void MakeHinge()
        {
            EndStroke();
            VoxelHinge hinge = ReadHingeFields(out string error);
            if (hinge == null)
            {
                status = "hinge not made: " + error;
                return;
            }
            if (!model.ResolveHinge(hinge, null, out _, out string problem))
            {
                status = "hinge not made: " + problem;
                return;
            }
            bool existed = model.HasHinge(hinge.name);
            model.BeginGroup();
            model.SetHinge(hinge, out _);
            int added = model.AddFrontierLinks(hinge.piece);
            model.EndGroup();
            partsText = "";
            VoxelHinge made = model.FindHinge(hinge.name);
            int joints = made != null && model.ResolveHinge(made, null, out VoxelObjectModel.HingeGeometry g, out _) ? g.links.Count : 0;
            status = "hinge \"" + hinge.name + "\" " + (existed ? "updated" : "made") + ": " + joints + " hinge joints at the frontier of \"" + hinge.piece + "\""
                + (added > 0 ? " (" + added + " of them new joints)" : "") + "; Ctrl+Z undoes it";
        }

        // The axis of every hinge as a line in the scene, with a small cross at the center voxel; found again when the object changes.
        void DrawHingeGizmos()
        {
            if (model.HingeCount == 0)
                return;
            if (hingeGizmoModel != model || hingeGizmoVersion != model.Version)
            {
                model.ResolveHinges(hingeGizmo, hingeProblemScratch);
                hingeGizmoModel = model;
                hingeGizmoVersion = model.Version;
            }
            float arm = 0.6f * model.voxelSize;
            foreach (KeyValuePair<VoxelHinge, VoxelObjectModel.HingeGeometry> pair in hingeGizmo)
            {
                VoxelObjectModel.HingeGeometry g = pair.Value;
                var a = new Vector3((float)g.point1X, (float)g.point1Y, (float)g.point1Z);
                var b = new Vector3((float)g.point2X, (float)g.point2Y, (float)g.point2Z);
                var center = new Vector3((float)g.centerX, (float)g.centerY, (float)g.centerZ);
                DrawWorldLine(a, b, HingeAxisColor, 3f);
                DrawWorldLine(center - Vector3.right * arm, center + Vector3.right * arm, HingeAxisColor, 2f);
                DrawWorldLine(center - Vector3.up * arm, center + Vector3.up * arm, HingeAxisColor, 2f);
                DrawWorldLine(center - Vector3.forward * arm, center + Vector3.forward * arm, HingeAxisColor, 2f);
            }
        }

        void DrawJointOptions()
        {
            GUILayout.Label("Connectivity of new voxels and of Rebuild: " + model.connectivity, wrapLabel);
            GUILayout.BeginHorizontal();
            foreach (int c in new[] { 6, 18, 26 })
            {
                if (GUILayout.Toggle(model.connectivity == c, c.ToString(), GUI.skin.button) && model.connectivity != c)
                {
                    int chosen = c;
                    Request(() => model.connectivity = chosen);
                }
            }
            GUILayout.EndHorizontal();
            GUILayout.Label("6: face neighbors. 18: and edge neighbors. 26: and corner neighbors.", wrapLabel);
            keepLongJoints = GUILayout.Toggle(keepLongJoints, "Rebuild keeps joints between voxels that are not neighbors");

            if (GUILayout.Button("Rebuild all joints with this connectivity"))
                Request(() =>
                {
                    EndStroke();
                    model.RebuildLinks(model.connectivity, out int added, out int removed, keepLongJoints);
                    status = "rebuilt the joints: " + added + " added, " + removed + " removed (" + model.LinkCount + " joints)";
                });
            if (GUILayout.Button("Remove all joints"))
                Request(() =>
                {
                    EndStroke();
                    int removed = model.RemoveAllLinks();
                    status = "removed " + removed + " joints";
                });
            if (GUILayout.Button("Count parts (groups of joined voxels)"))
                Request(() =>
                {
                    model.AnalyzeParts(out int parts, out int loose, out int largest);
                    partsText = parts + " parts, " + loose + " loose voxels, the largest part has " + largest + " voxels";
                    partsVersion = model.Version;
                });
            GUILayout.Label(partsText, wrapLabel);
        }

        void DrawViewOptions()
        {
            GUILayout.Label("Voxel size on the screen: " + (voxelScale * 100f).ToString("0") + "%");
            voxelScale = GUILayout.HorizontalSlider(voxelScale, 0.3f, 1f);
            showJoints = GUILayout.Toggle(showJoints, "Show joints");
            if (chunkMaterial == null)
            {
                GUILayout.Label("Smooth surface: not available (the package's block chunk shader is missing or not supported on this device).", wrapLabel);
            }
            else
            {
                if (GUILayout.Toggle(smoothSurface, "Smooth surface (draw the voxels with their chunks) (F)") != smoothSurface)
                    Request(ToggleSmoothSurface);
                if (smoothSurface)
                    GUILayout.Label(chunkVoxelCount + " of " + model.VoxelCount + " voxels have a chunk and are drawn with it, in the color of the voxel; the others (added here, or from a file without chunks) stay boxes of the size above. Picking with the mouse uses the whole cell.", wrapLabel);
            }
            if (jointsHidden)
                GUILayout.Label("There are more than " + MaxDrawnLinks + " joints: they are not drawn.", wrapLabel);
            showGrid = GUILayout.Toggle(showGrid, "Show the grid of the layer (add voxel tool)");
            shadows = GUILayout.Toggle(shadows, "Shadows");

            GUILayout.Label("Camera speed: " + moveSpeed.ToString("0.##") + " m/s (Shift: 3 times faster)");
            float logSpeed = Mathf.Log10(Mathf.Clamp(moveSpeed, MinMoveSpeed, MaxMoveSpeed));
            float newLogSpeed = GUILayout.HorizontalSlider(logSpeed, Mathf.Log10(MinMoveSpeed), Mathf.Log10(MaxMoveSpeed));
            if (newLogSpeed != logSpeed)
            {
                moveSpeed = Mathf.Clamp(Mathf.Pow(10f, newLogSpeed), MinMoveSpeed, MaxMoveSpeed);
                speedChosen = true;
            }
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Slower")) Request(() => ChangeSpeed(0.7f));
            if (GUILayout.Button("Faster")) Request(() => ChangeSpeed(1f / 0.7f));
            if (GUILayout.Button("Fit the object"))
                Request(() =>
                {
                    speedChosen = false;
                    FrameObject();
                });
            GUILayout.EndHorizontal();
            GUILayout.Label("The speed of W A S D Q E (Shift: 3 times that). The mouse wheel changes it too: up is faster. Frame (F) keeps the speed you set; Fit the object sets it from the size of the object again.", wrapLabel);
            if (GUILayout.Button("Frame the object (Home)")) Request(FrameObject);
        }

        void DrawChunkOptions()
        {
            GUILayout.Label("Bakes the smooth surface of the original mesh into the voxels that are here now, so that it fits the object after voxels were added or removed. The mesh that the object was made from: \"" + (string.IsNullOrEmpty(model.source) ? "unknown" : model.source) + "\" (the file stores its name only, not where it is, nor its scale and axes: give them as they were given to the voxelizer).", wrapLabel);
            GUILayout.Label("Path of the mesh (.stl or .obj):");
            GUI.SetNextControlName(MeshPathControl);
            meshPathField = GUILayout.TextField(meshPathField);
            GUILayout.BeginHorizontal();
            GUILayout.Label("Scale", GUILayout.Width(40f));
            GUI.SetNextControlName(MeshScaleControl);
            meshScaleField = GUILayout.TextField(meshScaleField, GUILayout.Width(70f));
            GUILayout.Label("Crease", GUILayout.Width(44f));
            GUI.SetNextControlName(CreaseControl);
            creaseField = GUILayout.TextField(creaseField, GUILayout.Width(50f));
            GUILayout.Label("Reach", GUILayout.Width(44f));
            GUI.SetNextControlName(ReachControl);
            reachField = GUILayout.TextField(reachField, GUILayout.Width(50f));
            GUILayout.EndHorizontal();
            meshZUp = GUILayout.Toggle(meshZUp, "The mesh is z-up (turn it to y-up, like the voxelizer's --zup-to-yup)");
            keepOtherChunks = GUILayout.Toggle(keepOtherChunks, "Keep the chunks of voxels that the mesh does not reach (merged or moved objects)");
            GUILayout.BeginHorizontal();
            GUILayout.Label("Threads", GUILayout.Width(56f));
            GUI.SetNextControlName(ThreadsControl);
            threadsField = GUILayout.TextField(threadsField, GUILayout.Width(50f));
            GUILayout.Label("(0: all but one of " + Environment.ProcessorCount + ")");
            GUILayout.EndHorizontal();
            GUILayout.Label("Scale: the factor the mesh was scaled by (the voxelizer's --scale). Crease: the angle, in degrees up to which edges are smoothed. Reach: the farthest, in cells, that the mesh of a removed voxel may be given away; 0 is no limit, so it always goes to the nearest voxel that is still present. Threads: the re-bake runs on other threads, so the editor stays usable; edits made meanwhile are not in the chunks.", wrapLabel);
            if (rebake != null)
            {
                GUILayout.Label("Re-baking: " + rebake.stage + " (" + rebake.stopwatch.Elapsed.TotalSeconds.ToString("0") + " s)", boldLabel);
                if (GUILayout.Button("Cancel the re-bake"))
                    Request(() =>
                    {
                        if (rebake != null)
                            rebake.cancel.Cancel();
                    });
            }
            else if (GUILayout.Button("Re-bake the chunks (Ctrl+Z undoes it)"))
            {
                Request(RebakeChunks);
            }
        }

        // A re-bake in the background: the mesh is read and baked on a thread of the pool (the baker uses more threads itself), the main thread only shows its stage and, when it is done, applies the result.
        sealed class RebakeJob
        {
            public readonly System.Threading.CancellationTokenSource cancel = new System.Threading.CancellationTokenSource();
            public readonly System.Diagnostics.Stopwatch stopwatch = System.Diagnostics.Stopwatch.StartNew();
            public System.Threading.Tasks.Task task;
            public volatile string stage = "reading the mesh";
            public VoxelObjectModel model;
            public int versionAtStart;
            public bool keepOthers;
            // what the thread leaves for the main thread
            public SmoothChunkResult result;
            public int triangleCount;
            public double readMilliseconds;
            public bool cancelled;
            public string error;
            public Exception exception;
        }

        void RebakeChunks()
        {
            EndStroke();
            if (rebake != null)
                return;
            string path = meshPathField.Trim();
            if (path.Length == 0)
            {
                status = "re-bake: type the path of the mesh the object was made from";
                return;
            }
            if (!File.Exists(path))
            {
                status = "re-bake: there is no file at " + path;
                return;
            }
            var culture = System.Globalization.CultureInfo.InvariantCulture;
            if (!float.TryParse(meshScaleField.Trim(), System.Globalization.NumberStyles.Float, culture, out float scale) || !(scale > 0f))
            {
                status = "re-bake: the scale must be a number above 0";
                return;
            }
            if (!float.TryParse(creaseField.Trim(), System.Globalization.NumberStyles.Float, culture, out float crease) || crease < 0f || crease > 180f)
            {
                status = "re-bake: the crease angle must be a number from 0 to 180";
                return;
            }
            if (!int.TryParse(reachField.Trim(), System.Globalization.NumberStyles.Integer, culture, out int reach) || reach < 0)
            {
                status = "re-bake: the reach must be a whole number, 0 or more";
                return;
            }
            if (!int.TryParse(threadsField.Trim(), System.Globalization.NumberStyles.Integer, culture, out int threads) || threads < 0)
            {
                status = "re-bake: the threads must be a whole number, 0 or more";
                return;
            }
            if (model.VoxelCount == 0)
            {
                status = "re-bake: there are no voxels";
                return;
            }
            if (threads == 0)
                threads = Math.Max(1, Environment.ProcessorCount - 1);

            // the thread gets a copy of everything it needs: the model belongs to the main thread
            var voxels = new List<VoxelCell>(model.Voxels);
            float originX = model.originX, originY = model.originY, originZ = model.originZ, voxelSize = model.voxelSize;
            bool zUp = meshZUp;
            var job = new RebakeJob { model = model, versionAtStart = model.Version, keepOthers = keepOtherChunks };
            var options = new SmoothChunkOptions { creaseDegrees = crease, maxReach = reach, maxThreads = threads, cancel = job.cancel.Token, progress = name => job.stage = name };
            job.task = System.Threading.Tasks.Task.Run(() =>
            {
                try
                {
                    var clock = System.Diagnostics.Stopwatch.StartNew();
                    float[] triangles = MeshFileReader.Read(path, scale, zUp);
                    job.readMilliseconds = clock.Elapsed.TotalMilliseconds;
                    job.triangleCount = triangles.Length / 9;
                    job.result = SmoothChunkBaker.Bake(triangles, originX, originY, originZ, voxelSize, voxels, options);
                }
                catch (OperationCanceledException)
                {
                    job.cancelled = true;
                }
                catch (Exception exception)
                {
                    Exception inner = exception;
                    while (inner is AggregateException aggregate && aggregate.InnerExceptions.Count > 0)
                        inner = aggregate.InnerExceptions[0];
                    if (inner is OperationCanceledException)
                    {
                        job.cancelled = true;
                    }
                    else
                    {
                        job.error = inner.Message;
                        job.exception = inner;
                    }
                }
            });
            rebake = job;
            status = "re-bake started on " + threads + " threads";
        }

        void FinishRebake()
        {
            RebakeJob job = rebake;
            rebake = null;
            job.cancel.Dispose();
            if (job.cancelled)
            {
                status = "re-bake cancelled; nothing was changed";
                return;
            }
            if (job.error != null)
            {
                if (job.exception != null)
                    Debug.LogException(job.exception);
                status = "re-bake failed: " + job.error;
                return;
            }
            if (job.model != model)
            {
                status = "re-bake finished after another object was loaded; its result was dropped";
                return;
            }
            SmoothChunkResult result = job.result;
            if (result == null || result.chunks.Count == 0)
            {
                status = "re-bake made no chunks (" + job.triangleCount + " triangles read); the mesh is probably not where the object is: check the scale and the z-up switch. Nothing was changed.";
                return;
            }

            bool editedMeanwhile = model.Version != job.versionAtStart;
            int changed = model.ReplaceChunks(result.chunks, job.keepOthers);
            status = "re-baked: " + result.Summary() + "; " + changed + " voxels got a different chunk. Time: mesh " + job.triangleCount + " triangles read in " + (job.readMilliseconds / 1000.0).ToString("0.00") + " s, bake " + result.TimingText()
                + (editedMeanwhile ? ". The object was edited meanwhile: the chunks are for the voxels as they were when the re-bake started" : "")
                + (!smoothSurface && chunkMaterial != null ? " (View > Smooth surface shows them)" : "");
        }

        void DrawFileOptions()
        {
            GUILayout.Label("Path of the file to save to (and to load or merge with the button next to Save):", wrapLabel);
            GUI.SetNextControlName(PathControl);
            pathField = GUILayout.TextField(pathField);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Save (Ctrl+S)")) Request(SaveRequested);
            if (GUILayout.Button(mergeMode ? "Merge this path" : "Load this path"))
                Request(() =>
                {
                    string path = pathField.Trim();
                    if (MayLoad("file:" + path))
                        LoadFile(path);
                });
            GUILayout.EndHorizontal();
            if (GUILayout.Button("New block (4 x 4 x 4 voxels)"))
                Request(() =>
                {
                    if (ConfirmDiscard("new"))
                        NewBlock();
                });

            if (GUILayout.Toggle(mergeMode, "Merge: add the object you pick to this one instead of replacing it") != mergeMode)
                Request(() => mergeMode = !mergeMode);
            if (mergeMode)
            {
                GUILayout.BeginHorizontal();
                foreach (VoxelObjectModel.MergePlacement placement in new[] { VoxelObjectModel.MergePlacement.AsSaved, VoxelObjectModel.MergePlacement.Beside, VoxelObjectModel.MergePlacement.OnTop })
                {
                    string title = placement == VoxelObjectModel.MergePlacement.AsSaved ? "As saved" : placement == VoxelObjectModel.MergePlacement.Beside ? "Beside" : "On top";
                    if (GUILayout.Toggle(mergePlacement == placement, title, GUI.skin.button) && mergePlacement != placement)
                    {
                        VoxelObjectModel.MergePlacement chosen = placement;
                        Request(() => mergePlacement = chosen);
                    }
                }
                GUILayout.EndHorizontal();
                if (GUILayout.Toggle(mergeJoin, "Join the new voxels to the voxels they touch (connectivity " + model.connectivity + ")") != mergeJoin)
                    Request(() => mergeJoin = !mergeJoin);
                GUILayout.Label("As saved: the object keeps its place in the world (cells that already have a voxel keep it). Beside: touching this object on the +x side. On top: touching it from above. The new voxels are selected: press G and drag to place them. Labels of the same name are merged, with their properties (this object's are kept where both have them), and the hinges come along. The voxel size must be the same.", wrapLabel);
            }

            GUILayout.Space(4f);
            GUILayout.Label("Objects of the sample (Resources/" + resourceFolder + "):", boldLabel);
            if (resourceNames.Length == 0)
                GUILayout.Label("none");
            foreach (string objectName in resourceNames)
            {
                string captured = objectName;
                if (GUILayout.Button(captured))
                    Request(() =>
                    {
                        if (MayLoad("resource:" + captured))
                            LoadResource(captured);
                    });
            }

            GUILayout.Space(4f);
            GUILayout.Label("Saved files (" + saveFolder + "):", boldLabel);
            if (savedNames.Length == 0)
                GUILayout.Label("none");
            foreach (string fileName in savedNames)
            {
                string path = Path.Combine(saveFolder, fileName);
                if (GUILayout.Button(fileName))
                    Request(() =>
                    {
                        if (MayLoad("file:" + path))
                            LoadFile(path);
                    });
            }
            if (GUILayout.Button("Refresh the lists")) Request(RefreshLists);
        }
    }
}
