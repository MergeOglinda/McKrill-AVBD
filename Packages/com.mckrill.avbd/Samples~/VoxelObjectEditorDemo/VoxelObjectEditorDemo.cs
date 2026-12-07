using System;
using System.Collections.Generic;
using System.IO;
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
        }

        enum Fold
        {
            ToolOptions,
            Joints,
            View,
            File,
            Help,
        }

        static readonly string[] ToolNames = { "1 Add voxel", "2 Remove voxel", "3 Joint", "4 Cut joint" };

        const string PathControl = "VoxelObjectEditorPath";
        const string SaveFolderName = "VoxelObjectEditorDemo";

        // The room in the buffers for what is drawn besides the model (the grid, the highlights), and the most joints that are drawn (a joint is a box).
        const int OverlayMax = 4096;
        const int MaxDrawnLinks = 300000;
        // With at most this many joints, the one under the mouse is looked for every frame in the cut joint tool; with more it is looked for at the click.
        const int HoverLinkMax = 20000;
        const float JointThickness = 0.14f; // of the voxel size

        static readonly Color VoxelColorA = new Color(0.62f, 0.70f, 0.82f);
        static readonly Color VoxelColorB = new Color(0.55f, 0.64f, 0.78f);
        static readonly Color JointColor = new Color(0.95f, 0.60f, 0.12f);
        static readonly Color GridColor = new Color(0.20f, 0.22f, 0.26f);
        static readonly Color GhostColor = new Color(0.25f, 0.90f, 0.35f);
        static readonly Color RemoveColor = new Color(0.95f, 0.25f, 0.20f);
        static readonly Color AnchorColor = new Color(0.95f, 0.25f, 0.85f);
        static readonly Color HoverColor = new Color(1.0f, 0.92f, 0.25f);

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
        int layer;                    // the layer (j) of the grid that clicks in empty space add voxels on
        VoxelCell anchor;             // the first voxel of a joint
        bool anchorSet;
        string partsText = "";
        int partsVersion = -1;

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
        int strokeAdded, strokeRemoved;
        Vector2 lastProcessedMouse;

        // Input, set in OnGUI and used in Update.
        Vector2 mouse;                // IMGUI coordinates: y down
        bool leftHeld, leftPressed, looking;
        bool typingInPath;            // the text field of the path has the keyboard focus (set in OnGUI)
        readonly HashSet<KeyCode> held = new HashSet<KeyCode>();
        Rect panelRect;
        Vector2 panelScroll;
        readonly bool[] foldOpen = { true, false, false, true, false };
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

        // Drawing.
        Material boxMaterial;
        Mesh cubeMesh;
        GameObject meshSource;
        GraphicsBuffer poseBuffer, instanceBuffer;
        BoxPose[] poses;
        BoxInstance[] instances;
        int modelCount, overlayCount;
        int builtVersion = -1;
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
            if (model != null && model.IsModified)
                Debug.LogWarning("Voxel Object Editor Demo: the object \"" + model.name + "\" has edits that were not saved.");
            EndStroke();
            ReleaseBuffers();
            if (meshSource != null) Destroy(meshSource);
            meshSource = null;
            cubeMesh = null;
            if (boxMaterial != null) Destroy(boxMaterial);
            boxMaterial = null;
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
        }

        void Update()
        {
            if (model == null)
                return;

            while (requests.Count > 0)
                requests.Dequeue()();

            if (partsVersion != model.Version)
                partsText = "";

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
            EndStroke();
            model = loaded;
            loadedPath = fromPath;
            pathField = fromPath ?? Path.Combine(saveFolder, objectName + ".json");
            overwriteKey = discardKey = null;
            ResetViewOfModel();
            status = "loaded " + label + ": " + model.VoxelCount + " voxels, " + model.LinkCount + " joints" + (message != null ? " (" + message + ")" : "");
        }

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
            tool = newTool;
            anchorSet = false;
        }

        void BeginStroke()
        {
            if (strokeOpen)
                return;
            strokeOpen = true;
            model.BeginGroup();
            strokeCells.Clear();
            strokeAdded = strokeRemoved = 0;
        }

        void EndStroke()
        {
            if (!strokeOpen)
                return;
            strokeOpen = false;
            model.EndGroup();
            strokeCells.Clear();
            if (strokeAdded > 0 || strokeRemoved > 0)
                status = (strokeAdded > 0 ? "added " + strokeAdded + " voxels" : "") + (strokeAdded > 0 && strokeRemoved > 0 ? ", " : "") + (strokeRemoved > 0 ? "removed " + strokeRemoved + " voxels" : "")
                    + " (" + model.VoxelCount + " voxels, " + model.LinkCount + " joints)";
        }

        void UpdateEditing()
        {
            hoverVoxel = hoverPlane = hoverLink = false;
            hoverText = "";
            bool usable = cam != null && !looking && !panelRect.Contains(mouse);
            Ray ray = default;
            if (usable)
            {
                ray = cam.ScreenPointToRay(new Vector3(mouse.x, Screen.height - mouse.y, 0f));
                ComputeHover(ray);
            }

            bool pressed = leftPressed;
            leftPressed = false;
            if (pressed && usable)
            {
                BeginStroke();
                ApplyTool(true, ray);
                lastProcessedMouse = mouse;
            }
            else if (leftHeld && strokeOpen && usable && (tool == Tool.AddVoxel || tool == Tool.RemoveVoxel) && (mouse - lastProcessedMouse).sqrMagnitude >= 9f)
            {
                ApplyTool(false, ray);
                lastProcessedMouse = mouse;
            }
            if (!leftHeld)
                EndStroke();
        }

        void ComputeHover(Ray ray)
        {
            Vector3 o = ray.origin, d = ray.direction;
            hoverVoxel = model.Raycast(o.x, o.y, o.z, d.x, d.y, d.z, 10000f, tool == Tool.AddVoxel ? strokeCells : null, out hoverHit, out hoverBefore);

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
                hoverText = "voxel " + hoverHit + ", " + CountLinksOf(hoverHit) + " joints";
            else if (hoverPlane)
                hoverText = "empty cell " + hoverPlaneCell;
            if (hoverLink)
                hoverText = "joint " + hoverLinkValue;
        }

        float JointPickRadius() => 0.12f * model.voxelSize;

        int CountLinksOf(VoxelCell cell)
        {
            int count = 0;
            foreach (VoxelCell offset in VoxelObjectModel.AllOffsets(26))
                if (model.HasLink(cell, cell + offset))
                    count++;
            return count;
        }

        bool TryGetAddTarget(out VoxelCell target)
        {
            if (hoverVoxel)
            {
                target = hoverBefore;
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
                    if (!TryGetAddTarget(out VoxelCell target))
                        return;
                    BrushRange(brush, out int low, out int high);
                    for (int i = low; i <= high; i++)
                        for (int j = low; j <= high; j++)
                            for (int k = low; k <= high; k++)
                            {
                                var cell = new VoxelCell(target.i + i, target.j + j, target.k + k);
                                if (model.AddVoxel(cell, joinNewVoxels))
                                {
                                    strokeCells.Add(cell);
                                    strokeAdded++;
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
            }
        }

        // The first click picks a voxel, the second one a neighbor of it: the joint between them is added, or removed if there is one. The second voxel is then the first of the next.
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
                status = "joint: now click a voxel next to " + clicked + " (face, edge or corner) to join the two, or to cut the joint they have";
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
                    status = "joint added between " + anchor + " and " + clicked;
                    anchor = clicked;
                    break;
                case LinkResult.NotNeighbors:
                    status = "joint: " + clicked + " is not next to " + anchor + ", so it is selected instead";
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
            moveSpeed = Mathf.Max(1f, radius * 1.5f);
            ApplyCamera();
        }

        Vector3 CellCorner(int i, int j, int k) => new Vector3(model.originX + i * model.voxelSize, model.originY + j * model.voxelSize, model.originZ + k * model.voxelSize);

        Vector3 CellCenter(VoxelCell cell) => new Vector3(
            model.originX + (cell.i + 0.5f) * model.voxelSize,
            model.originY + (cell.j + 0.5f) * model.voxelSize,
            model.originZ + (cell.k + 0.5f) * model.voxelSize);

        void MoveCamera()
        {
            if (cam == null || typingInPath)
                return;
            Quaternion rotation = Quaternion.Euler(pitch, yaw, 0f);
            Vector3 move = Vector3.zero;
            if (held.Contains(KeyCode.W)) move += rotation * Vector3.forward;
            if (held.Contains(KeyCode.S)) move -= rotation * Vector3.forward;
            if (held.Contains(KeyCode.D)) move += rotation * Vector3.right;
            if (held.Contains(KeyCode.A)) move -= rotation * Vector3.right;
            if (held.Contains(KeyCode.E)) move += Vector3.up;
            if (held.Contains(KeyCode.Q)) move -= Vector3.up;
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
            int n = 0;
            foreach (VoxelCell cell in model.Voxels)
                Put(n++, CellCenter(cell), Quaternion.identity, voxelBox, ((cell.i + cell.j + cell.k) & 1) == 0 ? VoxelColorA : VoxelColorB);

            if (linkCount > 0)
            {
                float thickness = size * JointThickness;
                foreach (VoxelLink link in model.Links)
                {
                    Vector3 a = CellCenter(link.a), b = CellCenter(link.b);
                    Vector3 delta = b - a;
                    Put(n++, (a + b) * 0.5f, Quaternion.FromToRotation(Vector3.right, delta), new Vector3(delta.magnitude, thickness, thickness), JointColor);
                }
            }

            modelCount = n;
            if (n > 0)
            {
                poseBuffer.SetData(poses, 0, 0, n);
                instanceBuffer.SetData(instances, 0, 0, n);
            }
            builtVersion = model.Version;
            builtScale = voxelScale;
            builtJoints = showJoints;
            forceRebuild = false;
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

                if (TryGetAddTarget(out VoxelCell target))
                {
                    BrushRange(brush, out int low, out int high);
                    for (int i = low; i <= high; i++)
                        for (int j = low; j <= high; j++)
                            for (int k = low; k <= high; k++)
                            {
                                var cell = new VoxelCell(target.i + i, target.j + j, target.k + k);
                                if (!model.Contains(cell))
                                    AddOverlay(CellCenter(cell), Quaternion.identity, enlarged, GhostColor);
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

            if (poseBuffer == null || forceRebuild || model.Version != builtVersion || !Mathf.Approximately(builtScale, voxelScale) || builtJoints != showJoints)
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

            bool overPanel = panelRect.Contains(e.mousePosition);
            DrawPanel();
            typingInPath = GUI.GetNameOfFocusedControl() == PathControl;
            if (typingInPath)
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
                // The wheel moves the camera forward and back. IMGUI gives the wheel as a delta of a few units per notch, positive when scrolled down.
                camPosition -= Quaternion.Euler(pitch, yaw, 0f) * Vector3.forward * (Mathf.Sign(e.delta.y) * moveSpeed * 0.25f);
            }
            else if (e.type == EventType.KeyDown && !typingInPath)
            {
                bool control = e.control || e.command;
                switch (e.keyCode)
                {
                    case KeyCode.Alpha1: Request(() => SetTool(Tool.AddVoxel)); break;
                    case KeyCode.Alpha2: Request(() => SetTool(Tool.RemoveVoxel)); break;
                    case KeyCode.Alpha3: Request(() => SetTool(Tool.Joint)); break;
                    case KeyCode.Alpha4: Request(() => SetTool(Tool.CutJoint)); break;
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
                    case KeyCode.F when !control: Request(FrameObject); break;
                    case KeyCode.Escape: Request(() => anchorSet = false); break;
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

        void DrawPanel()
        {
            const float margin = 8f;
            const float width = 360f;
            float scale = Mathf.Clamp(Screen.height / 800f, 1f, 2.5f);

            Matrix4x4 oldMatrix = GUI.matrix;
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));

            GUILayout.BeginArea(new Rect(margin, margin, width, Screen.height / scale - 2f * margin));
            GUILayout.BeginVertical(GUI.skin.box);
            panelScroll = GUILayout.BeginScrollView(panelScroll);

            GUILayout.Label("Voxel object editor", boldLabel);
            GUILayout.Label(model.name + (model.IsModified ? "  (unsaved edits)" : ""), boldLabel);
            GUILayout.Label(model.VoxelCount + " voxels, " + model.LinkCount + " joints, voxel " + model.voxelSize.ToString("0.###") + " m, connectivity " + model.connectivity);
            if (model.TryGetBounds(out VoxelCell min, out VoxelCell max))
                GUILayout.Label("size " + (max.i - min.i + 1) + " x " + (max.j - min.j + 1) + " x " + (max.k - min.k + 1) + " cells");
            else
                GUILayout.Label("the object is empty");
            GUILayout.Label(status, wrapLabel);
            GUILayout.Label(hoverText);

            GUILayout.Space(4f);
            GUILayout.Label("Left click:", boldLabel);
            GUILayout.BeginHorizontal();
            for (int i = 0; i < ToolNames.Length; i++)
            {
                if (GUILayout.Toggle(tool == (Tool)i, ToolNames[i], GUI.skin.button) && tool != (Tool)i)
                {
                    Tool chosen = (Tool)i;
                    Request(() => SetTool(chosen));
                }
            }
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            GUI.enabled = model.CanUndo;
            if (GUILayout.Button("Undo (Ctrl+Z)")) Request(DoUndo);
            GUI.enabled = model.CanRedo;
            if (GUILayout.Button("Redo (Ctrl+Y)")) Request(DoRedo);
            GUI.enabled = true;
            GUILayout.EndHorizontal();

            if (Foldout(Fold.ToolOptions, "Tool options"))
                DrawToolOptions();
            if (Foldout(Fold.Joints, "Joints of the whole object"))
                DrawJointOptions();
            if (Foldout(Fold.View, "View"))
                DrawViewOptions();
            if (Foldout(Fold.File, "Files: load, save, new"))
                DrawFileOptions();
            if (Foldout(Fold.Help, "Controls"))
                GUILayout.Label("Left click or drag: use the tool\nRight drag: look   W A S D Q E: move (Shift: faster)\nMouse wheel: forward and back\n1 2 3 4: tools   Ctrl+Z / Ctrl+Y: undo, redo   Ctrl+S: save\n[ and ] (or Page Down, Page Up): the layer of the grid   F: frame the object   Esc: clear the selected voxel", wrapLabel);

            GUILayout.EndScrollView();
            GUILayout.EndVertical();
            GUILayout.EndArea();

            if (Event.current.type == EventType.Repaint)
                panelRect = new Rect(0f, 0f, (width + 2f * margin) * scale, Screen.height);

            GUI.matrix = oldMatrix;
        }

        void DrawToolOptions()
        {
            if (tool == Tool.AddVoxel || tool == Tool.RemoveVoxel)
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
                GUILayout.Label("Click a voxel, then a voxel next to it (face, edge or corner): the two are joined, or the joint between them is cut if there is one. The second voxel is the start of the next joint. Esc or a click on the same voxel clears it.", wrapLabel);
            }
            else
            {
                GUILayout.Label("Click a joint to remove it. Joints are the orange bars between the voxels: draw the voxels smaller (View) to see them.", wrapLabel);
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

            if (GUILayout.Button("Rebuild all joints with this connectivity"))
                Request(() =>
                {
                    EndStroke();
                    model.RebuildLinks(model.connectivity, out int added, out int removed);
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
            if (jointsHidden)
                GUILayout.Label("There are more than " + MaxDrawnLinks + " joints: they are not drawn.", wrapLabel);
            showGrid = GUILayout.Toggle(showGrid, "Show the grid of the layer (add voxel tool)");
            shadows = GUILayout.Toggle(shadows, "Shadows");
            if (GUILayout.Button("Frame the object (F)")) Request(FrameObject);
        }

        void DrawFileOptions()
        {
            GUILayout.Label("Path of the file to save to (and to load with Load):", wrapLabel);
            GUI.SetNextControlName(PathControl);
            pathField = GUILayout.TextField(pathField);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Save (Ctrl+S)")) Request(SaveRequested);
            if (GUILayout.Button("Load this path"))
                Request(() =>
                {
                    string path = pathField.Trim();
                    if (ConfirmDiscard("file:" + path))
                        LoadFile(path);
                });
            GUILayout.EndHorizontal();
            if (GUILayout.Button("New block (4 x 4 x 4 voxels)"))
                Request(() =>
                {
                    if (ConfirmDiscard("new"))
                        NewBlock();
                });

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
                        if (ConfirmDiscard("resource:" + captured))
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
                        if (ConfirmDiscard("file:" + path))
                            LoadFile(path);
                    });
            }
            if (GUILayout.Button("Refresh the lists")) Request(RefreshLists);
        }
    }
}
