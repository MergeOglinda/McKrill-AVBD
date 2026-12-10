using System;
using System.Collections.Generic;

namespace McKrill.Avbd.Samples
{
    /// <summary>The integer index (i, j, k) of a voxel in the grid of a voxel object. Indices are not limited to the grid of the file: a voxel may be added at a negative index.</summary>
    public readonly struct VoxelCell : IEquatable<VoxelCell>, IComparable<VoxelCell>
    {
        public readonly int i, j, k;

        public VoxelCell(int i, int j, int k)
        {
            this.i = i;
            this.j = j;
            this.k = k;
        }

        public bool Equals(VoxelCell other) => i == other.i && j == other.j && k == other.k;
        public override bool Equals(object obj) => obj is VoxelCell other && Equals(other);

        public override int GetHashCode()
        {
            unchecked
            {
                return (i * 73856093) ^ (j * 19349663) ^ (k * 83492791);
            }
        }

        /// <summary>The order of the voxels in a file: by i, then j, then k.</summary>
        public int CompareTo(VoxelCell other)
        {
            if (i != other.i) return i < other.i ? -1 : 1;
            if (j != other.j) return j < other.j ? -1 : 1;
            if (k != other.k) return k < other.k ? -1 : 1;
            return 0;
        }

        public static VoxelCell operator +(VoxelCell a, VoxelCell b) => new VoxelCell(a.i + b.i, a.j + b.j, a.k + b.k);

        /// <summary>True when the two cells share a face, an edge or a corner (they differ by at most 1 along every axis and are not the same cell).</summary>
        public bool IsNeighborOf(VoxelCell other)
        {
            int di = Math.Abs(i - other.i), dj = Math.Abs(j - other.j), dk = Math.Abs(k - other.k);
            return di <= 1 && dj <= 1 && dk <= 1 && (di + dj + dk) > 0;
        }

        public override string ToString() => "(" + i + ", " + j + ", " + k + ")";
    }

    /// <summary>
    /// The smooth surface of one voxel, a chunk of the optional arrays of a file made with <c>--smooth</c>: <see cref="positions"/> and <see cref="normals"/> are three floats
    /// for each vertex, relative to the center of the voxel in the units of the file, and <see cref="triangles"/> three vertex numbers (counted from the chunk's first vertex) for
    /// each triangle. The editor does not draw or change it, it only carries it from the file it loaded to the file it saves.
    /// </summary>
    public sealed class VoxelChunk
    {
        public readonly float[] positions, normals;
        public readonly int[] triangles;

        public VoxelChunk(float[] positions, float[] normals, int[] triangles)
        {
            this.positions = positions;
            this.normals = normals;
            this.triangles = triangles;
        }

        public int VertexCount => positions.Length / 3;
        public int TriangleCount => triangles.Length / 3;
    }

    /// <summary>A joint between two voxels, neighbors or not. The pair is unordered: (a, b) and (b, a) are the same joint.</summary>
    public readonly struct VoxelLink : IEquatable<VoxelLink>
    {
        public readonly VoxelCell a, b;

        public VoxelLink(VoxelCell x, VoxelCell y)
        {
            // The smaller cell is a, so that equal joints are equal values and the file order of a joint is the order of its voxels.
            if (x.CompareTo(y) <= 0)
            {
                a = x;
                b = y;
            }
            else
            {
                a = y;
                b = x;
            }
        }

        public bool Equals(VoxelLink other) => a.Equals(other.a) && b.Equals(other.b);
        public override bool Equals(object obj) => obj is VoxelLink other && Equals(other);

        public override int GetHashCode()
        {
            unchecked
            {
                return a.GetHashCode() * 31 + b.GetHashCode();
            }
        }

        public override string ToString() => a + " - " + b;
    }

    /// <summary>How <see cref="VoxelObjectModel.ApplySelection"/> combines cells with the selection.</summary>
    public enum SelectionOp
    {
        Replace, // the cells are the new selection
        Add,
        Remove,
        Toggle,
    }

    /// <summary>What <see cref="VoxelObjectModel.AddLink"/> did.</summary>
    public enum LinkResult
    {
        Added,
        AlreadyLinked,
        MissingVoxel,
        SameVoxel, // a joint needs two different voxels
    }

    /// <summary>
    /// The voxels and joints of an object, and the edits of the editor: add or remove a voxel (with or without joints to its neighbors), add or remove a joint,
    /// rebuild all joints for a connectivity, a selection of voxels, and named labels on sets of voxels, with undo and redo (not for the selection). It does not use the Unity engine, so the code can be read (and tested) on its own.
    ///
    /// The object is a set of cells and a set of joints between cells. A joint is stored as the pair of its two cells, not as voxel numbers, so removing a voxel
    /// removes its joints and nothing renumbers: numbers exist only in the file (see <see cref="VoxelObjectFile"/>). A joint joins any two different voxels:
    /// usually two that share a face, an edge or a corner, but also two that are far apart (a rod or a rope between parts of the object). The world position of the center of a voxel is <c>origin + (i + 0.5, j + 0.5, k + 0.5) * voxelSize</c>, as in the file.
    /// </summary>
    public sealed class VoxelObjectModel
    {
        /// <summary>The most edits that undo remembers (an edit is one click, or one stroke of the mouse).</summary>
        public const int MaxUndoGroups = 200;

        // The offsets of the neighbors for the three connectivities of the file: faces (6), faces and edges (18), faces, edges and corners (26).
        // "Half" lists have one of each pair of opposite offsets, so a pass over all voxels finds every pair once.
        static readonly VoxelCell[] allOffsets6 = BuildOffsets(6, false);
        static readonly VoxelCell[] allOffsets18 = BuildOffsets(18, false);
        static readonly VoxelCell[] allOffsets26 = BuildOffsets(26, false);
        static readonly VoxelCell[] halfOffsets6 = BuildOffsets(6, true);
        static readonly VoxelCell[] halfOffsets18 = BuildOffsets(18, true);
        static readonly VoxelCell[] halfOffsets26 = BuildOffsets(26, true);

        public static bool IsValidConnectivity(int connectivity) => connectivity == 6 || connectivity == 18 || connectivity == 26;

        /// <summary>All the offsets to the neighbors of a voxel for the connectivity 6, 18 or 26.</summary>
        public static VoxelCell[] AllOffsets(int connectivity) => connectivity == 6 ? allOffsets6 : connectivity == 18 ? allOffsets18 : allOffsets26;

        static VoxelCell[] HalfOffsets(int connectivity) => connectivity == 6 ? halfOffsets6 : connectivity == 18 ? halfOffsets18 : halfOffsets26;

        static VoxelCell[] BuildOffsets(int connectivity, bool halfOnly)
        {
            int mostAxes = connectivity == 6 ? 1 : connectivity == 18 ? 2 : 3; // how many of the three offsets may be non-zero: face 1, edge 2, corner 3
            var list = new List<VoxelCell>();
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dz = -1; dz <= 1; dz++)
                    {
                        int axes = (dx != 0 ? 1 : 0) + (dy != 0 ? 1 : 0) + (dz != 0 ? 1 : 0);
                        if (axes == 0 || axes > mostAxes)
                            continue;
                        bool positiveHalf = dx > 0 || (dx == 0 && (dy > 0 || (dy == 0 && dz > 0)));
                        if (halfOnly && !positiveHalf)
                            continue;
                        list.Add(new VoxelCell(dx, dy, dz));
                    }
            return list.ToArray();
        }

        // ---- the object ----------------------------------------------------------------------------------

        /// <summary>The name shown in the editor (the file name).</summary>
        public string name = "object";

        /// <summary>The <c>source</c> of the file (the mesh it was made from), kept so that a saved file says where the object came from.</summary>
        public string source = "";

        /// <summary>The edge of a voxel in meters.</summary>
        public float voxelSize = 0.25f;

        /// <summary>The position of the corner of the cell (0, 0, 0).</summary>
        public float originX, originY, originZ;

        /// <summary>6, 18 or 26: which neighbors a new voxel is joined to, and which pairs <see cref="RebuildLinks"/> joins. Written to the file.</summary>
        public int connectivity = 6;

        /// <summary>The <c>surface</c> of the file (how the voxelizer decided that a cell is inside), kept as it was.</summary>
        public string surface = "center";

        readonly HashSet<VoxelCell> voxels = new HashSet<VoxelCell>();
        readonly HashSet<VoxelLink> links = new HashSet<VoxelLink>();
        // The voxels that each voxel is joined to, kept with the joints: a joint can reach any voxel, so the joints of a voxel cannot be found by looking at the cells around it.
        readonly Dictionary<VoxelCell, HashSet<VoxelCell>> partners = new Dictionary<VoxelCell, HashSet<VoxelCell>>();

        // The chunks of the loaded file, by the cell of their voxel. An edit does not touch them: a chunk is saved with the voxel at its cell if there is one when the file is
        // written, so a voxel that was removed loses its chunk (and gets it back if the removal is undone, or if a voxel is added again at the cell: it is the same piece of the mesh).
        readonly Dictionary<VoxelCell, VoxelChunk> chunks = new Dictionary<VoxelCell, VoxelChunk>();

        public int VoxelCount => voxels.Count;
        public int LinkCount => links.Count;
        public IReadOnlyCollection<VoxelCell> Voxels => voxels;
        public IReadOnlyCollection<VoxelLink> Links => links;

        public bool Contains(VoxelCell cell) => voxels.Contains(cell);
        public bool HasLink(VoxelCell a, VoxelCell b) => links.Contains(new VoxelLink(a, b));

        /// <summary>The number of joints that end at the voxel (0 for a cell without a voxel).</summary>
        public int LinkCountOf(VoxelCell cell) => partners.TryGetValue(cell, out HashSet<VoxelCell> set) ? set.Count : 0;

        /// <summary>The number of joints between voxels that are not neighbors (they do not share a face, an edge or a corner). It walks over every joint.</summary>
        public int CountLongLinks()
        {
            int count = 0;
            foreach (VoxelLink link in links)
                if (!link.a.IsNeighborOf(link.b))
                    count++;
            return count;
        }

        /// <summary>Counts every change (also undo and redo), so that a view can tell that it must be rebuilt.</summary>
        public int Version { get; private set; }

        int savedVersion;

        /// <summary>True when the object differs from what was loaded or saved last.</summary>
        public bool IsModified => Version != savedVersion;

        public void MarkSaved() => savedVersion = Version;

        // The bounding box of the cells, found when it is asked for after a change.
        bool boundsDirty = true;
        bool hasBounds;
        VoxelCell boundsMin, boundsMax;

        /// <summary>The lowest and highest index of the voxels along each axis. False when there are no voxels.</summary>
        public bool TryGetBounds(out VoxelCell min, out VoxelCell max)
        {
            if (boundsDirty)
            {
                hasBounds = voxels.Count > 0;
                if (hasBounds)
                {
                    int i0 = int.MaxValue, j0 = int.MaxValue, k0 = int.MaxValue, i1 = int.MinValue, j1 = int.MinValue, k1 = int.MinValue;
                    foreach (VoxelCell c in voxels)
                    {
                        if (c.i < i0) i0 = c.i;
                        if (c.j < j0) j0 = c.j;
                        if (c.k < k0) k0 = c.k;
                        if (c.i > i1) i1 = c.i;
                        if (c.j > j1) j1 = c.j;
                        if (c.k > k1) k1 = c.k;
                    }
                    boundsMin = new VoxelCell(i0, j0, k0);
                    boundsMax = new VoxelCell(i1, j1, k1);
                }
                boundsDirty = false;
            }
            min = boundsMin;
            max = boundsMax;
            return hasBounds;
        }

        // ---- changes without history (loading, and what undo and redo replay) ---------------------------

        bool AddVoxelRaw(VoxelCell cell)
        {
            if (!voxels.Add(cell))
                return false;
            boundsDirty = true;
            Version++;
            return true;
        }

        bool RemoveVoxelRaw(VoxelCell cell)
        {
            if (!voxels.Remove(cell))
                return false;
            if (selection.Remove(cell))
                SelectionVersion++;
            boundsDirty = true;
            Version++;
            return true;
        }

        bool AddLinkRaw(VoxelLink link)
        {
            if (!links.Add(link))
                return false;
            Partners(link.a).Add(link.b);
            Partners(link.b).Add(link.a);
            Version++;
            return true;
        }

        bool RemoveLinkRaw(VoxelLink link)
        {
            if (!links.Remove(link))
                return false;
            ForgetPartner(link.a, link.b);
            ForgetPartner(link.b, link.a);
            Version++;
            return true;
        }

        HashSet<VoxelCell> Partners(VoxelCell cell)
        {
            if (!partners.TryGetValue(cell, out HashSet<VoxelCell> set))
                partners[cell] = set = new HashSet<VoxelCell>();
            return set;
        }

        void ForgetPartner(VoxelCell cell, VoxelCell other)
        {
            if (partners.TryGetValue(cell, out HashSet<VoxelCell> set) && set.Remove(other) && set.Count == 0)
                partners.Remove(cell);
        }

        /// <summary>Adds a voxel without recording it in the history. For loading a file.</summary>
        public bool AddVoxelUnrecorded(VoxelCell cell) => AddVoxelRaw(cell);

        /// <summary>Adds a joint between two voxels without recording it in the history and without any check but that both voxels exist and are different. For loading a file.</summary>
        public bool AddLinkUnrecorded(VoxelCell a, VoxelCell b) => voxels.Contains(a) && voxels.Contains(b) && !a.Equals(b) && AddLinkRaw(new VoxelLink(a, b));

        /// <summary>Gives the voxel at the cell the chunk of the file. For loading a file; false if there is no voxel at the cell.</summary>
        public bool SetChunkUnrecorded(VoxelCell cell, VoxelChunk chunk)
        {
            if (!voxels.Contains(cell) || chunk == null)
                return false;
            chunks[cell] = chunk;
            return true;
        }

        /// <summary>The chunk that the voxel at the cell would be saved with: null if there is none or if there is no voxel at the cell.</summary>
        public VoxelChunk ChunkOf(VoxelCell cell) => voxels.Contains(cell) && chunks.TryGetValue(cell, out VoxelChunk chunk) ? chunk : null;

        /// <summary>The number of voxels that have a chunk now (those of the file that were not removed). It walks over every chunk.</summary>
        public int CountChunks()
        {
            int count = 0;
            foreach (VoxelCell cell in chunks.Keys)
                if (voxels.Contains(cell))
                    count++;
            return count;
        }

        /// <summary>Forgets undo and redo and takes the present state as the saved one. Called after loading.</summary>
        public void ResetHistory()
        {
            undoStack.Clear();
            redoStack.Clear();
            open = null;
            depth = 0;
            savedVersion = Version;
        }

        // ---- history -------------------------------------------------------------------------------------

        enum OpKind
        {
            AddVoxel,
            RemoveVoxel,
            AddLink,
            RemoveLink,
            Links, // many joints at once (rebuild, remove all), as the two lists of the joints that were added and removed
            LabelCreate,
            LabelDelete, // with the cells it had and its place in the list, so that undo brings it back as it was
            LabelRename,
            LabelCells,  // cells added to a label (flag true) or taken from it (flag false); only the cells that changed
        }

        struct Op
        {
            public OpKind kind;
            public VoxelCell a, b;
            public VoxelLink[] added, removed;
            public int connectivityBefore, connectivityAfter;
            public string label, label2;
            public VoxelCell[] cells;
            public bool flag;
            public int index;
        }

        sealed class Group
        {
            public readonly List<Op> ops = new List<Op>();
        }

        readonly List<Group> undoStack = new List<Group>();
        readonly List<Group> redoStack = new List<Group>();
        Group open;
        int depth;

        public bool CanUndo => depth == 0 && undoStack.Count > 0;
        public bool CanRedo => depth == 0 && redoStack.Count > 0;

        /// <summary>
        /// Starts a group of edits that undo takes back together (a stroke of the mouse). Calls nest: only the outermost pair counts. Every edit method opens a group of its
        /// own when none is open.
        /// </summary>
        public void BeginGroup()
        {
            if (depth++ == 0)
                open = new Group();
        }

        /// <summary>Ends the group. A group in which nothing changed is not remembered.</summary>
        public void EndGroup()
        {
            if (depth == 0)
                return;
            if (--depth > 0)
                return;
            if (open.ops.Count > 0)
            {
                undoStack.Add(open);
                if (undoStack.Count > MaxUndoGroups)
                    undoStack.RemoveAt(0);
                redoStack.Clear();
            }
            open = null;
        }

        void Record(Op op) => open.ops.Add(op);

        void Apply(Op op, bool forward)
        {
            switch (op.kind)
            {
                case OpKind.AddVoxel:
                    if (forward) AddVoxelRaw(op.a); else RemoveVoxelRaw(op.a);
                    break;
                case OpKind.RemoveVoxel:
                    if (forward) RemoveVoxelRaw(op.a); else AddVoxelRaw(op.a);
                    break;
                case OpKind.AddLink:
                {
                    var link = new VoxelLink(op.a, op.b);
                    if (forward) AddLinkRaw(link); else RemoveLinkRaw(link);
                    break;
                }
                case OpKind.RemoveLink:
                {
                    var link = new VoxelLink(op.a, op.b);
                    if (forward) RemoveLinkRaw(link); else AddLinkRaw(link);
                    break;
                }
                case OpKind.Links:
                {
                    VoxelLink[] toAdd = forward ? op.added : op.removed;
                    VoxelLink[] toRemove = forward ? op.removed : op.added;
                    foreach (VoxelLink link in toRemove)
                        RemoveLinkRaw(link);
                    foreach (VoxelLink link in toAdd)
                        AddLinkRaw(link);
                    connectivity = forward ? op.connectivityAfter : op.connectivityBefore;
                    break;
                }
                case OpKind.LabelCreate:
                    if (forward) LabelCreateRaw(op.label, -1); else LabelDeleteRaw(op.label);
                    break;
                case OpKind.LabelDelete:
                    if (forward)
                    {
                        LabelDeleteRaw(op.label);
                    }
                    else
                    {
                        LabelCreateRaw(op.label, op.index);
                        LabelCellsRaw(op.label, op.cells, true);
                    }
                    break;
                case OpKind.LabelRename:
                    if (forward) LabelRenameRaw(op.label, op.label2); else LabelRenameRaw(op.label2, op.label);
                    break;
                case OpKind.LabelCells:
                    LabelCellsRaw(op.label, op.cells, forward ? op.flag : !op.flag);
                    break;
            }
        }

        /// <summary>Takes back the last edit. False when there is none.</summary>
        public bool Undo()
        {
            if (!CanUndo)
                return false;
            Group group = undoStack[undoStack.Count - 1];
            undoStack.RemoveAt(undoStack.Count - 1);
            for (int n = group.ops.Count - 1; n >= 0; n--)
                Apply(group.ops[n], false);
            redoStack.Add(group);
            return true;
        }

        /// <summary>Repeats the edit that was taken back last. False when there is none.</summary>
        public bool Redo()
        {
            if (!CanRedo)
                return false;
            Group group = redoStack[redoStack.Count - 1];
            redoStack.RemoveAt(redoStack.Count - 1);
            for (int n = 0; n < group.ops.Count; n++)
                Apply(group.ops[n], true);
            undoStack.Add(group);
            return true;
        }

        // ---- edits ---------------------------------------------------------------------------------------

        /// <summary>
        /// Adds a voxel. With <paramref name="joinNeighbors"/> it is also joined to the voxels next to it that the <see cref="connectivity"/> says (face neighbors for 6,
        /// plus edge neighbors for 18, plus corner neighbors for 26). False when there already is a voxel at the cell.
        /// </summary>
        public bool AddVoxel(VoxelCell cell, bool joinNeighbors)
        {
            BeginGroup();
            bool added = AddVoxelRaw(cell);
            if (added)
            {
                Record(new Op { kind = OpKind.AddVoxel, a = cell });
                if (joinNeighbors)
                {
                    foreach (VoxelCell offset in AllOffsets(connectivity))
                    {
                        VoxelCell neighbor = cell + offset;
                        if (!voxels.Contains(neighbor))
                            continue;
                        var link = new VoxelLink(cell, neighbor);
                        if (AddLinkRaw(link))
                            Record(new Op { kind = OpKind.AddLink, a = link.a, b = link.b });
                    }
                }
            }
            EndGroup();
            return added;
        }

        /// <summary>Removes a voxel and every joint that ends at it. Returns the number of joints removed, or -1 when there was no voxel at the cell.</summary>
        public int RemoveVoxel(VoxelCell cell)
        {
            if (!voxels.Contains(cell))
                return -1;
            BeginGroup();
            int removedLinks = 0;
            if (partners.TryGetValue(cell, out HashSet<VoxelCell> joined))
            {
                var others = new List<VoxelCell>(joined); // the set changes as the joints go
                others.Sort();
                foreach (VoxelCell other in others)
                {
                    var link = new VoxelLink(cell, other);
                    if (RemoveLinkRaw(link))
                    {
                        Record(new Op { kind = OpKind.RemoveLink, a = link.a, b = link.b });
                        removedLinks++;
                    }
                }
            }
            foreach (string label in labelNames)
            {
                if (!labelCells[label].Contains(cell))
                    continue;
                var one = new[] { cell };
                LabelCellsRaw(label, one, false);
                Record(new Op { kind = OpKind.LabelCells, label = label, cells = one, flag = false });
            }
            RemoveVoxelRaw(cell);
            Record(new Op { kind = OpKind.RemoveVoxel, a = cell });
            EndGroup();
            return removedLinks;
        }

        /// <summary>Adds a joint between two different voxels, whether or not they touch.</summary>
        public LinkResult AddLink(VoxelCell a, VoxelCell b)
        {
            if (!voxels.Contains(a) || !voxels.Contains(b))
                return LinkResult.MissingVoxel;
            if (a.Equals(b))
                return LinkResult.SameVoxel;
            var link = new VoxelLink(a, b);
            if (links.Contains(link))
                return LinkResult.AlreadyLinked;
            BeginGroup();
            AddLinkRaw(link);
            Record(new Op { kind = OpKind.AddLink, a = link.a, b = link.b });
            EndGroup();
            return LinkResult.Added;
        }

        /// <summary>Removes the joint between two voxels. False when there is none.</summary>
        public bool RemoveLink(VoxelCell a, VoxelCell b)
        {
            var link = new VoxelLink(a, b);
            if (!links.Contains(link))
                return false;
            BeginGroup();
            RemoveLinkRaw(link);
            Record(new Op { kind = OpKind.RemoveLink, a = link.a, b = link.b });
            EndGroup();
            return true;
        }

        /// <summary>
        /// Replaces the joints between neighbors by the joints of a connectivity: each voxel is joined to the voxels that share a face (6), a face or an edge (18) or a face, an edge or a corner (26).
        /// With <paramref name="keepLongLinks"/> (the default) the joints between voxels that are not neighbors stay as they are; without it they go too, and every joint is the connectivity's.
        /// The connectivity becomes the one of the object. One edit for undo. Returns the number of joints added and removed.
        /// </summary>
        public void RebuildLinks(int newConnectivity, out int added, out int removed, bool keepLongLinks = true)
        {
            added = removed = 0;
            if (!IsValidConnectivity(newConnectivity))
                return;

            var wanted = new HashSet<VoxelLink>();
            foreach (VoxelCell cell in voxels)
                foreach (VoxelCell offset in HalfOffsets(newConnectivity))
                {
                    VoxelCell neighbor = cell + offset;
                    if (voxels.Contains(neighbor))
                        wanted.Add(new VoxelLink(cell, neighbor));
                }

            var toAdd = new List<VoxelLink>();
            foreach (VoxelLink link in wanted)
                if (!links.Contains(link))
                    toAdd.Add(link);
            var toRemove = new List<VoxelLink>();
            foreach (VoxelLink link in links)
                if (!wanted.Contains(link) && !(keepLongLinks && !link.a.IsNeighborOf(link.b)))
                    toRemove.Add(link);

            ApplyBulk(toAdd.ToArray(), toRemove.ToArray(), newConnectivity);
            added = toAdd.Count;
            removed = toRemove.Count;
        }

        /// <summary>Removes every joint (the voxels become free bodies). One edit for undo. Returns the number removed.</summary>
        public int RemoveAllLinks()
        {
            if (links.Count == 0)
                return 0;
            var all = new VoxelLink[links.Count];
            links.CopyTo(all);
            ApplyBulk(new VoxelLink[0], all, connectivity);
            return all.Length;
        }

        void ApplyBulk(VoxelLink[] toAdd, VoxelLink[] toRemove, int newConnectivity)
        {
            if (toAdd.Length == 0 && toRemove.Length == 0 && newConnectivity == connectivity)
                return;
            BeginGroup();
            var op = new Op { kind = OpKind.Links, added = toAdd, removed = toRemove, connectivityBefore = connectivity, connectivityAfter = newConnectivity };
            Apply(op, true);
            Record(op);
            EndGroup();
        }

        // ---- selection -----------------------------------------------------------------------------------
        // The selection is a set of voxels for the editor's tools. It is not part of the object: it is not saved and undo does not touch it
        // (removing a voxel takes it out of the selection).

        readonly HashSet<VoxelCell> selection = new HashSet<VoxelCell>();

        public IReadOnlyCollection<VoxelCell> Selection => selection;
        public int SelectedCount => selection.Count;
        public bool IsSelected(VoxelCell cell) => selection.Contains(cell);

        /// <summary>Counts every change of the selection, so that a view can tell that it must be redrawn.</summary>
        public int SelectionVersion { get; private set; }

        public void ClearSelection()
        {
            if (selection.Count == 0)
                return;
            selection.Clear();
            SelectionVersion++;
        }

        /// <summary>Combines cells with the selection. Cells without a voxel are skipped. Returns how many cells changed their state (for <see cref="SelectionOp.Replace"/>, the cells selected).</summary>
        public int ApplySelection(IEnumerable<VoxelCell> cells, SelectionOp op)
        {
            if (op == SelectionOp.Replace)
            {
                ClearSelection();
                op = SelectionOp.Add;
            }
            int changed = 0;
            foreach (VoxelCell cell in cells)
            {
                if (!voxels.Contains(cell))
                    continue;
                bool did = op == SelectionOp.Add ? selection.Add(cell) : op == SelectionOp.Remove ? selection.Remove(cell) : (selection.Remove(cell) || selection.Add(cell));
                if (did)
                    changed++;
            }
            if (changed > 0)
                SelectionVersion++;
            return changed;
        }

        public void SelectAll() => ApplySelection(voxels, SelectionOp.Replace);

        public void InvertSelection()
        {
            var rest = new List<VoxelCell>();
            foreach (VoxelCell cell in voxels)
                if (!selection.Contains(cell))
                    rest.Add(cell);
            ApplySelection(rest, SelectionOp.Replace);
        }

        /// <summary>Adds the voxels that share a face with a selected voxel.</summary>
        public int GrowSelection()
        {
            var added = new List<VoxelCell>();
            foreach (VoxelCell cell in selection)
                foreach (VoxelCell offset in allOffsets6)
                {
                    VoxelCell neighbor = cell + offset;
                    if (voxels.Contains(neighbor) && !selection.Contains(neighbor))
                        added.Add(neighbor);
                }
            return ApplySelection(added, SelectionOp.Add);
        }

        /// <summary>Takes out the selected voxels that have a face neighbor that is not selected (a cell without a voxel is not selected either).</summary>
        public int ShrinkSelection()
        {
            var edge = new List<VoxelCell>();
            foreach (VoxelCell cell in selection)
                foreach (VoxelCell offset in allOffsets6)
                    if (!selection.Contains(cell + offset))
                    {
                        edge.Add(cell);
                        break;
                    }
            return ApplySelection(edge, SelectionOp.Remove);
        }

        /// <summary>Combines the voxel and every voxel that is joined to it, directly or through other voxels, with the selection: the part it belongs to.</summary>
        public int SelectConnected(VoxelCell start, SelectionOp op)
        {
            if (!voxels.Contains(start))
                return 0;
            var part = new List<VoxelCell> { start };
            var seen = new HashSet<VoxelCell> { start };
            for (int n = 0; n < part.Count; n++)
                if (partners.TryGetValue(part[n], out HashSet<VoxelCell> joined))
                    foreach (VoxelCell other in joined)
                        if (seen.Add(other))
                            part.Add(other);
            return ApplySelection(part, op);
        }

        /// <summary>Adds the voxels that have no joint to the selection. Returns how many were not selected before.</summary>
        public int SelectLoose()
        {
            var loose = new List<VoxelCell>();
            foreach (VoxelCell cell in voxels)
                if (!partners.ContainsKey(cell))
                    loose.Add(cell);
            return ApplySelection(loose, SelectionOp.Add);
        }

        /// <summary>Removes the selected voxels and their joints and labels, as one edit. Returns how many voxels were removed.</summary>
        public int RemoveSelectedVoxels()
        {
            var chosen = new List<VoxelCell>(selection);
            BeginGroup();
            int removed = 0;
            foreach (VoxelCell cell in chosen)
                if (RemoveVoxel(cell) >= 0)
                    removed++;
            EndGroup();
            return removed;
        }

        // ---- labels --------------------------------------------------------------------------------------
        // A label is a name and a set of voxels. A voxel can have any number of labels. The labels are in the file (see VoxelObjectFile), in the order of creation.

        public const int MaxLabelNameLength = 64;

        readonly List<string> labelNames = new List<string>();
        readonly Dictionary<string, HashSet<VoxelCell>> labelCells = new Dictionary<string, HashSet<VoxelCell>>();

        public IReadOnlyList<string> LabelNames => labelNames;
        public bool HasLabel(string label) => label != null && labelCells.ContainsKey(label);
        public int LabelVoxelCount(string label) => label != null && labelCells.TryGetValue(label, out HashSet<VoxelCell> set) ? set.Count : 0;
        public bool CellHasLabel(VoxelCell cell, string label) => label != null && labelCells.TryGetValue(label, out HashSet<VoxelCell> set) && set.Contains(cell);

        /// <summary>The voxels of a label (an empty collection for a label that does not exist).</summary>
        public IReadOnlyCollection<VoxelCell> LabelVoxels(string label) => label != null && labelCells.TryGetValue(label, out HashSet<VoxelCell> set) ? set : (IReadOnlyCollection<VoxelCell>)Array.Empty<VoxelCell>();

        /// <summary>Fills <paramref name="into"/> with the labels of a voxel, in the order of the list.</summary>
        public void GetLabelsOf(VoxelCell cell, List<string> into)
        {
            into.Clear();
            foreach (string label in labelNames)
                if (labelCells[label].Contains(cell))
                    into.Add(label);
        }

        /// <summary>A label name is 1 to 64 characters, with no space at either end and no control characters.</summary>
        public static bool IsValidLabelName(string name, out string error)
        {
            error = null;
            if (string.IsNullOrEmpty(name))
                error = "the label name is empty";
            else if (name.Length > MaxLabelNameLength)
                error = "the label name is longer than " + MaxLabelNameLength + " characters";
            else if (name != name.Trim())
                error = "the label name starts or ends with a space";
            else
                foreach (char c in name)
                    if (c < ' ')
                    {
                        error = "the label name has a control character";
                        break;
                    }
            return error == null;
        }

        void LabelCreateRaw(string label, int index)
        {
            if (labelCells.ContainsKey(label))
                return;
            labelCells[label] = new HashSet<VoxelCell>();
            if (index < 0 || index >= labelNames.Count)
                labelNames.Add(label);
            else
                labelNames.Insert(index, label);
            Version++;
        }

        void LabelDeleteRaw(string label)
        {
            if (!labelCells.Remove(label))
                return;
            labelNames.Remove(label);
            Version++;
        }

        void LabelRenameRaw(string from, string to)
        {
            if (!labelCells.TryGetValue(from, out HashSet<VoxelCell> set) || labelCells.ContainsKey(to))
                return;
            labelNames[labelNames.IndexOf(from)] = to;
            labelCells.Remove(from);
            labelCells[to] = set;
            Version++;
        }

        void LabelCellsRaw(string label, VoxelCell[] cells, bool add)
        {
            if (!labelCells.TryGetValue(label, out HashSet<VoxelCell> set))
                return;
            bool changed = false;
            foreach (VoxelCell cell in cells)
                changed |= add ? set.Add(cell) : set.Remove(cell);
            if (changed)
                Version++;
        }

        /// <summary>Adds a label with its voxels without recording it in the history. For loading a file. False for a name that is not valid or is taken.</summary>
        public bool AddLabelUnrecorded(string label, IEnumerable<VoxelCell> cells)
        {
            if (!IsValidLabelName(label, out _) || labelCells.ContainsKey(label))
                return false;
            LabelCreateRaw(label, -1);
            HashSet<VoxelCell> set = labelCells[label];
            foreach (VoxelCell cell in cells)
                if (voxels.Contains(cell))
                    set.Add(cell);
            return true;
        }

        /// <summary>Makes an empty label at the end of the list. False, with the reason, when the name is not valid or there is a label of that name.</summary>
        public bool CreateLabel(string label, out string error)
        {
            if (!IsValidLabelName(label, out error))
                return false;
            if (labelCells.ContainsKey(label))
            {
                error = "there is a label \"" + label + "\" already";
                return false;
            }
            BeginGroup();
            LabelCreateRaw(label, -1);
            Record(new Op { kind = OpKind.LabelCreate, label = label });
            EndGroup();
            return true;
        }

        /// <summary>Removes a label (the voxels stay). False when there is none.</summary>
        public bool DeleteLabel(string label)
        {
            if (!HasLabel(label))
                return false;
            var cells = new VoxelCell[labelCells[label].Count];
            labelCells[label].CopyTo(cells);
            BeginGroup();
            int index = labelNames.IndexOf(label);
            LabelDeleteRaw(label);
            Record(new Op { kind = OpKind.LabelDelete, label = label, cells = cells, index = index });
            EndGroup();
            return true;
        }

        /// <summary>Gives a label another name (it keeps its place in the list). False, with the reason, when there is no such label, the new name is not valid or is taken.</summary>
        public bool RenameLabel(string from, string to, out string error)
        {
            error = null;
            if (!HasLabel(from))
            {
                error = "there is no label \"" + from + "\"";
                return false;
            }
            if (!IsValidLabelName(to, out error))
                return false;
            if (from == to)
                return true;
            if (labelCells.ContainsKey(to))
            {
                error = "there is a label \"" + to + "\" already";
                return false;
            }
            BeginGroup();
            LabelRenameRaw(from, to);
            Record(new Op { kind = OpKind.LabelRename, label = from, label2 = to });
            EndGroup();
            return true;
        }

        /// <summary>Gives the voxels the label. Returns how many did not have it yet, or -1 when there is no such label.</summary>
        public int AssignLabel(string label, IEnumerable<VoxelCell> cells) => ChangeLabelCells(label, cells, true);

        /// <summary>Takes the label from the voxels. Returns how many had it, or -1 when there is no such label.</summary>
        public int UnassignLabel(string label, IEnumerable<VoxelCell> cells) => ChangeLabelCells(label, cells, false);

        int ChangeLabelCells(string label, IEnumerable<VoxelCell> cells, bool add)
        {
            if (!HasLabel(label))
                return -1;
            HashSet<VoxelCell> set = labelCells[label];
            var changed = new List<VoxelCell>();
            var seen = new HashSet<VoxelCell>();
            foreach (VoxelCell cell in cells)
                if (voxels.Contains(cell) && set.Contains(cell) != add && seen.Add(cell))
                    changed.Add(cell);
            if (changed.Count == 0)
                return 0;
            VoxelCell[] array = changed.ToArray();
            BeginGroup();
            LabelCellsRaw(label, array, add);
            Record(new Op { kind = OpKind.LabelCells, label = label, cells = array, flag = add });
            EndGroup();
            return array.Length;
        }

        /// <summary>Combines the voxels of a label with the selection.</summary>
        public int SelectLabel(string label, SelectionOp op) => ApplySelection(new List<VoxelCell>(LabelVoxels(label)), op);

        // ---- queries -------------------------------------------------------------------------------------

        /// <summary>
        /// The parts of the object: groups of voxels that are joined to each other (through joints, not just by touching). A voxel without joints is a part of its own and is counted
        /// as loose. It walks over every voxel, so it is run when asked for, not every frame.
        /// </summary>
        public void AnalyzeParts(out int parts, out int looseVoxels, out int largestPart)
        {
            parts = looseVoxels = largestPart = 0;
            var seen = new HashSet<VoxelCell>();
            var queue = new Queue<VoxelCell>();
            foreach (VoxelCell start in voxels)
            {
                if (!seen.Add(start))
                    continue;
                int size = 0;
                queue.Enqueue(start);
                while (queue.Count > 0)
                {
                    VoxelCell cell = queue.Dequeue();
                    size++;
                    if (partners.TryGetValue(cell, out HashSet<VoxelCell> joined))
                        foreach (VoxelCell other in joined)
                            if (seen.Add(other))
                                queue.Enqueue(other);
                }
                parts++;
                if (size == 1)
                    looseVoxels++;
                if (size > largestPart)
                    largestPart = size;
            }
        }

        /// <summary>
        /// The first voxel that the ray hits, and the empty cell the ray was in just before it (the cell where a new voxel goes when the face that was hit is clicked).
        /// The ray is in world units: its origin and its direction (which need not be a unit vector). Cells in <paramref name="ignore"/> are skipped as if they were empty.
        /// When the ray starts inside a voxel, that voxel is the hit and <paramref name="before"/> is the same cell.
        /// </summary>
        public bool Raycast(float ox, float oy, float oz, float dx, float dy, float dz, float maxDistance, HashSet<VoxelCell> ignore, out VoxelCell hit, out VoxelCell before)
        {
            hit = default;
            before = default;
            if (!TryGetBounds(out VoxelCell min, out VoxelCell max))
                return false;
            double length = Math.Sqrt((double)dx * dx + (double)dy * dy + (double)dz * dz);
            if (length < 1e-12)
                return false;

            // Everything in units of cells, with the direction a unit vector, so that t is a distance in cells.
            double inverse = 1.0 / voxelSize;
            double[] p = { (ox - originX) * inverse, (oy - originY) * inverse, (oz - originZ) * inverse };
            double[] d = { dx / length, dy / length, dz / length };
            int[] lowest = { min.i - 1, min.j - 1, min.k - 1 };    // the cells that the ray may be in: the bounding box and a cell all around it,
            int[] highest = { max.i + 1, max.j + 1, max.k + 1 };   // so the first cell of a ray from outside is always empty

            double tEnter = 0.0, tExit = maxDistance * inverse;
            for (int axis = 0; axis < 3; axis++)
            {
                double low = lowest[axis], high = highest[axis] + 1.0;
                if (Math.Abs(d[axis]) < 1e-12)
                {
                    if (p[axis] < low || p[axis] >= high)
                        return false;
                }
                else
                {
                    double t1 = (low - p[axis]) / d[axis], t2 = (high - p[axis]) / d[axis];
                    if (t1 > t2)
                    {
                        double swap = t1;
                        t1 = t2;
                        t2 = swap;
                    }
                    if (t1 > tEnter) tEnter = t1;
                    if (t2 < tExit) tExit = t2;
                    if (tEnter > tExit)
                        return false;
                }
            }

            int[] cell = new int[3];
            int[] step = new int[3];
            double[] tNext = new double[3];
            double[] tDelta = new double[3];
            for (int axis = 0; axis < 3; axis++)
            {
                double start = p[axis] + d[axis] * tEnter;
                cell[axis] = (int)Math.Floor(start);
                if (cell[axis] < lowest[axis]) cell[axis] = lowest[axis];
                if (cell[axis] > highest[axis]) cell[axis] = highest[axis];
                if (Math.Abs(d[axis]) < 1e-12)
                {
                    step[axis] = 0;
                    tNext[axis] = double.PositiveInfinity;
                    tDelta[axis] = double.PositiveInfinity;
                }
                else
                {
                    step[axis] = d[axis] > 0 ? 1 : -1;
                    tNext[axis] = ((d[axis] > 0 ? cell[axis] + 1 : cell[axis]) - p[axis]) / d[axis];
                    tDelta[axis] = Math.Abs(1.0 / d[axis]);
                }
            }

            VoxelCell previous = new VoxelCell(cell[0], cell[1], cell[2]);
            int mostSteps = (highest[0] - lowest[0] + 1) + (highest[1] - lowest[1] + 1) + (highest[2] - lowest[2] + 1) + 3;
            for (int n = 0; n < mostSteps; n++)
            {
                var current = new VoxelCell(cell[0], cell[1], cell[2]);
                if (voxels.Contains(current) && (ignore == null || !ignore.Contains(current)))
                {
                    hit = current;
                    before = previous;
                    return true;
                }
                previous = current;

                int axis = tNext[0] <= tNext[1] && tNext[0] <= tNext[2] ? 0 : tNext[1] <= tNext[2] ? 1 : 2;
                if (tNext[axis] > tExit)
                    return false;
                cell[axis] += step[axis];
                tNext[axis] += tDelta[axis];
                if (cell[axis] < lowest[axis] || cell[axis] > highest[axis])
                    return false;
            }
            return false;
        }

        /// <summary>
        /// The joint whose line (from the center of one voxel to the center of the other) passes closest to the ray, if it is within <paramref name="maxDistance"/> (world units);
        /// of several, the one that is nearest along the ray. It looks at every joint, so it is meant for a click, not for every frame of a big object.
        /// </summary>
        public bool PickLink(float ox, float oy, float oz, float dx, float dy, float dz, float maxDistance, out VoxelLink picked)
        {
            picked = default;
            double length = Math.Sqrt((double)dx * dx + (double)dy * dy + (double)dz * dz);
            if (length < 1e-12 || links.Count == 0)
                return false;
            double ux = dx / length, uy = dy / length, uz = dz / length;
            double bestAlong = double.PositiveInfinity;
            bool found = false;
            double limit = (double)maxDistance * maxDistance;

            foreach (VoxelLink link in links)
            {
                // The segment A + s * W for s in [0, 1], and the ray O + t * U for t >= 0, in world units.
                double ax = originX + (link.a.i + 0.5) * voxelSize, ay = originY + (link.a.j + 0.5) * voxelSize, az = originZ + (link.a.k + 0.5) * voxelSize;
                double wx = (link.b.i - link.a.i) * (double)voxelSize, wy = (link.b.j - link.a.j) * (double)voxelSize, wz = (link.b.k - link.a.k) * (double)voxelSize;
                double rx = ox - ax, ry = oy - ay, rz = oz - az;
                double b = ux * wx + uy * wy + uz * wz;
                double c = wx * wx + wy * wy + wz * wz;
                double d0 = ux * rx + uy * ry + uz * rz;
                double e = wx * rx + wy * ry + wz * rz;

                // The closest points have (P - Q) perpendicular to both lines: t = s * b - d0 and e + t * b - s * c = 0.
                double denominator = c - b * b;
                double s = denominator > 1e-12 * c ? (e - b * d0) / denominator : 0.0;
                s = s < 0.0 ? 0.0 : s > 1.0 ? 1.0 : s;
                double t = s * b - d0;
                if (t < 0.0)
                {
                    t = 0.0;
                    s = e / c;
                    s = s < 0.0 ? 0.0 : s > 1.0 ? 1.0 : s;
                }

                double qx = ax + s * wx - (ox + t * ux), qy = ay + s * wy - (oy + t * uy), qz = az + s * wz - (oz + t * uz);
                double distanceSquared = qx * qx + qy * qy + qz * qz;
                if (distanceSquared <= limit && t < bestAlong)
                {
                    bestAlong = t;
                    picked = link;
                    found = true;
                }
            }
            return found;
        }

        // ---- creating ------------------------------------------------------------------------------------

        /// <summary>A box of nx * ny * nz voxels with the joints of the connectivity, without history. For the editor's "New".</summary>
        public static VoxelObjectModel CreateBox(string name, int nx, int ny, int nz, float voxelSize, int connectivity)
        {
            var model = new VoxelObjectModel { name = name, source = "", voxelSize = voxelSize, connectivity = connectivity };
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k < nz; k++)
                        model.AddVoxelRaw(new VoxelCell(i, j, k));
            foreach (VoxelCell cell in model.voxels)
                foreach (VoxelCell offset in HalfOffsets(connectivity))
                {
                    VoxelCell neighbor = cell + offset;
                    if (model.voxels.Contains(neighbor))
                        model.AddLinkRaw(new VoxelLink(cell, neighbor));
                }
            model.ResetHistory();
            return model;
        }
    }
}
