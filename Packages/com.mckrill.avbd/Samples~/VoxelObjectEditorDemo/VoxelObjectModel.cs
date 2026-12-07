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

    /// <summary>A joint between two neighboring voxels. The pair is unordered: (a, b) and (b, a) are the same joint.</summary>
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

    /// <summary>What <see cref="VoxelObjectModel.AddLink"/> did.</summary>
    public enum LinkResult
    {
        Added,
        AlreadyLinked,
        MissingVoxel,
        NotNeighbors,
    }

    /// <summary>
    /// The voxels and joints of an object, and the edits of the editor: add or remove a voxel (with or without joints to its neighbors), add or remove a joint,
    /// rebuild all joints for a connectivity, with undo and redo. It does not use the Unity engine, so the code can be read (and tested) on its own.
    ///
    /// The object is a set of cells and a set of joints between cells. A joint is stored as the pair of its two cells, not as voxel numbers, so removing a voxel
    /// removes its joints and nothing renumbers: numbers exist only in the file (see <see cref="VoxelObjectFile"/>). A joint always joins two voxels that share
    /// a face, an edge or a corner. The world position of the center of a voxel is <c>origin + (i + 0.5, j + 0.5, k + 0.5) * voxelSize</c>, as in the file.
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

        public int VoxelCount => voxels.Count;
        public int LinkCount => links.Count;
        public IReadOnlyCollection<VoxelCell> Voxels => voxels;
        public IReadOnlyCollection<VoxelLink> Links => links;

        public bool Contains(VoxelCell cell) => voxels.Contains(cell);
        public bool HasLink(VoxelCell a, VoxelCell b) => links.Contains(new VoxelLink(a, b));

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
            boundsDirty = true;
            Version++;
            return true;
        }

        bool AddLinkRaw(VoxelLink link)
        {
            if (!links.Add(link))
                return false;
            Version++;
            return true;
        }

        bool RemoveLinkRaw(VoxelLink link)
        {
            if (!links.Remove(link))
                return false;
            Version++;
            return true;
        }

        /// <summary>Adds a voxel without recording it in the history. For loading a file.</summary>
        public bool AddVoxelUnrecorded(VoxelCell cell) => AddVoxelRaw(cell);

        /// <summary>Adds a joint between two voxels without recording it in the history and without any check but that both voxels exist and are neighbors. For loading a file.</summary>
        public bool AddLinkUnrecorded(VoxelCell a, VoxelCell b) => voxels.Contains(a) && voxels.Contains(b) && a.IsNeighborOf(b) && AddLinkRaw(new VoxelLink(a, b));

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
        }

        struct Op
        {
            public OpKind kind;
            public VoxelCell a, b;
            public VoxelLink[] added, removed;
            public int connectivityBefore, connectivityAfter;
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
            foreach (VoxelCell offset in AllOffsets(26))
            {
                var link = new VoxelLink(cell, cell + offset);
                if (RemoveLinkRaw(link))
                {
                    Record(new Op { kind = OpKind.RemoveLink, a = link.a, b = link.b });
                    removedLinks++;
                }
            }
            RemoveVoxelRaw(cell);
            Record(new Op { kind = OpKind.RemoveVoxel, a = cell });
            EndGroup();
            return removedLinks;
        }

        /// <summary>Adds a joint between two voxels that share a face, an edge or a corner.</summary>
        public LinkResult AddLink(VoxelCell a, VoxelCell b)
        {
            if (!voxels.Contains(a) || !voxels.Contains(b))
                return LinkResult.MissingVoxel;
            if (!a.IsNeighborOf(b))
                return LinkResult.NotNeighbors;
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
        /// Replaces every joint by the joints of a connectivity: each voxel is joined to the voxels that share a face (6), a face or an edge (18) or a face, an edge or a corner (26).
        /// The connectivity becomes the one of the object. One edit for undo. Returns the number of joints added and removed.
        /// </summary>
        public void RebuildLinks(int newConnectivity, out int added, out int removed)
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
                if (!wanted.Contains(link))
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
            VoxelCell[] offsets = AllOffsets(26);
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
                    foreach (VoxelCell offset in offsets)
                    {
                        VoxelCell neighbor = cell + offset;
                        if (links.Contains(new VoxelLink(cell, neighbor)) && seen.Add(neighbor))
                            queue.Enqueue(neighbor);
                    }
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
