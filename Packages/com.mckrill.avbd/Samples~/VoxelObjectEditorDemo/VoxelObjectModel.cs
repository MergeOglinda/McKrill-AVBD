using System;
using System.Collections.Generic;

namespace McKrill.Avbd.Samples
{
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

        public int CompareTo(VoxelCell other)
        {
            if (i != other.i) return i < other.i ? -1 : 1;
            if (j != other.j) return j < other.j ? -1 : 1;
            if (k != other.k) return k < other.k ? -1 : 1;
            return 0;
        }

        public static VoxelCell operator +(VoxelCell a, VoxelCell b) => new VoxelCell(a.i + b.i, a.j + b.j, a.k + b.k);

        public bool IsNeighborOf(VoxelCell other)
        {
            int di = Math.Abs(i - other.i), dj = Math.Abs(j - other.j), dk = Math.Abs(k - other.k);
            return di <= 1 && dj <= 1 && dk <= 1 && (di + dj + dk) > 0;
        }

        public override string ToString() => "(" + i + ", " + j + ", " + k + ")";
    }

    public readonly struct CellOffset : IEquatable<CellOffset>
    {
        public const double Step = 1.0 / 256.0;
        public readonly float i, j, k;

        public CellOffset(float i, float j, float k)
        {
            this.i = i;
            this.j = j;
            this.k = k;
        }

        public static double Quantize(double value) => Math.Round(value / Step) * Step;

        public bool IsZero => i == 0f && j == 0f && k == 0f;
        public bool Equals(CellOffset other) => i == other.i && j == other.j && k == other.k;
        public override bool Equals(object obj) => obj is CellOffset other && Equals(other);
        public override int GetHashCode() => (i.GetHashCode() * 397 ^ j.GetHashCode()) * 397 ^ k.GetHashCode();
        public override string ToString() => "(" + i.ToString("0.##") + ", " + j.ToString("0.##") + ", " + k.ToString("0.##") + ")";
    }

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

    public readonly struct VoxelLink : IEquatable<VoxelLink>
    {
        public readonly VoxelCell a, b;

        public VoxelLink(VoxelCell x, VoxelCell y)
        {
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

    [Serializable]
    public struct PropertyValue : IEquatable<PropertyValue>
    {
        public const int AsDemo = 0, Off = 1, Number = 2;
        public int mode;
        public float value;

        public static PropertyValue Of(float value) => new PropertyValue { mode = Number, value = value };
        public bool Equals(PropertyValue other) => mode == other.mode && (mode != Number || value == other.value);
        public override bool Equals(object obj) => obj is PropertyValue other && Equals(other);
        public override int GetHashCode() => mode * 397 ^ (mode == Number ? value.GetHashCode() : 0);

        public string Check(string what, bool allowOff, float minExclusive, float max, bool zeroAllowed)
        {
            if (mode < AsDemo || mode > Number || (mode == Off && !allowOff))
                return what + " has a mode that is not allowed";
            if (mode != Number)
                return null;
            if (float.IsNaN(value) || float.IsInfinity(value))
                return what + " is not a finite number";
            if (zeroAllowed ? value < 0f : value <= minExclusive)
                return what + (zeroAllowed ? " must be 0 or more" : " must be above " + minExclusive.ToString(System.Globalization.CultureInfo.InvariantCulture));
            if (value > max)
                return what + " must be at most " + max.ToString(System.Globalization.CultureInfo.InvariantCulture);
            return null;
        }
    }

    [Serializable]
    public sealed class VoxelProps
    {
        public PropertyValue density;
        public PropertyValue friction;

        public VoxelProps Clone() => (VoxelProps)MemberwiseClone();
        public bool SameAs(VoxelProps other) => other != null && density.Equals(other.density) && friction.Equals(other.friction);

        public string Check()
        {
            return density.Check("the density", false, 0f, 1e6f, false) ?? friction.Check("the friction", false, 0f, 100f, true);
        }

        public bool IsEmpty => density.mode == PropertyValue.AsDemo && friction.mode == PropertyValue.AsDemo;
    }

    public enum JointScope
    {
        Inside = 0,
        Touching = 1,
        Border = 2,
    }

    [Serializable]
    public sealed class JointProps
    {
        public JointScope scope;
        public PropertyValue stiffness;
        public PropertyValue fracture;
        public PropertyValue yield;
        public PropertyValue bendLimit;
        public PropertyValue linearFracture;
        public PropertyValue linearYield;
        public PropertyValue stretchLimit;

        public JointProps Clone() => (JointProps)MemberwiseClone();

        public bool SameAs(JointProps other) =>
            other != null && scope == other.scope && stiffness.Equals(other.stiffness) && fracture.Equals(other.fracture) && yield.Equals(other.yield) && bendLimit.Equals(other.bendLimit)
            && linearFracture.Equals(other.linearFracture) && linearYield.Equals(other.linearYield) && stretchLimit.Equals(other.stretchLimit);

        public string Check()
        {
            if (scope < JointScope.Inside || scope > JointScope.Border)
                return "the scope is not one of inside, touching, border";
            return stiffness.Check("the stiffness", true, 0f, 1e12f, false) ?? fracture.Check("the fracture limit", true, 0f, 1e9f, false) ?? yield.Check("the yield limit", true, 0f, 1e9f, false)
                ?? bendLimit.Check("the bend limit", true, 0f, 180f, false) ?? linearFracture.Check("the linear fracture limit", true, 0f, 1e9f, false)
                ?? linearYield.Check("the linear yield limit", true, 0f, 1e9f, false) ?? stretchLimit.Check("the stretch limit", true, 0f, 1e3f, false);
        }

        public bool IsEmpty =>
            stiffness.mode == 0 && fracture.mode == 0 && yield.mode == 0 && bendLimit.mode == 0 && linearFracture.mode == 0 && linearYield.mode == 0 && stretchLimit.mode == 0;
    }

    public sealed class VoxelHinge
    {
        public string name = "";
        public string piece = "";
        public string center = "";
        public float axisX, axisY, axisZ = 1f;

        public PropertyValue stiffness;
        public PropertyValue linearFracture;
        public PropertyValue linearYield;
        public PropertyValue stretchLimit;
        public PropertyValue friction;

        public string CheckProperties() =>
            stiffness.Check("the stiffness", true, 0f, 1e12f, false) ?? linearFracture.Check("the linear fracture limit", true, 0f, 1e9f, false)
            ?? linearYield.Check("the linear yield limit", true, 0f, 1e9f, false) ?? stretchLimit.Check("the stretch limit", true, 0f, 1e3f, false)
            ?? friction.Check("the friction", false, 0f, 1e9f, false);

        public VoxelHinge Clone() => (VoxelHinge)MemberwiseClone();

        public void Normalize()
        {
            float length = (float)Math.Sqrt((double)axisX * axisX + (double)axisY * axisY + (double)axisZ * axisZ);
            if (length > 1e-6f && !float.IsInfinity(length))
            {
                axisX /= length;
                axisY /= length;
                axisZ /= length;
            }
        }

        public bool SameAs(VoxelHinge other) =>
            other != null && name == other.name && piece == other.piece && center == other.center && axisX == other.axisX && axisY == other.axisY && axisZ == other.axisZ
            && stiffness.Equals(other.stiffness) && linearFracture.Equals(other.linearFracture) && linearYield.Equals(other.linearYield) && stretchLimit.Equals(other.stretchLimit)
            && friction.Equals(other.friction);
    }

    public enum SelectionOp
    {
        Replace,
        Add,
        Remove,
        Toggle,
    }

    public enum PathRoute
    {
        Shortest,
        MostProtected,
    }

    public struct PathInfo
    {
        public int voxels;
        public int hops;
        public double length;
        public int minDepth;
        public double meanDepth;
    }

    public enum LinkResult
    {
        Added,
        AlreadyLinked,
        MissingVoxel,
        SameVoxel,
    }

    public sealed class VoxelObjectModel
    {
        public const int MaxUndoGroups = 200;

        static readonly VoxelCell[] allOffsets6 = BuildOffsets(6, false);
        static readonly VoxelCell[] allOffsets18 = BuildOffsets(18, false);
        static readonly VoxelCell[] allOffsets26 = BuildOffsets(26, false);
        static readonly VoxelCell[] halfOffsets6 = BuildOffsets(6, true);
        static readonly VoxelCell[] halfOffsets18 = BuildOffsets(18, true);
        static readonly VoxelCell[] halfOffsets26 = BuildOffsets(26, true);

        public static bool IsValidConnectivity(int connectivity) => connectivity == 6 || connectivity == 18 || connectivity == 26;

        public static VoxelCell[] AllOffsets(int connectivity) => connectivity == 6 ? allOffsets6 : connectivity == 18 ? allOffsets18 : allOffsets26;

        static VoxelCell[] HalfOffsets(int connectivity) => connectivity == 6 ? halfOffsets6 : connectivity == 18 ? halfOffsets18 : halfOffsets26;

        static VoxelCell[] BuildOffsets(int connectivity, bool halfOnly)
        {
            int mostAxes = connectivity == 6 ? 1 : connectivity == 18 ? 2 : 3;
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

        public string name = "object";

        public string source = "";

        public float voxelSize = 0.25f;

        public float originX, originY, originZ;

        public int connectivity = 6;

        public string surface = "center";

        readonly HashSet<VoxelCell> voxels = new HashSet<VoxelCell>();
        readonly HashSet<VoxelLink> links = new HashSet<VoxelLink>();
        readonly Dictionary<VoxelCell, HashSet<VoxelCell>> partners = new Dictionary<VoxelCell, HashSet<VoxelCell>>();

        readonly Dictionary<VoxelCell, VoxelChunk> chunks = new Dictionary<VoxelCell, VoxelChunk>();

        public int VoxelCount => voxels.Count;
        public int LinkCount => links.Count;
        public IReadOnlyCollection<VoxelCell> Voxels => voxels;
        public IReadOnlyCollection<VoxelLink> Links => links;

        public bool Contains(VoxelCell cell) => voxels.Contains(cell);
        public bool HasLink(VoxelCell a, VoxelCell b) => links.Contains(new VoxelLink(a, b));

        readonly Dictionary<VoxelCell, CellOffset> offsets = new Dictionary<VoxelCell, CellOffset>();

        public bool HasOffsets => offsets.Count > 0;

        public CellOffset OffsetOf(VoxelCell cell) => offsets.TryGetValue(cell, out CellOffset offset) ? offset : default;

        void PositionOf(VoxelCell cell, out double i, out double j, out double k)
        {
            CellOffset offset = OffsetOf(cell);
            i = cell.i + (double)offset.i;
            j = cell.j + (double)offset.j;
            k = cell.k + (double)offset.k;
        }

        static void Split(double i, double j, double k, out VoxelCell cell, out CellOffset offset)
        {
            cell = new VoxelCell((int)Math.Floor(i + 0.5), (int)Math.Floor(j + 0.5), (int)Math.Floor(k + 0.5));
            offset = new CellOffset((float)(i - cell.i), (float)(j - cell.j), (float)(k - cell.k));
        }

        public bool Overlaps(VoxelCell cell, CellOffset offset, ICollection<VoxelCell> ignore = null)
        {
            if (offsets.Count == 0 && offset.IsZero)
                return voxels.Contains(cell) && (ignore == null || !ignore.Contains(cell));
            double i = cell.i + (double)offset.i, j = cell.j + (double)offset.j, k = cell.k + (double)offset.k;
            for (int di = -1; di <= 1; di++)
                for (int dj = -1; dj <= 1; dj++)
                    for (int dk = -1; dk <= 1; dk++)
                    {
                        var other = new VoxelCell(cell.i + di, cell.j + dj, cell.k + dk);
                        if (!voxels.Contains(other) || (ignore != null && ignore.Contains(other)))
                            continue;
                        PositionOf(other, out double oi, out double oj, out double ok);
                        if (Math.Abs(oi - i) < 1.0 && Math.Abs(oj - j) < 1.0 && Math.Abs(ok - k) < 1.0)
                            return true;
                    }
            return false;
        }

        void NeighborsOf(VoxelCell cell, int kind, List<VoxelCell> into)
        {
            into.Clear();
            if (offsets.Count == 0)
            {
                foreach (VoxelCell step in AllOffsets(kind))
                    if (voxels.Contains(cell + step))
                        into.Add(cell + step);
                return;
            }
            int mostAxes = kind == 6 ? 1 : kind == 18 ? 2 : 3;
            PositionOf(cell, out double i, out double j, out double k);
            for (int di = -2; di <= 2; di++)
                for (int dj = -2; dj <= 2; dj++)
                    for (int dk = -2; dk <= 2; dk++)
                    {
                        var other = new VoxelCell(cell.i + di, cell.j + dj, cell.k + dk);
                        if (other.Equals(cell) || !voxels.Contains(other))
                            continue;
                        PositionOf(other, out double oi, out double oj, out double ok);
                        double si = Math.Abs(Math.Round(oi - i)), sj = Math.Abs(Math.Round(oj - j)), sk = Math.Abs(Math.Round(ok - k));
                        if (si <= 1.0 && sj <= 1.0 && sk <= 1.0 && si + sj + sk >= 1.0 && si + sj + sk <= mostAxes)
                            into.Add(other);
                    }
        }

        public bool AreNeighbors(VoxelCell a, VoxelCell b)
        {
            if (a.IsNeighborOf(b))
                return true;
            if (offsets.Count == 0 || a.Equals(b))
                return false;
            PositionOf(a, out double ai, out double aj, out double ak);
            PositionOf(b, out double bi, out double bj, out double bk);
            return Math.Abs(Math.Round(bi - ai)) <= 1.0 && Math.Abs(Math.Round(bj - aj)) <= 1.0 && Math.Abs(Math.Round(bk - ak)) <= 1.0;
        }

        public bool SetOffsetUnrecorded(VoxelCell cell, CellOffset offset)
        {
            if (!voxels.Contains(cell))
                return false;
            offset = new CellOffset((float)CellOffset.Quantize(offset.i), (float)CellOffset.Quantize(offset.j), (float)CellOffset.Quantize(offset.k));
            if (offset.IsZero)
                offsets.Remove(cell);
            else
                offsets[cell] = offset;
            return true;
        }

        public int LinkCountOf(VoxelCell cell) => partners.TryGetValue(cell, out HashSet<VoxelCell> set) ? set.Count : 0;

        public int CountLongLinks()
        {
            int count = 0;
            foreach (VoxelLink link in links)
                if (!AreNeighbors(link.a, link.b))
                    count++;
            return count;
        }

        public int Version { get; private set; }

        int savedVersion;

        public bool IsModified => Version != savedVersion;

        public void MarkSaved() => savedVersion = Version;

        bool boundsDirty = true;
        bool hasBounds;
        VoxelCell boundsMin, boundsMax;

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

        bool AddVoxelRaw(VoxelCell cell, CellOffset offset = default)
        {
            if (!voxels.Add(cell))
                return false;
            if (!offset.IsZero)
                offsets[cell] = offset;
            boundsDirty = true;
            Version++;
            return true;
        }

        bool RemoveVoxelRaw(VoxelCell cell)
        {
            if (!voxels.Remove(cell))
                return false;
            offsets.Remove(cell);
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

        public bool AddVoxelUnrecorded(VoxelCell cell) => AddVoxelRaw(cell);

        public bool AddLinkUnrecorded(VoxelCell a, VoxelCell b) => voxels.Contains(a) && voxels.Contains(b) && !a.Equals(b) && AddLinkRaw(new VoxelLink(a, b));

        public bool SetChunkUnrecorded(VoxelCell cell, VoxelChunk chunk)
        {
            if (!voxels.Contains(cell) || chunk == null)
                return false;
            chunks[cell] = chunk;
            return true;
        }

        public VoxelChunk ChunkOf(VoxelCell cell) => voxels.Contains(cell) && chunks.TryGetValue(cell, out VoxelChunk chunk) ? chunk : null;

        public int CountChunks()
        {
            int count = 0;
            foreach (VoxelCell cell in chunks.Keys)
                if (voxels.Contains(cell))
                    count++;
            return count;
        }

        public int ReplaceChunks(IReadOnlyDictionary<VoxelCell, VoxelChunk> baked, bool keepOthers)
        {
            var cells = new List<VoxelCell>();
            var values = new List<VoxelChunk>();
            foreach (VoxelCell cell in voxels)
            {
                chunks.TryGetValue(cell, out VoxelChunk old);
                baked.TryGetValue(cell, out VoxelChunk fresh);
                if (fresh == null && keepOthers)
                    continue;
                if (fresh != null && offsets.TryGetValue(cell, out CellOffset offset))
                    fresh = Shifted(fresh, -offset.i * voxelSize, -offset.j * voxelSize, -offset.k * voxelSize);
                if (ReferenceEquals(old, fresh))
                    continue;
                cells.Add(cell);
                values.Add(fresh);
            }
            if (cells.Count == 0)
                return 0;
            BeginGroup();
            var op = new Op { kind = OpKind.SetChunks, cells = cells.ToArray(), chunkValues = values.ToArray(), move = new MoveRecord() };
            Apply(op, true);
            Record(op);
            EndGroup();
            return cells.Count;
        }

        static VoxelChunk Shifted(VoxelChunk chunk, float x, float y, float z)
        {
            var positions = (float[])chunk.positions.Clone();
            for (int n = 0; n + 2 < positions.Length; n += 3)
            {
                positions[n] += x;
                positions[n + 1] += y;
                positions[n + 2] += z;
            }
            return new VoxelChunk(positions, chunk.normals, chunk.triangles);
        }

        public void ResetHistory()
        {
            undoStack.Clear();
            redoStack.Clear();
            open = null;
            depth = 0;
            savedVersion = Version;
        }

        enum OpKind
        {
            AddVoxel,
            RemoveVoxel,
            AddLink,
            RemoveLink,
            Links,
            LabelCreate,
            LabelDelete,
            LabelRename,
            LabelCells,
            Move,
            SetChunks,
            PropsSet,
            HingeSet,
        }

        struct Op
        {
            public OpKind kind;
            public VoxelCell a, b;
            public CellOffset offset;
            public VoxelCell[] targets;
            public CellOffset[] offsetsBefore, offsetsAfter;
            public VoxelLink[] added, removed;
            public int connectivityBefore, connectivityAfter;
            public string label, label2;
            public VoxelCell[] cells;
            public bool flag;
            public int index;
            public MoveRecord move;
            public VoxelChunk[] chunkValues;
            public VoxelHinge hingeBefore, hingeAfter;
            public VoxelProps voxelPropsBefore, voxelPropsAfter;
            public JointProps jointPropsBefore, jointPropsAfter;
        }

        sealed class MoveRecord
        {
            public readonly HashSet<VoxelCell> carried = new HashSet<VoxelCell>();
            public readonly Dictionary<VoxelCell, VoxelChunk> stash = new Dictionary<VoxelCell, VoxelChunk>();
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

        public void BeginGroup()
        {
            if (depth++ == 0)
                open = new Group();
        }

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
                    if (forward) AddVoxelRaw(op.a, op.offset); else RemoveVoxelRaw(op.a);
                    break;
                case OpKind.RemoveVoxel:
                    if (forward) RemoveVoxelRaw(op.a); else AddVoxelRaw(op.a, op.offset);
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
                case OpKind.PropsSet:
                    PropsSetRaw(op.label, forward ? op.voxelPropsAfter : op.voxelPropsBefore, forward ? op.jointPropsAfter : op.jointPropsBefore);
                    break;
                case OpKind.HingeSet:
                    HingeSetRaw(op.label, forward ? op.hingeAfter : op.hingeBefore, op.index);
                    break;
                case OpKind.SetChunks:
                    if (forward)
                    {
                        op.move.stash.Clear();
                        for (int n = 0; n < op.cells.Length; n++)
                        {
                            if (chunks.TryGetValue(op.cells[n], out VoxelChunk before))
                                op.move.stash[op.cells[n]] = before;
                            if (op.chunkValues[n] == null)
                                chunks.Remove(op.cells[n]);
                            else
                                chunks[op.cells[n]] = op.chunkValues[n];
                        }
                        Version++;
                    }
                    else
                    {
                        foreach (VoxelCell cell in op.cells)
                        {
                            if (op.move.stash.TryGetValue(cell, out VoxelChunk before))
                                chunks[cell] = before;
                            else
                                chunks.Remove(cell);
                        }
                        Version++;
                    }
                    break;
                case OpKind.Move:
                    if (forward)
                        MoveCellsRaw(op.cells, op.targets, op.offsetsAfter, op.move, true);
                    else
                        MoveCellsRaw(op.targets, op.cells, op.offsetsBefore, op.move, false);
                    break;
            }
        }

        void MoveCellsRaw(VoxelCell[] cells, VoxelCell[] targets, CellOffset[] targetOffsets, MoveRecord record, bool forward)
        {
            var landing = new Dictionary<VoxelCell, VoxelCell>(cells.Length);
            for (int n = 0; n < cells.Length; n++)
                landing[cells[n]] = targets[n];

            var affected = new List<VoxelLink>();
            var seen = new HashSet<VoxelLink>();
            foreach (VoxelCell cell in cells)
                if (partners.TryGetValue(cell, out HashSet<VoxelCell> joined))
                    foreach (VoxelCell other in joined)
                    {
                        var link = new VoxelLink(cell, other);
                        if (seen.Add(link))
                            affected.Add(link);
                    }
            foreach (VoxelLink link in affected)
                RemoveLinkRaw(link);

            foreach (VoxelCell cell in cells)
            {
                voxels.Remove(cell);
                offsets.Remove(cell);
            }
            for (int n = 0; n < targets.Length; n++)
            {
                voxels.Add(targets[n]);
                if (!targetOffsets[n].IsZero)
                    offsets[targets[n]] = targetOffsets[n];
            }

            foreach (string label in labelNames)
            {
                HashSet<VoxelCell> set = labelCells[label];
                var had = new List<VoxelCell>();
                foreach (VoxelCell cell in cells)
                    if (set.Remove(cell))
                        had.Add(cell);
                foreach (VoxelCell cell in had)
                    set.Add(landing[cell]);
            }

            var carried = new List<KeyValuePair<VoxelCell, VoxelChunk>>();
            foreach (VoxelCell cell in cells)
                if ((forward || record.carried.Contains(cell)) && chunks.TryGetValue(cell, out VoxelChunk chunk))
                {
                    carried.Add(new KeyValuePair<VoxelCell, VoxelChunk>(landing[cell], chunk));
                    chunks.Remove(cell);
                }
            if (forward)
            {
                record.carried.Clear();
                record.stash.Clear();
            }
            foreach (KeyValuePair<VoxelCell, VoxelChunk> pair in carried)
            {
                if (forward)
                {
                    record.carried.Add(pair.Key);
                    if (chunks.TryGetValue(pair.Key, out VoxelChunk covered))
                        record.stash[pair.Key] = covered;
                }
                chunks[pair.Key] = pair.Value;
            }
            if (!forward)
                foreach (KeyValuePair<VoxelCell, VoxelChunk> pair in record.stash)
                    chunks[pair.Key] = pair.Value;

            List<VoxelCell> selected = null;
            foreach (VoxelCell cell in cells)
                if (selection.Remove(cell))
                {
                    if (selected == null)
                        selected = new List<VoxelCell>();
                    selected.Add(cell);
                }
            if (selected != null)
            {
                foreach (VoxelCell cell in selected)
                    selection.Add(landing[cell]);
                SelectionVersion++;
            }

            foreach (VoxelLink link in affected)
            {
                VoxelCell a = landing.TryGetValue(link.a, out VoxelCell movedA) ? movedA : link.a;
                VoxelCell b = landing.TryGetValue(link.b, out VoxelCell movedB) ? movedB : link.b;
                AddLinkRaw(new VoxelLink(a, b));
            }
            boundsDirty = true;
            Version++;
        }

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

        public bool AddVoxel(VoxelCell cell, bool joinNeighbors, CellOffset offset = default)
        {
            if (Overlaps(cell, offset))
                return false;
            BeginGroup();
            bool added = AddVoxelRaw(cell, offset);
            if (added)
            {
                Record(new Op { kind = OpKind.AddVoxel, a = cell, offset = offset });
                if (joinNeighbors)
                {
                    var near = new List<VoxelCell>();
                    NeighborsOf(cell, connectivity, near);
                    foreach (VoxelCell neighbor in near)
                    {
                        var link = new VoxelLink(cell, neighbor);
                        if (AddLinkRaw(link))
                            Record(new Op { kind = OpKind.AddLink, a = link.a, b = link.b });
                    }
                }
            }
            EndGroup();
            return added;
        }

        public int RemoveVoxel(VoxelCell cell)
        {
            if (!voxels.Contains(cell))
                return -1;
            BeginGroup();
            int removedLinks = 0;
            if (partners.TryGetValue(cell, out HashSet<VoxelCell> joined))
            {
                var others = new List<VoxelCell>(joined);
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
            CellOffset offset = OffsetOf(cell);
            RemoveVoxelRaw(cell);
            Record(new Op { kind = OpKind.RemoveVoxel, a = cell, offset = offset });
            EndGroup();
            return removedLinks;
        }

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

        public void RebuildLinks(int newConnectivity, out int added, out int removed, bool keepLongLinks = true)
        {
            added = removed = 0;
            if (!IsValidConnectivity(newConnectivity))
                return;

            var wanted = new HashSet<VoxelLink>();
            var near = new List<VoxelCell>();
            foreach (VoxelCell cell in voxels)
            {
                NeighborsOf(cell, newConnectivity, near);
                foreach (VoxelCell neighbor in near)
                    wanted.Add(new VoxelLink(cell, neighbor));
            }

            var toAdd = new List<VoxelLink>();
            foreach (VoxelLink link in wanted)
                if (!links.Contains(link))
                    toAdd.Add(link);
            var toRemove = new List<VoxelLink>();
            foreach (VoxelLink link in links)
                if (!wanted.Contains(link) && !(keepLongLinks && !AreNeighbors(link.a, link.b)))
                    toRemove.Add(link);

            ApplyBulk(toAdd.ToArray(), toRemove.ToArray(), newConnectivity);
            added = toAdd.Count;
            removed = toRemove.Count;
        }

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

        readonly HashSet<VoxelCell> selection = new HashSet<VoxelCell>();

        public IReadOnlyCollection<VoxelCell> Selection => selection;
        public int SelectedCount => selection.Count;
        public bool IsSelected(VoxelCell cell) => selection.Contains(cell);

        public int SelectionVersion { get; private set; }

        public void ClearSelection()
        {
            if (selection.Count == 0)
                return;
            selection.Clear();
            SelectionVersion++;
        }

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

        public int SelectLoose()
        {
            var loose = new List<VoxelCell>();
            foreach (VoxelCell cell in voxels)
                if (!partners.ContainsKey(cell))
                    loose.Add(cell);
            return ApplySelection(loose, SelectionOp.Add);
        }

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

        const double VolumeEpsilon = 1e-4;

        static int ClampCell(double value) => (int)Math.Max(-1e9, Math.Min(1e9, value));

        public void CollectInBox(float minI, float minJ, float minK, float maxI, float maxJ, float maxK, List<VoxelCell> into)
        {
            CollectVolume(false, (minI + maxI) * 0.5, (minJ + maxJ) * 0.5, (minK + maxK) * 0.5, (maxI - minI) * 0.5, (maxJ - minJ) * 0.5, (maxK - minK) * 0.5, into);
        }

        public void CollectInSphere(float centerI, float centerJ, float centerK, float radius, List<VoxelCell> into)
        {
            CollectVolume(true, centerI, centerJ, centerK, radius, radius, radius, into);
        }

        void CollectVolume(bool sphere, double ci, double cj, double ck, double hi, double hj, double hk, List<VoxelCell> into)
        {
            into.Clear();
            if (hi < 0.0 || hj < 0.0 || hk < 0.0)
                return;
            if (offsets.Count > 0)
            {
                foreach (VoxelCell cell in voxels)
                {
                    PositionOf(cell, out double i, out double j, out double k);
                    double di = i + 0.5 - ci, dj = j + 0.5 - cj, dk = k + 0.5 - ck;
                    bool inside = sphere ? di * di + dj * dj + dk * dk <= hi * hi + VolumeEpsilon
                        : Math.Abs(di) <= hi + VolumeEpsilon && Math.Abs(dj) <= hj + VolumeEpsilon && Math.Abs(dk) <= hk + VolumeEpsilon;
                    if (inside)
                        into.Add(cell);
                }
                return;
            }
            int i0 = ClampCell(Math.Ceiling(ci - hi - 0.5 - VolumeEpsilon)), i1 = ClampCell(Math.Floor(ci + hi - 0.5 + VolumeEpsilon));
            int j0 = ClampCell(Math.Ceiling(cj - hj - 0.5 - VolumeEpsilon)), j1 = ClampCell(Math.Floor(cj + hj - 0.5 + VolumeEpsilon));
            int k0 = ClampCell(Math.Ceiling(ck - hk - 0.5 - VolumeEpsilon)), k1 = ClampCell(Math.Floor(ck + hk - 0.5 + VolumeEpsilon));
            if (i1 < i0 || j1 < j0 || k1 < k0)
                return;

            double limit = hi * hi + VolumeEpsilon;
            long candidates = (long)(i1 - i0 + 1) * (j1 - j0 + 1) * (k1 - k0 + 1);
            if (candidates <= voxels.Count)
            {
                for (int i = i0; i <= i1; i++)
                    for (int j = j0; j <= j1; j++)
                        for (int k = k0; k <= k1; k++)
                        {
                            var cell = new VoxelCell(i, j, k);
                            if (voxels.Contains(cell) && (!sphere || InsideSphere(cell, ci, cj, ck, limit)))
                                into.Add(cell);
                        }
            }
            else
            {
                foreach (VoxelCell cell in voxels)
                    if (cell.i >= i0 && cell.i <= i1 && cell.j >= j0 && cell.j <= j1 && cell.k >= k0 && cell.k <= k1 && (!sphere || InsideSphere(cell, ci, cj, ck, limit)))
                        into.Add(cell);
            }
        }

        static bool InsideSphere(VoxelCell cell, double ci, double cj, double ck, double limitSquared)
        {
            double di = cell.i + 0.5 - ci, dj = cell.j + 0.5 - cj, dk = cell.k + 0.5 - ck;
            return di * di + dj * dj + dk * dk <= limitSquared;
        }

        public bool CanMove(IEnumerable<VoxelCell> cells, VoxelCell offset) => CanMove(cells, offset.i, offset.j, offset.k);

        public bool CanMove(IEnumerable<VoxelCell> cells, double di, double dj, double dk)
        {
            HashSet<VoxelCell> moving = VoxelsAmong(cells);
            if (moving.Count == 0)
                return false;
            var from = new VoxelCell[moving.Count];
            moving.CopyTo(from);
            return PlanMove(from, moving, di, dj, dk, out _, out _);
        }

        HashSet<VoxelCell> VoxelsAmong(IEnumerable<VoxelCell> cells)
        {
            var among = new HashSet<VoxelCell>();
            foreach (VoxelCell cell in cells)
                if (voxels.Contains(cell))
                    among.Add(cell);
            return among;
        }

        bool PlanMove(VoxelCell[] from, HashSet<VoxelCell> moving, double di, double dj, double dk, out VoxelCell[] to, out CellOffset[] toOffsets)
        {
            di = CellOffset.Quantize(di);
            dj = CellOffset.Quantize(dj);
            dk = CellOffset.Quantize(dk);
            to = new VoxelCell[from.Length];
            toOffsets = new CellOffset[from.Length];
            var taken = new HashSet<VoxelCell>();
            for (int n = 0; n < from.Length; n++)
            {
                PositionOf(from[n], out double i, out double j, out double k);
                Split(i + di, j + dj, k + dk, out to[n], out toOffsets[n]);
                if (!taken.Add(to[n]) || Overlaps(to[n], toOffsets[n], moving))
                    return false;
            }
            return true;
        }

        public int MoveVoxels(IEnumerable<VoxelCell> cells, VoxelCell offset, bool keepOuterJoints, bool joinAtTarget) => MoveVoxels(cells, offset.i, offset.j, offset.k, keepOuterJoints, joinAtTarget);

        public int MoveVoxels(IEnumerable<VoxelCell> cells, double di, double dj, double dk, bool keepOuterJoints, bool joinAtTarget)
        {
            HashSet<VoxelCell> moving = VoxelsAmong(cells);
            if (moving.Count == 0 || (CellOffset.Quantize(di) == 0.0 && CellOffset.Quantize(dj) == 0.0 && CellOffset.Quantize(dk) == 0.0))
                return 0;

            var array = new VoxelCell[moving.Count];
            moving.CopyTo(array);
            Array.Sort(array);
            if (!PlanMove(array, moving, di, dj, dk, out VoxelCell[] targets, out CellOffset[] targetOffsets))
                return -1;
            var offsetsBefore = new CellOffset[array.Length];
            for (int n = 0; n < array.Length; n++)
                offsetsBefore[n] = OffsetOf(array[n]);

            BeginGroup();
            if (!keepOuterJoints)
            {
                foreach (VoxelCell cell in array)
                {
                    if (!partners.TryGetValue(cell, out HashSet<VoxelCell> joined))
                        continue;
                    var outer = new List<VoxelCell>();
                    foreach (VoxelCell other in joined)
                        if (!moving.Contains(other))
                            outer.Add(other);
                    outer.Sort();
                    foreach (VoxelCell other in outer)
                    {
                        var link = new VoxelLink(cell, other);
                        if (RemoveLinkRaw(link))
                            Record(new Op { kind = OpKind.RemoveLink, a = link.a, b = link.b });
                    }
                }
            }

            var moveOp = new Op { kind = OpKind.Move, cells = array, targets = targets, offsetsBefore = offsetsBefore, offsetsAfter = targetOffsets, move = new MoveRecord() };
            Apply(moveOp, true);
            Record(moveOp);

            if (joinAtTarget)
            {
                var arrived = new HashSet<VoxelCell>(targets);
                var near = new List<VoxelCell>();
                foreach (VoxelCell target in targets)
                {
                    NeighborsOf(target, connectivity, near);
                    foreach (VoxelCell neighbor in near)
                    {
                        if (arrived.Contains(neighbor))
                            continue;
                        var link = new VoxelLink(target, neighbor);
                        if (AddLinkRaw(link))
                            Record(new Op { kind = OpKind.AddLink, a = link.a, b = link.b });
                    }
                }
            }
            EndGroup();
            return array.Length;
        }

        public int MoveSelection(VoxelCell offset, bool keepOuterJoints, bool joinAtTarget) => MoveVoxels(new List<VoxelCell>(selection), offset, keepOuterJoints, joinAtTarget);

        public int MoveSelection(double di, double dj, double dk, bool keepOuterJoints, bool joinAtTarget) => MoveVoxels(new List<VoxelCell>(selection), di, dj, dk, keepOuterJoints, joinAtTarget);

        public static VoxelCell MirrorCell(VoxelCell cell, int axis, int planeTwice)
        {
            return axis == 0 ? new VoxelCell(planeTwice - 1 - cell.i, cell.j, cell.k)
                 : axis == 1 ? new VoxelCell(cell.i, planeTwice - 1 - cell.j, cell.k)
                 : new VoxelCell(cell.i, cell.j, planeTwice - 1 - cell.k);
        }

        public void MirrorPlace(VoxelCell cell, int axis, int planeTwice, out VoxelCell target, out CellOffset offset)
        {
            PositionOf(cell, out double i, out double j, out double k);
            if (axis == 0) i = planeTwice - 1 - i;
            else if (axis == 1) j = planeTwice - 1 - j;
            else k = planeTwice - 1 - k;
            Split(i, j, k, out target, out offset);
        }

        static VoxelChunk MirrorChunk(VoxelChunk chunk, int axis)
        {
            var positions = (float[])chunk.positions.Clone();
            var normals = (float[])chunk.normals.Clone();
            for (int n = axis; n < positions.Length; n += 3)
                positions[n] = -positions[n];
            for (int n = axis; n < normals.Length; n += 3)
                normals[n] = -normals[n];
            var triangles = (int[])chunk.triangles.Clone();
            for (int n = 0; n + 2 < triangles.Length; n += 3)
            {
                int swap = triangles[n + 1];
                triangles[n + 1] = triangles[n + 2];
                triangles[n + 2] = swap;
            }
            return new VoxelChunk(positions, normals, triangles);
        }

        public int MirrorVoxels(IEnumerable<VoxelCell> cells, int axis, int planeTwice, bool joinTouching, List<VoxelCell> added, out int skipped)
        {
            added.Clear();
            skipped = 0;
            if (axis < 0 || axis > 2)
                return 0;

            var source = new HashSet<VoxelCell>();
            foreach (VoxelCell cell in cells)
                if (voxels.Contains(cell))
                    source.Add(cell);
            var order = new List<VoxelCell>(source);
            order.Sort();

            var landed = new Dictionary<VoxelCell, VoxelCell>(order.Count);
            var landedOffsets = new Dictionary<VoxelCell, CellOffset>(order.Count);
            var takenCells = new HashSet<VoxelCell>();
            foreach (VoxelCell cell in order)
            {
                MirrorPlace(cell, axis, planeTwice, out VoxelCell target, out CellOffset offset);
                if (voxels.Contains(target) || Overlaps(target, offset) || !takenCells.Add(target))
                    skipped++;
                else
                {
                    landed[cell] = target;
                    landedOffsets[cell] = offset;
                }
            }
            if (landed.Count == 0)
                return 0;

            BeginGroup();
            foreach (VoxelCell cell in order)
                if (landed.TryGetValue(cell, out VoxelCell target))
                {
                    AddVoxelRaw(target, landedOffsets[cell]);
                    Record(new Op { kind = OpKind.AddVoxel, a = target, offset = landedOffsets[cell] });
                    added.Add(target);
                }

            var copiedLinks = new List<VoxelLink>();
            foreach (VoxelCell cell in order)
                if (landed.ContainsKey(cell) && partners.TryGetValue(cell, out HashSet<VoxelCell> joined))
                    foreach (VoxelCell other in joined)
                        if (landed.ContainsKey(other) && cell.CompareTo(other) < 0)
                            copiedLinks.Add(new VoxelLink(cell, other));
            copiedLinks.Sort((x, y) => x.a.CompareTo(y.a) != 0 ? x.a.CompareTo(y.a) : x.b.CompareTo(y.b));
            foreach (VoxelLink link in copiedLinks)
            {
                var mirrored = new VoxelLink(landed[link.a], landed[link.b]);
                if (AddLinkRaw(mirrored))
                    Record(new Op { kind = OpKind.AddLink, a = mirrored.a, b = mirrored.b });
            }

            if (joinTouching)
            {
                var copies = new HashSet<VoxelCell>(added);
                var near = new List<VoxelCell>();
                foreach (VoxelCell target in added)
                {
                    NeighborsOf(target, connectivity, near);
                    foreach (VoxelCell neighbor in near)
                    {
                        if (copies.Contains(neighbor))
                            continue;
                        var link = new VoxelLink(target, neighbor);
                        if (AddLinkRaw(link))
                            Record(new Op { kind = OpKind.AddLink, a = link.a, b = link.b });
                    }
                }
            }

            foreach (string label in labelNames)
            {
                var labelled = new List<VoxelCell>();
                foreach (VoxelCell cell in order)
                    if (landed.TryGetValue(cell, out VoxelCell target) && labelCells[label].Contains(cell))
                        labelled.Add(target);
                if (labelled.Count == 0)
                    continue;
                labelled.Sort();
                VoxelCell[] array = labelled.ToArray();
                LabelCellsRaw(label, array, true);
                Record(new Op { kind = OpKind.LabelCells, label = label, cells = array, flag = true });
            }

            var chunkCells = new List<VoxelCell>();
            var chunkValues = new List<VoxelChunk>();
            foreach (VoxelCell cell in order)
                if (landed.TryGetValue(cell, out VoxelCell target) && chunks.TryGetValue(cell, out VoxelChunk chunk))
                {
                    chunkCells.Add(target);
                    chunkValues.Add(MirrorChunk(chunk, axis));
                }
            if (chunkCells.Count > 0)
            {
                var chunkOp = new Op { kind = OpKind.SetChunks, cells = chunkCells.ToArray(), chunkValues = chunkValues.ToArray(), move = new MoveRecord() };
                Apply(chunkOp, true);
                Record(chunkOp);
            }
            EndGroup();
            return added.Count;
        }

        public enum MergePlacement
        {
            AsSaved,
            Beside,
            OnTop,
        }

        public int MergeIn(VoxelObjectModel other, MergePlacement placement, bool joinTouching, List<VoxelCell> added, out string message)
        {
            added.Clear();
            message = null;
            if (other == null || other.voxels.Count == 0)
            {
                message = "there is nothing to merge";
                return -1;
            }
            if (Math.Abs(other.voxelSize - voxelSize) > 1e-4f * Math.Max(voxelSize, other.voxelSize))
            {
                message = "its voxels are " + other.voxelSize.ToString("0.###") + " m and this object's are " + voxelSize.ToString("0.###") + " m (only objects with the same voxel size can be merged)";
                return -1;
            }

            double fi = (other.originX - originX) / voxelSize, fj = (other.originY - originY) / voxelSize, fk = (other.originZ - originZ) / voxelSize;
            int bi = (int)Math.Round(fi), bj = (int)Math.Round(fj), bk = (int)Math.Round(fk);
            bool misaligned = Math.Abs(fi - bi) > 0.01 || Math.Abs(fj - bj) > 0.01 || Math.Abs(fk - bk) > 0.01;
            int si = bi, sj = bj, sk = bk;
            if (placement != MergePlacement.AsSaved && TryGetBounds(out VoxelCell mine0, out VoxelCell mine1) && other.TryGetBounds(out VoxelCell theirs0, out VoxelCell theirs1))
            {
                if (placement == MergePlacement.Beside)
                    si = mine1.i + 1 - theirs0.i;
                else
                    sj = mine1.j + 1 - theirs0.j;
            }
            var shift = new VoxelCell(si, sj, sk);

            var order = new List<VoxelCell>(other.voxels);
            order.Sort();
            var landed = new Dictionary<VoxelCell, VoxelCell>(order.Count);
            int skipped = 0;
            BeginGroup();
            foreach (VoxelCell cell in order)
            {
                VoxelCell target = cell + shift;
                CellOffset offset = other.OffsetOf(cell);
                if (voxels.Contains(target) || Overlaps(target, offset))
                {
                    skipped++;
                    continue;
                }
                AddVoxelRaw(target, offset);
                Record(new Op { kind = OpKind.AddVoxel, a = target, offset = offset });
                landed[cell] = target;
                added.Add(target);
            }

            var newLinks = new List<VoxelLink>(other.links);
            newLinks.Sort((x, y) => x.a.CompareTo(y.a) != 0 ? x.a.CompareTo(y.a) : x.b.CompareTo(y.b));
            int droppedLinks = 0;
            foreach (VoxelLink link in newLinks)
            {
                if (!landed.TryGetValue(link.a, out VoxelCell a) || !landed.TryGetValue(link.b, out VoxelCell b))
                {
                    droppedLinks++;
                    continue;
                }
                var moved = new VoxelLink(a, b);
                if (AddLinkRaw(moved))
                    Record(new Op { kind = OpKind.AddLink, a = moved.a, b = moved.b });
            }

            if (joinTouching)
            {
                var addedSet = new HashSet<VoxelCell>(added);
                var near = new List<VoxelCell>();
                foreach (VoxelCell target in added)
                {
                    NeighborsOf(target, connectivity, near);
                    foreach (VoxelCell neighbor in near)
                    {
                        if (addedSet.Contains(neighbor))
                            continue;
                        var link = new VoxelLink(target, neighbor);
                        if (AddLinkRaw(link))
                            Record(new Op { kind = OpKind.AddLink, a = link.a, b = link.b });
                    }
                }
            }

            var propsTaken = new List<string>();
            var propsDiffer = new List<string>();
            foreach (string label in other.labelNames)
            {
                var cells = new List<VoxelCell>();
                foreach (VoxelCell cell in other.labelCells[label])
                    if (landed.TryGetValue(cell, out VoxelCell target))
                        cells.Add(target);
                if (cells.Count == 0)
                    continue;
                cells.Sort();
                bool existed = labelCells.ContainsKey(label);
                if (!existed)
                {
                    LabelCreateRaw(label, -1);
                    Record(new Op { kind = OpKind.LabelCreate, label = label });
                }
                VoxelCell[] array = cells.ToArray();
                LabelCellsRaw(label, array, true);
                Record(new Op { kind = OpKind.LabelCells, label = label, cells = array, flag = true });

                other.voxelProps.TryGetValue(label, out VoxelProps theirVoxel);
                other.jointProps.TryGetValue(label, out JointProps theirJoint);
                if (theirVoxel != null && theirVoxel.IsEmpty) theirVoxel = null;
                if (theirJoint != null && theirJoint.IsEmpty) theirJoint = null;
                if (theirVoxel == null && theirJoint == null)
                    continue;
                VoxelProps myVoxel = GetVoxelProps(label);
                JointProps myJoint = GetJointProps(label);
                VoxelProps newVoxel = myVoxel ?? theirVoxel?.Clone();
                JointProps newJoint = myJoint ?? theirJoint?.Clone();
                if ((myVoxel != null && theirVoxel != null && !myVoxel.SameAs(theirVoxel)) || (myJoint != null && theirJoint != null && !myJoint.SameAs(theirJoint)))
                    propsDiffer.Add(label);
                if ((myVoxel == null) == (newVoxel == null) && (myJoint == null) == (newJoint == null))
                    continue;
                if (existed)
                    propsTaken.Add(label);
                PropsSetRaw(label, newVoxel, newJoint);
                Record(new Op { kind = OpKind.PropsSet, label = label, voxelPropsBefore = myVoxel, voxelPropsAfter = newVoxel?.Clone(), jointPropsBefore = myJoint, jointPropsAfter = newJoint?.Clone() });
            }

            var hingesClash = new List<string>();
            var hingesNoLabels = new List<string>();
            var hingesBroken = new List<string>();
            int hingesCarried = 0;
            foreach (VoxelHinge theirs in other.hinges)
            {
                VoxelHinge mine = FindHinge(theirs.name);
                if (mine != null)
                {
                    if (!mine.SameAs(theirs))
                        hingesClash.Add(theirs.name);
                    continue;
                }
                if (!HasLabel(theirs.piece) || !HasLabel(theirs.center))
                {
                    hingesNoLabels.Add(theirs.name);
                    continue;
                }
                VoxelHinge copy = theirs.Clone();
                HingeSetRaw(copy.name, copy, -1);
                Record(new Op { kind = OpKind.HingeSet, label = copy.name, hingeBefore = null, hingeAfter = copy.Clone(), index = -1 });
                hingesCarried++;
                if (!ResolveHinge(copy, null, out HingeGeometry unused, out string hingeProblem))
                    hingesBroken.Add(copy.name + " (" + hingeProblem + ")");
            }

            var chunkCells = new List<VoxelCell>();
            var chunkValues = new List<VoxelChunk>();
            foreach (VoxelCell cell in order)
                if (landed.TryGetValue(cell, out VoxelCell target) && other.chunks.TryGetValue(cell, out VoxelChunk chunk))
                {
                    chunkCells.Add(target);
                    chunkValues.Add(chunk);
                }
            if (chunkCells.Count > 0)
            {
                var chunkOp = new Op { kind = OpKind.SetChunks, cells = chunkCells.ToArray(), chunkValues = chunkValues.ToArray(), move = new MoveRecord() };
                Apply(chunkOp, true);
                Record(chunkOp);
            }
            EndGroup();

            var notes = new List<string>();
            if (skipped > 0)
                notes.Add(skipped + " voxels were not added because their cells already had a voxel");
            if (droppedLinks > 0)
                notes.Add(droppedLinks + " joints were dropped with them");
            if (propsTaken.Count > 0)
                notes.Add("the labels " + NameList(propsTaken) + " were already here without some of the properties they have in the other object: they took them, so this object's voxels of those labels use them too");
            if (propsDiffer.Count > 0)
                notes.Add("the labels " + NameList(propsDiffer) + " have different properties in the two objects: this object's were kept");
            if (hingesCarried > 0)
                notes.Add(hingesCarried + (hingesCarried == 1 ? " hinge came" : " hinges came") + " with it");
            if (hingesClash.Count > 0)
                notes.Add("the hinges " + NameList(hingesClash) + " were not taken: this object has a different hinge of that name");
            if (hingesNoLabels.Count > 0)
                notes.Add("the hinges " + NameList(hingesNoLabels) + " were not taken: their labels did not come with the merge");
            if (hingesBroken.Count > 0)
                notes.Add("the hinges " + NameList(hingesBroken) + " do not work in the merged object");
            if (misaligned)
                notes.Add("the other object's grid was not a whole number of cells from this one's, so it was moved by up to half a cell");
            if (added.Count == 0 && skipped > 0)
                notes.Add("nothing was merged");
            message = notes.Count > 0 ? string.Join("; ", notes) : null;
            return added.Count;
        }

        static string NameList(List<string> names)
        {
            var parts = new List<string>();
            for (int i = 0; i < names.Count && i < 3; i++)
                parts.Add("\"" + names[i] + "\"");
            string text = string.Join(", ", parts);
            return names.Count > 3 ? text + " and " + (names.Count - 3) + " more" : text;
        }

        public const int MaxLabelNameLength = 64;

        readonly List<string> labelNames = new List<string>();
        readonly Dictionary<string, HashSet<VoxelCell>> labelCells = new Dictionary<string, HashSet<VoxelCell>>();

        public IReadOnlyList<string> LabelNames => labelNames;
        public bool HasLabel(string label) => label != null && labelCells.ContainsKey(label);
        public int LabelVoxelCount(string label) => label != null && labelCells.TryGetValue(label, out HashSet<VoxelCell> set) ? set.Count : 0;
        public bool CellHasLabel(VoxelCell cell, string label) => label != null && labelCells.TryGetValue(label, out HashSet<VoxelCell> set) && set.Contains(cell);

        public IReadOnlyCollection<VoxelCell> LabelVoxels(string label) => label != null && labelCells.TryGetValue(label, out HashSet<VoxelCell> set) ? set : (IReadOnlyCollection<VoxelCell>)Array.Empty<VoxelCell>();

        public void GetLabelsOf(VoxelCell cell, List<string> into)
        {
            into.Clear();
            foreach (string label in labelNames)
                if (labelCells[label].Contains(cell))
                    into.Add(label);
        }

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
            if (voxelProps.TryGetValue(from, out VoxelProps movedVoxelProps))
            {
                voxelProps.Remove(from);
                voxelProps[to] = movedVoxelProps;
            }
            if (jointProps.TryGetValue(from, out JointProps movedJointProps))
            {
                jointProps.Remove(from);
                jointProps[to] = movedJointProps;
            }
            foreach (VoxelHinge hinge in hinges)
            {
                if (hinge.piece == from) hinge.piece = to;
                if (hinge.center == from) hinge.center = to;
            }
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

        public bool DeleteLabel(string label)
        {
            if (!HasLabel(label))
                return false;
            var cells = new VoxelCell[labelCells[label].Count];
            labelCells[label].CopyTo(cells);
            BeginGroup();
            if (voxelProps.ContainsKey(label) || jointProps.ContainsKey(label))
            {
                var op = new Op { kind = OpKind.PropsSet, label = label, voxelPropsBefore = GetVoxelProps(label), jointPropsBefore = GetJointProps(label) };
                PropsSetRaw(label, null, null);
                Record(op);
            }
            int index = labelNames.IndexOf(label);
            LabelDeleteRaw(label);
            Record(new Op { kind = OpKind.LabelDelete, label = label, cells = cells, index = index });
            EndGroup();
            return true;
        }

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

        public int AssignLabel(string label, IEnumerable<VoxelCell> cells) => ChangeLabelCells(label, cells, true);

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

        public int SelectLabel(string label, SelectionOp op) => ApplySelection(new List<VoxelCell>(LabelVoxels(label)), op);

        readonly Dictionary<string, VoxelProps> voxelProps = new Dictionary<string, VoxelProps>();
        readonly Dictionary<string, JointProps> jointProps = new Dictionary<string, JointProps>();

        public VoxelProps GetVoxelProps(string label) => label != null && voxelProps.TryGetValue(label, out VoxelProps p) ? p.Clone() : null;

        public JointProps GetJointProps(string label) => label != null && jointProps.TryGetValue(label, out JointProps p) ? p.Clone() : null;

        public void CountPropertySets(out int voxelSets, out int jointSets)
        {
            voxelSets = 0;
            jointSets = 0;
            foreach (string label in labelNames)
            {
                if (voxelProps.ContainsKey(label)) voxelSets++;
                if (jointProps.ContainsKey(label)) jointSets++;
            }
        }

        void PropsSetRaw(string label, VoxelProps voxel, JointProps joint)
        {
            if (voxel == null) voxelProps.Remove(label); else voxelProps[label] = voxel.Clone();
            if (joint == null) jointProps.Remove(label); else jointProps[label] = joint.Clone();
            Version++;
        }

        public bool SetLabelProperties(string label, VoxelProps voxel, JointProps joint, out string error)
        {
            error = null;
            if (!HasLabel(label))
                error = "there is no label \"" + label + "\"";
            else if (voxel != null)
                error = voxel.Check();
            if (error == null && joint != null)
                error = joint.Check();
            if (error != null)
                return false;
            if (voxel != null && voxel.IsEmpty) voxel = null;
            if (joint != null && joint.IsEmpty) joint = null;
            VoxelProps voxelBefore = GetVoxelProps(label);
            JointProps jointBefore = GetJointProps(label);
            if ((voxel == null ? voxelBefore == null : voxel.SameAs(voxelBefore)) && (joint == null ? jointBefore == null : joint.SameAs(jointBefore)))
                return true;
            BeginGroup();
            PropsSetRaw(label, voxel, joint);
            Record(new Op { kind = OpKind.PropsSet, label = label, voxelPropsBefore = voxelBefore, voxelPropsAfter = voxel?.Clone(), jointPropsBefore = jointBefore, jointPropsAfter = joint?.Clone() });
            EndGroup();
            return true;
        }

        public bool SetLabelPropertiesUnrecorded(string label, VoxelProps voxel, JointProps joint)
        {
            if (!HasLabel(label) || (voxel != null && voxel.Check() != null) || (joint != null && joint.Check() != null))
                return false;
            if (voxel != null) voxelProps[label] = voxel.Clone();
            if (joint != null) jointProps[label] = joint.Clone();
            Version++;
            return true;
        }

        public sealed class ResolvedVoxelSet
        {
            public string label;
            public VoxelProps props;
            public readonly List<VoxelCell> cells = new List<VoxelCell>();
        }

        public sealed class ResolvedJointSet
        {
            public string label;
            public JointProps props;
            public readonly List<VoxelLink> links = new List<VoxelLink>();
        }

        public List<ResolvedVoxelSet> ResolveVoxelSets()
        {
            var sets = new List<ResolvedVoxelSet>();
            var taken = new HashSet<VoxelCell>();
            foreach (string label in labelNames)
            {
                if (!voxelProps.TryGetValue(label, out VoxelProps props))
                    continue;
                var set = new ResolvedVoxelSet { label = label, props = props.Clone() };
                foreach (VoxelCell cell in labelCells[label])
                    if (taken.Add(cell))
                        set.cells.Add(cell);
                if (set.cells.Count == 0)
                    continue;
                set.cells.Sort();
                sets.Add(set);
            }
            return sets;
        }

        public List<ResolvedJointSet> ResolveJointSets()
        {
            var rules = new List<ResolvedJointSet>();
            var rulesCells = new List<HashSet<VoxelCell>>();
            foreach (string label in labelNames)
                if (jointProps.TryGetValue(label, out JointProps props))
                {
                    rules.Add(new ResolvedJointSet { label = label, props = props.Clone() });
                    rulesCells.Add(labelCells[label]);
                }
            if (rules.Count == 0)
                return rules;
            foreach (VoxelLink link in links)
                for (int r = 0; r < rules.Count; r++)
                {
                    bool a = rulesCells[r].Contains(link.a), b = rulesCells[r].Contains(link.b);
                    JointScope scope = rules[r].props.scope;
                    if (scope == JointScope.Inside ? a && b : scope == JointScope.Touching ? a || b : a != b)
                    {
                        rules[r].links.Add(link);
                        break;
                    }
                }
            rules.RemoveAll(set => set.links.Count == 0);
            foreach (ResolvedJointSet set in rules)
                set.links.Sort((x, y) => { int c = x.a.CompareTo(y.a); return c != 0 ? c : x.b.CompareTo(y.b); });
            return rules;
        }

        public HashSet<VoxelLink> LinksWithProperties()
        {
            var all = new HashSet<VoxelLink>();
            if (jointProps.Count == 0)
                return all;
            foreach (ResolvedJointSet set in ResolveJointSets())
                foreach (VoxelLink link in set.links)
                    all.Add(link);
            return all;
        }

        public int CountJointsOfScope(string label, JointScope scope)
        {
            if (!HasLabel(label))
                return 0;
            HashSet<VoxelCell> cells = labelCells[label];
            int count = 0;
            foreach (VoxelLink link in links)
            {
                bool a = cells.Contains(link.a), b = cells.Contains(link.b);
                if (scope == JointScope.Inside ? a && b : scope == JointScope.Touching ? a || b : a != b)
                    count++;
            }
            return count;
        }

        readonly List<VoxelHinge> hinges = new List<VoxelHinge>();

        public IReadOnlyList<VoxelHinge> Hinges => hinges;
        public int HingeCount => hinges.Count;
        public bool HasHinge(string name) => FindHinge(name) != null;

        public VoxelHinge FindHinge(string name)
        {
            foreach (VoxelHinge hinge in hinges)
                if (hinge.name == name)
                    return hinge;
            return null;
        }

        void HingeSetRaw(string name, VoxelHinge definition, int index)
        {
            int existing = hinges.FindIndex(h => h.name == name);
            if (existing >= 0)
                hinges.RemoveAt(existing);
            if (definition != null)
            {
                VoxelHinge copy = definition.Clone();
                if (index < 0 || index > hinges.Count)
                    hinges.Add(copy);
                else
                    hinges.Insert(index, copy);
            }
            Version++;
        }

        public static string CheckHingeFields(VoxelHinge hinge)
        {
            if (hinge == null)
                return "there is no hinge";
            if (!IsValidLabelName(hinge.name, out string error))
                return "the hinge name: " + error.Replace("the label name", "it");
            if (string.IsNullOrEmpty(hinge.piece))
                return "the label of the rotating piece is not chosen";
            if (string.IsNullOrEmpty(hinge.center))
                return "the label of the center of rotation is not chosen";
            float length = (float)Math.Sqrt((double)hinge.axisX * hinge.axisX + (double)hinge.axisY * hinge.axisY + (double)hinge.axisZ * hinge.axisZ);
            if (float.IsNaN(length) || float.IsInfinity(length) || length < 1e-6f)
                return "the axis is not a direction (three finite numbers that are not all zero)";
            return hinge.CheckProperties();
        }

        public bool SetHinge(VoxelHinge hinge, out string error)
        {
            error = CheckHingeFields(hinge);
            if (error != null)
                return false;
            VoxelHinge after = hinge.Clone();
            after.Normalize();
            int index = hinges.FindIndex(h => h.name == after.name);
            VoxelHinge before = index >= 0 ? hinges[index].Clone() : null;
            if (before != null && before.SameAs(after))
                return true;
            BeginGroup();
            HingeSetRaw(after.name, after, index);
            Record(new Op { kind = OpKind.HingeSet, label = after.name, hingeBefore = before, hingeAfter = after, index = index });
            EndGroup();
            return true;
        }

        public bool DeleteHinge(string name)
        {
            int index = hinges.FindIndex(h => h.name == name);
            if (index < 0)
                return false;
            VoxelHinge before = hinges[index].Clone();
            BeginGroup();
            HingeSetRaw(name, null, index);
            Record(new Op { kind = OpKind.HingeSet, label = name, hingeBefore = before, hingeAfter = null, index = index });
            EndGroup();
            return true;
        }

        public bool AddHingeUnrecorded(VoxelHinge hinge)
        {
            if (CheckHingeFields(hinge) != null || FindHinge(hinge.name) != null)
                return false;
            VoxelHinge copy = hinge.Clone();
            copy.Normalize();
            hinges.Add(copy);
            Version++;
            return true;
        }

        public sealed class HingeGeometry
        {
            public VoxelCell centerCell;
            public double centerX, centerY, centerZ;
            public double point1X, point1Y, point1Z;
            public double point2X, point2Y, point2Z;
            public int pieceVoxels;
            public readonly List<VoxelLink> links = new List<VoxelLink>();
        }

        public bool ResolveHinge(VoxelHinge hinge, ISet<VoxelLink> taken, out HingeGeometry geometry, out string problem)
        {
            geometry = null;
            problem = CheckHingeFields(hinge);
            if (problem != null)
                return false;
            if (!HasLabel(hinge.piece))
            {
                problem = "there is no label \"" + hinge.piece + "\" for the rotating piece";
                return false;
            }
            if (!HasLabel(hinge.center))
            {
                problem = "there is no label \"" + hinge.center + "\" for the center of rotation";
                return false;
            }
            HashSet<VoxelCell> piece = labelCells[hinge.piece];
            HashSet<VoxelCell> center = labelCells[hinge.center];
            if (piece.Count == 0)
            {
                problem = "the label \"" + hinge.piece + "\" has no voxels";
                return false;
            }
            if (center.Count != 1)
            {
                problem = "the center label \"" + hinge.center + "\" has " + center.Count + " voxels: it must be exactly one";
                return false;
            }

            VoxelCell centerCell = default;
            foreach (VoxelCell c in center)
                centerCell = c;

            double length = Math.Sqrt((double)hinge.axisX * hinge.axisX + (double)hinge.axisY * hinge.axisY + (double)hinge.axisZ * hinge.axisZ);
            double dx = hinge.axisX / length, dy = hinge.axisY / length, dz = hinge.axisZ / length;
            double size = voxelSize;
            PositionOf(centerCell, out double ci, out double cj, out double ck);
            var g = new HingeGeometry
            {
                centerCell = centerCell,
                centerX = originX + (ci + 0.5) * size,
                centerY = originY + (cj + 0.5) * size,
                centerZ = originZ + (ck + 0.5) * size,
                pieceVoxels = piece.Count,
            };

            double low = double.MaxValue, high = double.MinValue;
            foreach (VoxelCell cell in piece)
            {
                PositionOf(cell, out double i, out double j, out double k);
                double t = ((i - ci) * dx + (j - cj) * dy + (k - ck) * dz) * size;
                low = Math.Min(low, t);
                high = Math.Max(high, t);
            }
            if (high - low < size)
            {
                double middle = 0.5 * (low + high);
                low = middle - 0.5 * size;
                high = middle + 0.5 * size;
            }
            g.point1X = g.centerX + low * dx; g.point1Y = g.centerY + low * dy; g.point1Z = g.centerZ + low * dz;
            g.point2X = g.centerX + high * dx; g.point2Y = g.centerY + high * dy; g.point2Z = g.centerZ + high * dz;

            foreach (VoxelCell cell in piece)
                if (partners.TryGetValue(cell, out HashSet<VoxelCell> others))
                    foreach (VoxelCell other in others)
                    {
                        if (piece.Contains(other))
                            continue;
                        var link = new VoxelLink(cell, other);
                        if (taken == null || taken.Add(link))
                            g.links.Add(link);
                    }
            g.links.Sort((x, y) => { int c = x.a.CompareTo(y.a); return c != 0 ? c : x.b.CompareTo(y.b); });
            geometry = g;
            return true;
        }

        public void ResolveHinges(List<KeyValuePair<VoxelHinge, HingeGeometry>> resolved, List<string> problems)
        {
            resolved.Clear();
            problems.Clear();
            var taken = new HashSet<VoxelLink>();
            foreach (VoxelHinge hinge in hinges)
            {
                if (ResolveHinge(hinge, taken, out HingeGeometry geometry, out string problem))
                    resolved.Add(new KeyValuePair<VoxelHinge, HingeGeometry>(hinge, geometry));
                else
                    problems.Add("hinge \"" + hinge.name + "\": " + problem);
            }
        }

        public HashSet<VoxelLink> HingeLinks()
        {
            var all = new HashSet<VoxelLink>();
            if (hinges.Count == 0)
                return all;
            var resolved = new List<KeyValuePair<VoxelHinge, HingeGeometry>>();
            ResolveHinges(resolved, new List<string>());
            foreach (KeyValuePair<VoxelHinge, HingeGeometry> pair in resolved)
                foreach (VoxelLink link in pair.Value.links)
                    all.Add(link);
            return all;
        }

        public int CountMissingFrontierLinks(string pieceLabel)
        {
            if (!HasLabel(pieceLabel))
                return -1;
            return FindMissingFrontierLinks(labelCells[pieceLabel], null);
        }

        int FindMissingFrontierLinks(HashSet<VoxelCell> piece, List<VoxelLink> into)
        {
            int count = 0;
            var near = new List<VoxelCell>();
            foreach (VoxelCell cell in piece)
            {
                NeighborsOf(cell, connectivity, near);
                foreach (VoxelCell other in near)
                {
                    if (piece.Contains(other) || links.Contains(new VoxelLink(cell, other)))
                        continue;
                    count++;
                    into?.Add(new VoxelLink(cell, other));
                }
            }
            return count;
        }

        public int AddFrontierLinks(string pieceLabel)
        {
            if (!HasLabel(pieceLabel))
                return -1;
            var missing = new List<VoxelLink>();
            FindMissingFrontierLinks(labelCells[pieceLabel], missing);
            if (missing.Count == 0)
                return 0;
            BeginGroup();
            foreach (VoxelLink link in missing)
                AddLink(link.a, link.b);
            EndGroup();
            return missing.Count;
        }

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

        Dictionary<VoxelCell, int> depthCache;
        int depthVersion = -1;

        Dictionary<VoxelCell, int> Depths()
        {
            if (depthCache != null && depthVersion == Version)
                return depthCache;
            var depth = new Dictionary<VoxelCell, int>(voxels.Count);
            var queue = new Queue<VoxelCell>();
            VoxelCell[] around = allOffsets26;
            foreach (VoxelCell cell in voxels)
                foreach (VoxelCell offset in around)
                    if (!voxels.Contains(cell + offset))
                    {
                        depth[cell] = 1;
                        queue.Enqueue(cell);
                        break;
                    }
            while (queue.Count > 0)
            {
                VoxelCell cell = queue.Dequeue();
                int next = depth[cell] + 1;
                foreach (VoxelCell offset in around)
                {
                    VoxelCell neighbor = cell + offset;
                    if (voxels.Contains(neighbor) && !depth.ContainsKey(neighbor))
                    {
                        depth[neighbor] = next;
                        queue.Enqueue(neighbor);
                    }
                }
            }
            depthCache = depth;
            depthVersion = Version;
            return depth;
        }

        public int DepthOf(VoxelCell cell) => voxels.Contains(cell) && Depths().TryGetValue(cell, out int depth) ? depth : 0;

        static double Square(int value) => (double)value * value;

        double CellDistance(VoxelCell a, VoxelCell b)
        {
            PositionOf(a, out double ai, out double aj, out double ak);
            PositionOf(b, out double bi, out double bj, out double bk);
            double di = ai - bi, dj = aj - bj, dk = ak - bk;
            return Math.Sqrt(di * di + dj * dj + dk * dk);
        }

        public bool FindPath(VoxelCell from, VoxelCell to, PathRoute route, List<VoxelCell> path, out PathInfo info)
        {
            path.Clear();
            info = default;
            if (!voxels.Contains(from) || !voxels.Contains(to))
                return false;
            Dictionary<VoxelCell, int> depth = Depths();

            var best = new Dictionary<VoxelCell, double> { [from] = 0.0 };
            var previous = new Dictionary<VoxelCell, VoxelCell>();
            var heap = new PathHeap();
            heap.Push(0.0, from);
            bool found = from.Equals(to);
            while (!found && heap.Count > 0)
            {
                VoxelCell cell = heap.Pop(out double cost);
                if (cost > best[cell])
                    continue;
                if (cell.Equals(to))
                {
                    found = true;
                    break;
                }
                if (!partners.TryGetValue(cell, out HashSet<VoxelCell> joined))
                    continue;
                foreach (VoxelCell other in joined)
                {
                    double step = CellDistance(cell, other);
                    if (route == PathRoute.MostProtected)
                        step *= 0.5 * (1.0 / Square(Math.Max(1, depth[cell])) + 1.0 / Square(Math.Max(1, depth[other])));
                    double next = cost + step;
                    if (!best.TryGetValue(other, out double known) || next < known - 1e-12)
                    {
                        best[other] = next;
                        previous[other] = cell;
                        heap.Push(next, other);
                    }
                }
            }
            if (!found)
                return false;

            VoxelCell at = to;
            path.Add(at);
            while (!at.Equals(from))
            {
                at = previous[at];
                path.Add(at);
            }
            path.Reverse();

            info.voxels = path.Count;
            info.hops = path.Count - 1;
            info.minDepth = int.MaxValue;
            double depthSum = 0.0;
            for (int n = 0; n < path.Count; n++)
            {
                int d = depth[path[n]];
                info.minDepth = Math.Min(info.minDepth, d);
                depthSum += d;
                if (n > 0)
                    info.length += CellDistance(path[n - 1], path[n]);
            }
            info.meanDepth = depthSum / path.Count;
            return true;
        }

        sealed class PathHeap
        {
            readonly List<double> costs = new List<double>();
            readonly List<VoxelCell> cells = new List<VoxelCell>();

            public int Count => costs.Count;

            public void Push(double cost, VoxelCell cell)
            {
                costs.Add(cost);
                cells.Add(cell);
                int at = costs.Count - 1;
                while (at > 0)
                {
                    int parent = (at - 1) / 2;
                    if (costs[parent] <= costs[at])
                        break;
                    Swap(at, parent);
                    at = parent;
                }
            }

            public VoxelCell Pop(out double cost)
            {
                cost = costs[0];
                VoxelCell top = cells[0];
                int last = costs.Count - 1;
                costs[0] = costs[last];
                cells[0] = cells[last];
                costs.RemoveAt(last);
                cells.RemoveAt(last);
                int at = 0, count = costs.Count;
                while (true)
                {
                    int left = 2 * at + 1, right = left + 1, smallest = at;
                    if (left < count && costs[left] < costs[smallest]) smallest = left;
                    if (right < count && costs[right] < costs[smallest]) smallest = right;
                    if (smallest == at)
                        break;
                    Swap(at, smallest);
                    at = smallest;
                }
                return top;
            }

            void Swap(int a, int b)
            {
                double cost = costs[a];
                costs[a] = costs[b];
                costs[b] = cost;
                VoxelCell cell = cells[a];
                cells[a] = cells[b];
                cells[b] = cell;
            }
        }

        public bool Raycast(float ox, float oy, float oz, float dx, float dy, float dz, float maxDistance, HashSet<VoxelCell> ignore, out VoxelCell hit, out VoxelCell before, float fill = 1f)
        {
            hit = default;
            before = default;
            if (!TryGetBounds(out VoxelCell min, out VoxelCell max))
                return false;
            double length = Math.Sqrt((double)dx * dx + (double)dy * dy + (double)dz * dz);
            if (length < 1e-12)
                return false;

            double inverse = 1.0 / voxelSize;
            double[] p = { (ox - originX) * inverse, (oy - originY) * inverse, (oz - originZ) * inverse };
            double[] d = { dx / length, dy / length, dz / length };
            int[] lowest = { min.i - 1, min.j - 1, min.k - 1 };
            int[] highest = { max.i + 1, max.j + 1, max.k + 1 };

            double tLimit = maxDistance * inverse;
            double inner = Math.Max(0.01, Math.Min(1.0, (double)fill));
            if (offsets.Count > 0)
                return RaycastEveryVoxel(p, d, inner, tLimit, ignore, out hit, out before);
            double tEnter = 0.0, tExit = tLimit;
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
                bool solid = voxels.Contains(current) && (ignore == null || !ignore.Contains(current));
                if (solid && (inner >= 0.9999 || RayHitsBox(p, d, cell, inner, tLimit)))
                {
                    hit = current;
                    before = previous;
                    return true;
                }
                if (!solid)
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

        bool RaycastEveryVoxel(double[] p, double[] d, double edge, double tLimit, HashSet<VoxelCell> ignore, out VoxelCell hit, out VoxelCell before)
        {
            hit = default;
            before = default;
            double best = double.PositiveInfinity;
            int bestAxis = -1;
            bool found = false;
            var middle = new double[3];
            foreach (VoxelCell cell in voxels)
            {
                if (ignore != null && ignore.Contains(cell))
                    continue;
                PositionOf(cell, out middle[0], out middle[1], out middle[2]);
                double tEnter = 0.0, tExit = tLimit;
                int entered = -1;
                for (int axis = 0; axis < 3 && tEnter <= tExit; axis++)
                {
                    double low = middle[axis] + 0.5 - 0.5 * edge, high = middle[axis] + 0.5 + 0.5 * edge;
                    if (Math.Abs(d[axis]) < 1e-12)
                    {
                        if (p[axis] < low || p[axis] > high)
                            tExit = -1.0;
                        continue;
                    }
                    double t1 = (low - p[axis]) / d[axis], t2 = (high - p[axis]) / d[axis];
                    if (t1 > t2)
                    {
                        double swap = t1;
                        t1 = t2;
                        t2 = swap;
                    }
                    if (t1 > tEnter)
                    {
                        tEnter = t1;
                        entered = axis;
                    }
                    if (t2 < tExit) tExit = t2;
                }
                if (tEnter > tExit || tEnter >= best)
                    continue;
                best = tEnter;
                bestAxis = entered;
                hit = cell;
                found = true;
            }
            if (!found)
                return false;
            before = hit;
            if (bestAxis >= 0)
            {
                int back = d[bestAxis] > 0 ? -1 : 1;
                before = hit + new VoxelCell(bestAxis == 0 ? back : 0, bestAxis == 1 ? back : 0, bestAxis == 2 ? back : 0);
            }
            return true;
        }

        static bool RayHitsBox(double[] p, double[] d, int[] cell, double edge, double tLimit)
        {
            double margin = (1.0 - edge) * 0.5;
            double tEnter = 0.0, tExit = tLimit;
            for (int axis = 0; axis < 3; axis++)
            {
                double low = cell[axis] + margin, high = cell[axis] + 1.0 - margin;
                if (Math.Abs(d[axis]) < 1e-12)
                {
                    if (p[axis] < low || p[axis] > high)
                        return false;
                    continue;
                }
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
            return true;
        }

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
                PositionOf(link.a, out double ai, out double aj, out double ak);
                PositionOf(link.b, out double bi, out double bj, out double bk);
                double ax = originX + (ai + 0.5) * voxelSize, ay = originY + (aj + 0.5) * voxelSize, az = originZ + (ak + 0.5) * voxelSize;
                double wx = (bi - ai) * voxelSize, wy = (bj - aj) * voxelSize, wz = (bk - ak) * voxelSize;
                double rx = ox - ax, ry = oy - ay, rz = oz - az;
                double b = ux * wx + uy * wy + uz * wz;
                double c = wx * wx + wy * wy + wz * wz;
                double d0 = ux * rx + uy * ry + uz * rz;
                double e = wx * rx + wy * ry + wz * rz;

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
