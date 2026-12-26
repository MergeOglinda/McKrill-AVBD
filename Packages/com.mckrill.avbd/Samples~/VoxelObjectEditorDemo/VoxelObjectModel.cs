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
    /// How far a voxel is from the middle of its cell, in cells: zero for a voxel on the grid, else each part is within -0.5 to 0.5 (a voxel that was moved with the editor's <i>Snap to grid</i> off).
    /// The parts are multiples of <see cref="Step"/>, a binary fraction, so that positions add and compare exactly.
    /// </summary>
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

        /// <summary>The nearest multiple of <see cref="Step"/>.</summary>
        public static double Quantize(double value) => Math.Round(value / Step) * Step;

        public bool IsZero => i == 0f && j == 0f && k == 0f;
        public bool Equals(CellOffset other) => i == other.i && j == other.j && k == other.k;
        public override bool Equals(object obj) => obj is CellOffset other && Equals(other);
        public override int GetHashCode() => (i.GetHashCode() * 397 ^ j.GetHashCode()) * 397 ^ k.GetHashCode();
        public override string ToString() => "(" + i.ToString("0.##") + ", " + j.ToString("0.##") + ", " + k.ToString("0.##") + ")";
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

    /// <summary>
    /// A property of a voxel or a joint that a property set can change. <c>mode</c> 0 leaves it as the program that plays the object has it (the JSON Mesh Import Demo's settings),
    /// 1 turns it off (infinite: a rigid joint, a joint that never breaks, no limit; not for the properties of voxels) and 2 gives it the number in <c>value</c>.
    /// </summary>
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

        /// <summary>Null when the value is usable: the mode is one of the three (<paramref name="allowOff"/>: 1 only if the property can be turned off), a number is finite and in range.</summary>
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

    /// <summary>The properties of the voxels of a label: the density as a multiple of the program's, and the friction.</summary>
    [Serializable]
    public sealed class VoxelProps
    {
        public PropertyValue density;   // x the program's density (1 = as it is); AsDemo or Number
        public PropertyValue friction;  // the friction coefficient; AsDemo or Number

        public VoxelProps Clone() => (VoxelProps)MemberwiseClone();
        public bool SameAs(VoxelProps other) => other != null && density.Equals(other.density) && friction.Equals(other.friction);

        /// <summary>Null when usable, else what is wrong.</summary>
        public string Check()
        {
            return density.Check("the density", false, 0f, 1e6f, false) ?? friction.Check("the friction", false, 0f, 100f, true);
        }

        /// <summary>True when it changes nothing (everything as the program has it).</summary>
        public bool IsEmpty => density.mode == PropertyValue.AsDemo && friction.mode == PropertyValue.AsDemo;
    }

    /// <summary>Which joints of the voxels of a label a joint property set applies to.</summary>
    public enum JointScope
    {
        Inside = 0,   // both ends in the label
        Touching = 1, // at least one end in the label
        Border = 2,   // exactly one end in the label
    }

    /// <summary>The properties of the joints of a label (see <see cref="JointScope"/>): stiffness and the strength limits. Off means rigid / never breaks / no limit.</summary>
    [Serializable]
    public sealed class JointProps
    {
        public JointScope scope;
        public PropertyValue stiffness;       // 1 = rigid, a number = a soft joint of that stiffness (N/m)
        public PropertyValue fracture;        // the angular multiplier above which the joint breaks
        public PropertyValue yield;           // the angular multiplier above which the joint bends and stays bent
        public PropertyValue bendLimit;       // degrees of bend after which a bent joint breaks
        public PropertyValue linearFracture;  // the linear multiplier above which the joint breaks (rigid joints only)
        public PropertyValue linearYield;     // the linear multiplier above which the joint stretches and stays stretched (rigid joints only)
        public PropertyValue stretchLimit;    // meters of stretch after which a stretched joint breaks (rigid joints only)

        public JointProps Clone() => (JointProps)MemberwiseClone();

        public bool SameAs(JointProps other) =>
            other != null && scope == other.scope && stiffness.Equals(other.stiffness) && fracture.Equals(other.fracture) && yield.Equals(other.yield) && bendLimit.Equals(other.bendLimit)
            && linearFracture.Equals(other.linearFracture) && linearYield.Equals(other.linearYield) && stretchLimit.Equals(other.stretchLimit);

        /// <summary>Null when usable, else what is wrong.</summary>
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

    /// <summary>
    /// The definition of a hinge of a voxel object (see the hinges section of <see cref="VoxelObjectModel"/>): a name, the label of the rotating piece, the label of the center of rotation
    /// (one voxel) and the direction of the axis in the frame of the object.
    /// </summary>
    public sealed class VoxelHinge
    {
        public string name = "";
        public string piece = "";
        public string center = "";
        public float axisX, axisY, axisZ = 1f;

        // What the hinge joints get instead of the program's settings (and instead of a joint property set). Each is as in JointProps; a hinge has no angular limits.
        public PropertyValue stiffness;       // 1 = rigid, a number = a soft hinge of that stiffness (N/m)
        public PropertyValue linearFracture;  // the linear multiplier above which a joint of the hinge breaks (rigid hinges only)
        public PropertyValue linearYield;     // the linear multiplier above which it stretches and stays stretched (rigid hinges only)
        public PropertyValue stretchLimit;    // meters of stretch after which a stretched joint breaks (needs a linear yield limit)
        public PropertyValue friction;        // AsDemo = turns freely, a number = the angular yield that resists turning

        /// <summary>Null when the properties are usable, else what is wrong.</summary>
        public string CheckProperties() =>
            stiffness.Check("the stiffness", true, 0f, 1e12f, false) ?? linearFracture.Check("the linear fracture limit", true, 0f, 1e9f, false)
            ?? linearYield.Check("the linear yield limit", true, 0f, 1e9f, false) ?? stretchLimit.Check("the stretch limit", true, 0f, 1e3f, false)
            ?? friction.Check("the friction", false, 0f, 1e9f, false);

        public VoxelHinge Clone() => (VoxelHinge)MemberwiseClone();

        /// <summary>Scales the axis to length 1 (does nothing for a vector that is not a direction).</summary>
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

    /// <summary>How <see cref="VoxelObjectModel.ApplySelection"/> combines cells with the selection.</summary>
    public enum SelectionOp
    {
        Replace, // the cells are the new selection
        Add,
        Remove,
        Toggle,
    }

    /// <summary>Which chain of joints <see cref="VoxelObjectModel.FindPath"/> looks for.</summary>
    public enum PathRoute
    {
        /// <summary>The chain with the least total length (the sum of the distances between the voxels of its joints).</summary>
        Shortest,
        /// <summary>
        /// The chain that stays deepest inside the object. The depth of a voxel is the number of layers of voxels between it and the outside (1 for a voxel with an empty cell around it,
        /// 2 for one whose neighbors all have a voxel but that touches such a voxel, and so on). A joint costs its length divided by the square of the depth of its voxels (the mean of the two),
        /// so the route keeps away from the surface and takes a longer way to do it when that is cheaper.
        /// </summary>
        MostProtected,
    }

    /// <summary>What <see cref="VoxelObjectModel.FindPath"/> found: the numbers of a chain of joints. Lengths are in cells (multiply by the voxel size for meters).</summary>
    public struct PathInfo
    {
        public int voxels;
        public int hops;          // the joints of the chain
        public double length;
        public int minDepth;      // the depth of the most exposed voxel of the chain (see PathRoute.MostProtected)
        public double meanDepth;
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
    /// usually two that share a face, an edge or a corner, but also two that are far apart (a rod or a rope between parts of the object). The world position of the center of a voxel is <c>origin + (i + 0.5, j + 0.5, k + 0.5) * voxelSize</c>, as in the file,
    /// plus its <see cref="CellOffset"/> (times the voxel size) if it was moved off the grid. No two voxels overlap through the edits, so a voxel's cell (the one nearest to it) identifies it.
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

        // ---- voxels off the grid -------------------------------------------------------------------------

        readonly Dictionary<VoxelCell, CellOffset> offsets = new Dictionary<VoxelCell, CellOffset>(); // only the voxels that are not in the middle of their cell

        public bool HasOffsets => offsets.Count > 0;

        /// <summary>How far the voxel is from the middle of its cell (zero for a voxel on the grid, and for a cell without a voxel).</summary>
        public CellOffset OffsetOf(VoxelCell cell) => offsets.TryGetValue(cell, out CellOffset offset) ? offset : default;

        // Where the voxel is, in cells: cell + offset (its center is half a cell further along each axis).
        void PositionOf(VoxelCell cell, out double i, out double j, out double k)
        {
            CellOffset offset = OffsetOf(cell);
            i = cell.i + (double)offset.i;
            j = cell.j + (double)offset.j;
            k = cell.k + (double)offset.k;
        }

        // The cell and the offset of a position given as cell + offset.
        static void Split(double i, double j, double k, out VoxelCell cell, out CellOffset offset)
        {
            cell = new VoxelCell((int)Math.Floor(i + 0.5), (int)Math.Floor(j + 0.5), (int)Math.Floor(k + 0.5));
            offset = new CellOffset((float)(i - cell.i), (float)(j - cell.j), (float)(k - cell.k));
        }

        /// <summary>True when a voxel at the cell with the offset would overlap a voxel of the object (touching is not overlapping). The voxels in <paramref name="ignore"/> do not count.</summary>
        public bool Overlaps(VoxelCell cell, CellOffset offset, ICollection<VoxelCell> ignore = null)
        {
            if (offsets.Count == 0 && offset.IsZero)
                return voxels.Contains(cell) && (ignore == null || !ignore.Contains(cell));
            double i = cell.i + (double)offset.i, j = cell.j + (double)offset.j, k = cell.k + (double)offset.k;
            // Only a voxel of a cell next to this one can be less than a cell away along every axis.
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

        // The voxels next to a voxel for a connectivity. On the grid they are the voxels of the cells around it; with voxels off the grid, those whose distance, rounded to whole cells, is such a step.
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
            for (int di = -2; di <= 2; di++) // a neighbor can be two cells away by its number: up to 1.5 cells apart, and each offset half a cell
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

        /// <summary>True when the two voxels are next to each other (a face, an edge or a corner), by their cells or, off the grid, by where they are.</summary>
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

        /// <summary>Puts the voxel at the cell off the middle of it, without recording it in the history. For loading a file.</summary>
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

        /// <summary>The number of joints that end at the voxel (0 for a cell without a voxel).</summary>
        public int LinkCountOf(VoxelCell cell) => partners.TryGetValue(cell, out HashSet<VoxelCell> set) ? set.Count : 0;

        /// <summary>The number of joints between voxels that are not neighbors (they do not share a face, an edge or a corner). It walks over every joint.</summary>
        public int CountLongLinks()
        {
            int count = 0;
            foreach (VoxelLink link in links)
                if (!AreNeighbors(link.a, link.b))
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

        /// <summary>
        /// Gives the voxels the chunks of a re-bake (see <see cref="SmoothChunkBaker"/>) as one edit that undo takes back. A voxel that the re-bake gave no chunk loses the one it had, unless
        /// <paramref name="keepOthers"/> is true: then it keeps it (for the voxels of other meshes, merged or moved ones). Returns the number of voxels whose chunk changed.
        /// </summary>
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
                // The re-bake works on the cells: for a voxel off the grid the piece is moved back, so that the surface stays where the mesh is.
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
            Move,        // the voxels of cells moved to targets (with offsetsBefore/After), with their joints, labels, chunks and selection
            SetChunks,   // the chunks of a merge: chunkValues for cells; undo gives back what was there (move.stash) or removes the chunk
            PropsSet,    // the properties of a label (voxelPropsBefore/After and jointPropsBefore/After, null for none), label = its name
            HingeSet,    // a hinge made, changed or deleted: label = its name, hingeBefore and hingeAfter (null for none), index = its place in the list (-1: at the end)
        }

        struct Op
        {
            public OpKind kind;
            public VoxelCell a, b;
            public CellOffset offset; // AddVoxel and RemoveVoxel: that of the voxel
            public VoxelCell[] targets;                      // Move: where the voxel of cells[n] goes
            public CellOffset[] offsetsBefore, offsetsAfter; // Move
            public VoxelLink[] added, removed;
            public int connectivityBefore, connectivityAfter;
            public string label, label2;
            public VoxelCell[] cells;
            public bool flag;
            public int index;
            public MoveRecord move; // Move and SetChunks: what undo needs to put the chunks back exactly
            public VoxelChunk[] chunkValues;
            public VoxelHinge hingeBefore, hingeAfter;
            public VoxelProps voxelPropsBefore, voxelPropsAfter;
            public JointProps jointPropsBefore, jointPropsAfter;
        }

        // The chunks of a move: the cells (after the move) whose voxel took its chunk along, and the chunks of removed voxels that the moved ones replaced.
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
                                chunks.Remove(op.cells[n]);   // a re-bake that left the voxel without a chunk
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

        // Moves the voxel of cells[n] to targets[n] with the offset targetOffsets[n]: with it go the joints that end at it (an end that moves goes with it), its labels, its chunk and its place in the selection.
        // The cells must be voxels and every target must be free or one of the cells. On the way forward the record notes which voxels had a chunk and the chunks of removed voxels that the moved chunks cover; on the way back it puts them back as they were.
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
        /// plus edge neighbors for 18, plus corner neighbors for 26). <paramref name="offset"/> puts it off the middle of the cell (flush with a voxel that is off the grid).
        /// False when there already is a voxel at the cell, or it would overlap one.
        /// </summary>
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
            CellOffset offset = OffsetOf(cell);
            RemoveVoxelRaw(cell);
            Record(new Op { kind = OpKind.RemoveVoxel, a = cell, offset = offset });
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

        // ---- volumes -------------------------------------------------------------------------------------
        // A box or a sphere in cell units: the cell (i, j, k) spans i to i + 1 along each axis, so a voxel is inside when its center (i + 0.5, j + 0.5, k + 0.5) is.
        // A box from 2 to 5 along an axis therefore holds the cells 2, 3 and 4.

        const double VolumeEpsilon = 1e-4;

        static int ClampCell(double value) => (int)Math.Max(-1e9, Math.Min(1e9, value));

        /// <summary>Fills <paramref name="into"/> with the voxels whose centers are in the box (its corners in cell units, the borders count as inside).</summary>
        public void CollectInBox(float minI, float minJ, float minK, float maxI, float maxJ, float maxK, List<VoxelCell> into)
        {
            CollectVolume(false, (minI + maxI) * 0.5, (minJ + maxJ) * 0.5, (minK + maxK) * 0.5, (maxI - minI) * 0.5, (maxJ - minJ) * 0.5, (maxK - minK) * 0.5, into);
        }

        /// <summary>Fills <paramref name="into"/> with the voxels whose centers are in the sphere (its center and radius in cell units, the surface counts as inside).</summary>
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
                // Voxels off the grid: test where each one is.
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
                // Fewer cells in the box than voxels in the object: look at the cells.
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

        // ---- moving --------------------------------------------------------------------------------------

        /// <summary>True when the voxels among <paramref name="cells"/> can move by the offset: there is at least one, and none of them would overlap a voxel that stays.</summary>
        public bool CanMove(IEnumerable<VoxelCell> cells, VoxelCell offset) => CanMove(cells, offset.i, offset.j, offset.k);

        /// <summary>As the other <c>CanMove</c>, for a move that need not be by whole cells: <paramref name="di"/>, <paramref name="dj"/>, <paramref name="dk"/> are in cells, rounded to <see cref="CellOffset.Step"/>.</summary>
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

        // Where the voxels of `from` (the set `moving`) land after a move. False when one of them would overlap a voxel that stays, or two would take the same cell.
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

        /// <summary>
        /// Moves voxels by a whole number of cells, as one edit. Each voxel takes its joints (when both ends move, the joint keeps its length), its labels and its smooth surface chunk with it, and
        /// stays selected if it was. The joints between a moving voxel and one that stays are cut, or with <paramref name="keepOuterJoints"/> kept and stretched or shortened.
        /// With <paramref name="joinAtTarget"/> each moved voxel is then joined to the voxels that stayed and touch it at its new place, for the <see cref="connectivity"/>.
        /// Returns the number of voxels moved, 0 when there was nothing to move, and -1 when a voxel would overlap one that does not move.
        /// </summary>
        public int MoveVoxels(IEnumerable<VoxelCell> cells, VoxelCell offset, bool keepOuterJoints, bool joinAtTarget) => MoveVoxels(cells, offset.i, offset.j, offset.k, keepOuterJoints, joinAtTarget);

        /// <summary>As the other <c>MoveVoxels</c>, for a move that need not be by whole cells (in cells, rounded to <see cref="CellOffset.Step"/>).</summary>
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

        /// <summary>Moves the selected voxels, see <see cref="MoveVoxels"/>. They stay selected.</summary>
        public int MoveSelection(VoxelCell offset, bool keepOuterJoints, bool joinAtTarget) => MoveVoxels(new List<VoxelCell>(selection), offset, keepOuterJoints, joinAtTarget);

        /// <summary>Moves the selected voxels by any distance, in cells. They stay selected.</summary>
        public int MoveSelection(double di, double dj, double dk, bool keepOuterJoints, bool joinAtTarget) => MoveVoxels(new List<VoxelCell>(selection), di, dj, dk, keepOuterJoints, joinAtTarget);

        // ---- mirroring -----------------------------------------------------------------------------------

        /// <summary>
        /// The cell that a cell goes to when mirrored in the plane of <paramref name="axis"/> (0 = x, 1 = y, 2 = z) at <paramref name="planeTwice"/> / 2 cells from the grid's zero: an even
        /// number puts the plane on the boundary between two cells, an odd number through the middle of a row of cells (those cells stay where they are).
        /// </summary>
        public static VoxelCell MirrorCell(VoxelCell cell, int axis, int planeTwice)
        {
            return axis == 0 ? new VoxelCell(planeTwice - 1 - cell.i, cell.j, cell.k)
                 : axis == 1 ? new VoxelCell(cell.i, planeTwice - 1 - cell.j, cell.k)
                 : new VoxelCell(cell.i, cell.j, planeTwice - 1 - cell.k);
        }

        /// <summary>Where the copy of a voxel goes in a mirror (see <see cref="MirrorCell"/>), also for a voxel off the grid.</summary>
        public void MirrorPlace(VoxelCell cell, int axis, int planeTwice, out VoxelCell target, out CellOffset offset)
        {
            PositionOf(cell, out double i, out double j, out double k);
            if (axis == 0) i = planeTwice - 1 - i;
            else if (axis == 1) j = planeTwice - 1 - j;
            else k = planeTwice - 1 - k;
            Split(i, j, k, out target, out offset);
        }

        // The smooth surface of a mirrored voxel: the positions and normals are relative to the center of the voxel, so the axis component changes its sign, and the triangles turn
        // their winding so that they still face outwards.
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

        /// <summary>
        /// Makes mirrored copies of voxels, as one edit: each voxel among <paramref name="cells"/> gets a copy at the cell it would have in a mirror (see <see cref="MirrorCell"/>). The copy
        /// has the labels of the voxel and its smooth surface mirrored. A joint between two voxels that were copied is copied between their copies (so is a joint between voxels that are not
        /// neighbors); joints to voxels that were not copied are not. With <paramref name="joinTouching"/> each copy is also joined to the voxels of the object next to it that are not copies,
        /// for the <see cref="connectivity"/> (the copies that touch the mirror meet the originals that way). A cell that already has a voxel keeps it: no copy is made there, nor where the copy would overlap a voxel.
        /// <paramref name="added"/> gets the cells of the copies. Returns the number of copies made (0 when there was nothing to copy or every target cell was taken); <paramref name="skipped"/> is
        /// the number of voxels that got no copy because their target cell already had a voxel.
        /// </summary>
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

            var landed = new Dictionary<VoxelCell, VoxelCell>(order.Count); // a voxel that was copied -> its copy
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

            // The joints between two copied voxels.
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

        // ---- merging -------------------------------------------------------------------------------------

        /// <summary>Where <see cref="MergeIn"/> puts the other object.</summary>
        public enum MergePlacement
        {
            /// <summary>Where it is in the world (its own origin and cells): two objects made from the same mesh land on each other.</summary>
            AsSaved,
            /// <summary>Next to this object along +x, touching it, at the height and depth it has in the world.</summary>
            Beside,
            /// <summary>On top of this object (along +y), touching it, at the place it has in the world along x and z.</summary>
            OnTop,
        }

        /// <summary>
        /// Adds the voxels, joints, labels and smooth-surface chunks of another object to this one, as one edit. The voxel sizes must be the same (false otherwise, with the reason in
        /// <paramref name="message"/>). The other object's cells are placed by its origin, so that the voxels keep their place in the world, then moved by the <paramref name="placement"/>.
        /// A cell that already has a voxel keeps it (the other object's voxel is skipped, with its joints and labels; so is one that would overlap a voxel). Labels of the same name are merged, with their properties: a kind (voxel or joint properties) that this object's label has stays as it is, one that it lacks is taken from the other
        /// object's label (the message says so, as the voxels that were already here take it too). Its hinges are added too, unless this object has a hinge of the name or the labels of the hinge did not
        /// come (the message says which). With <paramref name="joinTouching"/> each new
        /// voxel is also joined to the voxels of this object around it, for the <see cref="connectivity"/>. <paramref name="added"/> gets the cells of the new voxels. Returns the number of voxels added, or -1.
        /// </summary>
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

            // The cell of the other object that is at the cell (0, 0, 0) of this one's grid: the origins differ by whole cells when both come from one voxelization.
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
            var landed = new Dictionary<VoxelCell, VoxelCell>(order.Count); // the other object's cell -> the cell of its new voxel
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

            var propsTaken = new List<string>();    // labels that this object already had, which now take properties from the other object
            var propsDiffer = new List<string>();   // labels that carry different properties in the two objects: this object's are kept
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

                // The properties of the label come along. A kind (voxel or joint) that this object's label already has stays as it is; one that it does not have is taken from the other object,
                // for all the voxels of the label (the properties belong to the label, not to a voxel).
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
                    continue; // nothing new for this label
                if (existed)
                    propsTaken.Add(label);
                PropsSetRaw(label, newVoxel, newJoint);
                Record(new Op { kind = OpKind.PropsSet, label = label, voxelPropsBefore = myVoxel, voxelPropsAfter = newVoxel?.Clone(), jointPropsBefore = myJoint, jointPropsAfter = newJoint?.Clone() });
            }

            // The hinges come along, after the labels they name: a hinge is a definition (two labels and an axis), the cells it means follow the labels, and the merge only moves cells, so the axis
            // stays as it is. A hinge of a name that this object has is not taken (this object's stays, even when the two differ).
            var hingesClash = new List<string>();       // the other object's hinges that have a name this object uses for a different hinge
            var hingesNoLabels = new List<string>();    // the other object's hinges whose labels did not come (their voxels were all skipped)
            var hingesBroken = new List<string>();      // carried hinges that cannot be resolved in the merged object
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

        /// <summary>The names for a message: quoted, at most three, then the number of the others.</summary>
        static string NameList(List<string> names)
        {
            var parts = new List<string>();
            for (int i = 0; i < names.Count && i < 3; i++)
                parts.Add("\"" + names[i] + "\"");
            string text = string.Join(", ", parts);
            return names.Count > 3 ? text + " and " + (names.Count - 3) + " more" : text;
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
            if (voxelProps.TryGetValue(from, out VoxelProps movedVoxelProps)) // the properties of a label follow its name
            {
                voxelProps.Remove(from);
                voxelProps[to] = movedVoxelProps;
            }
            if (jointProps.TryGetValue(from, out JointProps movedJointProps))
            {
                jointProps.Remove(from);
                jointProps[to] = movedJointProps;
            }
            foreach (VoxelHinge hinge in hinges) // a hinge follows the labels it names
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
            if (voxelProps.ContainsKey(label) || jointProps.ContainsKey(label))
            {
                var op = new Op { kind = OpKind.PropsSet, label = label, voxelPropsBefore = GetVoxelProps(label), jointPropsBefore = GetJointProps(label) };
                PropsSetRaw(label, null, null); // the properties of a label that is gone would be picked up by a new label of the same name
                Record(op);
            }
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

        // ---- properties ----------------------------------------------------------------------------------
        // A label can carry properties, which makes it a property set: its voxels get the voxel properties (density, friction) and the joints that the scope picks (inside the label, touching it, or
        // on its border) get the joint properties (stiffness and strength). Nothing is stored for a voxel or a joint: the sets follow the labels, so a voxel that is added, removed, moved,
        // mirrored or merged keeps its set with its labels and undo and redo need nothing more. A voxel in several property sets takes the first of them in the order of the labels; so does a joint.
        // A label of an object that is merged in brings its properties along (see MergeIn): a kind that this object's label of the same name already has is kept, one it lacks is taken.

        readonly Dictionary<string, VoxelProps> voxelProps = new Dictionary<string, VoxelProps>();
        readonly Dictionary<string, JointProps> jointProps = new Dictionary<string, JointProps>();

        /// <summary>The voxel properties of the label, or null when it has none.</summary>
        public VoxelProps GetVoxelProps(string label) => label != null && voxelProps.TryGetValue(label, out VoxelProps p) ? p.Clone() : null;

        /// <summary>The joint properties of the label, or null when it has none.</summary>
        public JointProps GetJointProps(string label) => label != null && jointProps.TryGetValue(label, out JointProps p) ? p.Clone() : null;

        /// <summary>The number of labels that carry voxel properties and the number that carry joint properties.</summary>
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

        /// <summary>
        /// Gives the label these properties (null: none of that kind), replacing what it had; both null removes its properties. One undo step. False, with the reason, when the label does not exist
        /// or a value is not usable.
        /// </summary>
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
            if (voxel != null && voxel.IsEmpty) voxel = null; // nothing to change is no property
            if (joint != null && joint.IsEmpty) joint = null;
            VoxelProps voxelBefore = GetVoxelProps(label);
            JointProps jointBefore = GetJointProps(label);
            if ((voxel == null ? voxelBefore == null : voxel.SameAs(voxelBefore)) && (joint == null ? jointBefore == null : joint.SameAs(jointBefore)))
                return true; // no change, no history
            BeginGroup();
            PropsSetRaw(label, voxel, joint);
            Record(new Op { kind = OpKind.PropsSet, label = label, voxelPropsBefore = voxelBefore, voxelPropsAfter = voxel?.Clone(), jointPropsBefore = jointBefore, jointPropsAfter = joint?.Clone() });
            EndGroup();
            return true;
        }

        /// <summary>Sets the properties of a label without recording them in the history and without telling why when they are refused. For loading a file.</summary>
        public bool SetLabelPropertiesUnrecorded(string label, VoxelProps voxel, JointProps joint)
        {
            if (!HasLabel(label) || (voxel != null && voxel.Check() != null) || (joint != null && joint.Check() != null))
                return false;
            if (voxel != null) voxelProps[label] = voxel.Clone();
            if (joint != null) jointProps[label] = joint.Clone();
            Version++;
            return true;
        }

        /// <summary>A property set as it applies to the object now: the label, its properties and the voxels (or joints) that take them.</summary>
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

        /// <summary>The voxel property sets, in the order of the labels, each with the voxels that take its properties (a voxel that an earlier set has is not in a later one). Sets without voxels are left out.</summary>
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

        /// <summary>The joint property sets, in the order of the labels, each with the joints that take its properties (a joint goes to the first set whose scope it matches). Sets without joints are left out.</summary>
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

        /// <summary>Every joint that has joint properties now (for drawing them in another color). Empty when no label has joint properties.</summary>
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

        /// <summary>How many joints the scope would give a label's joint properties (0 when it has none): for the panel.</summary>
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

        // ---- hinges --------------------------------------------------------------------------------------
        // A hinge makes a piece of the object (the voxels of a label) turn about an axis. The definition is a name, the label of the rotating piece, the label of the center of rotation (it
        // holds one voxel: the axis passes through the middle of that voxel) and the direction of the axis. The hinge joints themselves are not stored: they are the joints that cross the frontier
        // of the piece (one end in the piece, the other not), found when they are needed, so that an edit of the voxels or the joints never leaves a stale list behind. A joint that crosses the
        // frontier of two hinges belongs to the first of them. The file has them as the pairs of voxels of each hinge, with the two points of the axis (see VoxelObjectFile).

        readonly List<VoxelHinge> hinges = new List<VoxelHinge>();

        public IReadOnlyList<VoxelHinge> Hinges => hinges;
        public int HingeCount => hinges.Count;
        public bool HasHinge(string name) => FindHinge(name) != null;

        /// <summary>The hinge of that name, or null.</summary>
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

        /// <summary>Checks the fields of a hinge definition that do not depend on the object: the name, the two label names and the axis. Null when they are usable, else what is wrong.</summary>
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

        /// <summary>
        /// Makes the hinge, or replaces the one of the same name (it keeps its place in the list). The axis is stored as a unit vector. False, with the reason, when the fields are not usable
        /// (<see cref="CheckHingeFields"/>). The labels need not exist yet: a hinge whose labels are missing is kept, and <see cref="ResolveHinge"/> says what is wrong with it.
        /// </summary>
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
                return true; // nothing changes: no history either
            BeginGroup();
            HingeSetRaw(after.name, after, index);
            Record(new Op { kind = OpKind.HingeSet, label = after.name, hingeBefore = before, hingeAfter = after, index = index });
            EndGroup();
            return true;
        }

        /// <summary>Removes the hinge (its joints stay, as plain joints). False when there is none of that name.</summary>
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

        /// <summary>Adds a hinge without recording it in the history and without a check of the labels. For loading a file. False for fields that are not usable or a name that is taken.</summary>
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

        /// <summary>The geometry of a hinge as it is now: where its axis is and which joints are its joints. See <see cref="ResolveHinge"/>.</summary>
        public sealed class HingeGeometry
        {
            public VoxelCell centerCell;
            public double centerX, centerY, centerZ;            // the middle of the center voxel, in the units and the frame of the object (originX + (i + 0.5) voxelSize, ...)
            public double point1X, point1Y, point1Z;            // the two points of the axis: the piece's extent along the axis, from the center, at least one voxel long
            public double point2X, point2Y, point2Z;
            public int pieceVoxels;
            public readonly List<VoxelLink> links = new List<VoxelLink>(); // the joints across the frontier of the piece that this hinge owns
        }

        /// <summary>
        /// Finds what a hinge definition means in the object as it is: the voxel at its center, the two points of its axis (the line through the middle of the center voxel in the direction of the
        /// axis, from the first to the last voxel of the piece along it; if the piece is shorter than a voxel along the axis, one voxel long about the middle of it) and the joints across the
        /// frontier of the piece. <paramref name="taken"/> (optional) holds the joints that earlier hinges own: those are not listed, and the ones listed are added to it. False, with the reason,
        /// when a label is missing or empty, the center label does not hold exactly one voxel, or the axis is not a direction.
        /// </summary>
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

            // The joints across the frontier, in a fixed order (by the voxels) so that a file is the same every time it is written.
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

        /// <summary>
        /// Resolves every hinge, in the order of the list; a joint across the frontier of two hinges goes to the first. Fills <paramref name="resolved"/> with the hinges that could be resolved
        /// and <paramref name="problems"/> with one text for each that could not (both are cleared first).
        /// </summary>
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

        /// <summary>Every joint that is a hinge joint now (for drawing them in another color). Empty when there are no hinges.</summary>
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

        /// <summary>
        /// The pairs of voxels at the frontier of the piece that are neighbors at the connectivity of the object (<see cref="connectivity"/>) and have no joint between them yet: the joints that
        /// <see cref="AddFrontierLinks"/> would add. -1 when the label of the piece does not exist.
        /// </summary>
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

        /// <summary>
        /// Joins every voxel of the piece to the voxels next to it that are not in the piece (neighbors at the connectivity of the object), where there is no joint yet, so that the frontier of the
        /// piece is closed with joints that become the hinge's. The joints are edits of the history like any other (call it inside a group to undo it together with <see cref="SetHinge"/>).
        /// Returns how many were added, or -1 when the label does not exist.
        /// </summary>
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

        // The depth of each voxel (see PathRoute.MostProtected), found when it is asked for after a change.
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

        /// <summary>The depth of a voxel: 1 when one of the 26 cells around it is empty, else 1 more than its shallowest neighbor. 0 for a cell without a voxel.</summary>
        public int DepthOf(VoxelCell cell) => voxels.Contains(cell) && Depths().TryGetValue(cell, out int depth) ? depth : 0;

        static double Square(int value) => (double)value * value;

        double CellDistance(VoxelCell a, VoxelCell b)
        {
            PositionOf(a, out double ai, out double aj, out double ak);
            PositionOf(b, out double bi, out double bj, out double bk);
            double di = ai - bi, dj = aj - bj, dk = ak - bk;
            return Math.Sqrt(di * di + dj * dj + dk * dk);
        }

        /// <summary>
        /// Finds a chain of joints from one voxel to another (<paramref name="path"/> gets the voxels in order, both ends included). Only joints are followed, so the voxels must be in the same part.
        /// <see cref="PathRoute.Shortest"/> minimizes the total length of the joints, <see cref="PathRoute.MostProtected"/> minimizes the length of each joint divided by the square of the depth of its voxels (the mean of the two; see <see cref="PathRoute.MostProtected"/>).
        /// False when no chain joins them. It can look at every voxel, so it is run for a click, or for a hover on a small object, not for every frame of a big one.
        /// </summary>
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
                    continue; // an older, longer way to a cell that was reached again since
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

        // A binary heap of cells ordered by cost, for the search of FindPath (there is no priority queue in the Unity runtime).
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

        /// <summary>
        /// The first voxel that the ray hits, and the empty cell the ray was in just before it (the cell where a new voxel goes when the face that was hit is clicked).
        /// The ray is in world units: its origin and its direction (which need not be a unit vector). Cells in <paramref name="ignore"/> are skipped as if they were empty.
        /// When the ray starts inside a voxel, that voxel is the hit and <paramref name="before"/> is the same cell.
        /// With a <paramref name="fill"/> below 1 a voxel is only the box in the middle of its cell with that fraction of the cell's edge (the voxel as it is drawn when it is drawn smaller),
        /// so a ray that passes between two such boxes goes on to the voxels behind them.
        /// </summary>
        public bool Raycast(float ox, float oy, float oz, float dx, float dy, float dz, float maxDistance, HashSet<VoxelCell> ignore, out VoxelCell hit, out VoxelCell before, float fill = 1f)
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

            double tLimit = maxDistance * inverse;
            double inner = Math.Max(0.01, Math.Min(1.0, (double)fill)); // the edge of a voxel's box in cells
            // With voxels off the grid a box can reach out of its cell, so the walk through the cells below would miss it: try every voxel.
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
                    previous = current; // a voxel that the ray passed beside is not the empty cell in front of the hit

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

        // As Raycast, over all voxels where they are. `before` is the cell beyond the face of the hit voxel that the ray entered by (the hit itself when the ray starts inside).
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

        // True when the ray (in units of cells, d a unit vector) meets the box of the given edge in the middle of the cell, within tLimit.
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
                PositionOf(link.a, out double ai, out double aj, out double ak);
                PositionOf(link.b, out double bi, out double bj, out double bk);
                double ax = originX + (ai + 0.5) * voxelSize, ay = originY + (aj + 0.5) * voxelSize, az = originZ + (ak + 0.5) * voxelSize;
                double wx = (bi - ai) * voxelSize, wy = (bj - aj) * voxelSize, wz = (bk - ak) * voxelSize;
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
