using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;

namespace McKrill.Avbd.Samples
{
    /// <summary>What <see cref="SmoothChunkBaker.Bake"/> is told besides the mesh and the voxels.</summary>
    public sealed class SmoothChunkOptions
    {
        /// <summary>Angles between neighboring triangles of up to this many degrees are smoothed; larger ones stay sharp edges.</summary>
        public float creaseDegrees = 50f;

        /// <summary>
        /// The farthest a piece of the mesh is given away, in cells (counted as the largest of the three index differences): a piece in a cell without a voxel goes to the
        /// nearest voxel that is present, but not to one farther than this. 0 or less: no limit, every piece goes to the nearest voxel wherever it is.
        /// </summary>
        public int maxReach;

        /// <summary>How many threads the bake may use; 0 or less: one for each processor.</summary>
        public int maxThreads;

        /// <summary>Called, from the thread that bakes, with the name of every stage as it starts (for a progress line). May be null.</summary>
        public Action<string> progress;

        /// <summary>When cancelled, the bake stops soon and throws an <see cref="OperationCanceledException"/>.</summary>
        public CancellationToken cancel;
    }

    /// <summary>The chunks that <see cref="SmoothChunkBaker.Bake"/> made, and what it did to make them.</summary>
    public sealed class SmoothChunkResult
    {
        /// <summary>The chunk of every voxel that has one (the voxels that are plain boxes are not in it).</summary>
        public readonly Dictionary<VoxelCell, VoxelChunk> chunks = new Dictionary<VoxelCell, VoxelChunk>();

        public int vertices, triangles, capTriangles;
        /// <summary>Cells without a voxel in which the mesh has surface, given to the nearest voxel that is present (all of them, including the ones next to a voxel).</summary>
        public int cellsGivenToAVoxel;
        /// <summary>Of those, the cells whose nearest voxel is more than one cell away (the surface of a part that was removed or that never had a voxel).</summary>
        public int cellsGivenFarther;
        /// <summary>The farthest a cell was given, in cells.</summary>
        public int farthestGiven;
        /// <summary>Cells with surface that no voxel could take (none within the maximum reach).</summary>
        public int cellsLost;
        public int cavityTriangles, piecesInsideOtherShells;

        /// <summary>The threads the bake was allowed to use.</summary>
        public int threads;
        /// <summary>The time of every stage in milliseconds, in the order they ran.</summary>
        public readonly List<KeyValuePair<string, double>> stageMilliseconds = new List<KeyValuePair<string, double>>();

        public double TotalMilliseconds
        {
            get
            {
                double total = 0.0;
                foreach (KeyValuePair<string, double> stage in stageMilliseconds)
                    total += stage.Value;
                return total;
            }
        }

        /// <summary>For example "3.2 s on 8 threads: orient 0.4, clip 0.9, caps 1.5 (seconds)": the stages that took at least a twentieth of the whole.</summary>
        public string TimingText()
        {
            double total = TotalMilliseconds;
            var text = new System.Text.StringBuilder();
            text.Append((total / 1000.0).ToString("0.00", System.Globalization.CultureInfo.InvariantCulture)).Append(" s on ").Append(threads).Append(threads == 1 ? " thread" : " threads");
            string separator = ": ";
            foreach (KeyValuePair<string, double> stage in stageMilliseconds)
                if (stage.Value >= 0.05 * total)
                {
                    text.Append(separator).Append(stage.Key).Append(' ').Append((stage.Value / 1000.0).ToString("0.00", System.Globalization.CultureInfo.InvariantCulture));
                    separator = ", ";
                }
            return text.ToString();
        }

        public string Summary()
        {
            string text = chunks.Count + " chunks, " + vertices + " vertices, " + triangles + " triangles (" + capTriangles + " of them caps)";
            if (cellsGivenToAVoxel > 0)
                text += "; mesh in " + cellsGivenToAVoxel + " cells without a voxel went to the nearest voxel" + (cellsGivenFarther > 0 ? " (" + cellsGivenFarther + " of them more than one cell away, up to " + farthestGiven + ")" : "");
            if (cellsLost > 0)
                text += "; mesh in " + cellsLost + " cells had no voxel within reach and was dropped";
            return text;
        }
    }

    /// <summary>
    /// Bakes the smooth surface of a mesh into the voxels of an object: for every voxel on the surface the piece of the mesh that belongs to it (a <see cref="VoxelChunk"/>). It is a port of
    /// <c>Tools/Voxelize/smooth_chunks.py</c> (the steps and the constants are the same, see that file for the reasoning) with one change that makes it usable after the voxels were edited: the
    /// mesh in a cell that has no voxel goes to the nearest voxel that is present, wherever that is, not only to one of the 26 cells around it. A voxel that was removed gives its piece of the mesh to the
    /// voxels that are still there, and a part that was removed whole leaves its mesh glued to the voxels nearest to it.
    ///
    /// The work: (1) the mesh is turned into cell units (a cell c is [c, c + 1]); the winding of every shell is turned outward; smooth normals are computed; (2) every triangle is clipped against the
    /// cells it overlaps; (3) the pieces that are inside another shell (such as the walls of a closed cavity) are left out; (4) the pieces of a cell go to its voxel, or to the nearest voxel;
    /// (5) the faces of a chunk that border solid that is not in the same chunk get caps (the cross-section of the mesh, found by clipping and a ray test); (6) the vertices are written relative to the center of
    /// the voxel and welded. Nothing here uses Unity, so it can be run in a test project.
    /// </summary>
    public static class SmoothChunkBaker
    {
        const double Guard = 3.0e-4;
        static readonly double[] GuardOffset = { 1.1e-5, 7.3e-6, 5.1e-6 };
        const double CapSlice = 1.0e-4;
        const double MinArea = 1.0e-12;
        const double OrientStep = 1.0e-3;
        static readonly double[] QueryJitter = { 3.1e-7, 1.7e-7 };
        const double WeldPosition = 1.0e5;
        const double WeldNormal = 1.0e3;
        const int SplitDepth = 4;

        const double MaxBinSize = 0.25;
        const double MinBinSize = 0.002;
        const long MaxBins = 4_000_000;

        static readonly int[][] Neighbors26 = BuildNeighbors();
        // the six faces of a cell: the axis and the direction of the outward normal
        static readonly int[][] Faces = { new[] { 0, -1 }, new[] { 0, 1 }, new[] { 1, -1 }, new[] { 1, 1 }, new[] { 2, -1 }, new[] { 2, 1 } };

        static int[][] BuildNeighbors()
        {
            var list = new List<int[]>();
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dz = -1; dz <= 1; dz++)
                        if (dx != 0 || dy != 0 || dz != 0)
                            list.Add(new[] { dx, dy, dz });
            return list.ToArray();
        }

        // ---- the inside test --------------------------------------------------------------------------------

        /// <summary>Tells for points whether they are inside a closed mesh: the number of crossings of the ray up (+z) from the point is odd. The triangles are binned by their x, y box.</summary>
        sealed class PointParity
        {
            readonly double[] tris;   // 9 numbers per triangle
            readonly double[] area2;
            readonly bool empty;
            double bin;
            int originX, originY, shapeX, shapeY;
            int[] binStart, binTriangles;

            public PointParity(double[] tris)
            {
                this.tris = tris;
                int count = tris.Length / 9;
                area2 = new double[count];
                var usable = new List<int>();
                for (int t = 0; t < count; t++)
                {
                    int o = 9 * t;
                    double s = (tris[o + 3] - tris[o]) * (tris[o + 7] - tris[o + 1]) - (tris[o + 4] - tris[o + 1]) * (tris[o + 6] - tris[o]);
                    area2[t] = s;
                    if (Math.Abs(s) > 1e-14)
                        usable.Add(t);
                }
                empty = usable.Count == 0;
                if (empty)
                    return;

                int n = usable.Count;
                var lowX = new double[n];
                var lowY = new double[n];
                var highX = new double[n];
                var highY = new double[n];
                var extent = new double[n];
                double minX = double.MaxValue, minY = double.MaxValue, maxX = double.MinValue, maxY = double.MinValue;
                for (int m = 0; m < n; m++)
                {
                    int o = 9 * usable[m];
                    lowX[m] = Math.Min(tris[o], Math.Min(tris[o + 3], tris[o + 6]));
                    highX[m] = Math.Max(tris[o], Math.Max(tris[o + 3], tris[o + 6]));
                    lowY[m] = Math.Min(tris[o + 1], Math.Min(tris[o + 4], tris[o + 7]));
                    highY[m] = Math.Max(tris[o + 1], Math.Max(tris[o + 4], tris[o + 7]));
                    extent[m] = Math.Max(highX[m] - lowX[m], highY[m] - lowY[m]);
                    minX = Math.Min(minX, lowX[m]);
                    minY = Math.Min(minY, lowY[m]);
                    maxX = Math.Max(maxX, highX[m]);
                    maxY = Math.Max(maxY, highY[m]);
                }
                Array.Sort(extent);
                double usual = n % 2 == 1 ? extent[n / 2] : 0.5 * (extent[n / 2 - 1] + extent[n / 2]);
                bin = Math.Min(MaxBinSize, Math.Max(MinBinSize, 4.0 * usual));
                bin = Math.Max(bin, Math.Sqrt((maxX - minX) * (maxY - minY) / MaxBins));

                // the table of bins must stay small: a bin size that makes it too large is doubled
                while (true)
                {
                    originX = (int)Math.Floor(minX / bin);
                    originY = (int)Math.Floor(minY / bin);
                    shapeX = (int)Math.Floor(maxX / bin) - originX + 1;
                    shapeY = (int)Math.Floor(maxY / bin) - originY + 1;
                    if ((long)shapeX * shapeY <= 2 * MaxBins)
                        break;
                    bin *= 2.0;
                }

                var counts = new int[shapeX * shapeY + 1];
                for (int m = 0; m < n; m++)
                {
                    int x0 = (int)Math.Floor(lowX[m] / bin) - originX, x1 = (int)Math.Floor(highX[m] / bin) - originX;
                    int y0 = (int)Math.Floor(lowY[m] / bin) - originY, y1 = (int)Math.Floor(highY[m] / bin) - originY;
                    for (int bx = x0; bx <= x1; bx++)
                        for (int by = y0; by <= y1; by++)
                            counts[bx * shapeY + by + 1]++;
                }
                for (int b = 0; b < shapeX * shapeY; b++)
                    counts[b + 1] += counts[b];
                binStart = counts;
                binTriangles = new int[binStart[shapeX * shapeY]];
                var fill = new int[shapeX * shapeY];
                for (int m = 0; m < n; m++)
                {
                    int x0 = (int)Math.Floor(lowX[m] / bin) - originX, x1 = (int)Math.Floor(highX[m] / bin) - originX;
                    int y0 = (int)Math.Floor(lowY[m] / bin) - originY, y1 = (int)Math.Floor(highY[m] / bin) - originY;
                    for (int bx = x0; bx <= x1; bx++)
                        for (int by = y0; by <= y1; by++)
                        {
                            int key = bx * shapeY + by;
                            binTriangles[binStart[key] + fill[key]++] = usable[m];
                        }
                }
            }

            public bool Inside(double[] point) => Inside(point[0], point[1], point[2]);

            public bool Inside(double px0, double py0, double pz)
            {
                if (empty)
                    return false;
                double px = px0 + QueryJitter[0], py = py0 + QueryJitter[1];
                double fx = Math.Floor(px / bin) - originX, fy = Math.Floor(py / bin) - originY;
                if (fx < 0 || fx >= shapeX || fy < 0 || fy >= shapeY)
                    return false;
                int key = (int)fx * shapeY + (int)fy;
                int crossings = 0;
                for (int p = binStart[key]; p < binStart[key + 1]; p++)
                {
                    int t = binTriangles[p];
                    int o = 9 * t;
                    double s = area2[t];
                    double ax = tris[o], ay = tris[o + 1], az = tris[o + 2];
                    double bx = tris[o + 3], by = tris[o + 4], bz = tris[o + 5];
                    double cx = tris[o + 6], cy = tris[o + 7], cz = tris[o + 8];
                    double la = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / s;
                    double lb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / s;
                    double lc = 1.0 - la - lb;
                    if (la >= 0 && lb >= 0 && lc >= 0 && (la * az + lb * bz + lc * cz) > pz)
                        crossings++;
                }
                return (crossings & 1) == 1;
            }
        }

        /// <summary>PointParity for a mesh of several shells: a point is inside if it is inside at least one of them.</summary>
        sealed class ShellPointParity
        {
            struct Shell
            {
                public int label;
                public double[] low, high;
                public PointParity parity;
            }

            readonly List<Shell> shells = new List<Shell>();

            /// <summary>`include` (or null for all) tells which triangles take part.</summary>
            public ShellPointParity(double[] tris, int[] labels, bool[] include)
            {
                var byLabel = new SortedDictionary<int, List<int>>();
                for (int t = 0; t < labels.Length; t++)
                {
                    if (include != null && !include[t])
                        continue;
                    if (!byLabel.TryGetValue(labels[t], out List<int> list))
                        byLabel[labels[t]] = list = new List<int>();
                    list.Add(t);
                }
                foreach (KeyValuePair<int, List<int>> pair in byLabel)
                {
                    var part = new double[9 * pair.Value.Count];
                    var low = new[] { double.MaxValue, double.MaxValue, double.MaxValue };
                    var high = new[] { double.MinValue, double.MinValue, double.MinValue };
                    for (int m = 0; m < pair.Value.Count; m++)
                    {
                        Array.Copy(tris, 9 * pair.Value[m], part, 9 * m, 9);
                        for (int c = 0; c < 3; c++)
                            for (int a = 0; a < 3; a++)
                            {
                                double value = part[9 * m + 3 * c + a];
                                if (value < low[a]) low[a] = value;
                                if (value > high[a]) high[a] = value;
                            }
                    }
                    for (int a = 0; a < 3; a++)
                    {
                        low[a] -= 1e-5;
                        high[a] += 1e-5;
                    }
                    shells.Add(new Shell { label = pair.Key, low = low, high = high, parity = new PointParity(part) });
                }
            }

            /// <summary>Is the point inside any shell but the one with the label `skip` (-1: none is left out)?</summary>
            public bool Inside(double[] point, int skip)
            {
                foreach (Shell shell in shells)
                {
                    if (shell.label == skip)
                        continue;
                    if (point[0] >= shell.low[0] && point[0] <= shell.high[0] && point[1] >= shell.low[1] && point[1] <= shell.high[1] && point[2] >= shell.low[2] && point[2] <= shell.high[2]
                        && shell.parity.Inside(point))
                        return true;
                }
                return false;
            }
        }

        // ---- pieces that are inside another shell -----------------------------------------------------------

        static double[] Midpoint(double[] a, double[] b)
        {
            var result = new double[6];
            for (int k = 0; k < 6; k++)
                result[k] = 0.5 * (a[k] + b[k]);
            return result;
        }

        /// <summary>The points at which a piece is tested against the other shells: its corners and its center.</summary>
        static List<double[]> PolygonProbes(List<double[]> polygon)
        {
            var probes = new List<double[]>();
            var center = new double[3];
            foreach (double[] v in polygon)
            {
                probes.Add(new[] { v[0], v[1], v[2] });
                center[0] += v[0];
                center[1] += v[1];
                center[2] += v[2];
            }
            for (int a = 0; a < 3; a++)
                center[a] /= polygon.Count;
            probes.Add(center);
            return probes;
        }

        /// <summary>The parts of a convex polygon (a piece of a triangle of shell `skip`) that are not inside another shell. The count is the number of pieces left out.</summary>
        static void OutsideOfOtherShells(List<double[]> polygon, int skip, ShellPointParity shells, int depth, List<List<double[]>> kept, ref int leftOut)
        {
            List<double[]> probes = PolygonProbes(polygon);
            var inside = new bool[probes.Count];
            bool any = false, all = true;
            for (int i = 0; i < probes.Count; i++)
            {
                inside[i] = shells.Inside(probes[i], skip);
                any |= inside[i];
                all &= inside[i];
            }
            if (!any)
            {
                kept.Add(polygon);
                return;
            }
            if (all)
            {
                leftOut++;
                return;
            }
            if (depth == 0)
            {
                if (inside[inside.Length - 1])
                    leftOut++;
                else
                    kept.Add(polygon);
                return;
            }
            for (int i = 1; i < polygon.Count - 1; i++)
            {
                double[] a = polygon[0], b = polygon[i], c = polygon[i + 1];
                double[] ab = Midpoint(a, b), bc = Midpoint(b, c), ca = Midpoint(c, a);
                OutsideOfOtherShells(new List<double[]> { a, ab, ca }, skip, shells, depth - 1, kept, ref leftOut);
                OutsideOfOtherShells(new List<double[]> { ab, b, bc }, skip, shells, depth - 1, kept, ref leftOut);
                OutsideOfOtherShells(new List<double[]> { ca, bc, c }, skip, shells, depth - 1, kept, ref leftOut);
                OutsideOfOtherShells(new List<double[]> { ab, bc, ca }, skip, shells, depth - 1, kept, ref leftOut);
            }
        }

        // ---- the mesh in cell units -------------------------------------------------------------------------

        /// <summary>The corners of the triangles as numbers of vertices (3 per triangle): the corners at the same place (to a ten-millionth of the extent of the mesh) have the same number.</summary>
        static int[] WeldedCornerIds(double[] tris, out int vertexCount)
        {
            double[] low = { double.MaxValue, double.MaxValue, double.MaxValue }, high = { double.MinValue, double.MinValue, double.MinValue };
            for (int m = 0; m < tris.Length; m++)
            {
                int a = m % 3;
                if (tris[m] < low[a]) low[a] = tris[m];
                if (tris[m] > high[a]) high[a] = tris[m];
            }
            double extent = Math.Max(Math.Max(high[0] - low[0], Math.Max(high[1] - low[1], high[2] - low[2])), 1e-12);
            double quantum = extent * 1e-7;
            var ids = new Dictionary<(long, long, long), int>();
            var corner = new int[tris.Length / 3];
            for (int m = 0; m < corner.Length; m++)
            {
                var key = ((long)Math.Round(tris[3 * m] / quantum), (long)Math.Round(tris[3 * m + 1] / quantum), (long)Math.Round(tris[3 * m + 2] / quantum));
                if (!ids.TryGetValue(key, out int id))
                    ids[key] = id = ids.Count;
                corner[m] = id;
            }
            vertexCount = ids.Count;
            return corner;
        }

        /// <summary>The shells whose triangles agree about their winding: every edge of the shell is run as often in one direction as in the other (so the shell is also closed).</summary>
        static HashSet<int> ConsistentShells(double[] tris, int[] labels)
        {
            int[] corner = WeldedCornerIds(tris, out _);
            var balance = new Dictionary<(int, int, int), int>();   // (shell, vertex, vertex)
            for (int t = 0; t < labels.Length; t++)
                for (int i = 0; i < 3; i++)
                {
                    int a = corner[3 * t + i], b = corner[3 * t + (i + 1) % 3];
                    if (a == b)
                        continue;   // a side that is shorter than the weld distance is no edge
                    var key = (labels[t], Math.Min(a, b), Math.Max(a, b));
                    balance.TryGetValue(key, out int sum);
                    balance[key] = sum + (a < b ? 1 : -1);
                }
            var consistent = new HashSet<int>(labels);
            foreach (KeyValuePair<(int, int, int), int> pair in balance)
                if (pair.Value != 0)
                    consistent.Remove(pair.Key.Item1);
            return consistent;
        }

        /// <summary>The shell of every triangle: triangles that share a vertex (at the same place) have the same label; the labels are numbered in the order of the first triangle of each shell.</summary>
        static int[] ShellLabels(double[] tris, out int count)
        {
            int triangleCount = tris.Length / 9;
            int[] corner = WeldedCornerIds(tris, out int vertexCount);
            var parent = new int[vertexCount];
            for (int i = 0; i < parent.Length; i++)
                parent[i] = i;
            int Find(int x)
            {
                while (parent[x] != x)
                {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                return x;
            }
            for (int t = 0; t < triangleCount; t++)
            {
                int a = Find(corner[3 * t]), b = Find(corner[3 * t + 1]), c = Find(corner[3 * t + 2]);
                if (a != b) parent[Math.Max(a, b)] = Math.Min(a, b);
                b = Find(corner[3 * t + 1]);
                c = Find(corner[3 * t + 2]);
                if (b != c) parent[Math.Max(b, c)] = Math.Min(b, c);
            }
            var labels = new int[triangleCount];
            var renumber = new Dictionary<int, int>();
            for (int t = 0; t < triangleCount; t++)
            {
                int root = Find(corner[3 * t]);
                if (!renumber.TryGetValue(root, out int label))
                    renumber[root] = label = renumber.Count;
                labels[t] = label;
            }
            count = renumber.Count;
            return labels;
        }

        /// <summary>
        /// Makes the winding face outward and drops the triangles that have no area; returns the triangles that are kept, with their labels. A shell with a consistent winding is kept or turned as a
        /// whole, by the sign of the volume it encloses. Only in a shell without one is every triangle tested by itself (it is turned if a point just in front of it is inside the shell): that test can
        /// be wrong for a triangle at a sharp edge or a narrow gap, and a wrongly turned triangle is a hole in the drawn surface.
        /// </summary>
        static double[] OrientOutward(double[] tris, int[] labels, ParallelOptions po, out int[] keptLabels)
        {
            int count = tris.Length / 9;
            HashSet<int> consistent = ConsistentShells(tris, labels);   // of all triangles: one without area still joins its neighbors
            var kept = new List<int>();
            var unit = new List<double[]>();
            for (int t = 0; t < count; t++)
            {
                int o = 9 * t;
                double ux = tris[o + 3] - tris[o], uy = tris[o + 4] - tris[o + 1], uz = tris[o + 5] - tris[o + 2];
                double vx = tris[o + 6] - tris[o], vy = tris[o + 7] - tris[o + 1], vz = tris[o + 8] - tris[o + 2];
                double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                double length = Math.Sqrt(nx * nx + ny * ny + nz * nz);
                if (length > 1e-12)
                {
                    kept.Add(t);
                    unit.Add(new[] { nx / length, ny / length, nz / length });
                }
            }
            var result = new double[9 * kept.Count];
            keptLabels = new int[kept.Count];
            for (int m = 0; m < kept.Count; m++)
            {
                Array.Copy(tris, 9 * kept[m], result, 9 * m, 9);
                keptLabels[m] = labels[kept[m]];
            }
            var byLabel = new Dictionary<int, List<int>>();
            for (int m = 0; m < kept.Count; m++)
            {
                if (!byLabel.TryGetValue(keptLabels[m], out List<int> list))
                    byLabel[keptLabels[m]] = list = new List<int>();
                list.Add(m);
            }
            var flip = new bool[kept.Count];
            foreach (KeyValuePair<int, List<int>> pair in byLabel)
            {
                if (consistent.Contains(pair.Key))
                {
                    double volume = 0.0;
                    int first = 9 * pair.Value[0];
                    double px = result[first], py = result[first + 1], pz = result[first + 2];
                    foreach (int m in pair.Value)
                    {
                        int o = 9 * m;
                        double ax = result[o] - px, ay = result[o + 1] - py, az = result[o + 2] - pz;
                        double bx = result[o + 3] - px, by = result[o + 4] - py, bz = result[o + 5] - pz;
                        double cx = result[o + 6] - px, cy = result[o + 7] - py, cz = result[o + 8] - pz;
                        volume += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
                    }
                    if (volume < 0.0)
                        foreach (int m in pair.Value)
                            flip[m] = true;
                    continue;
                }
                var part = new double[9 * pair.Value.Count];
                for (int m = 0; m < pair.Value.Count; m++)
                    Array.Copy(result, 9 * pair.Value[m], part, 9 * m, 9);
                var parity = new PointParity(part);
                List<int> members = pair.Value;
                Parallel.For(0, members.Count, po, n =>
                {
                    int m = members[n];
                    int o = 9 * m;
                    double cx = (result[o] + result[o + 3] + result[o + 6]) / 3.0, cy = (result[o + 1] + result[o + 4] + result[o + 7]) / 3.0, cz = (result[o + 2] + result[o + 5] + result[o + 8]) / 3.0;
                    flip[m] = parity.Inside(cx + unit[m][0] * OrientStep, cy + unit[m][1] * OrientStep, cz + unit[m][2] * OrientStep);
                });
            }
            for (int m = 0; m < kept.Count; m++)
                if (flip[m])
                    for (int a = 0; a < 3; a++)
                    {
                        double swap = result[9 * m + 3 + a];
                        result[9 * m + 3 + a] = result[9 * m + 6 + a];
                        result[9 * m + 6 + a] = swap;
                    }
            return result;
        }

        /// <summary>Smooth normals for the three corners of every triangle (9 numbers per triangle): the angle-weighted mean of the normals of the triangles that share the corner and whose normals are within the crease angle of this one's.</summary>
        static double[] CornerNormals(double[] tris, double creaseDegrees, ParallelOptions po)
        {
            int count = tris.Length / 9;
            var face = new double[3 * count];
            var angles = new double[3 * count];
            for (int t = 0; t < count; t++)
            {
                int o = 9 * t;
                double ux = tris[o + 3] - tris[o], uy = tris[o + 4] - tris[o + 1], uz = tris[o + 5] - tris[o + 2];
                double vx = tris[o + 6] - tris[o], vy = tris[o + 7] - tris[o + 1], vz = tris[o + 8] - tris[o + 2];
                double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                double length = Math.Sqrt(nx * nx + ny * ny + nz * nz);
                face[3 * t] = nx / length;
                face[3 * t + 1] = ny / length;
                face[3 * t + 2] = nz / length;
                for (int i = 0; i < 3; i++)
                {
                    int p = o + 3 * i, q = o + 3 * ((i + 1) % 3), r = o + 3 * ((i + 2) % 3);
                    double ax = tris[q] - tris[p], ay = tris[q + 1] - tris[p + 1], az = tris[q + 2] - tris[p + 2];
                    double bx = tris[r] - tris[p], by = tris[r + 1] - tris[p + 1], bz = tris[r + 2] - tris[p + 2];
                    double denominator = Math.Sqrt(ax * ax + ay * ay + az * az) * Math.Sqrt(bx * bx + by * by + bz * bz);
                    double cosine = denominator > 0.0 ? (ax * bx + ay * by + az * bz) / denominator : 1.0;
                    angles[3 * t + i] = Math.Acos(Math.Max(-1.0, Math.Min(1.0, cosine)));
                }
            }
            var groups = new Dictionary<(long, long, long), List<int>>();
            for (int corner = 0; corner < 3 * count; corner++)
            {
                var key = ((long)Math.Round(tris[3 * corner] / 1e-6), (long)Math.Round(tris[3 * corner + 1] / 1e-6), (long)Math.Round(tris[3 * corner + 2] / 1e-6));
                if (!groups.TryGetValue(key, out List<int> list))
                    groups[key] = list = new List<int>();
                list.Add(corner);
            }
            var result = new double[9 * count];
            double cosineLimit = Math.Cos(creaseDegrees * Math.PI / 180.0);
            var groupList = new List<List<int>>(groups.Values);
            Parallel.For(0, groupList.Count, po, g =>
            {
                foreach (int i in groupList[g])
                {
                    double sx = 0, sy = 0, sz = 0;
                    int fi = i / 3;
                    foreach (int j in groupList[g])
                    {
                        int fj = j / 3;
                        double dot = face[3 * fi] * face[3 * fj] + face[3 * fi + 1] * face[3 * fj + 1] + face[3 * fi + 2] * face[3 * fj + 2];
                        if (dot >= cosineLimit)
                        {
                            sx += angles[j] * face[3 * fj];
                            sy += angles[j] * face[3 * fj + 1];
                            sz += angles[j] * face[3 * fj + 2];
                        }
                    }
                    double length = Math.Sqrt(sx * sx + sy * sy + sz * sz);
                    if (length < 1e-12)
                        length = 1.0;
                    result[3 * i] = sx / length;
                    result[3 * i + 1] = sy / length;
                    result[3 * i + 2] = sz / length;
                }
            });
            return result;
        }

        // ---- clipping ---------------------------------------------------------------------------------------

        /// <summary>Sutherland-Hodgman against one plane. A vertex is (x, y, z, nx, ny, nz); the vertices on the plane are kept.</summary>
        static List<double[]> ClipAxis(List<double[]> polygon, int axis, double value, bool keepAbove)
        {
            var result = new List<double[]>(polygon.Count + 2);
            int count = polygon.Count;
            for (int i = 0; i < count; i++)
            {
                double[] a = polygon[i], b = polygon[(i + 1) % count];
                double da = keepAbove ? a[axis] - value : value - a[axis];
                double db = keepAbove ? b[axis] - value : value - b[axis];
                if (da >= 0.0)
                    result.Add(a);
                if ((da >= 0.0) != (db >= 0.0))
                {
                    double t = da / (da - db);
                    var v = new double[6];
                    for (int k = 0; k < 6; k++)
                        v[k] = a[k] + (b[k] - a[k]) * t;
                    result.Add(v);
                }
            }
            return result;
        }

        static double PolygonArea(List<double[]> polygon)
        {
            double[] p0 = polygon[0];
            double tx = 0, ty = 0, tz = 0;
            for (int i = 1; i < polygon.Count - 1; i++)
            {
                double ax = polygon[i][0] - p0[0], ay = polygon[i][1] - p0[1], az = polygon[i][2] - p0[2];
                double bx = polygon[i + 1][0] - p0[0], by = polygon[i + 1][1] - p0[1], bz = polygon[i + 1][2] - p0[2];
                tx += ay * bz - az * by;
                ty += az * bx - ax * bz;
                tz += ax * by - ay * bx;
            }
            return 0.5 * Math.Sqrt(tx * tx + ty * ty + tz * tz);
        }

        static void AxisRange(List<double[]> polygon, int axis, out int first, out int last)
        {
            double low = double.MaxValue, high = double.MinValue;
            foreach (double[] v in polygon)
            {
                if (v[axis] < low) low = v[axis];
                if (v[axis] > high) high = v[axis];
            }
            first = (int)Math.Floor(low);
            last = (int)Math.Floor(high);
        }

        /// <summary>
        /// Clips a triangle against every cell it overlaps, as cell by cell clipping against the six planes in the order x, y, z (low, high) would, but narrowing the range of cells with every axis.
        /// Calls `emit` with the cell and the part of the triangle in it, when that has an area.
        /// </summary>
        static void ClipToCells(List<double[]> triangle, Action<int, int, int, List<double[]>> emit)
        {
            AxisRange(triangle, 0, out int x0, out int x1);
            for (int cx = x0; cx <= x1; cx++)
            {
                List<double[]> px = ClipAxis(triangle, 0, cx, true);
                if (px.Count < 3) continue;
                px = ClipAxis(px, 0, cx + 1, false);
                if (px.Count < 3) continue;
                AxisRange(px, 1, out int y0, out int y1);
                for (int cy = y0; cy <= y1; cy++)
                {
                    List<double[]> py = ClipAxis(px, 1, cy, true);
                    if (py.Count < 3) continue;
                    py = ClipAxis(py, 1, cy + 1, false);
                    if (py.Count < 3) continue;
                    AxisRange(py, 2, out int z0, out int z1);
                    for (int cz = z0; cz <= z1; cz++)
                    {
                        List<double[]> pz = ClipAxis(py, 2, cz, true);
                        if (pz.Count < 3) continue;
                        pz = ClipAxis(pz, 2, cz + 1, false);
                        if (pz.Count < 3) continue;
                        if (PolygonArea(pz) > MinArea)
                            emit(cx, cy, cz, pz);
                    }
                }
            }
        }

        // ---- the caps ---------------------------------------------------------------------------------------

        struct P2
        {
            public readonly double u, v;
            public P2(double u, double v)
            {
                this.u = u;
                this.v = v;
            }
        }

        struct Segment
        {
            public readonly P2 a, b;
            public Segment(P2 a, P2 b)
            {
                this.a = a;
                this.b = b;
            }
        }

        /// <summary>The segments in which the convex polygons cross the plane (coordinate `axis` equal to `plane`), as pairs of points in the other two axes (u, v) = ((axis + 1) % 3, (axis + 2) % 3).</summary>
        static List<Segment> SliceSegments(List<List<double[]>> polygons, int axis, double plane)
        {
            int u = (axis + 1) % 3, v = (axis + 2) % 3;
            var segments = new List<Segment>();
            foreach (List<double[]> polygon in polygons)
            {
                var points = new List<P2>();
                int count = polygon.Count;
                for (int i = 0; i < count; i++)
                {
                    double[] a = polygon[i], b = polygon[(i + 1) % count];
                    double da = a[axis] - plane, db = b[axis] - plane;
                    if ((da >= 0.0) != (db >= 0.0))
                    {
                        double t = da / (da - db);
                        points.Add(new P2(a[u] + (b[u] - a[u]) * t, a[v] + (b[v] - a[v]) * t));
                    }
                }
                if (points.Count == 2 && (Math.Abs(points[0].u - points[1].u) > 1e-12 || Math.Abs(points[0].v - points[1].v) > 1e-12))
                    segments.Add(new Segment(points[0], points[1]));
            }
            return segments;
        }

        /// <summary>The points of the polyline that the segments form, if they form exactly one open polyline; else null.</summary>
        static List<P2> Chain(List<Segment> segments)
        {
            var nodes = new List<P2>();
            int Node(P2 p)
            {
                for (int i = 0; i < nodes.Count; i++)
                    if (Math.Abs(p.u - nodes[i].u) < 1e-9 && Math.Abs(p.v - nodes[i].v) < 1e-9)
                        return i;
                nodes.Add(p);
                return nodes.Count - 1;
            }

            var adjacent = new Dictionary<int, List<int>>();
            var order = new List<int>();   // the nodes in the order they got a neighbor
            foreach (Segment s in segments)
            {
                int ia = Node(s.a), ib = Node(s.b);
                if (ia == ib)
                    continue;
                if (!adjacent.ContainsKey(ia)) { adjacent[ia] = new List<int>(); order.Add(ia); }
                if (!adjacent.ContainsKey(ib)) { adjacent[ib] = new List<int>(); order.Add(ib); }
                adjacent[ia].Add(ib);
                adjacent[ib].Add(ia);
            }
            var ends = new List<int>();
            foreach (int i in order)
                if (adjacent[i].Count == 1)
                    ends.Add(i);
            if (ends.Count != 2)
                return null;
            foreach (List<int> list in adjacent.Values)
                if (list.Count > 2)
                    return null;
            var chain = new List<int> { ends[0] };
            int previous = -1, current = ends[0];
            while (true)
            {
                int following = -1;
                foreach (int n in adjacent[current])
                    if (n != previous)
                    {
                        following = n;
                        break;
                    }
                if (following < 0 || chain.Contains(following))
                    break;
                previous = current;
                current = following;
                chain.Add(current);
            }
            if (chain.Count != adjacent.Count)
                return null;
            var result = new List<P2>();
            foreach (int i in chain)
                result.Add(nodes[i]);
            return result;
        }

        static double Mod4(double x) => x - 4.0 * Math.Floor(x / 4.0);

        /// <summary>The place of a point on the border of the square as a number in [0, 4) going counterclockwise from the corner (u0, v0), or NaN if the point is not on the border.</summary>
        static double Perimeter(P2 p, double u0, double u1, double v0, double v1)
        {
            const double eps = 1e-7;
            double du = u1 - u0, dv = v1 - v0;
            if (Math.Abs(p.v - v0) < eps)
                return Mod4((p.u - u0) / du);
            if (Math.Abs(p.u - u1) < eps)
                return 1.0 + (p.v - v0) / dv;
            if (Math.Abs(p.v - v1) < eps)
                return 2.0 + (u1 - p.u) / du;
            if (Math.Abs(p.u - u0) < eps)
                return Mod4(3.0 + (v1 - p.v) / dv);
            return double.NaN;
        }

        static double Cross(List<P2> points, int a, int b, int c) =>
            (points[b].u - points[a].u) * (points[c].v - points[a].v) - (points[b].v - points[a].v) * (points[c].u - points[a].u);

        /// <summary>Ear clipping of a simple counterclockwise polygon in (u, v): triples of point numbers, or null if it fails.</summary>
        static List<int[]> TriangulatePolygon(List<P2> points)
        {
            int count = points.Count;
            if (count < 3)
                return null;
            var index = new List<int>();
            for (int i = 0; i < count; i++)
                index.Add(i);
            var triangles = new List<int[]>();

            bool StrictlyInside(int p, int a, int b, int c)
            {
                double d1 = Cross(points, a, b, p), d2 = Cross(points, b, c, p), d3 = Cross(points, c, a, p);
                return d1 > 1e-14 && d2 > 1e-14 && d3 > 1e-14;
            }

            while (index.Count > 3)
            {
                bool found = false;
                for (int i = 0; i < index.Count; i++)
                {
                    int a = index[(i + index.Count - 1) % index.Count], b = index[i], c = index[(i + 1) % index.Count];
                    if (Cross(points, a, b, c) <= 1e-14)
                        continue;   // a reflex corner, or a straight or doubled one
                    bool blocked = false;
                    foreach (int j in index)
                        if (j != a && j != b && j != c && StrictlyInside(j, a, b, c))
                        {
                            blocked = true;
                            break;
                        }
                    if (blocked)
                        continue;
                    triangles.Add(new[] { a, b, c });
                    index.RemoveAt(i);
                    found = true;
                    break;
                }
                if (!found)
                {
                    // no ear: straight or doubled points keep the polygon from shrinking: take one out and go on, or give up
                    int straight = -1;
                    for (int i = 0; i < index.Count; i++)
                        if (Math.Abs(Cross(points, index[(i + index.Count - 1) % index.Count], index[i], index[(i + 1) % index.Count])) <= 1e-14)
                        {
                            straight = i;
                            break;
                        }
                    if (straight < 0)
                        return null;
                    index.RemoveAt(straight);
                }
            }
            if (index.Count == 3 && Cross(points, index[0], index[1], index[2]) > 1e-14)
                triangles.Add(new[] { index[0], index[1], index[2] });
            return triangles;
        }

        static double TriangleTwiceArea(List<P2> polygon, int[] t) =>
            (polygon[t[1]].u - polygon[t[0]].u) * (polygon[t[2]].v - polygon[t[0]].v) - (polygon[t[1]].v - polygon[t[0]].v) * (polygon[t[2]].u - polygon[t[0]].u);

        /// <summary>The cap when the cross-section within the square is one polyline from a point of the border to another: it cuts the square into two parts, of which one is inside. Null if the case is not this one.</summary>
        static List<P2[]> CapFromOneChain(List<P2> chain, double u0, double u1, double v0, double v1, Func<double, double, bool> isInside)
        {
            double ta = Perimeter(chain[0], u0, u1, v0, v1);
            double tb = Perimeter(chain[chain.Count - 1], u0, u1, v0, v1);
            if (double.IsNaN(ta) || double.IsNaN(tb) || Math.Abs(ta - tb) < 1e-9 || Math.Abs(Math.Abs(ta - tb) - 4.0) < 1e-9)
                return null;
            var corners = new[] { new P2(u0, v0), new P2(u1, v0), new P2(u1, v1), new P2(u0, v1) };
            var reversed = new List<P2>(chain);
            reversed.Reverse();

            var polygons = new List<P2>[2];
            var partTriangles = new List<int[]>[2];
            for (int part = 0; part < 2; part++)
            {
                List<P2> first = part == 0 ? chain : reversed;
                double taPart = part == 0 ? ta : tb, tbPart = part == 0 ? tb : ta;
                // this part is bounded by the polyline (from the point at taPart to the point at tbPart) and the border from tbPart back to taPart, counterclockwise
                var polygon = new List<P2>(first);
                var ordered = new List<int>();
                for (int k = 0; k < 4; k++)
                {
                    double along = Mod4(k - tbPart);
                    if (along > 1e-9 && along < Mod4(taPart - tbPart) - 1e-9)
                        ordered.Add(k);
                }
                ordered.Sort((p, q) => Mod4(p - tbPart).CompareTo(Mod4(q - tbPart)));
                foreach (int k in ordered)
                    polygon.Add(corners[k]);
                double twiceArea = 0.0;
                for (int i = 0; i < polygon.Count; i++)
                {
                    P2 p = polygon[i], q = polygon[(i + 1) % polygon.Count];
                    twiceArea += p.u * q.v - q.u * p.v;
                }
                if (twiceArea < 0.0)
                    return null;   // the polyline folds back on itself: not a simple cut
                List<int[]> triangles = TriangulatePolygon(polygon);
                if (triangles == null)
                    return null;
                polygons[part] = polygon;
                partTriangles[part] = triangles;
            }
            // the two parts together are the square (a check of the cut)
            double total = 0.0;
            for (int part = 0; part < 2; part++)
                foreach (int[] t in partTriangles[part])
                    total += 0.5 * TriangleTwiceArea(polygons[part], t);
            if (Math.Abs(total - (u1 - u0) * (v1 - v0)) > 1e-6 * (u1 - u0) * (v1 - v0))
                return null;
            // which part is inside: look at the middle of the largest triangle of the first one, which is far from the cut
            int[] best = null;
            double bestArea = double.MinValue;
            foreach (int[] t in partTriangles[0])
            {
                double area = Math.Abs(TriangleTwiceArea(polygons[0], t));
                if (area > bestArea)
                {
                    bestArea = area;
                    best = t;
                }
            }
            if (best == null)
                return null;
            double mu = (polygons[0][best[0]].u + polygons[0][best[1]].u + polygons[0][best[2]].u) / 3.0;
            double mv = (polygons[0][best[0]].v + polygons[0][best[1]].v + polygons[0][best[2]].v) / 3.0;
            int chosen = isInside(mu, mv) ? 0 : 1;
            var result = new List<P2[]>();
            foreach (int[] t in partTriangles[chosen])
                result.Add(new[] { polygons[chosen][t[0]], polygons[chosen][t[1]], polygons[chosen][t[2]] });
            return result;
        }

        /// <summary>
        /// The inside of a cross-section within the square [u0, u1] x [v0, v1], as triangles in (u, v), counterclockwise. The usual case, one polyline from one point of the border to another, is cut into two
        /// polygons that are triangulated. Any other case: the square is cut into slabs at the u of every segment end; in a slab the segments that span it do not cross, so the space between two of them alternates inside, outside.
        /// </summary>
        static List<P2[]> CapPolygons(List<Segment> segments, double u0, double u1, double v0, double v1, Func<double, double, bool> isInside)
        {
            if (segments.Count > 0)
            {
                List<P2> chain = Chain(segments);
                if (chain != null)
                {
                    List<P2[]> done = CapFromOneChain(chain, u0, u1, v0, v1, isInside);
                    if (done != null)
                        return done;
                }
            }
            var cutSet = new SortedSet<double> { u0, u1 };
            foreach (Segment s in segments)
            {
                if (s.a.u > u0 && s.a.u < u1) cutSet.Add(s.a.u);
                if (s.b.u > u0 && s.b.u < u1) cutSet.Add(s.b.u);
            }
            var cuts = new List<double>(cutSet);
            var lines = new List<double[]>();   // (u of the start, v there, u of the end, v there), the start has the smaller u
            foreach (Segment s in segments)
            {
                double ua = s.a.u, va = s.a.v, ub = s.b.u, vb = s.b.v;
                if (ua > ub)
                {
                    double swap = ua; ua = ub; ub = swap;
                    swap = va; va = vb; vb = swap;
                }
                if (ub - ua > 1e-12)
                    lines.Add(new[] { ua, va, ub, vb });
            }
            var triangles = new List<P2[]>();
            for (int k = 0; k < cuts.Count - 1; k++)
            {
                double left = cuts[k], right = cuts[k + 1];
                if (right - left < 1e-9)
                    continue;
                double middle = 0.5 * (left + right);
                var spanning = new List<double[]>();
                foreach (double[] line in lines)
                {
                    double ua = line[0], va = line[1], ub = line[2], vb = line[3];
                    if (ua <= left + 1e-9 && ub >= right - 1e-9)
                    {
                        double slope = (vb - va) / (ub - ua);
                        double atLeft = va + slope * (left - ua), atRight = va + slope * (right - ua);
                        spanning.Add(new[] { 0.5 * (atLeft + atRight), Math.Min(Math.Max(atLeft, v0), v1), Math.Min(Math.Max(atRight, v0), v1) });
                    }
                }
                spanning.Sort((p, q) =>
                {
                    for (int c = 0; c < 3; c++)
                    {
                        int compared = p[c].CompareTo(q[c]);
                        if (compared != 0)
                            return compared;
                    }
                    return 0;
                });
                var borders = new List<double[]> { new[] { v0, v0 } };
                foreach (double[] s in spanning)
                    borders.Add(new[] { s[1], s[2] });
                borders.Add(new[] { v1, v1 });
                var middles = new double[borders.Count];
                for (int i = 0; i < borders.Count; i++)
                    middles[i] = 0.5 * (borders[i][0] + borders[i][1]);
                // the space between two borders alternates between inside and outside; the thickest space tells which it is: the point is far from any surface
                int thickest = 0;
                double thickestSize = double.MinValue;
                for (int i = 0; i < borders.Count - 1; i++)
                    if (middles[i + 1] - middles[i] > thickestSize)
                    {
                        thickestSize = middles[i + 1] - middles[i];
                        thickest = i;
                    }
                if (thickestSize < 1e-9)
                    continue;
                bool thickestIsInside = isInside(middle, 0.5 * (middles[thickest] + middles[thickest + 1]));
                for (int i = 0; i < borders.Count - 1; i++)
                {
                    bool inside = (i - thickest) % 2 == 0 ? thickestIsInside : !thickestIsInside;
                    if (!inside)
                        continue;
                    double la = borders[i][0], lb = borders[i][1], ha = borders[i + 1][0], hb = borders[i + 1][1];
                    var quad = new[] { new P2(left, la), new P2(right, lb), new P2(right, hb), new P2(left, ha) };
                    var pair = new[] { new[] { quad[0], quad[1], quad[2] }, new[] { quad[0], quad[2], quad[3] } };
                    foreach (P2[] tri in pair)
                    {
                        double twiceArea = (tri[1].u - tri[0].u) * (tri[2].v - tri[0].v) - (tri[1].v - tri[0].v) * (tri[2].u - tri[0].u);
                        if (twiceArea > 1e-12)
                            triangles.Add(tri);
                    }
                }
            }
            return triangles;
        }

        // ---- the baking -------------------------------------------------------------------------------------

        sealed class Piece
        {
            public readonly int triangle;
            public readonly List<double[]> polygon;

            public Piece(int triangle, List<double[]> polygon)
            {
                this.triangle = triangle;
                this.polygon = polygon;
            }
        }

        sealed class ChunkBuild
        {
            public readonly List<double[]> vertices = new List<double[]>();   // (x, y, z, nx, ny, nz) in cell units
            public readonly List<int> triangles = new List<int>();            // three vertex numbers each
        }

        static void AddTriangle(ChunkBuild chunk, double[] a, double[] b, double[] c)
        {
            int baseIndex = chunk.vertices.Count;
            chunk.vertices.Add(a);
            chunk.vertices.Add(b);
            chunk.vertices.Add(c);
            chunk.triangles.Add(baseIndex);
            chunk.triangles.Add(baseIndex + 1);
            chunk.triangles.Add(baseIndex + 2);
        }

        static double[] CapCorner(int axis, int u, int v, double plane, double pu, double pv, int side)
        {
            var corner = new double[6];
            corner[axis] = plane;
            corner[u] = pu;
            corner[v] = pv;
            corner[3 + axis] = side;
            return corner;
        }

        /// <summary>
        /// The nearest voxel that is present to a cell that has none: the one whose box is nearest to `centroid` (a point in the cell); ties go to the one nearer in steps, then the first by index. Searches in growing
        /// shells around the cell and stops when no farther shell can hold a nearer box; when the shells would hold more cells than there are voxels it goes over the voxels instead. `maxReach` (0: none) limits the
        /// largest index difference. Returns false when there is no voxel within reach.
        /// </summary>
        static bool NearestVoxel(VoxelCell cell, double[] centroid, HashSet<VoxelCell> solid, VoxelCell[] voxelList, int maxReach, out VoxelCell best)
        {
            best = default;
            VoxelCell bestCell = default;
            bool found = false;
            double bestDistance = double.MaxValue;
            int bestSteps = int.MaxValue;

            void Consider(VoxelCell candidate)
            {
                double dx = Math.Max(0.0, Math.Max(candidate.i - centroid[0], centroid[0] - (candidate.i + 1.0)));
                double dy = Math.Max(0.0, Math.Max(candidate.j - centroid[1], centroid[1] - (candidate.j + 1.0)));
                double dz = Math.Max(0.0, Math.Max(candidate.k - centroid[2], centroid[2] - (candidate.k + 1.0)));
                double distance = dx * dx + dy * dy + dz * dz;
                int steps = Math.Abs(candidate.i - cell.i) + Math.Abs(candidate.j - cell.j) + Math.Abs(candidate.k - cell.k);
                bool better = !found || distance < bestDistance || (distance == bestDistance && (steps < bestSteps || (steps == bestSteps && candidate.CompareTo(bestCell) < 0)));
                if (better)
                {
                    found = true;
                    bestCell = candidate;
                    bestDistance = distance;
                    bestSteps = steps;
                }
            }

            int limit = maxReach > 0 ? maxReach : int.MaxValue;
            long visited = 0;
            for (int r = 1; r <= limit; r++)
            {
                if (found && (double)(r - 1) * (r - 1) > bestDistance)
                    break;
                long ring = (2L * r + 1) * (2L * r + 1) * (2L * r + 1) - (2L * r - 1) * (2L * r - 1) * (2L * r - 1);
                visited += ring;
                if (visited > 4L * voxelList.Length + 64)
                {
                    // the shells would hold more cells than there are voxels: look at the voxels
                    found = false;
                    bestDistance = double.MaxValue;
                    bestSteps = int.MaxValue;
                    foreach (VoxelCell candidate in voxelList)
                    {
                        int reach = Math.Max(Math.Abs(candidate.i - cell.i), Math.Max(Math.Abs(candidate.j - cell.j), Math.Abs(candidate.k - cell.k)));
                        if (reach <= limit)
                            Consider(candidate);
                    }
                    best = bestCell;
                    return found;
                }
                for (int dx = -r; dx <= r; dx++)
                    for (int dy = -r; dy <= r; dy++)
                    {
                        bool edge = Math.Abs(dx) == r || Math.Abs(dy) == r;
                        for (int dz = -r; dz <= r; dz += edge ? 1 : 2 * r)
                        {
                            var candidate = new VoxelCell(cell.i + dx, cell.j + dy, cell.k + dz);
                            if (solid.Contains(candidate))
                                Consider(candidate);
                        }
                    }
            }
            best = bestCell;
            return found;
        }

        /// <summary>
        /// Bakes the chunks of the voxels.
        /// </summary>
        /// <param name="triangles">The mesh: nine floats for each triangle (three corners, xyz), in the units of the object (the units of the voxel size and the origin) and in its frame (y up).</param>
        /// <param name="originX">The origin of the grid of the object (the world position of the lower corner of cell (0, 0, 0)).</param>
        /// <param name="voxelSize">The edge of a voxel.</param>
        /// <param name="voxels">The voxels that are present (cells; the indices may be negative).</param>
        public static SmoothChunkResult Bake(float[] triangles, float originX, float originY, float originZ, float voxelSize, IReadOnlyCollection<VoxelCell> voxels, SmoothChunkOptions options)
        {
            if (options == null)
                options = new SmoothChunkOptions();
            var result = new SmoothChunkResult();
            if (triangles == null || triangles.Length < 9 || voxels.Count == 0)
                return result;
            int threads = options.maxThreads > 0 ? options.maxThreads : Math.Max(1, Environment.ProcessorCount);
            result.threads = threads;
            // The stages that fan out (the ray tests, the clipping, the caps and the welding) split their work over the threads: the work items are independent, read the same data and
            // write each its own slot, and the results are joined in the order of the items, so the chunks do not depend on the number of threads or on their timing.
            var po = new ParallelOptions { MaxDegreeOfParallelism = threads, CancellationToken = options.cancel };
            var clock = Stopwatch.StartNew();
            string stageName = null;
            double stageStart = 0.0;
            void Stage(string name)
            {
                options.cancel.ThrowIfCancellationRequested();
                double now = clock.Elapsed.TotalMilliseconds;
                if (stageName != null)
                    result.stageMilliseconds.Add(new KeyValuePair<string, double>(stageName, now - stageStart));
                stageName = name;
                stageStart = now;
                if (name != null && options.progress != null)
                    options.progress(name);
            }
            Stage("prepare");
            double size = voxelSize;
            var solid = new HashSet<VoxelCell>(voxels);
            var voxelList = new VoxelCell[solid.Count];
            solid.CopyTo(voxelList);
            Array.Sort(voxelList);

            // the mesh in cell units, shrunk about the middle of its box and the voxels' by Guard and nudged, so that no face lies exactly in a plane between cells
            int triangleCount = triangles.Length / 9;
            var cellTris = new double[9 * triangleCount];
            double[] origin = { originX, originY, originZ };
            double[] low = { double.MaxValue, double.MaxValue, double.MaxValue }, high = { double.MinValue, double.MinValue, double.MinValue };
            for (int m = 0; m < cellTris.Length; m++)
            {
                int a = m % 3;
                double u = (triangles[m] - origin[a]) / size;
                cellTris[m] = u;
                if (u < low[a]) low[a] = u;
                if (u > high[a]) high[a] = u;
            }
            foreach (VoxelCell cell in voxelList)
            {
                low[0] = Math.Min(low[0], cell.i); high[0] = Math.Max(high[0], cell.i + 1.0);
                low[1] = Math.Min(low[1], cell.j); high[1] = Math.Max(high[1], cell.j + 1.0);
                low[2] = Math.Min(low[2], cell.k); high[2] = Math.Max(high[2], cell.k + 1.0);
            }
            double[] center = new double[3], shrink = new double[3];
            for (int a = 0; a < 3; a++)
            {
                center[a] = 0.5 * (low[a] + high[a]);
                shrink[a] = 1.0 - 2.0 * Guard / Math.Max(high[a] - low[a], 1.0);
            }
            for (int m = 0; m < cellTris.Length; m++)
            {
                int a = m % 3;
                cellTris[m] = center[a] + (cellTris[m] - center[a]) * shrink[a] + GuardOffset[a];
            }

            // 1. the shells, the winding turned outward, the smooth normals
            Stage("shells");
            int[] allLabels = ShellLabels(cellTris, out int shellCount);
            Stage("orient");
            double[] tris = OrientOutward(cellTris, allLabels, po, out int[] labels);
            int count = tris.Length / 9;
            if (count == 0)
            {
                Stage(null);
                return result;
            }
            Stage("normals");
            double[] normals = CornerNormals(tris, options.creaseDegrees, po);

            // 2. clip every triangle against the cells it overlaps (all of them: the surface of a part whose voxels were removed passes through cells that are far from any voxel)
            Stage("clip");
            var pieces = new Dictionary<VoxelCell, List<Piece>>();
            const int ClipBlock = 256;
            int blockCount = (count + ClipBlock - 1) / ClipBlock;
            var blockPieces = new List<KeyValuePair<VoxelCell, Piece>>[blockCount];
            Parallel.For(0, blockCount, po, block =>
            {
                var found = new List<KeyValuePair<VoxelCell, Piece>>();
                int end = Math.Min(count, (block + 1) * ClipBlock);
                for (int t = block * ClipBlock; t < end; t++)
                {
                    var corners = new List<double[]>(3);
                    for (int i = 0; i < 3; i++)
                        corners.Add(new[] { tris[9 * t + 3 * i], tris[9 * t + 3 * i + 1], tris[9 * t + 3 * i + 2], normals[9 * t + 3 * i], normals[9 * t + 3 * i + 1], normals[9 * t + 3 * i + 2] });
                    int triangleNumber = t;
                    ClipToCells(corners, (cx, cy, cz, polygon) => found.Add(new KeyValuePair<VoxelCell, Piece>(new VoxelCell(cx, cy, cz), new Piece(triangleNumber, polygon))));
                }
                blockPieces[block] = found;
            });
            foreach (List<KeyValuePair<VoxelCell, Piece>> found in blockPieces)   // in the order of the triangles
                foreach (KeyValuePair<VoxelCell, Piece> pair in found)
                {
                    if (!pieces.TryGetValue(pair.Key, out List<Piece> list))
                        pieces[pair.Key] = list = new List<Piece>();
                    list.Add(pair.Value);
                }
            blockPieces = null;

            Stage("cavities");
            // 2a. closed cavities. The wall of one is a connected piece of the mesh of its own (a shell) that is inside another shell and of which no triangle is in a cell that is not a voxel or that has
            // an empty cell next to it. It is decided for the shell as a whole: a triangle of the outer surface can also have voxels all around it (the side of a narrow groove or recess), and without it
            // the groove has no sides and the inside test of the caps is wrong for the points above it. The walls are only counted here: 2b leaves them out, and the inside test keeps them (the cavity is solid)
            var outsideCache = new Dictionary<VoxelCell, bool>();
            bool OnTheOutside(VoxelCell cell)
            {
                if (outsideCache.TryGetValue(cell, out bool known))
                    return known;
                bool outside = !solid.Contains(cell);
                if (!outside)
                    foreach (int[] d in Neighbors26)
                        if (!solid.Contains(new VoxelCell(cell.i + d[0], cell.j + d[1], cell.k + d[2])))
                        {
                            outside = true;
                            break;
                        }
                outsideCache[cell] = outside;
                return outside;
            }

            ShellPointParity shells = shellCount > 1 ? new ShellPointParity(tris, labels, null) : null;
            if (shells != null)
            {
                var inACell = new bool[count];
                var outerShells = new HashSet<int>();
                foreach (KeyValuePair<VoxelCell, List<Piece>> pair in pieces)
                {
                    bool outside = OnTheOutside(pair.Key);
                    foreach (Piece piece in pair.Value)
                    {
                        inACell[piece.triangle] = true;
                        if (outside)
                            outerShells.Add(labels[piece.triangle]);
                    }
                }
                int cavityCount = 0;
                Parallel.For(0, count, po, t =>
                {
                    if (!inACell[t] || outerShells.Contains(labels[t]))
                        return;
                    var middle = new[]
                    {
                        (tris[9 * t] + tris[9 * t + 3] + tris[9 * t + 6]) / 3.0,
                        (tris[9 * t + 1] + tris[9 * t + 4] + tris[9 * t + 7]) / 3.0,
                        (tris[9 * t + 2] + tris[9 * t + 5] + tris[9 * t + 8]) / 3.0,
                    };
                    if (shells.Inside(middle, labels[t]))
                        Interlocked.Increment(ref cavityCount);
                });
                result.cavityTriangles = cavityCount;
            }

            // 2b. a mesh of several shells is the union of them: the pieces of a shell that are inside another shell are inside the object
            if (shells != null)
            {
                Stage("other shells");
                var shellCells = new List<VoxelCell>(pieces.Keys);
                var keptPieces = new List<Piece>[shellCells.Count];
                var leftOutOfCell = new int[shellCells.Count];
                Parallel.For(0, shellCells.Count, po, n =>
                {
                    var kept = new List<Piece>();
                    int cellLeftOut = 0;
                    foreach (Piece piece in pieces[shellCells[n]])
                    {
                        var parts = new List<List<double[]>>();
                        OutsideOfOtherShells(piece.polygon, labels[piece.triangle], shells, SplitDepth, parts, ref cellLeftOut);
                        foreach (List<double[]> part in parts)
                            kept.Add(new Piece(piece.triangle, part));
                    }
                    keptPieces[n] = kept;
                    leftOutOfCell[n] = cellLeftOut;
                });
                for (int n = 0; n < shellCells.Count; n++)
                {
                    result.piecesInsideOtherShells += leftOutOfCell[n];
                    if (keptPieces[n].Count > 0)
                        pieces[shellCells[n]] = keptPieces[n];
                    else
                        pieces.Remove(shellCells[n]);
                }
            }

            Stage("owners");
            // 3. who owns what: a cell that is a voxel is its own chunk's; the pieces of a cell that is not a voxel go to the nearest voxel that is present
            var owner = new Dictionary<VoxelCell, VoxelCell>();
            var cellsWithPieces = new List<VoxelCell>(pieces.Keys);
            cellsWithPieces.Sort();   // the same order every time
            foreach (VoxelCell cell in cellsWithPieces)
            {
                if (solid.Contains(cell))
                {
                    owner[cell] = cell;
                    continue;
                }
                var centroid = new double[3];
                double weight = 0.0;
                foreach (Piece piece in pieces[cell])
                {
                    double area = PolygonArea(piece.polygon);
                    var mean = new double[3];
                    foreach (double[] v in piece.polygon)
                        for (int a = 0; a < 3; a++)
                            mean[a] += v[a];
                    for (int a = 0; a < 3; a++)
                        centroid[a] += area * mean[a] / piece.polygon.Count;
                    weight += area;
                }
                for (int a = 0; a < 3; a++)
                    centroid[a] /= weight;
                if (NearestVoxel(cell, centroid, solid, voxelList, options.maxReach, out VoxelCell nearest))
                {
                    owner[cell] = nearest;
                    result.cellsGivenToAVoxel++;
                    int reach = Math.Max(Math.Abs(nearest.i - cell.i), Math.Max(Math.Abs(nearest.j - cell.j), Math.Abs(nearest.k - cell.k)));
                    if (reach > 1)
                        result.cellsGivenFarther++;
                    if (reach > result.farthestGiven)
                        result.farthestGiven = reach;
                }
                else
                {
                    result.cellsLost++;
                }
            }
            // the voxels that have no pieces are plain boxes, but they are solid: a chunk next to one needs a cap
            VoxelCell ChunkOf(VoxelCell cell, out bool has)
            {
                if (owner.TryGetValue(cell, out VoxelCell chunkVoxel))
                {
                    has = true;
                    return chunkVoxel;
                }
                has = solid.Contains(cell);
                return cell;
            }

            // for the faces of the cells: does a solid cell that is not in this chunk's cells border it? "relevant" is a voxel or a cell next to one (where no piece means no mesh solid)
            bool Relevant(VoxelCell cell)
            {
                if (solid.Contains(cell))
                    return true;
                foreach (int[] d in Neighbors26)
                    if (solid.Contains(new VoxelCell(cell.i + d[0], cell.j + d[1], cell.k + d[2])))
                        return true;
                return false;
            }

            Stage("caps");
            // 4. the geometry of every chunk: its pieces, and the caps of the cells' faces that border another solid
            var parity = new ShellPointParity(tris, labels, null);   // every triangle: a ray that misses a surface it crosses would turn the inside out
            var chunks = new Dictionary<VoxelCell, ChunkBuild>();
            int capCount = 0;
            // every cell builds its own part of the chunk of its owner (the pieces of the cell and the caps of its faces), the parts are joined in the order of the cells
            var fragments = new ChunkBuild[cellsWithPieces.Count];
            var fragmentCaps = new int[cellsWithPieces.Count];
            Parallel.For(0, cellsWithPieces.Count, po, cellNumber =>
            {
                VoxelCell cell = cellsWithPieces[cellNumber];
                if (!owner.TryGetValue(cell, out VoxelCell chunkVoxel))
                    return;
                var chunk = new ChunkBuild();
                int caps = 0;
                List<Piece> cellPieces = pieces[cell];
                var polygons = new List<List<double[]>>();
                foreach (Piece piece in cellPieces)
                {
                    polygons.Add(piece.polygon);
                    for (int i = 1; i < piece.polygon.Count - 1; i++)
                        AddTriangle(chunk, piece.polygon[0], piece.polygon[i], piece.polygon[i + 1]);
                }
                foreach (int[] face in Faces)
                {
                    int axis = face[0], side = face[1];
                    var across = new VoxelCell(cell.i + (axis == 0 ? side : 0), cell.j + (axis == 1 ? side : 0), cell.k + (axis == 2 ? side : 0));
                    VoxelCell acrossChunk = ChunkOf(across, out bool acrossHas);
                    if (acrossHas && acrossChunk.Equals(chunkVoxel))
                        continue;   // the same chunk goes on there: no face
                    if (!solid.Contains(across) && !pieces.ContainsKey(across) && Relevant(across))
                        continue;   // no solid there: the surface of the mesh is the end
                    double plane = (axis == 0 ? cell.i : axis == 1 ? cell.j : cell.k) + (side > 0 ? 1.0 : 0.0);
                    int u = (axis + 1) % 3, v = (axis + 2) % 3;
                    int[] cellIndex = { cell.i, cell.j, cell.k };
                    double sliceAt = plane - side * CapSlice;
                    List<Segment> segments = SliceSegments(polygons, axis, sliceAt);
                    int capAxis = axis, capU = u, capV = v;
                    bool IsInside(double pu, double pv)
                    {
                        var point = new double[3];
                        point[capAxis] = sliceAt;
                        point[capU] = pu;
                        point[capV] = pv;
                        return parity.Inside(point, -1);
                    }

                    foreach (P2[] tri in CapPolygons(segments, cellIndex[u], cellIndex[u] + 1.0, cellIndex[v], cellIndex[v] + 1.0, IsInside))
                    {
                        P2 p0 = tri[0], p1 = side > 0 ? tri[1] : tri[2], p2 = side > 0 ? tri[2] : tri[1];   // counterclockwise in (u, v) looks along -axis from +axis: normal +axis
                        AddTriangle(chunk, CapCorner(axis, u, v, plane, p0.u, p0.v, side), CapCorner(axis, u, v, plane, p1.u, p1.v, side), CapCorner(axis, u, v, plane, p2.u, p2.v, side));
                        caps++;
                    }
                }
                fragments[cellNumber] = chunk;
                fragmentCaps[cellNumber] = caps;
            });
            for (int cellNumber = 0; cellNumber < cellsWithPieces.Count; cellNumber++)
            {
                ChunkBuild fragment = fragments[cellNumber];
                if (fragment == null)
                    continue;
                VoxelCell chunkVoxel = owner[cellsWithPieces[cellNumber]];
                if (!chunks.TryGetValue(chunkVoxel, out ChunkBuild target))
                    chunks[chunkVoxel] = target = new ChunkBuild();
                int offset = target.vertices.Count;
                target.vertices.AddRange(fragment.vertices);
                foreach (int index in fragment.triangles)
                    target.triangles.Add(index + offset);
                capCount += fragmentCaps[cellNumber];
            }
            fragments = null;

            // 4b. a voxel that has no pieces of its own but owns the pieces of the cells around it (the surface passes outside of it) is solid all through: its faces toward other chunks are whole squares
            var ownersWithoutPieces = new List<VoxelCell>();
            var seenOwners = new HashSet<VoxelCell>();
            foreach (VoxelCell cell in cellsWithPieces)
                if (owner.TryGetValue(cell, out VoxelCell o) && seenOwners.Add(o) && !pieces.ContainsKey(o))
                    ownersWithoutPieces.Add(o);
            ownersWithoutPieces.Sort();
            foreach (VoxelCell cell in ownersWithoutPieces)
            {
                ChunkBuild chunk = chunks[cell];
                foreach (int[] face in Faces)
                {
                    int axis = face[0], side = face[1];
                    var across = new VoxelCell(cell.i + (axis == 0 ? side : 0), cell.j + (axis == 1 ? side : 0), cell.k + (axis == 2 ? side : 0));
                    VoxelCell acrossChunk = ChunkOf(across, out bool acrossHas);
                    if (acrossHas && acrossChunk.Equals(cell))
                        continue;
                    if (!solid.Contains(across) && !pieces.ContainsKey(across))
                        continue;
                    double plane = (axis == 0 ? cell.i : axis == 1 ? cell.j : cell.k) + (side > 0 ? 1.0 : 0.0);
                    int u = (axis + 1) % 3, v = (axis + 2) % 3;
                    int[] cellIndex = { cell.i, cell.j, cell.k };
                    double u0 = cellIndex[u], v0 = cellIndex[v];
                    var square = new[] { new P2(u0, v0), new P2(u0 + 1.0, v0), new P2(u0 + 1.0, v0 + 1.0), new P2(u0, v0 + 1.0) };
                    var pair = new[] { new[] { square[0], square[1], square[2] }, new[] { square[0], square[2], square[3] } };
                    foreach (P2[] tri in pair)
                    {
                        P2 p0 = tri[0], p1 = side > 0 ? tri[1] : tri[2], p2 = side > 0 ? tri[2] : tri[1];
                        AddTriangle(chunk, CapCorner(axis, u, v, plane, p0.u, p0.v, side), CapCorner(axis, u, v, plane, p1.u, p1.v, side), CapCorner(axis, u, v, plane, p2.u, p2.v, side));
                        capCount++;
                    }
                }
            }

            Stage("weld");
            // 5. out: relative to the center of the voxel, in the units of the object, welded (a chunk at a time, on the threads)
            var order = new List<VoxelCell>(chunks.Keys);
            order.Sort();
            var built = new VoxelChunk[order.Count];
            Parallel.For(0, order.Count, po, chunkNumber =>
            {
                VoxelCell voxel = order[chunkNumber];
                ChunkBuild chunk = chunks[voxel];
                double cx = voxel.i + 0.5, cy = voxel.j + 0.5, cz = voxel.k + 0.5;
                var welded = new Dictionary<(long, long, long, long, long, long), int>();
                var localPositions = new List<float>();
                var localNormals = new List<float>();
                var remap = new int[chunk.vertices.Count];
                for (int n = 0; n < remap.Length; n++)
                {
                    double[] vertex = chunk.vertices[n];
                    double px = (vertex[0] - cx) * size, py = (vertex[1] - cy) * size, pz = (vertex[2] - cz) * size;
                    double nx = vertex[3], ny = vertex[4], nz = vertex[5];
                    double length = Math.Sqrt(nx * nx + ny * ny + nz * nz);
                    if (length > 1e-12)
                    {
                        nx /= length;
                        ny /= length;
                        nz /= length;
                    }
                    var key = ((long)Math.Round(px * WeldPosition), (long)Math.Round(py * WeldPosition), (long)Math.Round(pz * WeldPosition),
                               (long)Math.Round(nx * WeldNormal), (long)Math.Round(ny * WeldNormal), (long)Math.Round(nz * WeldNormal));
                    if (!welded.TryGetValue(key, out int index))
                    {
                        index = localPositions.Count / 3;
                        welded[key] = index;
                        localPositions.Add((float)px);
                        localPositions.Add((float)py);
                        localPositions.Add((float)pz);
                        localNormals.Add((float)nx);
                        localNormals.Add((float)ny);
                        localNormals.Add((float)nz);
                    }
                    remap[n] = index;
                }
                var localTriangles = new List<int>();
                for (int m = 0; m + 2 < chunk.triangles.Count; m += 3)
                {
                    int a = remap[chunk.triangles[m]], b = remap[chunk.triangles[m + 1]], c = remap[chunk.triangles[m + 2]];
                    if (a != b && b != c && a != c)
                    {
                        localTriangles.Add(a);
                        localTriangles.Add(b);
                        localTriangles.Add(c);
                    }
                }
                if (localTriangles.Count == 0)
                    return;
                built[chunkNumber] = new VoxelChunk(localPositions.ToArray(), localNormals.ToArray(), localTriangles.ToArray());
            });
            for (int chunkNumber = 0; chunkNumber < order.Count; chunkNumber++)
            {
                VoxelChunk made = built[chunkNumber];
                if (made == null)
                    continue;
                result.chunks[order[chunkNumber]] = made;
                result.vertices += made.VertexCount;
                result.triangles += made.TriangleCount;
            }
            result.capTriangles = capCount;
            Stage(null);
            return result;
        }
    }
}
