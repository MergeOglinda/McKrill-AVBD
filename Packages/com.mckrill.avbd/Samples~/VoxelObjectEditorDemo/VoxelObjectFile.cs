using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

namespace McKrill.Avbd.Samples
{
    /// <summary>
    /// Reads and writes the voxel JSON of <c>Tools/Voxelize/voxelize_stl.py</c> (format <c>mckrill-avbd-voxels</c>, version 1, described in <c>Tools/Voxelize/README.md</c>) for
    /// <see cref="VoxelObjectModel"/>. A file saved here is read by the JSON Mesh Import Demo as any other voxel file.
    ///
    /// The optional chunk arrays of a file made with <c>--smooth</c> (the baked pieces of the smooth surface, one for each voxel on the surface) are kept for each voxel:
    /// loading reads the chunk of a voxel, an edit leaves it alone, and saving writes the chunks of the voxels that are still there. A voxel that was removed loses its chunk, a
    /// voxel that was added has none and is drawn as a box by the JSON Mesh Import Demo. The chunks of the voxels next to a removed one stay as they were baked, with their flat
    /// face where the removed voxel touched them. If the chunk arrays of a file are inconsistent, they are left out and loading says so. A joint can join any two voxels of the file, also two that are far apart.
    ///
    /// Voxels that were moved off the grid are saved in the optional <c>voxelOffsets</c> array: three numbers for each voxel, how far it is from the middle of its cell, in cells (each within -0.5 to 0.5).
    /// The array is there only when some voxel is off the grid. A reader that does not know it puts every voxel in the middle of its cell.
    ///
    /// The file can have an optional <c>labels</c> array (an addition to version 1 that readers that do not know it ignore): <c>[{"name": "arm", "voxels": [3, 4, 5]}, ...]</c>, a name and
    /// the numbers of the voxels that have it. A voxel can be in any number of labels, and the order of the labels is kept.
    ///
    /// The file can also have an optional <c>hinges</c> array (another addition that other readers ignore), one entry for each hinge of the object, see <see cref="HingeData"/>: the editor reads
    /// the name, the two labels and the axis and finds the hinge's joints again from the joints and the labels; the JSON Mesh Import Demo reads the points of the axis and the pairs of voxels
    /// and makes a hinge (<c>AvbdConstraintBuffers.AddHinge</c>) of each pair instead of an ordinary joint. The pairs are written for the joints that cross the frontier of the piece
    /// (<see cref="VoxelObjectModel.ResolveHinge"/>); a hinge whose labels are missing or whose center label does not hold exactly one voxel is not written (<see cref="HingeProblems"/>).
    ///
    /// The optional <c>voxelSets</c> and <c>jointSets</c> arrays hold the property sets (labels that carry properties, see the properties section of <see cref="VoxelObjectModel"/>): each entry has
    /// the name of its label, its properties and the voxels (or the pairs of voxels of the joints) that take them, which are what the JSON Mesh Import Demo reads. A property that an entry does
    /// not have is as the program has it. See <see cref="VoxelSetData"/> and <see cref="JointSetData"/>.
    /// </summary>
    public static class VoxelObjectFile
    {
        public const string FormatName = "mckrill-avbd-voxels";
        public const int FormatVersion = 1;

        /// <summary>The keys of the file that the editor reads, as <see cref="JsonUtility"/> fills them.</summary>
        [Serializable]
        public sealed class Data
        {
            public string format;
            public int version;
            public string source;
            public float voxelSize;
            public float[] origin;
            public int[] gridDimensions;
            public int connectivity;
            public string surface;
            public int voxelCount;
            public int jointCount;
            public int[] voxels;
            public float[] voxelOffsets; // optional
            public int[] joints;
            public LabelData[] labels; // optional
            public HingeData[] hinges; // optional
            public VoxelSetData[] voxelSets; // optional
            public JointSetData[] jointSets; // optional

            // Optional (the voxelizer's --smooth), as in VoxelMeshData: chunk c belongs to voxel chunkVoxels[c], has the vertices chunkVertexStart[c] to chunkVertexStart[c + 1] - 1
            // (three floats each in chunkPositions and chunkNormals) and the triangles chunkTriangleStart[c] to chunkTriangleStart[c + 1] - 1 (three vertex numbers each in
            // chunkTriangles, counted from the chunk's first vertex).
            public int chunkCount;
            public int[] chunkVoxels;
            public int[] chunkVertexStart;
            public int[] chunkTriangleStart;
            public float[] chunkPositions;
            public float[] chunkNormals;
            public int[] chunkTriangles;
        }

        /// <summary>
        /// A hinge of the optional <c>hinges</c> array. <c>name</c>, <c>piece</c> (the label of the rotating piece), <c>center</c> (the label of the voxel the axis goes through) and <c>axis</c>
        /// (three numbers, the direction, in the frame of the file) are what the editor needs. <c>axisPoints</c> (six numbers: two points of the axis in the frame of the file) and <c>pairs</c>
        /// (voxel numbers, two for each joint that is a hinge joint, each pair also in <c>joints</c>) are what a reader that only plays the object needs.
        /// </summary>
        [Serializable]
        public sealed class HingeData
        {
            public string name;
            public string piece;
            public string center;
            public float[] axis;
            public float[] axisPoints;
            public int[] pairs;
            public PropertyData stiffness, linearFracture, linearYield, stretchLimit, friction; // optional: what the hinge joints get
        }

        /// <summary>A property: <c>mode</c> 0 as the program has it, 1 off (infinite), 2 the number in <c>value</c> (see <see cref="PropertyValue"/>). Left out of the file when it is mode 0.</summary>
        [Serializable]
        public sealed class PropertyData
        {
            public int mode;
            public float value;
        }

        /// <summary>A voxel property set: the label's name, the density (a multiple of the program's) and the friction, and the numbers of the voxels that take them.</summary>
        [Serializable]
        public sealed class VoxelSetData
        {
            public string name;
            public PropertyData density;
            public PropertyData friction;
            public int[] voxels;
        }

        /// <summary>
        /// A joint property set: the label's name and the scope (<c>inside</c>, <c>touching</c> or <c>border</c>, for the editor), the properties and the pairs of voxel numbers (two for each joint,
        /// each also in <c>joints</c>) that take them.
        /// </summary>
        [Serializable]
        public sealed class JointSetData
        {
            public string name;
            public string scope;
            public PropertyData stiffness, fracture, yield, bendLimit, linearFracture, linearYield, stretchLimit;
            public int[] pairs;
        }

        /// <summary>A label of the optional <c>labels</c> array: a name and the numbers of the voxels that have it.</summary>
        [Serializable]
        public sealed class LabelData
        {
            public string name;
            public int[] voxels;
        }

        /// <summary>
        /// Parses and checks the text of a voxel file. On success <paramref name="message"/> is null or a warning (what was left out); on failure it says what is wrong.
        /// </summary>
        public static bool TryParse(string json, string name, out VoxelObjectModel model, out string message)
        {
            model = null;
            message = null;

            Data data;
            try
            {
                data = JsonUtility.FromJson<Data>(json);
            }
            catch (ArgumentException e)
            {
                message = "not valid JSON: " + e.Message;
                return false;
            }

            if (data == null)
            {
                message = "the file is empty";
                return false;
            }
            if (data.format != FormatName)
            {
                message = "the format is \"" + data.format + "\", not \"" + FormatName + "\"";
                return false;
            }
            if (data.version != FormatVersion)
            {
                message = "format version " + data.version + " is not supported (the editor reads version " + FormatVersion + ")";
                return false;
            }
            if (!(data.voxelSize > 0f) || float.IsInfinity(data.voxelSize))
            {
                message = "the voxel size is not a positive number";
                return false;
            }
            if (data.origin == null || data.origin.Length != 3 || !IsFinite(data.origin[0]) || !IsFinite(data.origin[1]) || !IsFinite(data.origin[2]))
            {
                message = "the origin does not have three numbers";
                return false;
            }
            if (data.gridDimensions == null || data.gridDimensions.Length != 3 || data.gridDimensions[0] <= 0 || data.gridDimensions[1] <= 0 || data.gridDimensions[2] <= 0)
            {
                message = "the grid dimensions are not three positive integers";
                return false;
            }
            if (!VoxelObjectModel.IsValidConnectivity(data.connectivity))
            {
                message = "the connectivity is " + data.connectivity + ", not 6, 18 or 26";
                return false;
            }
            int voxelLength = data.voxels == null ? 0 : data.voxels.Length;
            int jointLength = data.joints == null ? 0 : data.joints.Length;
            if (data.voxelCount < 0 || voxelLength != 3 * data.voxelCount)
            {
                message = "the voxel array does not have 3 * voxelCount (" + 3L * data.voxelCount + ") integers";
                return false;
            }
            if (data.jointCount < 0 || jointLength != 2 * data.jointCount)
            {
                message = "the joint array does not have 2 * jointCount (" + 2L * data.jointCount + ") integers";
                return false;
            }

            var result = new VoxelObjectModel
            {
                name = name,
                source = data.source ?? "",
                voxelSize = data.voxelSize,
                originX = data.origin[0],
                originY = data.origin[1],
                originZ = data.origin[2],
                connectivity = data.connectivity,
                surface = string.IsNullOrEmpty(data.surface) ? "center" : data.surface,
            };

            var cells = new VoxelCell[data.voxelCount];
            for (int n = 0; n < data.voxelCount; n++)
            {
                int i = data.voxels[3 * n], j = data.voxels[3 * n + 1], k = data.voxels[3 * n + 2];
                if (i < 0 || i >= data.gridDimensions[0] || j < 0 || j >= data.gridDimensions[1] || k < 0 || k >= data.gridDimensions[2])
                {
                    message = "voxel " + n + " lies outside the grid";
                    return false;
                }
                cells[n] = new VoxelCell(i, j, k);
                if (!result.AddVoxelUnrecorded(cells[n]))
                {
                    message = "voxel " + n + " is at the same cell as an earlier voxel";
                    return false;
                }
            }

            var offsetWarning = (string)null;
            if (data.voxelOffsets != null && data.voxelOffsets.Length > 0)
            {
                bool usable = data.voxelOffsets.Length == 3 * data.voxelCount;
                foreach (float value in data.voxelOffsets)
                    usable &= IsFinite(value) && value >= -0.5f && value <= 0.5f;
                if (usable)
                {
                    for (int n = 0; n < data.voxelCount; n++)
                        result.SetOffsetUnrecorded(cells[n], new CellOffset(data.voxelOffsets[3 * n], data.voxelOffsets[3 * n + 1], data.voxelOffsets[3 * n + 2]));
                }
                else
                    offsetWarning = "the voxel offsets were left out (they are not three numbers within -0.5 to 0.5 for each voxel)";
            }

            int repeated = 0;
            for (int m = 0; m < data.jointCount; m++)
            {
                int a = data.joints[2 * m], b = data.joints[2 * m + 1];
                if (a < 0 || a >= data.voxelCount || b < 0 || b >= data.voxelCount)
                {
                    message = "joint " + m + " refers to a voxel that does not exist";
                    return false;
                }
                if (a == b)
                {
                    message = "joint " + m + " joins a voxel to itself";
                    return false;
                }
                if (!result.AddLinkUnrecorded(cells[a], cells[b]))
                    repeated++;
            }

            if (data.labels != null)
            {
                for (int m = 0; m < data.labels.Length; m++)
                {
                    LabelData label = data.labels[m];
                    string nameError = null;
                    if (label == null || !VoxelObjectModel.IsValidLabelName(label.name, out nameError))
                    {
                        message = "label " + m + ": " + (label == null ? "it is empty" : nameError);
                        return false;
                    }
                    var labelCells = new List<VoxelCell>();
                    int[] numbers = label.voxels ?? new int[0];
                    for (int q = 0; q < numbers.Length; q++)
                    {
                        if (numbers[q] < 0 || numbers[q] >= data.voxelCount)
                        {
                            message = "label \"" + label.name + "\" refers to a voxel that does not exist";
                            return false;
                        }
                        labelCells.Add(cells[numbers[q]]);
                    }
                    if (!result.AddLabelUnrecorded(label.name, labelCells))
                    {
                        message = "the label \"" + label.name + "\" is there twice";
                        return false;
                    }
                }
            }

            var warnings = new List<string>();
            if (offsetWarning != null)
                warnings.Add(offsetWarning);
            if (data.hinges != null)
            {
                int left = 0;
                foreach (HingeData h in data.hinges)
                {
                    string why = null;
                    var hinge = new VoxelHinge();
                    if (h == null)
                        why = "it is empty";
                    else
                    {
                        hinge.name = h.name;
                        hinge.piece = h.piece;
                        hinge.center = h.center;
                        if (h.axis == null || h.axis.Length != 3 || !IsFinite(h.axis[0]) || !IsFinite(h.axis[1]) || !IsFinite(h.axis[2]))
                            why = "the axis does not have three numbers";
                        else
                        {
                            hinge.axisX = h.axis[0];
                            hinge.axisY = h.axis[1];
                            hinge.axisZ = h.axis[2];
                            hinge.stiffness = ReadProperty(h.stiffness);
                            hinge.linearFracture = ReadProperty(h.linearFracture);
                            hinge.linearYield = ReadProperty(h.linearYield);
                            hinge.stretchLimit = ReadProperty(h.stretchLimit);
                            hinge.friction = ReadProperty(h.friction);
                            why = VoxelObjectModel.CheckHingeFields(hinge);
                        }
                        if (why == null && !result.HasLabel(hinge.piece))
                            why = "there is no label \"" + hinge.piece + "\"";
                        if (why == null && !result.HasLabel(hinge.center))
                            why = "there is no label \"" + hinge.center + "\"";
                        if (why == null && !result.AddHingeUnrecorded(hinge))
                            why = "there is a hinge of that name already";
                    }
                    if (why != null)
                    {
                        left++;
                        warnings.Add("a hinge was left out (" + (h == null || string.IsNullOrEmpty(h.name) ? "no name" : "\"" + h.name + "\"") + "): " + why);
                    }
                }
                if (left > 0 && warnings.Count > 3)
                    warnings.RemoveRange(3, warnings.Count - 3); // the first few say enough
            }
            ReadPropertySets(data, result, warnings);
            if (HasChunkArrays(data))
            {
                string chunkError = CheckChunks(data);
                if (chunkError != null)
                    warnings.Add("the smooth surface was left out: " + chunkError);
                else
                    ReadChunks(data, cells, result);
            }

            result.ResetHistory();
            model = result;

            if (repeated > 0)
                warnings.Add(repeated + " repeated joints were merged");
            if (warnings.Count > 0)
                message = string.Join("; ", warnings);
            return true;
        }

        static bool IsFinite(float x) => !float.IsNaN(x) && !float.IsInfinity(x);

        static bool HasChunkArrays(Data d) =>
            d.chunkCount != 0 || NotEmpty(d.chunkVoxels) || NotEmpty(d.chunkVertexStart) || NotEmpty(d.chunkTriangleStart) || NotEmpty(d.chunkPositions)
            || NotEmpty(d.chunkNormals) || NotEmpty(d.chunkTriangles);

        static bool NotEmpty(Array array) => array != null && array.Length > 0;

        // The same checks as VoxelMeshData, for the chunk arrays of a file with data.voxelCount voxels; null if they are consistent, otherwise what is wrong.
        static string CheckChunks(Data d)
        {
            int count = d.chunkCount;
            if (count <= 0)
                return "the chunk arrays are there but chunkCount is not positive";
            if (d.chunkVoxels == null || d.chunkVoxels.Length != count)
                return "chunkVoxels does not have chunkCount (" + count + ") integers";
            if (d.chunkVertexStart == null || d.chunkVertexStart.Length != count + 1 || d.chunkTriangleStart == null || d.chunkTriangleStart.Length != count + 1)
                return "chunkVertexStart and chunkTriangleStart do not have chunkCount + 1 (" + (count + 1) + ") integers";
            if (d.chunkVertexStart[0] != 0 || d.chunkTriangleStart[0] != 0)
                return "the chunk start arrays do not begin with 0";
            for (int c = 0; c < count; c++)
            {
                if (d.chunkVoxels[c] < 0 || d.chunkVoxels[c] >= d.voxelCount)
                    return "chunk " + c + " belongs to a voxel that does not exist";
                if (c > 0 && d.chunkVoxels[c] <= d.chunkVoxels[c - 1])
                    return "chunkVoxels is not increasing (a voxel has one chunk)";
                if (d.chunkVertexStart[c + 1] <= d.chunkVertexStart[c] || d.chunkTriangleStart[c + 1] <= d.chunkTriangleStart[c])
                    return "chunk " + c + " is empty or its start numbers decrease";
            }
            int vertices = d.chunkVertexStart[count];
            int triangles = d.chunkTriangleStart[count];
            if (d.chunkPositions == null || d.chunkPositions.Length != 3 * vertices || d.chunkNormals == null || d.chunkNormals.Length != 3 * vertices)
                return "chunkPositions and chunkNormals do not have three floats for each of the " + vertices + " vertices";
            if (d.chunkTriangles == null || d.chunkTriangles.Length != 3 * triangles)
                return "chunkTriangles does not have three integers for each of the " + triangles + " triangles";
            for (int c = 0; c < count; c++)
            {
                int vertexCount = d.chunkVertexStart[c + 1] - d.chunkVertexStart[c];
                for (int m = 3 * d.chunkTriangleStart[c]; m < 3 * d.chunkTriangleStart[c + 1]; m++)
                    if (d.chunkTriangles[m] < 0 || d.chunkTriangles[m] >= vertexCount)
                        return "a triangle of chunk " + c + " refers to a vertex outside of the chunk";
            }
            for (int m = 0; m < d.chunkPositions.Length; m++)
                if (!IsFinite(d.chunkPositions[m]) || !IsFinite(d.chunkNormals[m]))
                    return "a chunk vertex has a position or a normal that is not a finite number";
            return null;
        }

        // Gives each voxel with a chunk its piece of the arrays (checked by CheckChunks); cells[n] is voxel n.
        static void ReadChunks(Data d, VoxelCell[] cells, VoxelObjectModel into)
        {
            for (int c = 0; c < d.chunkCount; c++)
            {
                int vertexStart = d.chunkVertexStart[c], vertexEnd = d.chunkVertexStart[c + 1];
                int triangleStart = d.chunkTriangleStart[c], triangleEnd = d.chunkTriangleStart[c + 1];
                var positions = new float[3 * (vertexEnd - vertexStart)];
                var normals = new float[positions.Length];
                var triangles = new int[3 * (triangleEnd - triangleStart)];
                Array.Copy(d.chunkPositions, 3 * vertexStart, positions, 0, positions.Length);
                Array.Copy(d.chunkNormals, 3 * vertexStart, normals, 0, normals.Length);
                Array.Copy(d.chunkTriangles, 3 * triangleStart, triangles, 0, triangles.Length);
                into.SetChunkUnrecorded(cells[d.chunkVoxels[c]], new VoxelChunk(positions, normals, triangles));
            }
        }

        /// <summary>
        /// The text of a voxel file for the object. The grid is moved so that the lowest voxel has index 0 and the highest index is the grid size minus 1 (the origin moves with it, so
        /// no voxel changes its place in the world), the voxels are in the order i, j, k, and each joint is a pair of voxel numbers, smaller first. Null (and an error) when the
        /// object has no voxels, which the file format does not allow.
        /// </summary>
        public static string ToJson(VoxelObjectModel model, out string error)
        {
            error = null;
            if (model.VoxelCount == 0)
            {
                error = "the object has no voxels";
                return null;
            }
            if (!VoxelObjectModel.IsValidConnectivity(model.connectivity))
            {
                error = "the connectivity is " + model.connectivity + ", not 6, 18 or 26";
                return null;
            }

            model.TryGetBounds(out VoxelCell min, out VoxelCell max);
            long dimensionI = (long)max.i - min.i + 1, dimensionJ = (long)max.j - min.j + 1, dimensionK = (long)max.k - min.k + 1;
            if (dimensionI > int.MaxValue || dimensionJ > int.MaxValue || dimensionK > int.MaxValue)
            {
                error = "the object is too large for the file format";
                return null;
            }

            double originX = model.originX + (double)min.i * model.voxelSize;
            double originY = model.originY + (double)min.j * model.voxelSize;
            double originZ = model.originZ + (double)min.k * model.voxelSize;
            if (!IsFinite((float)originX) || !IsFinite((float)originY) || !IsFinite((float)originZ) || !IsFinite(model.voxelSize))
            {
                error = "the origin or the voxel size is not a finite number";
                return null;
            }

            // The voxel numbers are the positions in the sorted list.
            var cells = new List<VoxelCell>(model.VoxelCount);
            foreach (VoxelCell cell in model.Voxels)
                cells.Add(cell);
            cells.Sort();
            var number = new Dictionary<VoxelCell, int>(cells.Count);
            for (int n = 0; n < cells.Count; n++)
                number[cells[n]] = n;

            var pairs = new List<long>(model.LinkCount);
            foreach (VoxelLink link in model.Links)
            {
                // A joint that ends at a voxel that is not there cannot happen through the model's edits; it is left out rather than written wrong.
                if (number.TryGetValue(link.a, out int a) && number.TryGetValue(link.b, out int b))
                    pairs.Add(((long)a << 32) | (uint)b);
            }
            pairs.Sort(); // by the number of the first voxel, then of the second (a < b because link.a < link.b)

            var text = new StringBuilder(64 + cells.Count * 16 + pairs.Count * 16);
            text.Append("{\n");
            text.Append("  \"format\": ").Append(Quote(FormatName)).Append(",\n");
            text.Append("  \"version\": ").Append(FormatVersion).Append(",\n");
            text.Append("  \"source\": ").Append(Quote(model.source ?? "")).Append(",\n");
            text.Append("  \"voxelSize\": ").Append(Number(model.voxelSize)).Append(",\n");
            text.Append("  \"origin\": [").Append(Number((float)originX)).Append(',').Append(Number((float)originY)).Append(',').Append(Number((float)originZ)).Append("],\n");
            text.Append("  \"gridDimensions\": [").Append((int)dimensionI).Append(',').Append((int)dimensionJ).Append(',').Append((int)dimensionK).Append("],\n");
            text.Append("  \"connectivity\": ").Append(model.connectivity).Append(",\n");
            text.Append("  \"surface\": ").Append(Quote(string.IsNullOrEmpty(model.surface) ? "center" : model.surface)).Append(",\n");
            text.Append("  \"voxelCount\": ").Append(cells.Count).Append(",\n");
            text.Append("  \"jointCount\": ").Append(pairs.Count).Append(",\n");

            text.Append("  \"voxels\": [");
            for (int n = 0; n < cells.Count; n++)
            {
                if (n > 0) text.Append(',');
                text.Append(cells[n].i - min.i).Append(',').Append(cells[n].j - min.j).Append(',').Append(cells[n].k - min.k);
            }
            text.Append("],\n");

            if (model.HasOffsets)
            {
                text.Append("  \"voxelOffsets\": [");
                for (int n = 0; n < cells.Count; n++)
                {
                    CellOffset offset = model.OffsetOf(cells[n]);
                    if (n > 0) text.Append(',');
                    text.Append(Number(offset.i)).Append(',').Append(Number(offset.j)).Append(',').Append(Number(offset.k));
                }
                text.Append("],\n");
            }

            text.Append("  \"joints\": [");
            for (int m = 0; m < pairs.Count; m++)
            {
                if (m > 0) text.Append(',');
                text.Append((int)(pairs[m] >> 32)).Append(',').Append((int)(pairs[m] & 0xFFFFFFFFL));
            }
            text.Append(']');

            // The labels, as the numbers of their voxels (the positions in the sorted list), increasing.
            if (model.LabelNames.Count > 0)
            {
                text.Append(",\n  \"labels\": [");
                var numbers = new List<int>();
                for (int l = 0; l < model.LabelNames.Count; l++)
                {
                    string label = model.LabelNames[l];
                    numbers.Clear();
                    foreach (VoxelCell cell in model.LabelVoxels(label))
                        if (number.TryGetValue(cell, out int labeled))
                            numbers.Add(labeled);
                    numbers.Sort();
                    text.Append(l > 0 ? ",\n    " : "\n    ");
                    text.Append("{\"name\": ").Append(Quote(label)).Append(", \"voxels\": [");
                    for (int q = 0; q < numbers.Count; q++)
                    {
                        if (q > 0) text.Append(',');
                        text.Append(numbers[q]);
                    }
                    text.Append("]}");
                }
                text.Append("\n  ]");
            }

            AppendHinges(text, model, number);
            AppendPropertySets(text, model, number);
            AppendChunks(text, model, cells);
            text.Append("\n}\n");
            return text.ToString();
        }

        static PropertyValue ReadProperty(PropertyData p) => p == null ? default : new PropertyValue { mode = p.mode, value = p.value };

        // The property sets of the file: each goes to the label of its name (the label must be in the file). One that is not usable is left out, with a warning.
        static void ReadPropertySets(Data data, VoxelObjectModel model, List<string> warnings)
        {
            if (data.voxelSets != null)
                foreach (VoxelSetData entry in data.voxelSets)
                {
                    string name = entry == null ? null : entry.name;
                    var props = entry == null ? null : new VoxelProps { density = ReadProperty(entry.density), friction = ReadProperty(entry.friction) };
                    string why = entry == null ? "it is empty" : !model.HasLabel(name) ? "there is no label \"" + name + "\"" : props.Check();
                    if (why == null)
                    {
                        JointProps joint = model.GetJointProps(name);
                        VoxelProps voxel = props.IsEmpty ? null : props;
                        if (voxel != null && !model.SetLabelPropertiesUnrecorded(name, voxel, joint))
                            why = "the properties are not usable";
                    }
                    if (why != null && warnings.Count < 6)
                        warnings.Add("a voxel property set was left out (" + (string.IsNullOrEmpty(name) ? "no name" : "\"" + name + "\"") + "): " + why);
                }
            if (data.jointSets != null)
                foreach (JointSetData entry in data.jointSets)
                {
                    string name = entry == null ? null : entry.name;
                    string why = null;
                    JointProps props = null;
                    if (entry == null)
                        why = "it is empty";
                    else if (!model.HasLabel(name))
                        why = "there is no label \"" + name + "\"";
                    else
                    {
                        props = new JointProps
                        {
                            scope = entry.scope == "touching" ? JointScope.Touching : entry.scope == "border" ? JointScope.Border : JointScope.Inside,
                            stiffness = ReadProperty(entry.stiffness), fracture = ReadProperty(entry.fracture), yield = ReadProperty(entry.yield), bendLimit = ReadProperty(entry.bendLimit),
                            linearFracture = ReadProperty(entry.linearFracture), linearYield = ReadProperty(entry.linearYield), stretchLimit = ReadProperty(entry.stretchLimit),
                        };
                        why = props.Check();
                        if (why == null && !props.IsEmpty && !model.SetLabelPropertiesUnrecorded(name, model.GetVoxelProps(name), props))
                            why = "the properties are not usable";
                    }
                    if (why != null && warnings.Count < 6)
                        warnings.Add("a joint property set was left out (" + (string.IsNullOrEmpty(name) ? "no name" : "\"" + name + "\"") + "): " + why);
                }
        }

        /// <summary>
        /// What is wrong with the hinges of the object, one text for each hinge that the file will not have (a label that is not there any more, a center label that does not hold exactly one
        /// voxel). Empty when every hinge can be written.
        /// </summary>
        public static List<string> HingeProblems(VoxelObjectModel model)
        {
            var problems = new List<string>();
            model.ResolveHinges(new List<KeyValuePair<VoxelHinge, VoxelObjectModel.HingeGeometry>>(), problems);
            return problems;
        }

        static void AppendProperty(StringBuilder text, string key, PropertyValue p)
        {
            if (p.mode == PropertyValue.AsDemo)
                return;
            text.Append(", \"").Append(key).Append("\": {\"mode\": ").Append(p.mode).Append(", \"value\": ").Append(Number(p.mode == PropertyValue.Number ? p.value : 0f)).Append('}');
        }

        // The property sets that have voxels or joints, as resolved now (a voxel or a joint is in the first set that has it). `voxelSets` first, then `jointSets`.
        static void AppendPropertySets(StringBuilder text, VoxelObjectModel model, Dictionary<VoxelCell, int> number)
        {
            List<VoxelObjectModel.ResolvedVoxelSet> voxelSets = model.ResolveVoxelSets();
            if (voxelSets.Count > 0)
            {
                text.Append(",\n  \"voxelSets\": [");
                for (int i = 0; i < voxelSets.Count; i++)
                {
                    VoxelObjectModel.ResolvedVoxelSet set = voxelSets[i];
                    var numbers = new List<int>(set.cells.Count);
                    foreach (VoxelCell cell in set.cells)
                        if (number.TryGetValue(cell, out int n))
                            numbers.Add(n);
                    numbers.Sort();
                    text.Append(i > 0 ? ",\n    " : "\n    ");
                    text.Append("{\"name\": ").Append(Quote(set.label));
                    AppendProperty(text, "density", set.props.density);
                    AppendProperty(text, "friction", set.props.friction);
                    text.Append(", \"voxels\": [").Append(string.Join(",", numbers)).Append("]}");
                }
                text.Append("\n  ]");
            }

            List<VoxelObjectModel.ResolvedJointSet> jointSets = model.ResolveJointSets();
            if (jointSets.Count > 0)
            {
                text.Append(",\n  \"jointSets\": [");
                for (int i = 0; i < jointSets.Count; i++)
                {
                    VoxelObjectModel.ResolvedJointSet set = jointSets[i];
                    var pairs = new List<long>(set.links.Count);
                    foreach (VoxelLink link in set.links)
                        if (number.TryGetValue(link.a, out int a) && number.TryGetValue(link.b, out int b))
                            pairs.Add(a < b ? ((long)a << 32) | (uint)b : ((long)b << 32) | (uint)a);
                    pairs.Sort();
                    text.Append(i > 0 ? ",\n    " : "\n    ");
                    text.Append("{\"name\": ").Append(Quote(set.label)).Append(", \"scope\": \"")
                        .Append(set.props.scope == JointScope.Touching ? "touching" : set.props.scope == JointScope.Border ? "border" : "inside").Append('"');
                    AppendProperty(text, "stiffness", set.props.stiffness);
                    AppendProperty(text, "fracture", set.props.fracture);
                    AppendProperty(text, "yield", set.props.yield);
                    AppendProperty(text, "bendLimit", set.props.bendLimit);
                    AppendProperty(text, "linearFracture", set.props.linearFracture);
                    AppendProperty(text, "linearYield", set.props.linearYield);
                    AppendProperty(text, "stretchLimit", set.props.stretchLimit);
                    text.Append(", \"pairs\": [");
                    for (int m = 0; m < pairs.Count; m++)
                    {
                        if (m > 0) text.Append(',');
                        text.Append((int)(pairs[m] >> 32)).Append(',').Append((int)(pairs[m] & 0xFFFFFFFFL));
                    }
                    text.Append("]}");
                }
                text.Append("\n  ]");
            }
        }

        // The hinges that can be resolved, each with its axis, the two points of the axis and the pairs of voxels of its joints (smaller number first, increasing).
        static void AppendHinges(StringBuilder text, VoxelObjectModel model, Dictionary<VoxelCell, int> number)
        {
            if (model.HingeCount == 0)
                return;
            var resolved = new List<KeyValuePair<VoxelHinge, VoxelObjectModel.HingeGeometry>>();
            model.ResolveHinges(resolved, new List<string>());
            if (resolved.Count == 0)
                return;
            text.Append(",\n  \"hinges\": [");
            for (int h = 0; h < resolved.Count; h++)
            {
                VoxelHinge hinge = resolved[h].Key;
                VoxelObjectModel.HingeGeometry g = resolved[h].Value;
                var pairs = new List<long>(g.links.Count);
                foreach (VoxelLink link in g.links)
                    if (number.TryGetValue(link.a, out int a) && number.TryGetValue(link.b, out int b))
                        pairs.Add(a < b ? ((long)a << 32) | (uint)b : ((long)b << 32) | (uint)a);
                pairs.Sort();
                text.Append(h > 0 ? ",\n    " : "\n    ");
                text.Append("{\"name\": ").Append(Quote(hinge.name)).Append(", \"piece\": ").Append(Quote(hinge.piece)).Append(", \"center\": ").Append(Quote(hinge.center));
                text.Append(", \"axis\": [").Append(Number(hinge.axisX)).Append(',').Append(Number(hinge.axisY)).Append(',').Append(Number(hinge.axisZ));
                text.Append("], \"axisPoints\": [").Append(Number((float)g.point1X)).Append(',').Append(Number((float)g.point1Y)).Append(',').Append(Number((float)g.point1Z)).Append(',')
                    .Append(Number((float)g.point2X)).Append(',').Append(Number((float)g.point2Y)).Append(',').Append(Number((float)g.point2Z));
                text.Append("], \"pairs\": [");
                for (int m = 0; m < pairs.Count; m++)
                {
                    if (m > 0) text.Append(',');
                    text.Append((int)(pairs[m] >> 32)).Append(',').Append((int)(pairs[m] & 0xFFFFFFFFL));
                }
                text.Append(']');
                AppendProperty(text, "stiffness", hinge.stiffness);
                AppendProperty(text, "linearFracture", hinge.linearFracture);
                AppendProperty(text, "linearYield", hinge.linearYield);
                AppendProperty(text, "stretchLimit", hinge.stretchLimit);
                AppendProperty(text, "friction", hinge.friction);
                text.Append('}');
            }
            text.Append("\n  ]");
        }

        // The chunk arrays for the voxels that have a chunk (cells is in the order of the voxel numbers, so chunkVoxels increases); nothing for an object without chunks.
        static void AppendChunks(StringBuilder text, VoxelObjectModel model, List<VoxelCell> cells)
        {
            var numbers = new List<int>();
            var chunks = new List<VoxelChunk>();
            for (int n = 0; n < cells.Count; n++)
            {
                VoxelChunk chunk = model.ChunkOf(cells[n]);
                if (chunk == null)
                    continue;
                numbers.Add(n);
                chunks.Add(chunk);
            }
            if (chunks.Count == 0)
                return;

            text.Append(",\n  \"chunkCount\": ").Append(chunks.Count).Append(",\n  \"chunkVoxels\": [");
            for (int c = 0; c < numbers.Count; c++)
            {
                if (c > 0) text.Append(',');
                text.Append(numbers[c]);
            }
            text.Append("],\n  \"chunkVertexStart\": [0");
            int vertices = 0;
            foreach (VoxelChunk chunk in chunks)
                text.Append(',').Append(vertices += chunk.VertexCount);
            text.Append("],\n  \"chunkTriangleStart\": [0");
            int triangles = 0;
            foreach (VoxelChunk chunk in chunks)
                text.Append(',').Append(triangles += chunk.TriangleCount);
            text.Append("],\n  \"chunkPositions\": [");
            AppendFloats(text, chunks, false);
            text.Append("],\n  \"chunkNormals\": [");
            AppendFloats(text, chunks, true);
            text.Append("],\n  \"chunkTriangles\": [");
            bool first = true;
            foreach (VoxelChunk chunk in chunks)
                foreach (int index in chunk.triangles)
                {
                    if (!first) text.Append(',');
                    first = false;
                    text.Append(index);
                }
            text.Append(']');
        }

        static void AppendFloats(StringBuilder text, List<VoxelChunk> chunks, bool normals)
        {
            bool first = true;
            foreach (VoxelChunk chunk in chunks)
                foreach (float x in normals ? chunk.normals : chunk.positions)
                {
                    if (!first) text.Append(',');
                    first = false;
                    text.Append(Number(x));
                }
        }

        // A float as JSON text that reads back as the same float, whatever the language of the system.
        static string Number(float x) => x.ToString("R", CultureInfo.InvariantCulture);

        static string Quote(string s)
        {
            var quoted = new StringBuilder(s.Length + 2);
            quoted.Append('"');
            foreach (char c in s)
            {
                if (c == '"' || c == '\\') quoted.Append('\\').Append(c);
                else if (c < 0x20) quoted.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                else quoted.Append(c);
            }
            quoted.Append('"');
            return quoted.ToString();
        }

        /// <summary>
        /// Writes the object to a file (through a temporary file next to it, so a failed write does not destroy an existing file). The folder is created when needed.
        /// </summary>
        public static bool TrySave(string path, VoxelObjectModel model, out string error)
        {
            string json = ToJson(model, out error);
            if (json == null)
                return false;
            try
            {
                string folder = Path.GetDirectoryName(Path.GetFullPath(path));
                if (!string.IsNullOrEmpty(folder))
                    Directory.CreateDirectory(folder);
                string temporary = path + ".tmp";
                File.WriteAllText(temporary, json, new UTF8Encoding(false));
                if (File.Exists(path))
                    File.Delete(path);
                File.Move(temporary, path);
                return true;
            }
            catch (Exception e)
            {
                error = "could not write " + path + ": " + e.Message;
                return false;
            }
        }
    }
}
