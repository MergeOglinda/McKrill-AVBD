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
    /// Loading ignores the optional chunk arrays of a file made with <c>--smooth</c> (the baked pieces of the smooth surface), and saving does not write them: they belong to
    /// the voxels of the original mesh, and an edited object no longer matches them. A joint between two voxels that are not neighbors is dropped when a file is loaded.
    ///
    /// The file can have an optional <c>labels</c> array (an addition to version 1 that readers that do not know it ignore): <c>[{"name": "arm", "voxels": [3, 4, 5]}, ...]</c>, a name and
    /// the numbers of the voxels that have it. A voxel can be in any number of labels, and the order of the labels is kept.
    /// </summary>
    public static class VoxelObjectFile
    {
        public const string FormatName = "mckrill-avbd-voxels";
        public const int FormatVersion = 1;

        /// <summary>The keys of the file that the editor reads, as <see cref="JsonUtility"/> fills them (the other keys, the chunk arrays, are skipped).</summary>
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
            public int[] joints;
            public LabelData[] labels; // optional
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

            int notNeighbors = 0, repeated = 0;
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
                if (!cells[a].IsNeighborOf(cells[b]))
                    notNeighbors++;
                else if (!result.AddLinkUnrecorded(cells[a], cells[b]))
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

            result.ResetHistory();
            model = result;

            var warnings = new List<string>();
            if (notNeighbors > 0)
                warnings.Add(notNeighbors + " joints between voxels that are not neighbors were dropped");
            if (repeated > 0)
                warnings.Add(repeated + " repeated joints were merged");
            if (warnings.Count > 0)
                message = string.Join("; ", warnings);
            return true;
        }

        static bool IsFinite(float x) => !float.IsNaN(x) && !float.IsInfinity(x);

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
            text.Append("\n}\n");
            return text.ToString();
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
