using System;
using System.IO;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd.Samples
{
    /// <summary>A named set of voxels of a voxel file (the optional <c>labels</c> key, see <see cref="VoxelMeshData.labels"/>).</summary>
    [Serializable]
    public sealed class VoxelLabelData
    {
        public string name;
        public int[] voxels; // voxel numbers: positions in the file's voxel array, as in the joints
    }

    /// <summary>
    /// A property of a property set: <c>mode</c> 0 leaves it as the demo's settings have it, 1 turns it off (infinite: rigid, never breaks, no limit; not for the properties of voxels) and 2 gives it
    /// the number in <c>value</c>. A property that the file leaves out (null) is mode 0.
    /// </summary>
    [Serializable]
    public sealed class VoxelPropertyData
    {
        public int mode;
        public float value;
    }

    /// <summary>
    /// A voxel property set (the optional <c>voxelSets</c> key; the Voxel Object Editor Demo writes it): the voxels in <see cref="voxels"/> get <see cref="density"/> (a multiple of the density that
    /// the demo's voxel mass gives; 1 is as it is) and <see cref="friction"/> (the coefficient). A voxel is in at most one set.
    /// </summary>
    [Serializable]
    public sealed class VoxelSetData
    {
        public string name;
        public VoxelPropertyData density;
        public VoxelPropertyData friction;
        public int[] voxels;
    }

    /// <summary>
    /// A joint property set (the optional <c>jointSets</c> key): the joints in <see cref="pairs"/> (two voxel numbers each, every pair a joint of the file) get these properties instead of the
    /// demo's settings. <c>stiffness</c>: mode 1 is a rigid joint, a number is a soft joint of that stiffness. <c>fracture</c>, <c>yield</c> and <c>bendLimit</c> (degrees) are the angular limits;
    /// <c>linearFracture</c>, <c>linearYield</c> and <c>stretchLimit</c> (meters) the linear ones, which only a rigid joint can have (a soft joint has none). A pair that is also a hinge pair
    /// gives the hinge its stiffness and its linear limits. <see cref="scope"/> is for the editor.
    /// </summary>
    [Serializable]
    public sealed class JointSetData
    {
        public string name;
        public string scope;
        public VoxelPropertyData stiffness, fracture, yield, bendLimit, linearFracture, linearYield, stretchLimit;
        public int[] pairs;
    }

    /// <summary>
    /// A hinge of a voxel file (the optional <c>hinges</c> key, see <see cref="VoxelMeshData.hinges"/>). The demo needs <see cref="axisPoints"/> and <see cref="pairs"/>: each pair of voxels is
    /// one of the joints of the file, and the demo makes a hinge of it (two ball joints at the two points) instead of an ordinary joint. The other fields are what the Voxel Object Editor
    /// Demo keeps to edit the hinge again.
    /// </summary>
    [Serializable]
    public sealed class VoxelHingeData
    {
        public string name;
        public string piece;  // the label of the rotating piece (editor)
        public string center; // the label of the voxel that the axis goes through (editor)
        public float[] axis;  // the direction of the axis (editor)
        public float[] axisPoints; // six numbers: two points of the axis, in the frame of the file
        public int[] pairs;        // 2 voxel numbers for each hinge joint

        // Optional: what the hinge joints get instead of the demo's settings and of a joint property set.
        public VoxelPropertyData stiffness, linearFracture, linearYield, stretchLimit;

        // Optional: mode 2 = the friction of the hinge (AddHinge), mode 0 = none.
        public VoxelPropertyData friction;
    }

    /// <summary>
    /// The contents of a voxel file written by <c>Tools/Voxelize/voxelize_stl.py</c> (format <c>mckrill-avbd-voxels</c>, version 1; the file format is
    /// described in <c>Tools/Voxelize/README.md</c>). The field names are the JSON keys, so <see cref="JsonUtility"/> fills the object directly.
    ///
    /// Voxel <c>n</c> is the box of edge <see cref="voxelSize"/> centered at <c>origin + (i + 0.5, j + 0.5, k + 0.5) * voxelSize</c>, where <c>(i, j, k)</c> are
    /// the three integers at <c>voxels[3 * n]</c>. A joint is a pair of voxel numbers at <c>joints[2 * m]</c>.
    ///
    /// A file written with <c>--smooth</c> also has the optional chunk arrays: for each of the <see cref="chunkCount"/> voxels on the surface of the object, the
    /// piece of the smooth surface that belongs to that block, as a closed triangle mesh in the frame of the voxel (<see cref="HasChunks"/>).
    /// </summary>
    [Serializable]
    public sealed class VoxelMeshData
    {
        public const string FormatName = "mckrill-avbd-voxels";
        public const int SupportedVersion = 1;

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

        // Optional: how far each voxel is from the middle of its cell, three numbers for each, in cells (-0.5 to 0.5; the Voxel Object Editor Demo writes it for voxels that were moved off the
        // grid). Null or empty when the file has none.
        public float[] voxelOffsets;

        // Optional: named sets of voxels (the Voxel Object Editor Demo writes them). Null when the file has none.
        public VoxelLabelData[] labels;

        // Optional: hinges (the Voxel Object Editor Demo writes them). The joints of a hinge are joints of the file that are made as hinges: the voxels of the piece turn about the axis relative to the
        // voxels on the other side. Null when the file has none.
        public VoxelHingeData[] hinges;

        // Optional: property sets (the Voxel Object Editor Demo writes them). Null when the file has none.
        public VoxelSetData[] voxelSets;
        public JointSetData[] jointSets;

        // Optional (the voxelizer's --smooth): chunk c belongs to voxel chunkVoxels[c], has the vertices chunkVertexStart[c] to chunkVertexStart[c + 1] - 1 (three
        // floats each in chunkPositions and chunkNormals, relative to the center of the voxel, in the units of the file) and the triangles chunkTriangleStart[c]
        // to chunkTriangleStart[c + 1] - 1 (three indices each in chunkTriangles, counted from the chunk's first vertex).
        public int chunkCount;
        public int[] chunkVoxels;
        public int[] chunkVertexStart;
        public int[] chunkTriangleStart;
        public float[] chunkPositions;
        public float[] chunkNormals;
        public int[] chunkTriangles;

        /// <summary>The voxel numbers of the first label called <paramref name="name"/> (an exact match), or null if the file has no such label.</summary>
        public int[] FindLabel(string name)
        {
            if (labels == null)
                return null;
            foreach (VoxelLabelData label in labels)
                if (label != null && label.name == name)
                    return label.voxels;
            return null;
        }

        /// <summary>True when the file carries the smooth surface of the blocks on the surface of the object.</summary>
        public bool HasChunks => chunkCount > 0;

        /// <summary>The total number of vertices of all chunks.</summary>
        public int ChunkVertexCount => HasChunks ? chunkVertexStart[chunkCount] : 0;

        /// <summary>The total number of triangles of all chunks.</summary>
        public int ChunkTriangleCount => HasChunks ? chunkTriangleStart[chunkCount] : 0;

        /// <summary>
        /// The number of joints between voxels that are not neighbors (they differ by more than one cell along some axis). The demo makes them like any other joint: a joint
        /// between two voxels anywhere in the object, anchored at the middle between their centers.
        /// </summary>
        public int CountLongJoints()
        {
            int count = 0;
            for (int m = 0; m < jointCount; m++)
            {
                int a = 3 * joints[2 * m], b = 3 * joints[2 * m + 1];
                if (Mathf.Abs(voxels[a] - voxels[b]) > 1 || Mathf.Abs(voxels[a + 1] - voxels[b + 1]) > 1 || Mathf.Abs(voxels[a + 2] - voxels[b + 2]) > 1)
                    count++;
            }
            return count;
        }

        /// <summary>Where voxel <paramref name="number"/> is, in cells: its cell, plus its offset for a voxel off the grid.</summary>
        public float3 VoxelPosition(int number)
        {
            var at = new float3(voxels[3 * number], voxels[3 * number + 1], voxels[3 * number + 2]);
            if (voxelOffsets != null && voxelOffsets.Length > 0)
                at += new float3(voxelOffsets[3 * number], voxelOffsets[3 * number + 1], voxelOffsets[3 * number + 2]);
            return at;
        }

        /// <summary>Center of voxel <paramref name="number"/> in the file's own frame.</summary>
        public float3 VoxelCenter(int number)
        {
            float3 at = VoxelPosition(number);
            return new float3(
                origin[0] + (at.x + 0.5f) * voxelSize,
                origin[1] + (at.y + 0.5f) * voxelSize,
                origin[2] + (at.z + 0.5f) * voxelSize);
        }

        /// <summary>
        /// Reads a voxel file. <paramref name="entry"/> is either the path of a file on disk (when it is rooted, for example <c>C:/models/engine.json</c>) or the name of a
        /// <see cref="TextAsset"/> in a <c>Resources</c> folder, with or without the <c>.json</c> extension (for example <c>JsonMeshImportDemo/Sphere</c>).
        /// </summary>
        public static bool TryLoad(string entry, out VoxelMeshData data, out string error)
        {
            data = null;
            string json;
            if (string.IsNullOrWhiteSpace(entry))
            {
                error = "the file name is empty";
                return false;
            }

            if (Path.IsPathRooted(entry))
            {
                try
                {
                    json = File.ReadAllText(entry);
                }
                catch (Exception e) when (e is IOException || e is UnauthorizedAccessException)
                {
                    error = "cannot read the file: " + e.Message;
                    return false;
                }
            }
            else
            {
                string resourceName = entry.EndsWith(".json", StringComparison.OrdinalIgnoreCase) ? entry.Substring(0, entry.Length - ".json".Length) : entry;
                var asset = Resources.Load<TextAsset>(resourceName);
                if (asset == null)
                {
                    error = "there is no text asset \"" + resourceName + "\" in a Resources folder (a file outside the project is given by its full path)";
                    return false;
                }
                json = asset.text;
            }

            return TryParse(json, out data, out error);
        }

        /// <summary>Parses the JSON text of a voxel file and checks that the arrays are consistent, so that the demo can index them without further tests.</summary>
        public static bool TryParse(string json, out VoxelMeshData data, out string error)
        {
            data = null;
            VoxelMeshData parsed;
            try
            {
                parsed = JsonUtility.FromJson<VoxelMeshData>(json);
            }
            catch (ArgumentException e)
            {
                error = "not valid JSON: " + e.Message;
                return false;
            }

            error = parsed == null ? "the file is empty" : parsed.Validate();
            if (error != null)
                return false;
            data = parsed;
            return true;
        }

        // Returns null when the data is usable, else what is wrong.
        string Validate()
        {
            if (format != FormatName)
                return "the format is \"" + format + "\", not \"" + FormatName + "\"";
            if (version != SupportedVersion)
                return "format version " + version + " is not supported (this demo reads version " + SupportedVersion + ")";
            if (!(voxelSize > 0f) || float.IsInfinity(voxelSize))
                return "the voxel size is not a positive number";
            if (origin == null || origin.Length != 3)
                return "the origin does not have three numbers";
            if (gridDimensions == null || gridDimensions.Length != 3 || gridDimensions[0] <= 0 || gridDimensions[1] <= 0 || gridDimensions[2] <= 0)
                return "the grid dimensions are not three positive integers";
            if (voxelCount <= 0)
                return "the file has no voxels";
            if (voxels == null || voxels.Length != 3 * voxelCount)
                return "the voxel array does not have 3 * voxelCount (" + 3 * voxelCount + ") integers";
            if (jointCount < 0 || joints == null || joints.Length != 2 * jointCount)
                return "the joint array does not have 2 * jointCount (" + 2 * jointCount + ") integers";
            if (voxelOffsets != null && voxelOffsets.Length > 0)
            {
                if (voxelOffsets.Length != 3 * voxelCount)
                    return "the voxel offset array does not have 3 * voxelCount (" + 3 * voxelCount + ") numbers";
                foreach (float x in voxelOffsets)
                    if (!(x >= -0.5f && x <= 0.5f))
                        return "a voxel offset is not a number from -0.5 to 0.5";
            }

            for (int n = 0; n < voxelCount; n++)
                for (int axis = 0; axis < 3; axis++)
                {
                    int index = voxels[3 * n + axis];
                    if (index < 0 || index >= gridDimensions[axis])
                        return "voxel " + n + " lies outside the grid";
                }
            for (int m = 0; m < 2 * jointCount; m++)
                if (joints[m] < 0 || joints[m] >= voxelCount)
                    return "joint " + m / 2 + " refers to a voxel that does not exist";
            for (int m = 0; m < jointCount; m++)
                if (joints[2 * m] == joints[2 * m + 1])
                    return "joint " + m + " joins a voxel to itself"; // any two different voxels can be joined, neighbors or not
            string labelError = ValidateLabels();
            if (labelError != null)
                return labelError;
            string hingeError = ValidateHinges();
            if (hingeError != null)
                return hingeError;
            string setError = ValidatePropertySets();
            return setError ?? ValidateChunks();
        }

        // The labels are optional; a label that names a voxel that does not exist is an error, so that the users of a label can index with its numbers.
        string ValidateLabels()
        {
            if (labels == null)
                return null;
            for (int l = 0; l < labels.Length; l++)
            {
                VoxelLabelData label = labels[l];
                if (label == null || string.IsNullOrEmpty(label.name))
                    return "label " + l + " has no name";
                if (label.voxels == null)
                    return "label \"" + label.name + "\" has no voxels";
                foreach (int number in label.voxels)
                    if (number < 0 || number >= voxelCount)
                        return "label \"" + label.name + "\" refers to voxel " + number + ", which does not exist";
            }
            return null;
        }

        /// <summary>The number of joints of the file that are hinge joints (the pairs of all its hinges).</summary>
        public int CountHingeJoints()
        {
            int count = 0;
            if (hinges != null)
                foreach (VoxelHingeData hinge in hinges)
                    if (hinge != null && hinge.pairs != null)
                        count += hinge.pairs.Length / 2;
            return count;
        }

        // The hinges are optional; one that is not consistent is an error (a hinge that is silently left out would make a door that is welded shut).
        string ValidateHinges()
        {
            if (hinges == null || hinges.Length == 0)
                return null;
            var jointKeys = new System.Collections.Generic.HashSet<long>();
            for (int m = 0; m < jointCount; m++)
                jointKeys.Add(PairKey(joints[2 * m], joints[2 * m + 1]));
            var used = new System.Collections.Generic.HashSet<long>();
            for (int h = 0; h < hinges.Length; h++)
            {
                VoxelHingeData hinge = hinges[h];
                string name = "hinge " + h + (hinge != null && !string.IsNullOrEmpty(hinge.name) ? " (\"" + hinge.name + "\")" : "");
                if (hinge == null)
                    return name + " is empty";
                if (hinge.axisPoints == null || hinge.axisPoints.Length != 6)
                    return name + " does not have six numbers for the two points of its axis";
                foreach (float x in hinge.axisPoints)
                    if (float.IsNaN(x) || float.IsInfinity(x))
                        return name + " has an axis point that is not a finite number";
                float dx = hinge.axisPoints[3] - hinge.axisPoints[0], dy = hinge.axisPoints[4] - hinge.axisPoints[1], dz = hinge.axisPoints[5] - hinge.axisPoints[2];
                if (!(dx * dx + dy * dy + dz * dz > 1e-8f))
                    return name + " has the same point twice: it is no axis";
                string bad = CheckProperty(hinge.stiffness, "stiffness", true, 0f, 1e12f, false) ?? CheckProperty(hinge.linearFracture, "linearFracture", true, 0f, 1e9f, false)
                    ?? CheckProperty(hinge.linearYield, "linearYield", true, 0f, 1e9f, false) ?? CheckProperty(hinge.stretchLimit, "stretchLimit", true, 0f, 1e3f, false)
                    ?? CheckProperty(hinge.friction, "friction", false, 0f, 1e9f, false);
                if (bad != null)
                    return name + ": " + bad;
                if (hinge.pairs == null || hinge.pairs.Length % 2 != 0)
                    return name + " does not have an even number of voxel numbers in its pairs";
                for (int m = 0; m < hinge.pairs.Length; m += 2)
                {
                    int a = hinge.pairs[m], b = hinge.pairs[m + 1];
                    if (a < 0 || a >= voxelCount || b < 0 || b >= voxelCount)
                        return name + " has a pair with a voxel that does not exist";
                    long key = PairKey(a, b);
                    if (a == b || !jointKeys.Contains(key))
                        return name + " has a pair (" + a + ", " + b + ") that is not a joint of the file";
                    if (!used.Add(key))
                        return name + " has a pair (" + a + ", " + b + ") that is already a hinge joint";
                }
            }
            return null;
        }

        // The property sets are optional; a set that is not consistent is an error (a silently dropped set would change the physics without a word).
        string ValidatePropertySets()
        {
            if (voxelSets != null)
            {
                var inSet = new System.Collections.Generic.HashSet<int>();
                for (int i = 0; i < voxelSets.Length; i++)
                {
                    VoxelSetData set = voxelSets[i];
                    string name = "voxel set " + i + (set != null && !string.IsNullOrEmpty(set.name) ? " (\"" + set.name + "\")" : "");
                    if (set == null)
                        return name + " is empty";
                    string bad = CheckProperty(set.density, "density", false, 0f, 1e6f, false) ?? CheckProperty(set.friction, "friction", false, 0f, 100f, true);
                    if (bad != null)
                        return name + ": " + bad;
                    if (set.voxels == null)
                        return name + " has no voxels array";
                    foreach (int n in set.voxels)
                    {
                        if (n < 0 || n >= voxelCount)
                            return name + " has a voxel that does not exist";
                        if (!inSet.Add(n))
                            return name + " has voxel " + n + ", which is in another voxel set";
                    }
                }
            }
            if (jointSets != null)
            {
                var jointKeys = new System.Collections.Generic.HashSet<long>();
                for (int m = 0; m < jointCount; m++)
                    jointKeys.Add(PairKey(joints[2 * m], joints[2 * m + 1]));
                var inSet = new System.Collections.Generic.HashSet<long>();
                for (int i = 0; i < jointSets.Length; i++)
                {
                    JointSetData set = jointSets[i];
                    string name = "joint set " + i + (set != null && !string.IsNullOrEmpty(set.name) ? " (\"" + set.name + "\")" : "");
                    if (set == null)
                        return name + " is empty";
                    string bad = CheckProperty(set.stiffness, "stiffness", true, 0f, 1e12f, false) ?? CheckProperty(set.fracture, "fracture", true, 0f, 1e9f, false)
                        ?? CheckProperty(set.yield, "yield", true, 0f, 1e9f, false) ?? CheckProperty(set.bendLimit, "bendLimit", true, 0f, 180f, false)
                        ?? CheckProperty(set.linearFracture, "linearFracture", true, 0f, 1e9f, false) ?? CheckProperty(set.linearYield, "linearYield", true, 0f, 1e9f, false)
                        ?? CheckProperty(set.stretchLimit, "stretchLimit", true, 0f, 1e3f, false);
                    if (bad != null)
                        return name + ": " + bad;
                    if (set.pairs == null || set.pairs.Length % 2 != 0)
                        return name + " does not have an even number of voxel numbers in its pairs";
                    for (int m = 0; m < set.pairs.Length; m += 2)
                    {
                        int a = set.pairs[m], b = set.pairs[m + 1];
                        long key = PairKey(a, b);
                        if (a < 0 || a >= voxelCount || b < 0 || b >= voxelCount || a == b || !jointKeys.Contains(key))
                            return name + " has a pair (" + a + ", " + b + ") that is not a joint of the file";
                        if (!inSet.Add(key))
                            return name + " has a pair (" + a + ", " + b + ") that is in another joint set";
                    }
                }
            }
            return null;
        }

        // Null when the property is usable. A null property is mode 0.
        static string CheckProperty(VoxelPropertyData p, string what, bool allowOff, float minExclusive, float max, bool zeroAllowed)
        {
            if (p == null || p.mode == 0)
                return null;
            if (p.mode < 0 || p.mode > 2 || (p.mode == 1 && !allowOff))
                return what + " has a mode that is not allowed";
            if (p.mode == 1)
                return null;
            if (float.IsNaN(p.value) || float.IsInfinity(p.value) || (zeroAllowed ? p.value < 0f : p.value <= minExclusive) || p.value > max)
                return what + " has a value that is out of range";
            return null;
        }

        static long PairKey(int a, int b) => a < b ? ((long)a << 32) | (uint)b : ((long)b << 32) | (uint)a;

        // The chunk arrays are optional. A file that has some of them but not all, or inconsistent ones, is an error (it is not silently shown as cubes).
        string ValidateChunks()
        {
            bool any = chunkCount != 0 || NotEmpty(chunkVoxels) || NotEmpty(chunkVertexStart) || NotEmpty(chunkTriangleStart) || NotEmpty(chunkPositions)
                       || NotEmpty(chunkNormals) || NotEmpty(chunkTriangles);
            if (!any)
                return null;
            if (chunkCount <= 0)
                return "the chunk arrays are there but chunkCount is not positive";
            if (chunkVoxels == null || chunkVoxels.Length != chunkCount)
                return "chunkVoxels does not have chunkCount (" + chunkCount + ") integers";
            if (chunkVertexStart == null || chunkVertexStart.Length != chunkCount + 1 || chunkTriangleStart == null || chunkTriangleStart.Length != chunkCount + 1)
                return "chunkVertexStart and chunkTriangleStart do not have chunkCount + 1 (" + (chunkCount + 1) + ") integers";
            if (chunkVertexStart[0] != 0 || chunkTriangleStart[0] != 0)
                return "the chunk start arrays do not begin with 0";
            for (int c = 0; c < chunkCount; c++)
            {
                if (chunkVoxels[c] < 0 || chunkVoxels[c] >= voxelCount)
                    return "chunk " + c + " belongs to a voxel that does not exist";
                if (c > 0 && chunkVoxels[c] <= chunkVoxels[c - 1])
                    return "chunkVoxels is not increasing (a voxel has one chunk)";
                if (chunkVertexStart[c + 1] <= chunkVertexStart[c] || chunkTriangleStart[c + 1] <= chunkTriangleStart[c])
                    return "chunk " + c + " is empty or its start numbers decrease";
            }
            int vertices = chunkVertexStart[chunkCount];
            int triangles = chunkTriangleStart[chunkCount];
            if (chunkPositions == null || chunkPositions.Length != 3 * vertices || chunkNormals == null || chunkNormals.Length != 3 * vertices)
                return "chunkPositions and chunkNormals do not have three floats for each of the " + vertices + " vertices";
            if (chunkTriangles == null || chunkTriangles.Length != 3 * triangles)
                return "chunkTriangles does not have three integers for each of the " + triangles + " triangles";
            for (int c = 0; c < chunkCount; c++)
            {
                int count = chunkVertexStart[c + 1] - chunkVertexStart[c];
                for (int m = 3 * chunkTriangleStart[c]; m < 3 * chunkTriangleStart[c + 1]; m++)
                    if (chunkTriangles[m] < 0 || chunkTriangles[m] >= count)
                        return "a triangle of chunk " + c + " refers to a vertex outside of the chunk";
            }
            return null;
        }

        static bool NotEmpty(Array array)
        {
            return array != null && array.Length > 0;
        }
    }
}
