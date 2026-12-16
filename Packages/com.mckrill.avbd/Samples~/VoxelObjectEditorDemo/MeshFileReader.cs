using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

namespace McKrill.Avbd.Samples
{
    /// <summary>
    /// Reads the triangles of a mesh file: a Wavefront OBJ if the name ends with .obj (any case), otherwise an STL (binary or ASCII). A port of <c>read_mesh</c> and <c>transform</c> of
    /// <c>Tools/Voxelize/voxelize_stl.py</c>. The result is nine floats for each triangle (three corners, xyz).
    /// </summary>
    public static class MeshFileReader
    {
        /// <summary>Reads the mesh and scales it; <paramref name="zUpToYUp"/> turns a mesh from a z-up tool into Unity's y-up frame: (x, y, z) becomes (x, z, -y), a rotation that keeps the winding.</summary>
        /// <exception cref="InvalidDataException">The file is not a mesh this reader understands (the message says why).</exception>
        public static float[] Read(string path, float scale, bool zUpToYUp)
        {
            float[] triangles = string.Equals(Path.GetExtension(path), ".obj", StringComparison.OrdinalIgnoreCase) ? ReadObj(path) : ReadStl(path);
            for (int m = 0; m < triangles.Length; m += 3)
            {
                float x = triangles[m] * scale, y = triangles[m + 1] * scale, z = triangles[m + 2] * scale;
                if (zUpToYUp)
                {
                    triangles[m] = x;
                    triangles[m + 1] = z;
                    triangles[m + 2] = -y;
                }
                else
                {
                    triangles[m] = x;
                    triangles[m + 1] = y;
                    triangles[m + 2] = z;
                }
            }
            return triangles;
        }

        static float[] ReadStl(string path)
        {
            byte[] data = File.ReadAllBytes(path);
            if (data.Length >= 84)
            {
                uint count = BitConverter.ToUInt32(data, 80);   // little endian, like the file (on the machines Unity runs on)
                if (!BitConverter.IsLittleEndian)
                    count = ((count & 0xFFu) << 24) | ((count & 0xFF00u) << 8) | ((count & 0xFF0000u) >> 8) | (count >> 24);
                if ((long)data.Length == 84L + 50L * count)   // binary: an 80 byte header, a count, 50 bytes per triangle
                {
                    var result = new float[9 * (int)count];
                    for (int t = 0; t < (int)count; t++)
                    {
                        int offset = 84 + 50 * t + 12;   // after the normal
                        for (int k = 0; k < 9; k++)
                        {
                            if (BitConverter.IsLittleEndian)
                            {
                                result[9 * t + k] = BitConverter.ToSingle(data, offset + 4 * k);
                            }
                            else
                            {
                                byte[] part = { data[offset + 4 * k + 3], data[offset + 4 * k + 2], data[offset + 4 * k + 1], data[offset + 4 * k] };
                                result[9 * t + k] = BitConverter.ToSingle(part, 0);
                            }
                        }
                    }
                    return result;
                }
            }

            string text = System.Text.Encoding.UTF8.GetString(data);
            var numbers = new List<float>();
            string[] words = text.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
            for (int i = 0; i + 3 < words.Length; i++)
            {
                if (words[i] != "vertex")
                    continue;
                for (int k = 1; k <= 3; k++)
                    if (!float.TryParse(words[i + k], NumberStyles.Float, CultureInfo.InvariantCulture, out float value))
                        throw new InvalidDataException(path + ": a vertex has a coordinate that is not a number ('" + words[i + k] + "')");
                    else
                        numbers.Add(value);
                i += 3;
            }
            if (numbers.Count == 0)
                throw new InvalidDataException(path + ": not an STL file (neither a binary STL of the right size nor an ASCII STL with 'vertex' lines)");
            if (numbers.Count % 9 != 0)
                throw new InvalidDataException(path + ": the number of vertices is not a multiple of 3");
            return numbers.ToArray();
        }

        /// <summary>
        /// Only the vertices (v) and the faces (f) are read; lines, points, normals, texture coordinates and the rest are skipped. A face vertex is <c>v</c>, <c>v/vt</c>, <c>v//vn</c> or
        /// <c>v/vt/vn</c>; an index is 1-based, or negative to count back from the last vertex defined so far. A polygon with more than three corners is split into a fan.
        /// </summary>
        static float[] ReadObj(string path)
        {
            string text = File.ReadAllText(path);
            text = text.Replace("\\\r\n", " ").Replace("\\\n", " ");   // a line that ends with a backslash goes on in the next one

            var vertices = new List<float>();   // three floats each
            var result = new List<float>();
            int lineNumber = 0;
            foreach (string rawLine in text.Split('\n'))
            {
                lineNumber++;
                string line = rawLine;
                int hash = line.IndexOf('#');
                if (hash >= 0)
                    line = line.Substring(0, hash);
                string[] words = line.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                if (words.Length == 0)
                    continue;
                if (words[0] == "v")
                {
                    if (words.Length < 4)
                        throw new InvalidDataException(path + ", line " + lineNumber + ": a vertex needs three numbers");
                    for (int k = 1; k <= 3; k++)
                        if (float.TryParse(words[k], NumberStyles.Float, CultureInfo.InvariantCulture, out float value))
                            vertices.Add(value);
                        else
                            throw new InvalidDataException(path + ", line " + lineNumber + ": a vertex has a coordinate that is not a number");
                }
                else if (words[0] == "f")
                {
                    if (words.Length < 4)
                        throw new InvalidDataException(path + ", line " + lineNumber + ": a face needs at least three vertices");
                    int vertexCount = vertices.Count / 3;
                    var corners = new List<int>();
                    for (int w = 1; w < words.Length; w++)
                    {
                        string token = words[w];
                        int slash = token.IndexOf('/');
                        string number = slash >= 0 ? token.Substring(0, slash) : token;
                        if (!int.TryParse(number, NumberStyles.Integer, CultureInfo.InvariantCulture, out int index))
                            throw new InvalidDataException(path + ", line " + lineNumber + ": '" + token + "' is not a vertex index");
                        index = index > 0 ? index - 1 : vertexCount + index;
                        if (index < 0 || index >= vertexCount)
                            throw new InvalidDataException(path + ", line " + lineNumber + ": the face refers to vertex " + number + ", which is not defined (yet)");
                        corners.Add(index);
                    }
                    for (int k = 1; k < corners.Count - 1; k++)
                        foreach (int corner in new[] { corners[0], corners[k], corners[k + 1] })
                        {
                            result.Add(vertices[3 * corner]);
                            result.Add(vertices[3 * corner + 1]);
                            result.Add(vertices[3 * corner + 2]);
                        }
                }
            }
            if (result.Count == 0)
                throw new InvalidDataException(path + ": no faces found (not an OBJ file, or one without faces)");
            return result.ToArray();
        }
    }
}
