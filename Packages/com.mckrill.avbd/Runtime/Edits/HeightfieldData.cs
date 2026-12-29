using System;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// The terrain of a heightfield body (<see cref="BodyDescriptor.Heightfield"/>): a grid of <see cref="CountX"/> x <see cref="CountZ"/> heights, <see cref="CellSize"/> apart,
    /// in the local frame of the body. Vertex (i, j) is at the local position (Origin.x + i * CellSize.x, height, Origin.y + j * CellSize.y), and its height is in the local y
    /// direction of the body; the body's position and rotation place the whole grid. Every cell is two flat triangles, split by the diagonal from vertex (i, j) to vertex
    /// (i + 1, j + 1): the triangles of a Unity terrain (<see cref="FromTerrain"/>). <see cref="TrySample"/>, the collision shaders and the ray cast share this surface. The normal
    /// is that of the triangle, so it changes at once from one triangle to the next.
    ///
    /// The terrain is solid below its surface without a bottom, and does not exist beyond the grid: a body that is outside the footprint does not touch it.
    /// The object is immutable once built. It is read when a heightfield is spawned (the solver keeps its own copy on the GPU), so changing the heights means spawning again.
    /// </summary>
    public sealed class HeightfieldData
    {
        /// <summary>The most vertices along one axis: the GPU holds the heights in a texture, and this is the largest side of one (a device can allow less).</summary>
        public const int MaxVerticesPerSide = 16384;

        /// <summary>The most vertices of a grid (4097 x 4097, the largest heightmap of a Unity terrain): a height takes 4 bytes on the CPU and again on the GPU.</summary>
        public const int MaxVertices = 4097 * 4097;

        readonly float[] heights;

        /// <summary>Vertices along the local x axis (at least 2).</summary>
        public int CountX { get; }

        /// <summary>Vertices along the local z axis (at least 2).</summary>
        public int CountZ { get; }

        /// <summary>Distance between neighboring vertices along the local x (x) and z (y) axes, in meters.</summary>
        public float2 CellSize { get; }

        /// <summary>Local x and z of vertex (0, 0).</summary>
        public float2 Origin { get; }

        /// <summary>The lowest height of any vertex.</summary>
        public float MinHeight { get; }

        /// <summary>The highest height of any vertex.</summary>
        public float MaxHeight { get; }

        /// <summary>
        /// The largest 1 / normal.y of the triangles: how much farther than the radius of a sphere the center can be above the surface under it (in y) and still touch its tangent plane.
        /// 1 for a flat terrain. The broadphase uses it to be sure that it never drops a sphere that the narrow phase would collide.
        /// </summary>
        public float ReachScale { get; }

        /// <summary>Width of the grid along x (meters).</summary>
        public float ExtentX => (CountX - 1) * CellSize.x;

        /// <summary>Width of the grid along z (meters).</summary>
        public float ExtentZ => (CountZ - 1) * CellSize.y;

        /// <summary>The heights, row by row: index j * CountX + i.</summary>
        public ReadOnlySpan<float> Heights => heights;

        /// <summary>
        /// The size that the shape record of the heightfield body holds: a box around the body's position that contains the whole terrain (the grid's footprint around the
        /// local origin, and the largest height above or below the body's local y = 0). The broadphase takes the bounding sphere of the body from it, which makes it a large body.
        /// </summary>
        public float3 BoundingSize
        {
            get
            {
                float halfX = math.max(math.abs(Origin.x), math.abs(Origin.x + ExtentX));
                float halfZ = math.max(math.abs(Origin.y), math.abs(Origin.y + ExtentZ));
                float halfY = math.max(math.abs(MinHeight), math.abs(MaxHeight));
                return new float3(halfX, halfY, halfZ) * 2f;
            }
        }

        HeightfieldData(int countX, int countZ, float2 cellSize, float2 origin, float[] heights)
        {
            CountX = countX;
            CountZ = countZ;
            CellSize = cellSize;
            Origin = origin;
            this.heights = heights;

            float min = float.PositiveInfinity;
            float max = float.NegativeInfinity;
            for (int i = 0; i < heights.Length; i++)
            {
                min = math.min(min, heights[i]);
                max = math.max(max, heights[i]);
            }
            MinHeight = min;
            MaxHeight = max;

            float steepest = 0f; // the largest squared slope of a triangle
            for (int j = 0; j < countZ - 1; j++)
            {
                for (int i = 0; i < countX - 1; i++)
                {
                    int k = j * countX + i;
                    float h00 = heights[k], h10 = heights[k + 1], h01 = heights[k + countX], h11 = heights[k + countX + 1];
                    steepest = math.max(steepest, math.lengthsq(new float2(h10 - h00, h11 - h10) / cellSize));
                    steepest = math.max(steepest, math.lengthsq(new float2(h11 - h01, h01 - h00) / cellSize));
                }
            }
            ReachScale = math.sqrt(1f + steepest);
        }

        /// <summary>
        /// Builds a heightfield. <paramref name="heights"/> has <c>countX * countZ</c> values, row by row (index <c>j * countX + i</c>); it is copied.
        /// Throws ArgumentException for fewer than 2 vertices along an axis, a wrong number of heights, a cell size that is not positive and finite, or a value that is not finite.
        /// </summary>
        public static HeightfieldData Create(int countX, int countZ, float2 cellSize, float2 origin, float[] heights)
        {
            if (countX < 2 || countZ < 2)
                throw new ArgumentException("A heightfield needs at least 2 x 2 vertices.");
            if (countX > MaxVerticesPerSide || countZ > MaxVerticesPerSide)
                throw new ArgumentException("A heightfield has at most " + MaxVerticesPerSide + " vertices along an axis.");
            if ((long)countX * countZ > MaxVertices)
                throw new ArgumentException("A heightfield has at most " + MaxVertices + " vertices (4097 x 4097).");
            if (!math.all(cellSize > 0f) || !math.all(math.isfinite(cellSize)))
                throw new ArgumentException("cellSize must be positive and finite.", nameof(cellSize));
            if (!math.all(math.isfinite(origin)))
                throw new ArgumentException("origin must be finite.", nameof(origin));
            if (heights == null || heights.Length != countX * countZ)
                throw new ArgumentException("heights must hold countX * countZ values.", nameof(heights));
            for (int i = 0; i < heights.Length; i++)
            {
                if (!math.isfinite(heights[i]))
                    throw new ArgumentException("Every height must be finite (index " + i + ").", nameof(heights));
            }
            return new HeightfieldData(countX, countZ, cellSize, origin, (float[])heights.Clone());
        }

        /// <summary>Builds a heightfield whose grid is centered on the body's local origin.</summary>
        public static HeightfieldData CreateCentered(int countX, int countZ, float2 cellSize, float[] heights)
        {
            return Create(countX, countZ, cellSize, -new float2(countX - 1, countZ - 1) * cellSize * 0.5f, heights);
        }

        /// <summary>A flat terrain at <paramref name="height"/>, centered on the body's origin, with a grid of cells that are as close to <paramref name="cellSize"/> as the size allows.</summary>
        public static HeightfieldData CreateFlat(float sizeX, float sizeZ, float cellSize, float height = 0f)
        {
            if (!(sizeX > 0f) || !(sizeZ > 0f) || !(cellSize > 0f))
                throw new ArgumentException("The size and the cell size must be positive.");
            int countX = math.max(2, (int)math.ceil(sizeX / cellSize) + 1);
            int countZ = math.max(2, (int)math.ceil(sizeZ / cellSize) + 1);
            var values = new float[countX * countZ];
            Array.Fill(values, height);
            return CreateCentered(countX, countZ, cellSize, values);
        }

        /// <summary>
        /// A copy of the surface of a Unity terrain: the same vertices and the same two triangles per cell, in the frame of the terrain (vertex (0, 0) at the local origin, the
        /// heights from 0 to size.y). Spawn it at the position of the Terrain's transform; a Unity terrain ignores the rotation and the scale of its transform. It is a copy at the
        /// time of the call: later changes of the terrain are not seen. Holes, trees and detail objects are not copied. Throws ArgumentException for a null terrain.
        /// </summary>
        public static HeightfieldData FromTerrain(TerrainData terrain)
        {
            if (terrain == null)
                throw new ArgumentException("terrain must not be null.", nameof(terrain));
            int count = terrain.heightmapResolution;
            float[,] source = terrain.GetHeights(0, 0, count, count); // [z, x], 0 to 1
            Vector3 size = terrain.size;
            var values = new float[count * count];
            for (int j = 0; j < count; j++)
                for (int i = 0; i < count; i++)
                    values[j * count + i] = source[j, i] * size.y;
            return Create(count, count, new float2(size.x, size.z) / (count - 1), float2.zero, values);
        }

        /// <summary>The height of vertex (i, j).</summary>
        public float Height(int i, int j) => heights[j * CountX + i];

        /// <summary>The local position of vertex (i, j).</summary>
        public float3 Vertex(int i, int j) => new float3(Origin.x + i * CellSize.x, heights[j * CountX + i], Origin.y + j * CellSize.y);

        /// <summary>
        /// The surface at the local position (x, z): its height and the unit normal (pointing up) of the triangle there. False if the position is outside the grid.
        /// The collision shader computes the same (AvbdHfSample).
        /// </summary>
        public bool TrySample(float x, float z, out float height, out float3 normal)
        {
            height = 0f;
            normal = new float3(0f, 1f, 0f);
            float u = (x - Origin.x) / CellSize.x;
            float v = (z - Origin.y) / CellSize.y;
            if (!(u >= 0f && u <= CountX - 1 && v >= 0f && v <= CountZ - 1))
                return false;

            int i = math.min((int)math.floor(u), CountX - 2);
            int j = math.min((int)math.floor(v), CountZ - 2);
            float fu = u - i;
            float fv = v - j;
            int k = j * CountX + i;
            float h00 = heights[k], h11 = heights[k + CountX + 1];
            float2 rise; // of the triangle, across a whole cell along x and along z
            if (fu > fv)
                rise = new float2(heights[k + 1] - h00, h11 - heights[k + 1]);
            else
                rise = new float2(h11 - heights[k + CountX], heights[k + CountX] - h00);
            height = h00 + rise.x * fu + rise.y * fv;
            float2 slope = rise / CellSize;
            normal = math.normalize(new float3(-slope.x, 1f, -slope.y));
            return true;
        }

        /// <summary>The height of the surface at the local position (x, z), or <paramref name="outside"/> beyond the grid.</summary>
        public float HeightAt(float x, float z, float outside = 0f) => TrySample(x, z, out float h, out _) ? h : outside;

        /// <summary>
        /// An upper bound of the surface over the box [xMin, xMax] x [zMin, zMax] (local): the largest vertex height of the cells that it touches, or the highest height of the
        /// whole grid for a box that touches more than 256 vertices; negative infinity if it misses the grid. Mirrors AvbdHfMaxOver in the shader (the broadphase's test).
        /// </summary>
        public float MaxOver(float xMin, float xMax, float zMin, float zMax)
        {
            float i0 = math.max(math.floor((xMin - Origin.x) / CellSize.x), 0f);
            float i1 = math.min(math.floor((xMax - Origin.x) / CellSize.x) + 1f, CountX - 1);
            float j0 = math.max(math.floor((zMin - Origin.y) / CellSize.y), 0f);
            float j1 = math.min(math.floor((zMax - Origin.y) / CellSize.y) + 1f, CountZ - 1);
            if (i0 > i1 || j0 > j1)
                return float.NegativeInfinity;
            if (!((i1 - i0 + 1f) * (j1 - j0 + 1f) <= 256f))
                return MaxHeight;

            float top = float.NegativeInfinity;
            for (int j = (int)j0; j <= (int)j1; j++)
                for (int i = (int)i0; i <= (int)i1; i++)
                    top = math.max(top, heights[j * CountX + i]);
            return top;
        }

        // The GPU side (AvbdHeightfield.hlsl): the heights are the texels of one texture, and two uniforms describe the grid.

        /// <summary>_HeightfieldGrid: vertices in x, vertices in z, cell size in x, cell size in z.</summary>
        internal Vector4 GridParams => new Vector4(CountX, CountZ, CellSize.x, CellSize.y);

        /// <summary>_HeightfieldRange: origin x, origin z, highest height, reach scale (see <see cref="ReachScale"/>).</summary>
        internal Vector4 RangeParams => new Vector4(Origin.x, Origin.y, MaxHeight, ReachScale);

        /// <summary>The texels, row by row (the row is z). Not a copy: the caller only reads it.</summary>
        internal float[] ToTexels() => heights;
    }
}
