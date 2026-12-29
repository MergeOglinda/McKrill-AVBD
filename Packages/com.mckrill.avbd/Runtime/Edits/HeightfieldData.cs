using System;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    public sealed class HeightfieldData
    {
        public const int MaxVerticesPerSide = 16384;

        public const int MaxVertices = 4097 * 4097;

        readonly float[] heights;
        readonly float2[] slopes;

        public int CountX { get; }

        public int CountZ { get; }

        public float CellSize { get; }

        public float2 Origin { get; }

        public float MinHeight { get; }

        public float MaxHeight { get; }

        public float ReachScale { get; }

        public float ExtentX => (CountX - 1) * CellSize;

        public float ExtentZ => (CountZ - 1) * CellSize;

        public ReadOnlySpan<float> Heights => heights;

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

        HeightfieldData(int countX, int countZ, float cellSize, float2 origin, float[] heights)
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

            slopes = new float2[countX * countZ];
            float reach = 1f;
            for (int j = 0; j < countZ; j++)
            {
                int j0 = math.max(j - 1, 0);
                int j1 = math.min(j + 1, countZ - 1);
                for (int i = 0; i < countX; i++)
                {
                    int i0 = math.max(i - 1, 0);
                    int i1 = math.min(i + 1, countX - 1);
                    var slope = new float2(
                        (heights[j * countX + i1] - heights[j * countX + i0]) / ((i1 - i0) * cellSize),
                        (heights[j1 * countX + i] - heights[j0 * countX + i]) / ((j1 - j0) * cellSize));
                    slopes[j * countX + i] = slope;
                    reach = math.max(reach, math.sqrt(1f + math.lengthsq(slope)));
                }
            }
            ReachScale = reach;
        }

        public static HeightfieldData Create(int countX, int countZ, float cellSize, float2 origin, float[] heights)
        {
            if (countX < 2 || countZ < 2)
                throw new ArgumentException("A heightfield needs at least 2 x 2 vertices.");
            if (countX > MaxVerticesPerSide || countZ > MaxVerticesPerSide)
                throw new ArgumentException("A heightfield has at most " + MaxVerticesPerSide + " vertices along an axis.");
            if ((long)countX * countZ > MaxVertices)
                throw new ArgumentException("A heightfield has at most " + MaxVertices + " vertices (4097 x 4097).");
            if (!(cellSize > 0f) || !math.isfinite(cellSize))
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

        public static HeightfieldData CreateCentered(int countX, int countZ, float cellSize, float[] heights)
        {
            return Create(countX, countZ, cellSize, new float2(-(countX - 1) * cellSize * 0.5f, -(countZ - 1) * cellSize * 0.5f), heights);
        }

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

        public float Height(int i, int j) => heights[j * CountX + i];

        public float3 Vertex(int i, int j) => new float3(Origin.x + i * CellSize, heights[j * CountX + i], Origin.y + j * CellSize);

        public bool TrySample(float x, float z, out float height, out float3 normal) => Sample(x, z, false, out height, out normal);

        internal bool TrySampleFiltered(float x, float z, out float height, out float3 normal) => Sample(x, z, true, out height, out normal);

        bool Sample(float x, float z, bool filtered, out float height, out float3 normal)
        {
            height = 0f;
            normal = new float3(0f, 1f, 0f);
            float u = (x - Origin.x) / CellSize;
            float v = (z - Origin.y) / CellSize;
            if (!(u >= 0f && u <= CountX - 1 && v >= 0f && v <= CountZ - 1))
                return false;

            if (filtered)
            {
                u = math.floor(u * 256f + 0.5f) / 256f;
                v = math.floor(v * 256f + 0.5f) / 256f;
            }
            int i = math.min((int)math.floor(u), CountX - 2);
            int j = math.min((int)math.floor(v), CountZ - 2);
            float fu = u - i;
            float fv = v - j;
            int k = j * CountX + i;
            height = math.lerp(math.lerp(heights[k], heights[k + 1], fu), math.lerp(heights[k + CountX], heights[k + CountX + 1], fu), fv);
            float2 slope = math.lerp(math.lerp(slopes[k], slopes[k + 1], fu), math.lerp(slopes[k + CountX], slopes[k + CountX + 1], fu), fv);
            normal = math.normalize(new float3(-slope.x, 1f, -slope.y));
            return true;
        }

        public float HeightAt(float x, float z, float outside = 0f) => TrySample(x, z, out float h, out _) ? h : outside;

        public float MaxOver(float xMin, float xMax, float zMin, float zMax)
        {
            float i0 = math.max(math.floor((xMin - Origin.x) / CellSize), 0f);
            float i1 = math.min(math.floor((xMax - Origin.x) / CellSize) + 1f, CountX - 1);
            float j0 = math.max(math.floor((zMin - Origin.y) / CellSize), 0f);
            float j1 = math.min(math.floor((zMax - Origin.y) / CellSize) + 1f, CountZ - 1);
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

        internal Vector4 GridParams => new Vector4(CountX, CountZ, CellSize, Origin.x);

        internal Vector4 RangeParams => new Vector4(Origin.y, MinHeight, MaxHeight, ReachScale);

        internal float[] ToTexels() => heights;

        internal float2[] ToSlopeTexels() => slopes;
    }
}
