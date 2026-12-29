using System;
using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    public static class SpatialOrder
    {
        public const int BitsPerAxis = 21;

        const uint MaxCoordinate = (1u << BitsPerAxis) - 1u;

        public static ulong[] Keys(IReadOnlyList<float3> positions)
        {
            if (positions == null) throw new ArgumentNullException(nameof(positions));

            int count = positions.Count;
            var keys = new ulong[count];
            if (count == 0)
                return keys;

            float3 min = new float3(float.PositiveInfinity);
            float3 max = new float3(float.NegativeInfinity);
            for (int i = 0; i < count; i++)
            {
                float3 p = positions[i];
                if (!math.all(math.isfinite(p)))
                    continue;
                min = math.min(min, p);
                max = math.max(max, p);
            }
            if (!math.all(math.isfinite(min)))
                return keys;

            float extent = math.cmax(max - min);
            for (int i = 0; i < count; i++)
            {
                float3 p = positions[i];
                if (!math.all(math.isfinite(p)))
                    continue;
                float3 q = extent > 0f ? math.clamp((p - min) / extent * (float)MaxCoordinate, 0f, (float)MaxCoordinate) : float3.zero;
                keys[i] = Interleave((uint)q.x, (uint)q.y, (uint)q.z);
            }
            return keys;
        }

        public static int[] Order(IReadOnlyList<float3> positions)
        {
            ulong[] keys = Keys(positions);
            var order = new int[keys.Length];
            for (int i = 0; i < order.Length; i++)
                order[i] = i;
            Array.Sort(order, (a, b) =>
            {
                int c = keys[a].CompareTo(keys[b]);
                return c != 0 ? c : a.CompareTo(b);
            });
            return order;
        }

        public static ulong Interleave(uint x, uint y, uint z)
        {
            return Spread(x) | (Spread(y) << 1) | (Spread(z) << 2);
        }

        static ulong Spread(ulong v)
        {
            v &= 0x1FFFFFUL;
            v = (v | (v << 32)) & 0x001F00000000FFFFUL;
            v = (v | (v << 16)) & 0x001F0000FF0000FFUL;
            v = (v | (v << 8)) & 0x100F00F00F00F00FUL;
            v = (v | (v << 4)) & 0x10C30C30C30C30C3UL;
            v = (v | (v << 2)) & 0x1249249249249249UL;
            return v;
        }
    }
}
