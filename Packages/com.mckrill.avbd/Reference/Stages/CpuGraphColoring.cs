using System;

namespace McKrill.Avbd.Reference
{
    internal static class CpuGraphColoring
    {
        public static uint HashSlot(uint x)
        {
            unchecked
            {
                x ^= x >> 16;
                x *= 0x7feb352du;
                x ^= x >> 15;
                x *= 0x846ca68bu;
                x ^= x >> 16;
                return x;
            }
        }

        public static bool ColorsBefore(uint other, uint self, GraphColoringOrder order)
        {
            if (order == GraphColoringOrder.SlotOrder)
                return other > self;

            uint hashOther = HashSlot(other);
            uint hashSelf = HashSlot(self);
            return hashOther != hashSelf ? hashOther > hashSelf : other > self;
        }

        public static int[] Color(ConstraintRecord[] records, ConstraintTopology topology, bool[] solved, int bodyCount, GraphColoringOrder order)
        {
            var visit = new System.Collections.Generic.List<uint>();
            for (int s = 0; s < bodyCount; s++)
                if (solved[s])
                    visit.Add((uint)s);
            visit.Sort((a, b) => a == b ? 0 : ColorsBefore(a, b, order) ? -1 : 1);

            var colors = new int[bodyCount];
            for (int s = 0; s < bodyCount; s++)
                colors[s] = -1;

            foreach (uint slot in visit)
            {
                var used = new System.Collections.Generic.HashSet<int>();
                int offset = (int)topology.Ranges[slot].range.x;
                int count = (int)topology.Ranges[slot].range.y;
                for (int e = 0; e < count; e++)
                {
                    ConstraintRecord c = records[topology.List[offset + e]];
                    uint other = c.ident.x == slot ? c.ident.y : c.ident.x;
                    if (other == AvbdConst.Invalid || !solved[other] || colors[other] < 0)
                        continue;
                    used.Add(colors[other]);
                }

                int color = 0;
                while (used.Contains(color))
                    color++;
                colors[slot] = color;
            }
            return colors;
        }

        public static int[] Persistent(ConstraintRecord[] records, ConstraintTopology topology, bool[] solved, int bodyCount, GraphColoringOrder order,
            int[] previous, int cap, out int forced)
        {
            var colors = new int[bodyCount];
            for (int s = 0; s < bodyCount; s++)
                colors[s] = solved[s] && previous[s] >= 0 && previous[s] < cap ? previous[s] : -1;

            var release = new bool[bodyCount];
            for (int s = 0; s < bodyCount; s++)
            {
                if (colors[s] < 0)
                    continue;
                foreach (int o in Neighbors(records, topology, solved, (uint)s))
                    if (colors[o] == colors[s] && ColorsBefore((uint)o, (uint)s, order))
                        release[s] = true;
            }
            var pending = new System.Collections.Generic.List<uint>();
            for (int s = 0; s < bodyCount; s++)
            {
                if (release[s])
                    colors[s] = -1;
                if (solved[s] && colors[s] < 0)
                    pending.Add((uint)s);
            }
            pending.Sort((a, b) => a == b ? 0 : ColorsBefore(a, b, order) ? -1 : 1);

            forced = 0;
            foreach (uint slot in pending)
            {
                var used = new System.Collections.Generic.HashSet<int>();
                foreach (int o in Neighbors(records, topology, solved, slot))
                    if (colors[o] >= 0)
                        used.Add(colors[o]);
                int color = 0;
                while (used.Contains(color))
                    color++;
                if (color >= cap)
                {
                    color = cap - 1;
                    forced++;
                }
                colors[slot] = color;
            }
            return colors;
        }

        public static int[] Reduce(ConstraintRecord[] records, ConstraintTopology topology, bool[] solved, int bodyCount, int[] colors, int passes)
        {
            int[] current = (int[])colors.Clone();
            for (int pass = 0; pass < passes; pass++)
            {
                int top = -1;
                for (int s = 0; s < bodyCount; s++)
                    top = Math.Max(top, current[s]);

                var next = new int[bodyCount];
                for (int s = 0; s < bodyCount; s++)
                    next[s] = -1;
                for (int c = top; c >= 0; c--)
                {
                    for (int s = 0; s < bodyCount; s++)
                    {
                        if (!solved[s] || current[s] != c)
                            continue;
                        var used = new System.Collections.Generic.HashSet<int>();
                        foreach (int o in Neighbors(records, topology, solved, (uint)s))
                            if (next[o] >= 0)
                                used.Add(next[o]);
                        int color = 0;
                        while (used.Contains(color))
                            color++;
                        next[s] = color;
                    }
                }
                current = next;
            }
            return current;
        }

        public static System.Collections.Generic.IEnumerable<int> Neighbors(ConstraintRecord[] records, ConstraintTopology topology, bool[] solved, uint slot)
        {
            int offset = (int)topology.Ranges[slot].range.x;
            int count = (int)topology.Ranges[slot].range.y;
            for (int e = 0; e < count; e++)
            {
                ConstraintRecord c = records[topology.List[offset + e]];
                uint other = c.ident.x == slot ? c.ident.y : c.ident.x;
                if (other != AvbdConst.Invalid && other != slot && solved[other])
                    yield return (int)other;
            }
        }
    }
}
