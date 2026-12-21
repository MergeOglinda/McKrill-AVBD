using System.Collections.Generic;

namespace McKrill.Avbd.Reference
{
    /// <summary>
    /// CPU oracle of Shaders/Compute/AvbdIslands.compute (<see cref="AvbdIslands"/>): the label of every body slot is the smallest slot of its connected component in the graph whose edges are the
    /// intact joints between two dynamic bodies (live, not kinematic, with mass). Any change to the kernels must be made here too. The oracle is a union-find, not the hooking of the GPU: it
    /// only has to agree on the result of a pass that was done.
    /// </summary>
    internal static class CpuIslands
    {
        /// <summary>A body that holds an island together: live, not kinematic, with mass (asleep or not).</summary>
        public static bool IsDynamic(CpuBodyArrays bodies, int slot)
        {
            uint flags = bodies.Flags[slot];
            return (flags & (uint)(BodyFlags.Free | BodyFlags.Kinematic)) == 0u && bodies.Mass[slot].momentMass.w > 0f;
        }

        /// <summary>An edge of the graph: an intact joint between two dynamic bodies.</summary>
        public static bool IsEdge(CpuBodyArrays bodies, ConstraintRecord c)
        {
            if (ConstraintFlagLayout.KindOf(c.ident.z) != ConstraintKind.Joint || (ConstraintFlagLayout.FlagsOf(c.ident.z) & ConstraintFlags.Broken) != 0)
                return false;
            int capacity = bodies.Capacity;
            if (c.ident.x >= (uint)capacity || c.ident.y >= (uint)capacity)
                return false;
            return IsDynamic(bodies, (int)c.ident.x) && IsDynamic(bodies, (int)c.ident.y);
        }

        /// <summary>The label of every body slot below the capacity (a slot without an edge is its own label).</summary>
        public static uint[] Label(CpuBodyArrays bodies, IReadOnlyList<ConstraintRecord> records)
        {
            int capacity = bodies.Capacity;
            var parent = new int[capacity];
            for (int i = 0; i < capacity; i++)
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

            for (int i = 0; i < records.Count; i++)
            {
                if (!IsEdge(bodies, records[i]))
                    continue;
                int a = Find((int)records[i].ident.x);
                int b = Find((int)records[i].ident.y);
                if (a == b)
                    continue;
                parent[a > b ? a : b] = a > b ? b : a; // the smaller slot stays the root
            }

            var labels = new uint[capacity];
            for (int i = 0; i < capacity; i++)
                labels[i] = (uint)Find(i);
            return labels;
        }
    }
}
