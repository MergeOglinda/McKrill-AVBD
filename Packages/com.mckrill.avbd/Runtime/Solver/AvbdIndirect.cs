using System;

namespace McKrill.Avbd
{
    internal static class AvbdIndirect
    {
        public const int ArgsStride = 12;

        public const int RowGroups = 65535;

        public static (uint x, uint y) GroupsFor(long count)
        {
            long groups = (count + AvbdConst.GroupSize - 1) / AvbdConst.GroupSize;
            long rows = Math.Max(1L, (groups + RowGroups - 1) / RowGroups);
            return ((uint)Math.Min(groups, RowGroups), (uint)rows);
        }
    }
}
