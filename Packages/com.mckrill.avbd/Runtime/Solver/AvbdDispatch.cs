using System;
using UnityEngine;

namespace McKrill.Avbd
{
    internal static class AvbdDispatch
    {
        const int MaxGroupsPerDispatch = 65535;

        static readonly int BaseId = Shader.PropertyToID("_Base");
        static readonly int CountId = Shader.PropertyToID("_Count");

        public static void Linear(Cs shader, int kernel, int count)
        {
            if (count <= 0)
                return;

            shader.SetInt(CountId, count);
            int groups = (count + AvbdConst.GroupSize - 1) / AvbdConst.GroupSize;
            for (int firstGroup = 0; firstGroup < groups; firstGroup += MaxGroupsPerDispatch)
            {
                shader.SetInt(BaseId, firstGroup * AvbdConst.GroupSize);
                shader.Dispatch(kernel, Math.Min(MaxGroupsPerDispatch, groups - firstGroup), 1, 1);
            }
        }

        public static void Range(Cs shader, int kernel, int first, int count)
        {
            if (count <= 0)
                return;

            shader.SetInt(CountId, first + count);
            int groups = (count + AvbdConst.GroupSize - 1) / AvbdConst.GroupSize;
            for (int firstGroup = 0; firstGroup < groups; firstGroup += MaxGroupsPerDispatch)
            {
                shader.SetInt(BaseId, first + firstGroup * AvbdConst.GroupSize);
                shader.Dispatch(kernel, Math.Min(MaxGroupsPerDispatch, groups - firstGroup), 1, 1);
            }
        }
    }
}
