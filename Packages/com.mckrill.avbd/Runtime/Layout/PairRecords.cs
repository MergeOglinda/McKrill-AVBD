using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal enum PairKind : uint
    {
        DynamicDynamic = 0,

        DynamicStatic = 1,
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct PairRecord
    {
        public uint4 pair;

        public uint BodyA => pair.x;
        public uint BodyB => pair.y;
        public PairKind Kind => (PairKind)pair.z;
        public bool BodyAIsSphere => (pair.w & AvbdBroadphase.PairSphereA) != 0u;
        public bool BodyBIsSphere => (pair.w & AvbdBroadphase.PairSphereB) != 0u;
    }
}
