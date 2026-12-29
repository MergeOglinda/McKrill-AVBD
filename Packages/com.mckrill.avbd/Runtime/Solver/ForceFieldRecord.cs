using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    [StructLayout(LayoutKind.Sequential)]
    internal struct ForceFieldRecord
    {
        public float4 value;

        public float4 axis;

        public float4 coefficients;

        public uint4 ident;
    }
}
