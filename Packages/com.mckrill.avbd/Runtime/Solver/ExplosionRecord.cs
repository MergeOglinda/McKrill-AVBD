using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    [StructLayout(LayoutKind.Sequential)]
    internal struct ExplosionRecord
    {
        public float4 centerRadius;

        public float impulse;

        public uint seed;

        public uint anchorSlot;

        public float padding;

        public float4 anchorLocal;
    }
}
