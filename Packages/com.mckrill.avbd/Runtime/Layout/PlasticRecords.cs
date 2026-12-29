using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal static class PlasticRecordStrides
    {
        public const int Plastic = 64;

        public const int Hot = 32;

        public const int Cold = 32;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct PlasticRecord
    {
        public float4 rest;

        public float4 limits;

        public float4 restStart;

        public float4 reserved;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct PlasticHotRecord
    {
        public float4 rest;

        public float4 limits;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct PlasticColdRecord
    {
        public float4 restStart;
        public float4 reserved;
    }

    internal static class PlasticRecordCodec
    {
        public static PlasticHotRecord Hot(in PlasticRecord p) => new PlasticHotRecord { rest = p.rest, limits = p.limits };

        public static PlasticColdRecord Cold(in PlasticRecord p) => new PlasticColdRecord { restStart = p.restStart, reserved = p.reserved };

        public static PlasticRecord Join(in PlasticHotRecord hot, in PlasticColdRecord cold)
        {
            return new PlasticRecord { rest = hot.rest, limits = hot.limits, restStart = cold.restStart, reserved = cold.reserved };
        }

        public static PlasticHotRecord NotPlastic => new PlasticHotRecord { rest = new float4(0f, 0f, 0f, 1f), limits = float4.zero };
    }
}
