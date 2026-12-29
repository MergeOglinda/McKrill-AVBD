using System;
using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal enum ConstraintKind : uint
    {
        Joint = 0,

        Spring = 1,

        Contact = 2,
    }

    [Flags]
    internal enum ConstraintFlags : uint
    {
        None = 0,

        HardLinear = 1u << 0,

        HardAngular = 1u << 1,

        Fracturable = 1u << 2,

        Broken = 1u << 3,

        Stick = 1u << 4,

        Plastic = 1u << 5,

        BendBreak = 1u << 6,

        FracturableLinear = 1u << 7,

        PlasticLinear = 1u << 8,

        StretchBreak = 1u << 9,
    }

    internal static class ConstraintFlagLayout
    {
        public const int KindShift = 24;
        public const uint FlagsMask = 0x00FFFFFFu;

        public static uint Pack(ConstraintFlags flags, ConstraintKind kind)
        {
            return ((uint)kind << KindShift) | ((uint)flags & FlagsMask);
        }

        public static ConstraintFlags FlagsOf(uint packed) => (ConstraintFlags)(packed & FlagsMask);

        public static ConstraintKind KindOf(uint packed) => (ConstraintKind)(packed >> KindShift);
    }

    internal static class ConstraintRecordStrides
    {
        public const int Constraint = 128;

        public const int Logical = 160;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuConstraintRecord
    {
        public uint4 ident;

        public float4 anchorA;

        public float4 anchorB;

        public float4 c0Lin;

        public float4 c0Ang;

        public float4 state0;

        public float4 state1;

        public float4 state2;
    }

    internal static class ConstraintRecordCodec
    {
        public static GpuConstraintRecord Pack(in ConstraintRecord r)
        {
            ConstraintFlags flags = ConstraintFlagLayout.FlagsOf(r.ident.z);
            float4 anchorA = r.anchorA;
            float4 anchorB = r.anchorB;
            if ((flags & ConstraintFlags.FracturableLinear) != 0)
            {
                if ((flags & ConstraintFlags.HardLinear) == 0)
                    throw new InvalidOperationException("A joint with a linear fracture value needs a hard linear row: its threshold is stored where the stiffness of a soft row would be.");
                anchorA.w = r.reserved.x;
            }
            if ((flags & ConstraintFlags.Fracturable) != 0 && (flags & ConstraintFlags.HardAngular) != 0)
                anchorB.w = r.c0Ang.w;

            return new GpuConstraintRecord
            {
                ident = r.ident,
                anchorA = anchorA,
                anchorB = anchorB,
                c0Lin = r.c0Lin,
                c0Ang = new float4(r.c0Ang.x, r.c0Ang.y, r.c0Ang.z, r.reserved.w),
                state0 = new float4(r.penaltyLin.x, r.penaltyLin.y, r.penaltyLin.z, r.penaltyAng.x),
                state1 = new float4(r.penaltyAng.y, r.penaltyAng.z, r.lambdaLin.x, r.lambdaLin.y),
                state2 = new float4(r.lambdaLin.z, r.lambdaAng.x, r.lambdaAng.y, r.lambdaAng.z),
            };
        }

        public static ConstraintRecord Unpack(in GpuConstraintRecord g)
        {
            ConstraintFlags flags = ConstraintFlagLayout.FlagsOf(g.ident.z);
            float4 anchorA = g.anchorA;
            float4 anchorB = g.anchorB;
            float fractureLinear = 0f;
            float fractureAngular = 0f;
            if ((flags & ConstraintFlags.FracturableLinear) != 0)
            {
                fractureLinear = anchorA.w;
                anchorA.w = 0f;
            }
            if ((flags & ConstraintFlags.Fracturable) != 0 && (flags & ConstraintFlags.HardAngular) != 0)
            {
                fractureAngular = anchorB.w;
                anchorB.w = 0f;
            }

            return new ConstraintRecord
            {
                ident = g.ident,
                anchorA = anchorA,
                anchorB = anchorB,
                c0Lin = g.c0Lin,
                c0Ang = new float4(g.c0Ang.x, g.c0Ang.y, g.c0Ang.z, fractureAngular),
                penaltyLin = new float4(g.state0.x, g.state0.y, g.state0.z, 0f),
                penaltyAng = new float4(g.state0.w, g.state1.x, g.state1.y, 0f),
                lambdaLin = new float4(g.state1.z, g.state1.w, g.state2.x, 0f),
                lambdaAng = new float4(g.state2.y, g.state2.z, g.state2.w, 0f),
                reserved = new float4(fractureLinear, 0f, 0f, g.c0Ang.w),
            };
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct ConstraintRecord
    {
        public uint4 ident;

        public float4 anchorA;

        public float4 anchorB;

        public float4 c0Lin;

        public float4 c0Ang;

        public float4 penaltyLin;

        public float4 penaltyAng;

        public float4 lambdaLin;

        public float4 lambdaAng;

        public float4 reserved;
    }
}

namespace McKrill.Avbd
{
    internal static class ContactLayout
    {
        public const int MaxContactsPerPair = 8;

        public const int StickBits = 8;

        public const float CollisionMargin = 0.01f;

        public const float StickThreshold = 0.00001f;

        public const int SphereFeature = 3 << 24;

        public const int PoolFreeTopWord = 0;

        public const int PoolOverflowWord = 1;

        public const int PoolHighWaterWord = 2;

        public const int PoolGroundFreeTopWord = 3;

        public const int PoolGroundHighWaterWord = 4;

        public const int PoolControlWords = 5;

        public const int PoolArgsRetire = 0;
        public const int PoolArgsAllocateDynamic = 1;
        public const int PoolArgsAllocateStatic = 2;
        public const int PoolArgsNarrowphase = 3;
        public const int PoolArgsDual = 4;
        public const int PoolArgsGround = 5;
        public const int PoolArgsCount = 6;

        public static long PairCount(int bodyCount) => (long)bodyCount * (bodyCount - 1) / 2;

        public static long PairIndex(int slotA, int slotB)
        {
            long hi = slotA > slotB ? slotA : slotB;
            long lo = slotA > slotB ? slotB : slotA;
            return hi * (hi - 1) / 2 + lo;
        }

        public static void BodiesOfPair(long pair, out int a, out int b)
        {
            long hi = (long)((1.0 + System.Math.Sqrt(1.0 + 8.0 * pair)) * 0.5);
            while (hi * (hi - 1) / 2 > pair)
                hi--;
            while ((hi + 1) * hi / 2 <= pair)
                hi++;
            a = (int)hi;
            b = (int)(pair - hi * (hi - 1) / 2);
        }
    }
}
