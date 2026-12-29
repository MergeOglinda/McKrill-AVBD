using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal static class ContactRecordStrides
    {
        public const int Pair = 32;

        public const int Point = 64;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct ContactPairRecord
    {
        public uint4 ident;

        public float4 normalFriction;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct ContactPointRecord
    {
        public float4 anchorA;

        public float4 anchorB;

        public float4 c0Penalty;

        public float4 penaltyLambda;
    }

    internal static class ContactCodec
    {
        public static float3 RA(in ContactPointRecord p) => p.anchorA.xyz;
        public static float3 RB(in ContactPointRecord p) => p.anchorB.xyz;
        public static int Key(in ContactPointRecord p) => math.asint(p.anchorA.w);
        public static float3 C0(in ContactPointRecord p) => new float3(p.anchorB.w, p.c0Penalty.x, p.c0Penalty.y);
        public static float3 Penalty(in ContactPointRecord p) => new float3(p.c0Penalty.z, p.c0Penalty.w, p.penaltyLambda.x);
        public static float3 Lambda(in ContactPointRecord p) => p.penaltyLambda.yzw;

        public static ContactPointRecord Make(float3 rA, float3 rB, int key, float3 c0, float3 penalty, float3 lambda)
        {
            return new ContactPointRecord
            {
                anchorA = new float4(rA, math.asfloat(key)),
                anchorB = new float4(rB, c0.x),
                c0Penalty = new float4(c0.y, c0.z, penalty.x, penalty.y),
                penaltyLambda = new float4(penalty.z, lambda),
            };
        }

        public static bool Stick(in ContactPairRecord pair, int k) => (pair.ident.w & (1u << k)) != 0u;

        public static uint StickBits(in ContactPairRecord pair) => pair.ident.w & StickMask;

        public static uint Mark(in ContactPairRecord pair) => pair.ident.w >> ContactLayout.StickBits;

        public static uint PackIdentW(uint stickBits, uint mark) => (mark << ContactLayout.StickBits) | (stickBits & StickMask);

        public const uint StickMask = (1u << ContactLayout.StickBits) - 1u;
        public const uint MarkMask = 0xFFFFFFu;

        public static ConstraintRecord ToRecord(in ContactPairRecord pair, in ContactPointRecord point, int k)
        {
            return new ConstraintRecord
            {
                ident = new uint4(pair.ident.x, pair.ident.y,
                    ConstraintFlagLayout.Pack(Stick(pair, k) ? ConstraintFlags.Stick : ConstraintFlags.None, ConstraintKind.Contact), (uint)Key(point)),
                anchorA = new float4(RA(point), pair.normalFriction.w),
                anchorB = new float4(RB(point), 0f),
                c0Lin = new float4(C0(point), 0f),
                c0Ang = new float4(pair.normalFriction.xyz, 0f),
                penaltyLin = new float4(Penalty(point), 0f),
                lambdaLin = new float4(Lambda(point), 0f),
            };
        }

        public static ContactPointRecord FromRecord(in ConstraintRecord r)
        {
            return Make(r.anchorA.xyz, r.anchorB.xyz, (int)r.ident.w, r.c0Lin.xyz, r.penaltyLin.xyz, r.lambdaLin.xyz);
        }
    }
}
