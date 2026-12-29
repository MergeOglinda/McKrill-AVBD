using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal static class ConstraintRecordFactory
    {
        public static ConstraintRecord Joint(
            uint slotA, uint slotB, float3 rA, float3 rB,
            float stiffnessLin, float stiffnessAng, float fracture, float torqueArm, float fractureLinear = float.PositiveInfinity)
        {
            ConstraintFlags flags = ConstraintFlags.None;

            float storedLin = stiffnessLin;
            if (float.IsPositiveInfinity(stiffnessLin))
            {
                flags |= ConstraintFlags.HardLinear;
                storedLin = 0f;
            }

            float storedAng = stiffnessAng;
            if (float.IsPositiveInfinity(stiffnessAng))
            {
                flags |= ConstraintFlags.HardAngular;
                storedAng = 0f;
            }

            float storedFracture = 0f;
            if (!float.IsPositiveInfinity(fracture))
            {
                flags |= ConstraintFlags.Fracturable;
                storedFracture = fracture;
            }

            float storedFractureLinear = 0f;
            if (!float.IsPositiveInfinity(fractureLinear))
            {
                if (!float.IsPositiveInfinity(stiffnessLin))
                    throw new System.ArgumentException("A linear fracture value needs a hard linear row: the multiplier of a soft row is always zero.", nameof(fractureLinear));
                flags |= ConstraintFlags.FracturableLinear;
                storedFractureLinear = fractureLinear;
            }

            return new ConstraintRecord
            {
                ident = new uint4(slotA, slotB, ConstraintFlagLayout.Pack(flags, ConstraintKind.Joint), 0u),
                anchorA = new float4(rA, storedLin),
                anchorB = new float4(rB, storedAng),
                c0Lin = new float4(0f, 0f, 0f, torqueArm),
                c0Ang = new float4(0f, 0f, 0f, storedFracture),
                reserved = new float4(storedFractureLinear, 0f, 0f, 0f),
            };
        }

        public static PlasticRecord MakePlastic(ref ConstraintRecord joint, uint plasticSlot, float yield, float bendLimit,
            float yieldLinear = float.PositiveInfinity, float stretchLimit = float.PositiveInfinity)
        {
            uint flags = 0u;
            float storedYield = 0f, storedBend = 0f, storedYieldLinear = 0f, storedStretch = 0f;
            if (!float.IsPositiveInfinity(yield))
            {
                flags |= (uint)ConstraintFlags.Plastic;
                storedYield = yield;
            }
            if (!float.IsPositiveInfinity(bendLimit))
            {
                flags |= (uint)ConstraintFlags.BendBreak;
                storedBend = bendLimit;
            }
            if (!float.IsPositiveInfinity(yieldLinear))
            {
                flags |= (uint)ConstraintFlags.PlasticLinear;
                storedYieldLinear = yieldLinear;
            }
            if (!float.IsPositiveInfinity(stretchLimit))
            {
                flags |= (uint)ConstraintFlags.StretchBreak;
                storedStretch = stretchLimit;
            }
            joint.ident.z |= flags;
            joint.ident.w = plasticSlot;
            return new PlasticRecord
            {
                rest = new float4(0f, 0f, 0f, 1f),
                limits = new float4(storedYield, storedBend, storedYieldLinear, storedStretch),
                restStart = new float4(0f, 0f, 0f, 1f),
                reserved = new float4(joint.anchorA.xyz, 0f),
            };
        }

        public static ConstraintRecord Spring(uint slotA, uint slotB, float3 rA, float3 rB, float stiffness, float rest)
        {
            return new ConstraintRecord
            {
                ident = new uint4(slotA, slotB, ConstraintFlagLayout.Pack(ConstraintFlags.None, ConstraintKind.Spring), 0u),
                anchorA = new float4(rA, stiffness),
                anchorB = new float4(rB, rest),
            };
        }
    }
}
