#ifndef MCKRILL_AVBD_JOINT_VALUES_INCLUDED
#define MCKRILL_AVBD_JOINT_VALUES_INCLUDED

// What the dual update (AvbdJointDual.hlsl) and the stamp of a joint (AvbdPrimal.compute) both start from: the rest rotation of the angular row and the
// constraint values of the two rows. In a file of its own because the primal kernel needs them in every variant, and the dual update only in the one with
// AVBD_FUSED_DUAL (it declares the record array as writable).
//
// The including shader includes AvbdConstraintRecords.hlsl, AvbdPlasticRecords.hlsl, AvbdSolverParams.hlsl and AvbdMath.hlsl first.

// The rest rotation of the angular row before the update: the one in the hot plastic record for a plastic joint, the identity for the others.
float4 AvbdJointRestBefore(uint flags, JointPlasticRead plasticRead)
{
    float4 rest = float4(0.0, 0.0, 0.0, 1.0);
#if defined(AVBD_PLASTIC_JOINTS)
    if (flags & AVBD_CONSTRAINT_FLAG_PLASTIC)
        rest = plasticRead.rest;
#endif
    return rest;
}

// The constraint values of the two rows as the update and the stamp of the primal stage both need them, with the stabilization of a hard row applied
// (C0 times alpha taken off): `cLin` is anchorA - anchorB (the world points of the two anchors; a world joint's anchor on A is the point itself) and `cAng`
// the angular error with the rest rotation `rest`, times the torque arm. A row whose penalty is zero has no update and no stamp: its value is not needed.
// The caller that stamps right after the update (AvbdPrimal.compute) computes them once for both and passes them in.
void AvbdJointValues(ConstraintRecord c, uint flags, float3 anchorA, float3 anchorB, float4 rotA, float4 rotB, float4 rest, out float3 cLin, out float3 cAng)
{
    float alpha = AVBD_ALPHA;
    cLin = float3(0.0, 0.0, 0.0);
    cAng = float3(0.0, 0.0, 0.0);
    if (dot(AvbdPenaltyLin(c), AvbdPenaltyLin(c)) > 0.0)
    {
        cLin = anchorA - anchorB;
        if (flags & AVBD_CONSTRAINT_FLAG_HARD_LIN)
            cLin -= AvbdC0Lin(c) * alpha;
    }
    if (dot(AvbdPenaltyAng(c), AvbdPenaltyAng(c)) > 0.0)
    {
        cAng = AvbdJointAngularError(rotA, rotB, rest) * AvbdTorqueArm(c); // times the torque arm; rotA is the identity for a world joint
        if (flags & AVBD_CONSTRAINT_FLAG_HARD_ANG)
            cAng -= AvbdC0Ang(c) * alpha;
    }
}

#endif // MCKRILL_AVBD_JOINT_VALUES_INCLUDED
