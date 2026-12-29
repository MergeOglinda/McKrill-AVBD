#ifndef MCKRILL_AVBD_JOINT_VALUES_INCLUDED
#define MCKRILL_AVBD_JOINT_VALUES_INCLUDED

float4 AvbdJointRestBefore(uint flags, JointPlasticRead plasticRead)
{
    float4 rest = float4(0.0, 0.0, 0.0, 1.0);
#if defined(AVBD_PLASTIC_JOINTS)
    if (flags & AVBD_CONSTRAINT_FLAG_PLASTIC)
        rest = plasticRead.rest;
#endif
    return rest;
}

void AvbdJointValues(ConstraintRecord c, uint flags, float3 anchorA, float3 anchorB, float4 rotA, float4 rotB, float4 rest, out float3 cLin, out float3 cAng)
{
    float alpha = AVBD_ALPHA;
    cLin = float3(0.0, 0.0, 0.0);
    cAng = float3(0.0, 0.0, 0.0);
    if (dot(AvbdPenaltyLin(c), AvbdPenaltyLin(c)) > 0.0)
    {
        cLin = anchorA - anchorB;
        if (flags & AVBD_CONSTRAINT_FLAG_HARD_LIN)
            cLin -= c.c0Lin.xyz * alpha;
    }
    if (dot(AvbdPenaltyAng(c), AvbdPenaltyAng(c)) > 0.0)
    {
        cAng = AvbdJointAngularError(rotA, rotB, rest) * c.c0Lin.w;
        if (flags & AVBD_CONSTRAINT_FLAG_HARD_ANG)
            cAng -= c.c0Ang.xyz * alpha;
    }
}

#endif
