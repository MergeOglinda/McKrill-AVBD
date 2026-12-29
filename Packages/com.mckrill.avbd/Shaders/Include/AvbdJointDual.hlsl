#ifndef MCKRILL_AVBD_JOINT_DUAL_INCLUDED
#define MCKRILL_AVBD_JOINT_DUAL_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdJointValues.hlsl"

struct JointDualResult
{
    bool breaks;
    bool yielded;
    bool yieldedLin;
};

JointPlasticRead AvbdJointPlasticLoad(uint index)
{
    JointPlasticRead r;
    r.limits = float4(0.0, 0.0, 0.0, 0.0);
    r.rest = float4(0.0, 0.0, 0.0, 1.0);
#if defined(AVBD_PLASTIC_JOINTS)
    PlasticHotRecord h = _PlasticHot[index];
    r.limits = h.limits;
    r.rest = h.rest;
#endif
    return r;
}

JointDualResult AvbdJointDualFromValues(inout ConstraintRecord c, uint flags, float3 cLin, float3 cAng, float3 anchorB, float3 posA, float4 rotA, float4 rotB, JointPlasticRead plasticRead, out float4 rest)
{
    bool hasA = c.ident.x != AVBD_INVALID;

    float3 penaltyLin = AvbdPenaltyLin(c);
    float3 penaltyAng = AvbdPenaltyAng(c);
    float3 lambdaLin = AvbdLambdaLin(c);
    float3 lambdaAng = AvbdLambdaAng(c);
    float fractureLin = c.anchorA.w;
    float fractureAng = c.anchorB.w;

    rest = AvbdJointRestBefore(flags, plasticRead);
#if defined(AVBD_PLASTIC_JOINTS)
    float4 limits = plasticRead.limits;
    bool isPlastic = (flags & AVBD_CONSTRAINT_FLAG_PLASTIC) != 0u;
    bool yielded = false;
    bool yieldedLin = false;
#endif

    if (dot(penaltyLin, penaltyLin) > 0.0)
    {
        float3 C = cLin;
        float cap = AVBD_PENALTY_MAX;

        if (flags & AVBD_CONSTRAINT_FLAG_HARD_LIN)
        {
            lambdaLin = penaltyLin * C + lambdaLin;
        }
        else
        {
            cap = min(c.anchorA.w, AVBD_PENALTY_MAX);
        }

#if defined(AVBD_PLASTIC_JOINTS)
        if (flags & AVBD_CONSTRAINT_FLAG_PLASTIC_LIN)
        {
            float forceSq = dot(lambdaLin, lambdaLin);
            bool fractures = (flags & AVBD_CONSTRAINT_FLAG_FRACTURABLE_LIN) && forceSq > fractureLin * fractureLin;
            if (forceSq > limits.z * limits.z && !fractures)
            {
                lambdaLin *= limits.z * rsqrt(forceSq);
                yieldedLin = true;
            }
        }
        if (!yieldedLin)
#endif
        penaltyLin = min(penaltyLin + abs(C) * AVBD_BETA_LIN, float3(cap, cap, cap));
    }

    if (dot(penaltyAng, penaltyAng) > 0.0)
    {
        float3 C = cAng;
        float cap = AVBD_PENALTY_MAX;

        if (flags & AVBD_CONSTRAINT_FLAG_HARD_ANG)
        {
            lambdaAng = penaltyAng * C + lambdaAng;
        }
        else
        {
            cap = min(c.anchorB.w, AVBD_PENALTY_MAX);
        }

#if defined(AVBD_PLASTIC_JOINTS)
        if (isPlastic)
        {
            float forceSq = dot(lambdaAng, lambdaAng);
            bool fractures = (flags & AVBD_CONSTRAINT_FLAG_FRACTURABLE) && forceSq > fractureAng * fractureAng;
            if (forceSq > limits.x * limits.x && !fractures)
            {
                lambdaAng *= limits.x * rsqrt(forceSq);
                yielded = true;
            }
        }
        if (!yielded)
#endif
        penaltyAng = min(penaltyAng + abs(C) * AVBD_BETA_ANG, float3(cap, cap, cap));
    }

    bool bentOff = false;
    bool stretchedOff = false;
#if defined(AVBD_PLASTIC_JOINTS)
    if (yielded)
    {
        rest = AvbdJointRestFromPose(rotA, rotB);
        if (flags & AVBD_CONSTRAINT_FLAG_BEND_BREAK)
            bentOff = AvbdJointBend(_PlasticCold[c.ident.w].restStart, rest) > limits.y;
    }
    if (yieldedLin)
    {
        float3 moved = hasA ? AvbdQuatRotate(AvbdQuatConjugate(rotA), anchorB - posA) : anchorB;
        c.anchorA = float4(moved, c.anchorA.w);
        if (flags & AVBD_CONSTRAINT_FLAG_STRETCH_BREAK)
            stretchedOff = length(moved - _PlasticCold[c.ident.w].reserved.xyz) > limits.w;
        c.c0Lin = float4(0.0, 0.0, 0.0, c.c0Lin.w);
    }
#endif

    bool breaks = bentOff || stretchedOff
        || ((flags & AVBD_CONSTRAINT_FLAG_FRACTURABLE) && dot(lambdaAng, lambdaAng) > fractureAng * fractureAng)
        || ((flags & AVBD_CONSTRAINT_FLAG_FRACTURABLE_LIN) && dot(lambdaLin, lambdaLin) > fractureLin * fractureLin);
    if (breaks)
    {
        penaltyLin = float3(0.0, 0.0, 0.0);
        penaltyAng = float3(0.0, 0.0, 0.0);
        lambdaLin = float3(0.0, 0.0, 0.0);
        lambdaAng = float3(0.0, 0.0, 0.0);
        c.ident.z |= AVBD_CONSTRAINT_FLAG_BROKEN;
    }

#if defined(AVBD_PLASTIC_JOINTS)
    if (yielded)
    {
        c.c0Ang.xyz = float3(0.0, 0.0, 0.0);
    }
#endif

    AvbdSetConstraintState(c, penaltyLin, penaltyAng, lambdaLin, lambdaAng);

    JointDualResult result;
    result.breaks = breaks;
#if defined(AVBD_PLASTIC_JOINTS)
    result.yielded = yielded;
    result.yieldedLin = yieldedLin;
#else
    result.yielded = false;
    result.yieldedLin = false;
#endif
    return result;
}

JointDualResult AvbdJointDual(inout ConstraintRecord c, uint flags, float3 posA, float4 rotA, float3 posB, float4 rotB, JointPlasticRead plasticRead, out float4 rest)
{
    bool hasA = c.ident.x != AVBD_INVALID;
    float3 anchorA = hasA ? AvbdQuatRotate(rotA, c.anchorA.xyz) + posA : c.anchorA.xyz;
    float3 anchorB = AvbdQuatRotate(rotB, c.anchorB.xyz) + posB;

    float3 cLin, cAng;
    AvbdJointValues(c, flags, anchorA, anchorB, rotA, rotB, AvbdJointRestBefore(flags, plasticRead), cLin, cAng);
    return AvbdJointDualFromValues(c, flags, cLin, cAng, anchorB, posA, rotA, rotB, plasticRead, rest);
}

void AvbdJointDualStore(uint index, ConstraintRecord c, JointDualResult result, float4 rest)
{
    _Constraints[index].state0 = c.state0;
    _Constraints[index].state1 = c.state1;
    _Constraints[index].state2 = c.state2;
    if (result.breaks)
        _Constraints[index].ident.z = c.ident.z;
#if defined(AVBD_PLASTIC_JOINTS)
    if (result.yielded)
    {
        _Constraints[index].c0Ang = c.c0Ang;
        _PlasticHot[index].rest = rest;
    }
    if (result.yieldedLin)
    {
        _Constraints[index].anchorA = c.anchorA;
        _Constraints[index].c0Lin = c.c0Lin;
    }
#endif
}

#endif
