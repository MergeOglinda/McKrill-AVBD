#ifndef MCKRILL_AVBD_JOINT_DUAL_INCLUDED
#define MCKRILL_AVBD_JOINT_DUAL_INCLUDED

// The dual update of one joint (the reference solver's Joint.UpdateDual): multiplier of hard rows, penalty ramp (Eqs. 11 and 16), plastic yield of
// the angular and the linear row, and fracture. Shared by the Dual kernel (AvbdDual.compute, one thread per joint after a primal sweep) and by the
// primal kernel (AvbdPrimal.compute, with AVBD_FUSED_DUAL: the first body of a joint to be solved in a sweep updates the joint, with the poses of
// the end of the sweep before, and marks it).
//
// The including shader declares, before including this file:
//   RWStructuredBuffer<ConstraintRecord> _Constraints;
//   StructuredBuffer<float4>             _JointExtra;  by the joint's index: x = linear and y = angular fracture threshold, z = plastic slot (as bits)
//   RWStructuredBuffer<PlasticHotRecord> _PlasticHot;  (only with AVBD_PLASTIC_JOINTS) rest rotation and limits, by the joint's index
//   StructuredBuffer<PlasticColdRecord>  _PlasticCold; (only with AVBD_PLASTIC_JOINTS) restStart and the anchor origin, by plastic slot
// and includes AvbdConstraintRecords.hlsl, AvbdPlasticRecords.hlsl, AvbdSolverParams.hlsl and AvbdMath.hlsl.

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdJointValues.hlsl"

// What a dual update did to the record, for AvbdJointDualStore.
struct JointDualResult
{
    bool breaks;       // the joint broke (its flags, penalties and multipliers are in the record)
    bool yielded;      // the angular row yielded: C0 of the angular row and the rest rotation changed
    bool yieldedLin;   // the linear row yielded: the anchor on A and C0 of the linear row changed
};

// The load of what a dual update needs besides the record and the poses: the hot plastic record depends on the joint's index only, never on the record, so
// a caller issues it in the same breath as the record read, and it arrives while the poses (which do wait for the record, for the body indices) are read.
// Before, it was found through the record (ident.w), which made it a read that started after the record had arrived and that the update then waited for.
// The price is that it is read for a joint that does not use it (in a solver with a plastic array 32 B of the hot record, which the flags then ignore).
// The fracture thresholds are in _JointExtra, which only a joint with a FRACTURABLE flag reads (after the record, which has the flags).

// The hot plastic record of joint `index` (see AvbdPlasticRecords.hlsl): the limits for the dual update, and the rest rotation for it and for the stamp.
// Only a joint with a PLASTIC flag uses them. Without AVBD_PLASTIC_JOINTS there is no plastic array and nothing is read.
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

// Updates `c`, a joint that is not broken, from the constraint values `cLin` and `cAng` of the poses of its two bodies (AvbdJointValues; a world body A is the
// origin with the identity rotation). A yield also needs `anchorB`, the world point of the anchor on body B, the pose of body A (`posA`, `rotA`) and the rotation
// of body B. `rest` returns the rest rotation of the angular row (the identity unless the joint is plastic): what the primal stage needs next. Writes nothing.
// A yield changes the anchor on A, the rest rotation and C0 of the rows: the values of the joint are then not the ones passed in, and the caller that
// stamps next computes them again (the result says whether the joint yielded).
JointDualResult AvbdJointDualFromValues(uint index, inout ConstraintRecord c, uint flags, float3 cLin, float3 cAng, float3 anchorB, float3 posA, float4 rotA, float4 rotB, JointPlasticRead plasticRead, out float4 rest)
{
    bool hasA = c.head.x != AVBD_INVALID;

    float3 penaltyLin = AvbdPenaltyLin(c);
    float3 penaltyAng = AvbdPenaltyAng(c);
    float3 lambdaLin = AvbdLambdaLin(c);
    float3 lambdaAng = AvbdLambdaAng(c);
    // Thresholds of the multipliers, read only for a joint with a FRACTURABLE flag.
    float fractureLin = 0.0;
    float fractureAng = 0.0;
    if (flags & (AVBD_CONSTRAINT_FLAG_FRACTURABLE | AVBD_CONSTRAINT_FLAG_FRACTURABLE_LIN))
    {
        float2 thresholds = _JointExtra[index].xy;
        fractureLin = thresholds.x;
        fractureAng = thresholds.y;
    }

    rest = AvbdJointRestBefore(flags, plasticRead);
#if defined(AVBD_PLASTIC_JOINTS)
    // The limits and the rest rotation are the caller's (AvbdJointPlasticLoad, requested with the record). restStart and the anchor origin (reserved) are
    // read from the cold record in the branches that need them, which a joint takes only in the step it breaks or yields.
    float4 limits = plasticRead.limits; // x = angular yield, y = bend limit, z = linear yield, w = stretch limit
    bool isPlastic = (flags & AVBD_CONSTRAINT_FLAG_PLASTIC) != 0u;
    bool yielded = false;
    bool yieldedLin = false;
#endif

    // Linear constraint
    if (dot(penaltyLin, penaltyLin) > 0.0)
    {
        float3 C = cLin; // with the stabilization of a hard row
        float cap = AVBD_PENALTY_MAX; // a hard constraint is limited by the maximum penalty only

        if (flags & AVBD_CONSTRAINT_FLAG_HARD_LIN)
        {
            // Store the updated force as the multiplier.
            lambdaLin = penaltyLin * C + lambdaLin;
        }
        else
        {
            cap = min(AvbdStiffnessLin(c), AVBD_PENALTY_MAX);
        }

#if defined(AVBD_PLASTIC_JOINTS)
        // Yield of the linear row: a multiplier above the yield value is clamped to it, and the joint keeps the stretch it has now (the anchor on body A
        // moves below). A multiplier above the fracture threshold does not yield: the joint breaks.
        if (flags & AVBD_CONSTRAINT_FLAG_PLASTIC_LIN)
        {
            // Squared norms: no square root unless the row yields.
            float forceSq = dot(lambdaLin, lambdaLin);
            bool fractures = (flags & AVBD_CONSTRAINT_FLAG_FRACTURABLE_LIN) && forceSq > fractureLin * fractureLin;
            if (forceSq > limits.z * limits.z && !fractures)
            {
                lambdaLin *= limits.z * rsqrt(forceSq);
                yieldedLin = true;
            }
        }
        // A yielding row does not ramp its penalty: the joint is not getting stiffer while it gives way.
        if (!yieldedLin)
#endif
        // Ramp the penalty, clamped to the material stiffness (Eq. 16).
        penaltyLin = min(penaltyLin + abs(C) * AVBD_BETA_LIN, float3(cap, cap, cap));
    }

    // Angular constraint
    if (dot(penaltyAng, penaltyAng) > 0.0)
    {
        float3 C = cAng; // with the stabilization of a hard row
        float cap = AVBD_PENALTY_MAX;

        if (flags & AVBD_CONSTRAINT_FLAG_HARD_ANG)
        {
            lambdaAng = penaltyAng * C + lambdaAng;
        }
        else
        {
            cap = min(AvbdStiffnessAng(c), AVBD_PENALTY_MAX);
        }

#if defined(AVBD_PLASTIC_JOINTS)
        // Yield: a multiplier above the yield value is clamped to it, and the joint keeps the bend it has now (the rest rotation moves below).
        // A multiplier above the fracture threshold does not yield: the joint breaks.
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
        // A yielding row does not ramp its penalty: the joint is not getting stiffer while it gives way.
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
            bentOff = AvbdJointBend(_PlasticCold[asuint(_JointExtra[index].z)].restStart, rest) > limits.y;
    }
    if (yieldedLin)
    {
        // The anchor on body A moves to where the anchor on body B is now (in the body space of A; a joint to the world keeps a world point), so the
        // linear error is zero from here on and the multiplier alone holds the joint at the stretch it has.
        float3 moved = hasA ? AvbdQuatRotate(AvbdQuatConjugate(rotA), anchorB - posA) : anchorB;
        c.wordA.xyz = asuint(moved);
        if (flags & AVBD_CONSTRAINT_FLAG_STRETCH_BREAK)
            stretchedOff = length(moved - _PlasticCold[asuint(_JointExtra[index].z)].reserved.xyz) > limits.w;
        AvbdSetC0(c, float3(0.0, 0.0, 0.0), AvbdC0Ang(c)); // the stabilization reference of this step must not pull the stretch back
    }
#endif

    // Fracture tests of the two rows, and the bend and stretch limits of a plastic joint
    bool breaks = bentOff || stretchedOff
        || ((flags & AVBD_CONSTRAINT_FLAG_FRACTURABLE) && dot(lambdaAng, lambdaAng) > fractureAng * fractureAng)
        || ((flags & AVBD_CONSTRAINT_FLAG_FRACTURABLE_LIN) && dot(lambdaLin, lambdaLin) > fractureLin * fractureLin);
    if (breaks)
    {
        penaltyLin = float3(0.0, 0.0, 0.0);
        penaltyAng = float3(0.0, 0.0, 0.0);
        lambdaLin = float3(0.0, 0.0, 0.0);
        lambdaAng = float3(0.0, 0.0, 0.0);
        c.head.z |= AVBD_CONSTRAINT_FLAG_BROKEN;
    }

#if defined(AVBD_PLASTIC_JOINTS)
    if (yielded)
    {
        // The joint now holds the bend it has: the stored C0 (the stabilization reference of this step) must not pull it back.
        AvbdSetC0(c, AvbdC0Lin(c), float3(0.0, 0.0, 0.0));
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

// Updates `c`, a joint that is not broken, for the poses of its two bodies (a world body A is the origin with the identity rotation): the values of the rows
// from the poses (AvbdJointValues), then the update (AvbdJointDualFromValues). For the callers that do not stamp right after (AvbdDual.compute).
JointDualResult AvbdJointDual(uint index, inout ConstraintRecord c, uint flags, float3 posA, float4 rotA, float3 posB, float4 rotB, JointPlasticRead plasticRead, out float4 rest)
{
    bool hasA = c.head.x != AVBD_INVALID;
    float3 anchorA = hasA ? AvbdQuatRotate(rotA, AvbdAnchorA(c)) + posA : AvbdAnchorA(c);
    float3 anchorB = AvbdQuatRotate(rotB, AvbdAnchorB(c)) + posB;

    float3 cLin, cAng;
    AvbdJointValues(c, flags, anchorA, anchorB, rotA, rotB, AvbdJointRestBefore(flags, plasticRead), cLin, cAng);
    return AvbdJointDualFromValues(index, c, flags, cLin, cAng, anchorB, posA, rotA, rotB, plasticRead, rest);
}

// Write back only what the update can have changed. The three state words (the penalties and multipliers, the last 48 B of the record) change in every
// call; the others only in the call in which a joint breaks (the info word), or yields (C0, and with a yield of the stretch the anchor on A). The mark of the
// fused dual update is in the info word: the caller that sets it does so after this store.
void AvbdJointDualStore(uint index, ConstraintRecord c, JointDualResult result, float4 rest)
{
    _Constraints[index].state0 = c.state0;
    _Constraints[index].state1 = c.state1;
    _Constraints[index].state2 = c.state2;
    if (result.breaks)
        _Constraints[index].head.z = c.head.z;
#if defined(AVBD_PLASTIC_JOINTS)
    if (result.yielded || result.yieldedLin)
    {
        _Constraints[index].head.w = c.head.w;
        _Constraints[index].wordA = c.wordA;
        _Constraints[index].wordB.w = c.wordB.w;
    }
    if (result.yielded)
        _PlasticHot[index].rest = rest;
#endif
}

#endif // MCKRILL_AVBD_JOINT_DUAL_INCLUDED
