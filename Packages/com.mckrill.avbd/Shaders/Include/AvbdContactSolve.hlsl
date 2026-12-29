#ifndef MCKRILL_AVBD_CONTACT_SOLVE_INCLUDED
#define MCKRILL_AVBD_CONTACT_SOLVE_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContacts.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdQuaternion.hlsl"

float3x3 AvbdContactBasis(float3 normal)
{
    float3 t1 = AvbdContactTangent1(normal);
    float3 t2 = cross(normal, t1);
    return float3x3(normal, t1, t2);
}

struct AvbdContactForce
{
    float3 C;
    float3 F;
    float bounds;
    float frictionScale;
};

AvbdContactForce AvbdContactForceFromC(float3 C, float3 penalty, float3 lambda, float friction)
{
    AvbdContactForce e;
    e.C = C;

    float3 F = penalty * C + lambda;

    F.x = min(F.x, 0.0);

    e.bounds = abs(F.x) * friction;
    e.frictionScale = sqrt(F.y * F.y + F.z * F.z);
    if (e.frictionScale > e.bounds && e.frictionScale > 0.0)
    {
        F.y *= e.bounds / e.frictionScale;
        F.z *= e.bounds / e.frictionScale;
    }
    e.F = F;
    return e;
}

float3 AvbdContactValue(float3 b0, float3 b1, float3 b2, float3 dLin, float3 dqAAng, float3 dqBAng, float3 rAWorld, float3 rBWorld, float3 c0, float alpha)
{
    float3 w = dLin + cross(dqAAng, rAWorld) - cross(dqBAng, rBWorld);
    return c0 * (1.0 - alpha) + float3(dot(b0, w), dot(b1, w), dot(b2, w));
}

struct AvbdContactEval
{
    float3x3 jALin;
    float3x3 jBLin;
    float3x3 jAAng;
    float3x3 jBAng;
    float3 C;
    float3 F;
    float bounds;
    float frictionScale;
};

AvbdContactEval AvbdEvaluateContactInBasis(
    float3x3 basis, float3 c0, float3 penalty, float3 lambda, float friction,
    float3 rA, float3 rB, float4 rotA, float4 rotB,
    float3 dqALin, float3 dqAAng, float3 dqBLin, float3 dqBAng, float alpha)
{
    AvbdContactEval e;

    float3 rAWorld = AvbdQuatRotate(rotA, rA);
    float3 rBWorld = AvbdQuatRotate(rotB, rB);

    e.jALin = basis;
    e.jBLin = -basis;
    e.jAAng = float3x3(cross(rAWorld, e.jALin[0]), cross(rAWorld, e.jALin[1]), cross(rAWorld, e.jALin[2]));
    e.jBAng = float3x3(cross(rBWorld, e.jBLin[0]), cross(rBWorld, e.jBLin[1]), cross(rBWorld, e.jBLin[2]));

    e.C = c0 * (1.0 - alpha)
        + mul(e.jALin, dqALin) + mul(e.jBLin, dqBLin)
        + mul(e.jAAng, dqAAng) + mul(e.jBAng, dqBAng);

    AvbdContactForce f = AvbdContactForceFromC(e.C, penalty, lambda, friction);
    e.F = f.F;
    e.bounds = f.bounds;
    e.frictionScale = f.frictionScale;
    return e;
}

AvbdContactEval AvbdEvaluateContact(
    float3 normal, float3 c0, float3 penalty, float3 lambda, float friction,
    float3 rA, float3 rB, float4 rotA, float4 rotB,
    float3 dqALin, float3 dqAAng, float3 dqBLin, float3 dqBAng, float alpha)
{
    return AvbdEvaluateContactInBasis(AvbdContactBasis(normal), c0, penalty, lambda, friction, rA, rB, rotA, rotB,
        dqALin, dqAAng, dqBLin, dqBAng, alpha);
}

struct AvbdContactStamp
{
    float3x3 lhsLin;
    float3x3 lhsAng;
    float3x3 lhsCross;
    float3 rhsLin;
    float3 rhsAng;
};

AvbdContactStamp AvbdStampContact(AvbdContactEval e, float3 penalty, bool isA)
{
    float3x3 K = float3x3(penalty.x, 0.0, 0.0, 0.0, penalty.y, 0.0, 0.0, 0.0, penalty.z);

    float3x3 jLin;
    float3x3 jAng;
    if (isA)
    {
        jLin = e.jALin;
        jAng = e.jAAng;
    }
    else
    {
        jLin = e.jBLin;
        jAng = e.jBAng;
    }

    float3x3 jLinT = transpose(jLin);
    float3x3 jAngT = transpose(jAng);
    float3x3 jAngTk = mul(jAngT, K);

    AvbdContactStamp s;
    s.lhsLin = mul(mul(jLinT, K), jLin);
    s.lhsAng = mul(jAngTk, jAng);
    s.lhsCross = mul(jAngTk, jLin);
    s.rhsLin = mul(jLinT, e.F);
    s.rhsAng = mul(jAngT, e.F);
    return s;
}

struct AvbdContactDualResult
{
    float3 lambda;
    float3 penalty;
    bool stick;
};

AvbdContactDualResult AvbdContactDualOfForce(AvbdContactForce e, float3 penalty, bool stick, float betaLin, float penaltyMax)
{
    AvbdContactDualResult r;
    r.lambda = e.F;
    r.penalty = penalty;
    r.stick = stick;

    if (e.F.x < 0.0)
        r.penalty.x = min(penalty.x + betaLin * abs(e.C.x), penaltyMax);
    if (e.frictionScale <= e.bounds)
    {
        r.penalty.y = min(penalty.y + betaLin * abs(e.C.y), penaltyMax);
        r.penalty.z = min(penalty.z + betaLin * abs(e.C.z), penaltyMax);
        r.stick = sqrt(e.C.y * e.C.y + e.C.z * e.C.z) < AVBD_STICK_THRESHOLD;
    }
    return r;
}

AvbdContactDualResult AvbdContactDual(AvbdContactEval e, float3 penalty, bool stick, float betaLin, float penaltyMax)
{
    AvbdContactForce f;
    f.C = e.C;
    f.F = e.F;
    f.bounds = e.bounds;
    f.frictionScale = e.frictionScale;
    return AvbdContactDualOfForce(f, penalty, stick, betaLin, penaltyMax);
}

#endif
