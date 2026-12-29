#ifndef MCKRILL_AVBD_CONTACT_RECORDS_INCLUDED
#define MCKRILL_AVBD_CONTACT_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

#define AVBD_CONTACT_STICK_MASK 0xFFu
#define AVBD_CONTACT_MARK_SHIFT 8u
#define AVBD_CONTACT_MARK_MASK  0xFFFFFFu

struct ContactPairRecord
{
    uint4  ident;
    float4 normalFriction;
};

struct ContactPointRecord
{
    float4 anchorA;
    float4 anchorB;
    float4 c0Penalty;
    float4 penaltyLambda;
};

float3 ContactPointC0(ContactPointRecord p)
{
    return float3(p.anchorB.w, p.c0Penalty.x, p.c0Penalty.y);
}

float3 ContactPointPenalty(ContactPointRecord p)
{
    return float3(p.c0Penalty.z, p.c0Penalty.w, p.penaltyLambda.x);
}

float3 ContactPointLambda(ContactPointRecord p)
{
    return p.penaltyLambda.yzw;
}

int ContactPointKey(ContactPointRecord p)
{
    return asint(p.anchorA.w);
}

ContactPointRecord MakeContactPoint(float3 rA, float3 rB, int key, float3 c0, float3 penalty, float3 lambda)
{
    ContactPointRecord p;
    p.anchorA = float4(rA, asfloat(key));
    p.anchorB = float4(rB, c0.x);
    p.c0Penalty = float4(c0.y, c0.z, penalty.x, penalty.y);
    p.penaltyLambda = float4(penalty.z, lambda);
    return p;
}

ContactPairRecord FreeContactPair()
{
    ContactPairRecord pair;
    pair.ident = uint4(AVBD_INVALID, AVBD_INVALID, 0u, 0u);
    pair.normalFriction = float4(0.0, 0.0, 0.0, 0.0);
    return pair;
}

#endif
