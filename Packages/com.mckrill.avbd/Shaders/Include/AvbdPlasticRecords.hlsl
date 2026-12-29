#ifndef MCKRILL_AVBD_PLASTIC_RECORDS_INCLUDED
#define MCKRILL_AVBD_PLASTIC_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdQuaternion.hlsl"

struct PlasticHotRecord
{
    float4 rest;
    float4 limits;
};

struct PlasticColdRecord
{
    float4 restStart;
    float4 reserved;
};

struct JointPlasticRead
{
    float4 limits;
    float4 rest;
};

float3 AvbdJointAngularError(float4 rotA, float4 rotB, float4 rest)
{
    return AvbdQuatDifference(AvbdQuatMul(rotA, rest), rotB);
}

float4 AvbdJointRestFromPose(float4 rotA, float4 rotB)
{
    return normalize(AvbdQuatMul(AvbdQuatConjugate(rotA), rotB));
}

float AvbdJointBend(float4 restStart, float4 rest)
{
    float4 d = AvbdQuatMul(AvbdQuatConjugate(restStart), rest);
    return 2.0 * atan2(length(d.xyz), abs(d.w));
}

#endif
