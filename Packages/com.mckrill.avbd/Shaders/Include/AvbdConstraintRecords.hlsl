#ifndef MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED
#define MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

#define AVBD_CONSTRAINT_FLAG_HARD_LIN    (1u << 0)
#define AVBD_CONSTRAINT_FLAG_HARD_ANG    (1u << 1)
#define AVBD_CONSTRAINT_FLAG_FRACTURABLE (1u << 2)
#define AVBD_CONSTRAINT_FLAG_BROKEN      (1u << 3)
#define AVBD_CONSTRAINT_FLAG_PLASTIC     (1u << 5)
#define AVBD_CONSTRAINT_FLAG_BEND_BREAK  (1u << 6)
#define AVBD_CONSTRAINT_FLAG_FRACTURABLE_LIN (1u << 7)
#define AVBD_CONSTRAINT_FLAG_PLASTIC_LIN (1u << 8)
#define AVBD_CONSTRAINT_FLAG_STRETCH_BREAK (1u << 9)

#define AVBD_CONSTRAINT_FLAGS_MASK 0x00FFFFFFu
#define AVBD_CONSTRAINT_KIND_SHIFT 24

#define AVBD_CONSTRAINT_KIND_JOINT  0u
#define AVBD_CONSTRAINT_KIND_SPRING 1u

struct ConstraintRecord
{
    uint4  ident;
    float4 anchorA;
    float4 anchorB;
    float4 c0Lin;
    float4 c0Ang;
    float4 state0;
    float4 state1;
    float4 state2;
};

float3 AvbdPenaltyLin(ConstraintRecord c) { return c.state0.xyz; }
float3 AvbdPenaltyAng(ConstraintRecord c) { return float3(c.state0.w, c.state1.x, c.state1.y); }
float3 AvbdLambdaLin(ConstraintRecord c) { return float3(c.state1.z, c.state1.w, c.state2.x); }
float3 AvbdLambdaAng(ConstraintRecord c) { return c.state2.yzw; }

void AvbdSetConstraintState(inout ConstraintRecord c, float3 penaltyLin, float3 penaltyAng, float3 lambdaLin, float3 lambdaAng)
{
    c.state0 = float4(penaltyLin, penaltyAng.x);
    c.state1 = float4(penaltyAng.yz, lambdaLin.xy);
    c.state2 = float4(lambdaLin.z, lambdaAng);
}

#endif
