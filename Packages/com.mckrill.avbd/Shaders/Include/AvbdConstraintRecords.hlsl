#ifndef MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED
#define MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

// Constraint (joint, spring and pin) records. Field-by-field mirror of Runtime/Layout/ConstraintRecords.cs.
// Built from float4 and uint4 words only (packing rules P1 and P2).

// Flag bits (rule P7), low 24 bits of ident.z.
#define AVBD_CONSTRAINT_FLAG_HARD_LIN    (1u << 0) // linear part is hard (stabilized, has a multiplier). Stored stiffness is ignored
#define AVBD_CONSTRAINT_FLAG_HARD_ANG    (1u << 1) // angular part is hard. Stored stiffness is ignored
#define AVBD_CONSTRAINT_FLAG_FRACTURABLE (1u << 2) // breaks above the stored fracture threshold of the angular multiplier (anchorB.w; a soft angular row has no multiplier and never breaks)
#define AVBD_CONSTRAINT_FLAG_BROKEN      (1u << 3) // fractured. Owner: D
#define AVBD_CONSTRAINT_FLAG_PLASTIC     (1u << 5) // plastic angular row: its PlasticRecord is slot ident.w (AvbdPlasticRecords.hlsl). Owner: creation
#define AVBD_CONSTRAINT_FLAG_BEND_BREAK  (1u << 6) // a plastic joint breaks when it has bent past the limit. Owner: creation
#define AVBD_CONSTRAINT_FLAG_FRACTURABLE_LIN (1u << 7) // breaks above the stored fracture threshold of the linear multiplier (anchorA.w). Needs HARD_LIN. Owner: creation
#define AVBD_CONSTRAINT_FLAG_PLASTIC_LIN (1u << 8) // plastic linear row: the PlasticRecord is slot ident.w too. Needs HARD_LIN. Owner: creation
#define AVBD_CONSTRAINT_FLAG_STRETCH_BREAK (1u << 9) // a linearly plastic joint breaks when its anchor on A has moved past the limit. Owner: creation
// Bit 4 is the CPU oracle's stick flag of a contact record. On the GPU the stick bits are in the pair record of the manifold (AvbdContactRecords.hlsl).

#define AVBD_CONSTRAINT_FLAGS_MASK 0x00FFFFFFu
#define AVBD_CONSTRAINT_KIND_SHIFT 24

#define AVBD_CONSTRAINT_KIND_JOINT  0u
#define AVBD_CONSTRAINT_KIND_SPRING 1u
// Kind 2 is the CPU oracle's contact record. The GPU stores contacts as manifolds (pair record + 64 B points, AvbdContactRecords.hlsl), not as
// constraint records.
#define AVBD_CONSTRAINT_KIND_PIN    3u // a body tied to a target pose, with no second body (see the accessors of the pin below)

// 128 B: a joint, a spring or a pin. Eight 16 B words with no padding: the primal sweep reads this record twice per iteration for every joint (once for each
// of its bodies), so its size is most of what the sweep streams from memory, and 128 B is four 32 B sectors and one cache line, aligned. The CPU oracle's
// ConstraintRecord (Runtime/Layout/ConstraintRecords.cs, 160 B) is the same information in the form that is easy to compute with; ConstraintRecordCodec
// packs it into this one: the fracture thresholds take the w of the anchors of a hard row (the stiffness that a hard row ignores), the mark of the fused dual update takes
// the unused w of c0Ang, and the penalties and multipliers (12 floats) take the last three words, with no padding between them. Read them with the
// accessors below, not as fields.
struct ConstraintRecord
{
    uint4  ident;   // x = body A (AVBD_INVALID = world), y = body B, z = flags | kind << 24, w = plastic slot (only with the PLASTIC or PLASTIC_LIN flag)
    float4 anchorA; // xyz = anchor on A (stage D moves it when a joint with PLASTIC_LIN yields), w = linear stiffness (joint, soft row), linear fracture threshold (joint with FRACTURABLE_LIN, which has a hard row), stiffness (spring)
    float4 anchorB; // xyz = anchor on B, w = angular stiffness (joint, soft row), angular fracture threshold (joint with FRACTURABLE and a hard angular row), rest length (spring)
    float4 c0Lin;   // xyz = linear constraint at the step start, w = torque arm
    float4 c0Ang;   // xyz = angular constraint at the step start, w = mark of the fused dual update (the id of a sweep as the bits of a float, 0 = none)
    float4 state0;  // penaltyLin.xyz, penaltyAng.x
    float4 state1;  // penaltyAng.yz, lambdaLin.xy
    float4 state2;  // lambdaLin.z, lambdaAng.xyz
};

float3 AvbdPenaltyLin(ConstraintRecord c) { return c.state0.xyz; }
float3 AvbdPenaltyAng(ConstraintRecord c) { return float3(c.state0.w, c.state1.x, c.state1.y); }
float3 AvbdLambdaLin(ConstraintRecord c) { return float3(c.state1.z, c.state1.w, c.state2.x); }
float3 AvbdLambdaAng(ConstraintRecord c) { return c.state2.yzw; }

// A pin (AVBD_CONSTRAINT_KIND_PIN) ties one body to a target pose that something else sets every step (the skinning kernel, AvbdSkin.compute). It is a plain
// implicit force, like a spring: finite stiffness, no multiplier and no penalty, so ConstraintInit and Dual skip it and nothing but the primal sweep reads it.
// It has no second body: ident.x is AVBD_INVALID (the world, as in a joint pinned to the world, which makes no edge of the coloring and is listed for body B only),
// ident.y is the pinned body and ident.w is unused. The target pose sits in the state words, which a pin does not need for penalties or multipliers; the
// limits of the force take the xyz of the anchors, which a pin does not need for anchors (it acts on the center of mass).
//   anchorA.x = the largest force the linear row exerts in N (0 = no limit),   anchorA.w = linear stiffness in N/m (0 = no linear row)
//   anchorB.x = the largest torque the angular row exerts in N m (0 = no limit), anchorB.w = angular stiffness in N m/rad (0 = no angular row)
//   state0.xyz = target position,  (state0.w, state1.xyz) = target rotation as x, y, z, w
float3 AvbdPinTargetPosition(ConstraintRecord c) { return c.state0.xyz; }
float4 AvbdPinTargetRotation(ConstraintRecord c) { return float4(c.state0.w, c.state1.x, c.state1.y, c.state1.z); }

// Sets the target pose of a pin. Only state0 and state1 change; state1.w and state2 stay (zero).
void AvbdSetPinTarget(inout ConstraintRecord c, float3 position, float4 rotation)
{
    c.state0 = float4(position, rotation.x);
    c.state1 = float4(rotation.y, rotation.z, rotation.w, c.state1.w);
}

// Sets the four state vectors (the penalties and multipliers of the linear and angular rows) together: they share the last three words.
void AvbdSetConstraintState(inout ConstraintRecord c, float3 penaltyLin, float3 penaltyAng, float3 lambdaLin, float3 lambdaAng)
{
    c.state0 = float4(penaltyLin, penaltyAng.x);
    c.state1 = float4(penaltyAng.yz, lambdaLin.xy);
    c.state2 = float4(lambdaLin.z, lambdaAng);
}

#endif // MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED
