#ifndef MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED
#define MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

// Constraint (joint and spring) records. Field-by-field mirror of Runtime/Layout/ConstraintRecords.cs.
// Built from float4 and uint4 words only (packing rules P1 and P2).

// Flag bits (rule P7), in the low 10 bits of the info word (head.z).
#define AVBD_CONSTRAINT_FLAG_HARD_LIN    (1u << 0) // linear part is hard (stabilized, has a multiplier)
#define AVBD_CONSTRAINT_FLAG_HARD_ANG    (1u << 1) // angular part is hard
#define AVBD_CONSTRAINT_FLAG_FRACTURABLE (1u << 2) // breaks above the fracture threshold of the angular multiplier (_JointExtra.y; a soft angular row has no multiplier and never breaks)
#define AVBD_CONSTRAINT_FLAG_BROKEN      (1u << 3) // fractured. Owner: D
#define AVBD_CONSTRAINT_FLAG_PLASTIC     (1u << 5) // plastic angular row: its PlasticColdRecord is slot _JointExtra.z (AvbdPlasticRecords.hlsl). Owner: creation
#define AVBD_CONSTRAINT_FLAG_BEND_BREAK  (1u << 6) // a plastic joint breaks when it has bent past the limit. Owner: creation
#define AVBD_CONSTRAINT_FLAG_FRACTURABLE_LIN (1u << 7) // breaks above the fracture threshold of the linear multiplier (_JointExtra.x). Needs HARD_LIN. Owner: creation
#define AVBD_CONSTRAINT_FLAG_PLASTIC_LIN (1u << 8) // plastic linear row: the PlasticColdRecord is slot _JointExtra.z too. Needs HARD_LIN. Owner: creation
#define AVBD_CONSTRAINT_FLAG_STRETCH_BREAK (1u << 9) // a linearly plastic joint breaks when its anchor on A has moved past the limit. Owner: creation
// Bit 4 is the CPU oracle's stick flag of a contact record. On the GPU the stick bits are in the pair record of the manifold (AvbdContactRecords.hlsl).

// The info word (head.z): flags | kind << 10 | mark of the fused dual update << 11 | torque arm as a 16-bit float << 16.
#define AVBD_CONSTRAINT_INFO_FLAGS_MASK  0x000003FFu
#define AVBD_CONSTRAINT_INFO_KIND_SHIFT  10
#define AVBD_CONSTRAINT_INFO_MARK_SHIFT  11
#define AVBD_CONSTRAINT_INFO_MARK_MASK   31u
#define AVBD_CONSTRAINT_INFO_TORQUE_SHIFT 16

#define AVBD_CONSTRAINT_KIND_JOINT  0u
#define AVBD_CONSTRAINT_KIND_SPRING 1u
// Kind 2 is the CPU oracle's contact record. The GPU stores contacts as manifolds (pair record + 64 B points, AvbdContactRecords.hlsl), not as
// constraint records.

// 96 B: a joint or a spring. Six 16 B words, three whole 32 B sectors: the primal sweep reads this record twice per iteration for every joint (once for each
// of its bodies), so its size is most of what the sweep streams from memory. The CPU oracle's ConstraintRecord (Runtime/Layout/ConstraintRecords.cs, 160 B)
// is the same information in the form that is easy to compute with; ConstraintRecordCodec packs it into this one:
//   - the constraint values at the start of the step (C0, made again every step) and the torque arm (a constant) are 16-bit floats;
//   - the anchors stay 32-bit: the anchor on A of a world joint is a world position, and group moves and plastic yield rewrite anchors, which rounding would
//     turn into drift;
//   - a soft row has no multiplier, so the word of the first multiplier of that row holds its stiffness, and a spring (no penalties, no multipliers) keeps its
//     stiffness and rest length in the words of the linear multiplier;
//   - what only some joints need, and only in the dual update, is in a buffer of its own by the joint's index (_JointExtra: the fracture thresholds and the plastic slot).
// Read the record with the accessors below, not as fields.
struct ConstraintRecord
{
    uint4  head;   // x = body A (AVBD_INVALID = world), y = body B, z = info word, w = C0 linear x | y << 16
    uint4  wordA;  // xyz = anchor on A as float bits (stage D moves it when a joint with PLASTIC_LIN yields), w = C0 linear z | C0 angular x << 16
    uint4  wordB;  // xyz = anchor on B as float bits, w = C0 angular y | z << 16
    float4 state0; // penaltyLin.xyz, penaltyAng.x
    float4 state1; // penaltyAng.yz, lambdaLin.xy (soft linear row: z = stiffness. spring: z = stiffness, w = rest length)
    float4 state2; // lambdaLin.z, lambdaAng.xyz (soft angular row: y = stiffness)
};

uint AvbdConstraintFlags(ConstraintRecord c)  { return c.head.z & AVBD_CONSTRAINT_INFO_FLAGS_MASK; }
uint AvbdConstraintKindOf(ConstraintRecord c) { return (c.head.z >> AVBD_CONSTRAINT_INFO_KIND_SHIFT) & 1u; }
float AvbdTorqueArm(ConstraintRecord c)       { return f16tof32(c.head.z >> AVBD_CONSTRAINT_INFO_TORQUE_SHIFT); }

// The mark of the fused dual update: 0 = none. It has 5 bits, so it is the id of the sweep folded to 1..31; the marks are cleared at the end of every step.
uint AvbdJointMark(ConstraintRecord c)        { return (c.head.z >> AVBD_CONSTRAINT_INFO_MARK_SHIFT) & AVBD_CONSTRAINT_INFO_MARK_MASK; }
uint AvbdJointMarkOfSweep(uint sweep)         { return (sweep - 1u) % AVBD_CONSTRAINT_INFO_MARK_MASK + 1u; }
void AvbdSetJointMark(inout ConstraintRecord c, uint mark)
{
    c.head.z = (c.head.z & ~(AVBD_CONSTRAINT_INFO_MARK_MASK << AVBD_CONSTRAINT_INFO_MARK_SHIFT)) | (mark << AVBD_CONSTRAINT_INFO_MARK_SHIFT);
}

float3 AvbdAnchorA(ConstraintRecord c) { return asfloat(c.wordA.xyz); }
float3 AvbdAnchorB(ConstraintRecord c) { return asfloat(c.wordB.xyz); }

float3 AvbdC0Lin(ConstraintRecord c) { return f16tof32(uint3(c.head.w, c.head.w >> 16, c.wordA.w)); }
float3 AvbdC0Ang(ConstraintRecord c) { return f16tof32(uint3(c.wordA.w >> 16, c.wordB.w, c.wordB.w >> 16)); }

// Both values together: they share the three words.
void AvbdSetC0(inout ConstraintRecord c, float3 lin, float3 ang)
{
    uint3 l = f32tof16(lin);
    uint3 a = f32tof16(ang);
    c.head.w = l.x | (l.y << 16);
    c.wordA.w = l.z | (a.x << 16);
    c.wordB.w = a.y | (a.z << 16);
}

float3 AvbdPenaltyLin(ConstraintRecord c) { return c.state0.xyz; }
float3 AvbdPenaltyAng(ConstraintRecord c) { return float3(c.state0.w, c.state1.x, c.state1.y); }
// The multiplier of a soft row is zero (the words hold its stiffness).
float3 AvbdLambdaLin(ConstraintRecord c) { return (c.head.z & AVBD_CONSTRAINT_FLAG_HARD_LIN) ? float3(c.state1.z, c.state1.w, c.state2.x) : float3(0.0, 0.0, 0.0); }
float3 AvbdLambdaAng(ConstraintRecord c) { return (c.head.z & AVBD_CONSTRAINT_FLAG_HARD_ANG) ? c.state2.yzw : float3(0.0, 0.0, 0.0); }
// Stiffness of a soft row of a joint.
float AvbdStiffnessLin(ConstraintRecord c) { return c.state1.z; }
float AvbdStiffnessAng(ConstraintRecord c) { return c.state2.y; }
float AvbdSpringStiffness(ConstraintRecord c)  { return c.state1.z; }
float AvbdSpringRestLength(ConstraintRecord c) { return c.state1.w; }

// Sets the four state vectors (the penalties and multipliers of the linear and angular rows) together: they share the last three words. The multiplier of a
// soft row is not written, so its stiffness stays.
void AvbdSetConstraintState(inout ConstraintRecord c, float3 penaltyLin, float3 penaltyAng, float3 lambdaLin, float3 lambdaAng)
{
    c.state0 = float4(penaltyLin, penaltyAng.x);
    c.state1.xy = penaltyAng.yz;
    if (c.head.z & AVBD_CONSTRAINT_FLAG_HARD_LIN)
    {
        c.state1.zw = lambdaLin.xy;
        c.state2.x = lambdaLin.z;
    }
    if (c.head.z & AVBD_CONSTRAINT_FLAG_HARD_ANG)
        c.state2.yzw = lambdaAng;
}

#endif // MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED
