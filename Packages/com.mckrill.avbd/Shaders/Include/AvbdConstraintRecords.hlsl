#ifndef MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED
#define MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

// Constraint (joint and spring) records. Field-by-field mirror of Runtime/Layout/ConstraintRecords.cs.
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

// 128 B: a joint or a spring. Eight 16 B words with no padding: the primal sweep reads this record twice per iteration for every joint (once for each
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

// Sets the four state vectors (the penalties and multipliers of the linear and angular rows) together: they share the last three words.
void AvbdSetConstraintState(inout ConstraintRecord c, float3 penaltyLin, float3 penaltyAng, float3 lambdaLin, float3 lambdaAng)
{
    c.state0 = float4(penaltyLin, penaltyAng.x);
    c.state1 = float4(penaltyAng.yz, lambdaLin.xy);
    c.state2 = float4(lambdaLin.z, lambdaAng);
}

// 80 B: the geometry of one joint or spring as seen from one of its bodies, a "directed" record. Stage G (ListGeometry in AvbdLists.compute) writes one for every
// solved body of every joint and spring, in the order of the body's list and contiguous per body, from offset (BodyRangeRecord.range.w - range.z) + the entry's
// index in the list: the joints and springs are the last entries of a list, so the entry at list index e is at (range.w - range.z) + e. The primal sweep streams them: a
// lane reads the records e, e + lanes, ... of its body, which are neighbors in memory, where it used to read the 128 B record of the joint by its id (a gather) after the list
// word that named it. What a joint or spring has of its own stays in ConstraintRecord (the master, which the codec, the oracles and the tests read): the penalties and
// multipliers (state0 to state2) and the mark of the fused dual update (c0Ang.w), which change in every sweep and which both bodies must see. Everything else is a copy,
// kept equal to the master: written here, by ConstraintInit (c0Lin and c0Ang change every step) and by the dual update when a joint breaks or yields (AvbdJointGeometryPatch),
// through _JointDir (the record of each side of a joint, by the joint's id).
// The anchors and the constraint values are in the order of the master (A, then B), whichever body the record is for, so the stamp is the same for both sides; the
// record says which side it is (AVBD_DIRECTED_FLAG_SELF_A) and names the other body.
#define AVBD_DIRECTED_FLAG_SELF_A (1u << 16) // the body this record is for is body A of the joint (bits above the constraint flags in use; the master never sets it)

struct JointGeometryRecord
{
    uint4  ident;   // x = the other body (AVBD_INVALID = the world), y = id of the joint or spring (its _Constraints index), z = flags | kind << 24 | AVBD_DIRECTED_FLAG_SELF_A, w = plastic slot (as ident.w of the master)
    float4 anchorA; // as ConstraintRecord.anchorA (with the fracture threshold or the stiffness in w, see there)
    float4 anchorB; // as ConstraintRecord.anchorB
    float4 c0Lin;   // as ConstraintRecord.c0Lin
    float4 c0Ang;   // xyz as ConstraintRecord.c0Ang, w unused (zero): the mark is per joint and is read from the master
};

// The directed record of joint or spring `id` (the master record `c`) for body `body`, which is one of its two bodies.
JointGeometryRecord AvbdDirectedFromRecord(ConstraintRecord c, uint id, uint body)
{
    bool selfA = c.ident.x == body;
    JointGeometryRecord g;
    g.ident = uint4(selfA ? c.ident.y : c.ident.x, id, (c.ident.z & ~AVBD_DIRECTED_FLAG_SELF_A) | (selfA ? AVBD_DIRECTED_FLAG_SELF_A : 0u), c.ident.w);
    g.anchorA = c.anchorA;
    g.anchorB = c.anchorB;
    g.c0Lin = c.c0Lin;
    g.c0Ang = float4(c.c0Ang.xyz, 0.0);
    return g;
}

// The master form of the joint or spring that `g` (a record for body `self`) describes, without the state and the mark: the caller sets state0 to state2 and c0Ang.w from the master.
ConstraintRecord AvbdConstraintOfDirected(JointGeometryRecord g, uint self)
{
    bool selfA = (g.ident.z & AVBD_DIRECTED_FLAG_SELF_A) != 0u;
    ConstraintRecord c = (ConstraintRecord)0;
    c.ident = uint4(selfA ? self : g.ident.x, selfA ? g.ident.x : self, g.ident.z & ~AVBD_DIRECTED_FLAG_SELF_A, g.ident.w);
    c.anchorA = g.anchorA;
    c.anchorB = g.anchorB;
    c.c0Lin = g.c0Lin;
    c.c0Ang = g.c0Ang;
    return c;
}

#endif // MCKRILL_AVBD_CONSTRAINT_RECORDS_INCLUDED
