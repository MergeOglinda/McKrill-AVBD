#ifndef MCKRILL_AVBD_PLASTIC_RECORDS_INCLUDED
#define MCKRILL_AVBD_PLASTIC_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdQuaternion.hlsl"

// Plastic joint records. Field-by-field mirror of Runtime/Layout/PlasticRecords.cs. Built from float4 words only (packing rules P1 and P2).
// The kernels that read them are compiled with AVBD_PLASTIC_JOINTS defined (a second variant of Dual, ConstraintInit and Primal).

// The extra state of a joint with AVBD_CONSTRAINT_FLAG_PLASTIC or AVBD_CONSTRAINT_FLAG_PLASTIC_LIN, in two arrays of 32 B records (one sector each).
//
// PlasticHotRecord, _PlasticHot: what the primal and dual stages read of a joint in every iteration, so it is stored **by the joint's index** (the index of its
// ConstraintRecord), not by plastic slot, and the kernels request it together with the record. A joint that is not plastic has one too (rest = the identity,
// limits = 0; nothing reads it for such a joint, the flags decide), which is what lets the read be issued before the record has arrived: a record found by
// ident.w would be a read that waits for the record, and then for itself.
//
// PlasticColdRecord, _PlasticCold: what is read only in the step in which a joint yields in its angle with a bend limit or in its stretch with a stretch
// limit, found by the plastic slot in ident.w (one per plastic joint).
struct PlasticHotRecord
{
    float4 rest;      // rest rotation (unit quaternion): body B is at rest when its rotation is rotA * rest. Identity at creation. Owner: D
    float4 limits;    // x = angular yield threshold (norm of the angular multiplier, with PLASTIC), y = bend limit in radians (with BEND_BREAK),
                      // z = linear yield threshold (norm of the linear multiplier, with PLASTIC_LIN), w = stretch limit in meters (with STRETCH_BREAK)
};

struct PlasticColdRecord
{
    float4 restStart; // the rest rotation at creation: the origin of the bend
    float4 reserved;  // xyz = the anchor on body A at creation: the origin the stretch is measured from (with PLASTIC_LIN)
};

// What a stamp or a dual update uses of the hot record: both words. The caller requests it with the constraint record (AvbdJointPlasticLoad) and hands it on.
struct JointPlasticRead
{
    float4 limits; // x = angular yield, y = bend limit, z = linear yield, w = stretch limit
    float4 rest;   // rest rotation of the angular row (the identity unless the joint is plastic)
};

// The angular constraint value of a joint, before the stabilization: the difference between the rotation of body B and the rest pose
// rotA * rest. With rest = identity it is exactly AvbdQuatDifference(rotA, rotB). rotA is the identity for a joint to the world.
float3 AvbdJointAngularError(float4 rotA, float4 rotB, float4 rest)
{
    return AvbdQuatDifference(AvbdQuatMul(rotA, rest), rotB);
}

// The rest rotation that makes the current relative rotation the rest pose: conj(rotA) * rotB, so that rotA * rest = rotB.
float4 AvbdJointRestFromPose(float4 rotA, float4 rotB)
{
    return normalize(AvbdQuatMul(AvbdQuatConjugate(rotA), rotB));
}

// How far the rest rotation has moved from where it started: the angle of conj(restStart) * rest, in [0, pi].
float AvbdJointBend(float4 restStart, float4 rest)
{
    float4 d = AvbdQuatMul(AvbdQuatConjugate(restStart), rest);
    return 2.0 * atan2(length(d.xyz), abs(d.w));
}

#endif // MCKRILL_AVBD_PLASTIC_RECORDS_INCLUDED
