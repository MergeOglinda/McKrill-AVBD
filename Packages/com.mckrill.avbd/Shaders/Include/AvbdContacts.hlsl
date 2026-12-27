#ifndef MCKRILL_AVBD_CONTACTS_INCLUDED
#define MCKRILL_AVBD_CONTACTS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

// Contact constants and the layout of the contact region. Mirrors ContactLayout in Runtime/Layout/ConstraintRecords.cs.
//
// Manifolds live in a pool of slots (stage N): slot s has a pair record (_ContactPairs[s]: the bodies, the contact count, the normal and the
// friction) and room for AVBD_MAX_CONTACTS contact points at s * AVBD_MAX_CONTACTS in _ContactPoints (see AvbdContactRecords.hlsl). The pool has two
// regions, each with its own stack of free slots and its own high-water mark: the slots of the pairs of bodies from 0, and after them the slots of the
// ground (the pairs of a body with the heightfield).

#define AVBD_MAX_CONTACTS 8u

#define AVBD_COLLISION_MARGIN  0.01
#define AVBD_STICK_THRESHOLD   0.00001

// The feature key of every contact that involves a sphere: the top byte is 3 (the box keys use 0 to 2 there). Mirrors ContactLayout.SphereFeature.
// Such a contact keeps no anchors when it sticks, and the primal and dual stages take its lever arms at the rotation of the start of the step.
#define AVBD_SPHERE_FEATURE    (3 << 24)

// Words of the manifold pool's control buffer (_NpControl).
#define AVBD_NP_FREE_TOP          0 // number of free slots of the pairs of bodies: the top of their stack
#define AVBD_NP_OVERFLOW          1 // candidate pairs dropped because no slot was free, in either region, since the buffer was made
#define AVBD_NP_HIGH_WATER        2 // the highest slot of the pairs of bodies ever taken + 1: every used one is below it, so their kernels need no more threads
#define AVBD_NP_GROUND_FREE_TOP   3 // number of free slots of the ground: the top of its stack
#define AVBD_NP_GROUND_HIGH_WATER 4 // the same as HIGH_WATER for the ground, counted from the start of its region
#define AVBD_NP_CONTROL_WORDS     5

// Entries of the indirect dispatch arguments of stage N (_NpArgs; AVBD_INDIRECT_ARGS_STRIDE bytes each), written by the NpPlan kernel.
#define AVBD_NP_ARGS_RETIRE            0 // NpRetire (and the lists of stage G): one thread per slot below the high-water marks of both regions
#define AVBD_NP_ARGS_ALLOCATE_DYNAMIC  1 // NpAllocate over the pairs stored in the broadphase's dynamic-dynamic bin
#define AVBD_NP_ARGS_ALLOCATE_STATIC   2 // NpAllocate over the pairs stored in the dynamic-static bin
#define AVBD_NP_ARGS_NARROWPHASE       3 // Narrowphase: one thread per slot of the pairs of bodies below their high-water mark
#define AVBD_NP_ARGS_DUAL              4 // DualContact: one thread per slot below the high-water marks of both regions
#define AVBD_NP_ARGS_GROUND            5 // HfNarrowphase: one thread per slot of the ground below the high-water mark of its region
#define AVBD_NP_ARGS_COUNT             6

// The slot of item `item` of a dispatch over the slots in use of both regions: first those of the pairs of bodies, below their high-water mark, then those of
// the ground, whose region starts at `groundStart`.
uint AvbdSlotOfItem(uint item, uint pairHighWater, uint groundStart)
{
    return item < pairHighWater ? item : groundStart + (item - pairHighWater);
}

// Dense index of the pair of slots (a, b) with a > b. No stage uses it any more (it was the manifold slot of the narrow phase over all
// pairs); the CPU oracle still stores its manifolds this way and the topology tests use it.
uint AvbdPairIndex(uint a, uint b)
{
    return (a * (a - 1u)) / 2u + b;
}

// Inverse of AvbdPairIndex: x = the higher slot a, y = the lower slot b. The float square root is corrected by the two loops.
uint2 AvbdPairBodies(uint pair)
{
    uint a = (uint)((1.0 + sqrt(1.0 + 8.0 * (float)pair)) * 0.5);
    while ((a * (a - 1u)) / 2u > pair)
        a--;
    while (((a + 1u) * a) / 2u <= pair)
        a++;
    return uint2(a, pair - (a * (a - 1u)) / 2u);
}

// First tangent of the contact basis whose normal is n (upstream's orthonormal(): rows are the normal, t1 and t2 = cross(n, t1)).
float3 AvbdContactTangent1(float3 n)
{
    float3 t = abs(n.x) > abs(n.z) ? float3(-n.y, n.x, 0.0) : float3(0.0, -n.z, n.y);
    return normalize(t);
}

#endif // MCKRILL_AVBD_CONTACTS_INCLUDED
