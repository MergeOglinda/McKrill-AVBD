#ifndef MCKRILL_AVBD_MANIFOLD_POOL_INCLUDED
#define MCKRILL_AVBD_MANIFOLD_POOL_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdBodyRecords.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContactRecords.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdSolverParams.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContactWarmStart.hlsl"

// The pool of manifold slots of stage N, for the kernels that take slots from it and fill them: AvbdNarrowphase.compute (boxes and spheres, over the pairs of the broadphase) and
// AvbdHeightfieldNarrowphase.compute (the terrain, over the bodies). Both declare the same buffers, so the host binds them the same way (AvbdSolver.DispatchNarrowphase).
// The layout of a slot, the pair table and the free stacks are described in AvbdNarrowphase.compute. The first _SlotCapacity slots are those of the pairs of
// bodies, which only AvbdNarrowphase.compute fills; the _GroundSlotCapacity slots after them are the ground's, which only the heightfield stage fills.

RWStructuredBuffer<ContactPairRecord>  _ContactPairs;  // per manifold slot: the bodies (AVBD_INVALID: free slot), the contact count, the stick bits, the normal and the friction
RWStructuredBuffer<ContactPointRecord> _ContactPoints; // AVBD_MAX_CONTACTS points per slot
RWStructuredBuffer<uint>               _PairTable;     // pair hash table of the pairs of bodies: a slot index, or AVBD_INVALID
RWStructuredBuffer<uint>               _FreeList;      // two stacks of free slots: of the pairs of bodies from word 0, of the ground from word _SlotCapacity
RWStructuredBuffer<uint>               _NpControl;     // AVBD_NP_*
RWStructuredBuffer<uint>               _GroundSlot;    // per body: the slot of its manifold with the ground, or AVBD_INVALID. A body has at most one, so no table is needed

uint _SlotCapacity;       // manifold slots of the pairs of bodies: [0, _SlotCapacity)
uint _GroundSlotCapacity; // manifold slots of the ground: [_SlotCapacity, _SlotCapacity + _GroundSlotCapacity)
uint _TableMask;          // size of _PairTable (a power of two) minus one

// A body the primal stage solves: not free, not kinematic, mass above zero.
bool IsSolved(uint meta, float mass)
{
    return (meta & (AVBD_BODY_FLAG_FREE | AVBD_BODY_FLAG_KINEMATIC)) == 0u && mass > 0.0;
}

uint HashPair(uint a, uint b)
{
    uint h = (a * 0x9E3779B1u) ^ ((b + 0x7F4A7C15u) * 0x85EBCA6Bu);
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    return h & _TableMask;
}

// Slots of the pairs of bodies a dispatch has to cover: below the high-water mark every used one is.
uint SlotsInUse()
{
    return _NpControl[AVBD_NP_HIGH_WATER];
}

// The same for the ground, counted from the start of its region.
uint GroundSlotsInUse()
{
    return _NpControl[AVBD_NP_GROUND_HIGH_WATER];
}

// Clears a slot (no pair, no contacts) and puts it on the stack whose top is in the control word `topWord` and whose words start at `stackStart`.
// Only the kernels of stage N push, and never in a dispatch that pops the same stack.
void PushSlot(uint topWord, uint stackStart, uint slot)
{
    _ContactPairs[slot] = FreeContactPair();
    uint top;
    InterlockedAdd(_NpControl[topWord], 1u, top);
    _FreeList[stackStart + top] = slot;
}

// Gives back a slot of a pair of bodies.
void FreeSlot(uint slot)
{
    PushSlot(AVBD_NP_FREE_TOP, 0u, slot);
}

// Gives back a used slot of the ground, and forgets it for its body. The pair is the body and the terrain, in either order, and the terrain has no ground
// slot of its own, so both entries can be cleared without knowing which is which.
void FreeGroundSlot(uint slot)
{
    uint4 ident = _ContactPairs[slot].ident;
    _GroundSlot[ident.x] = AVBD_INVALID;
    _GroundSlot[ident.y] = AVBD_INVALID;
    PushSlot(AVBD_NP_GROUND_FREE_TOP, _SlotCapacity, slot);
}

// True if the pair (a = the higher slot, b) has a slot (in the table NpRetire filled; a slot that a kernel took this step is not in it, and a pair is allocated only once).
bool PairHasSlot(uint a, uint b)
{
    uint entry = HashPair(a, b);
    for (uint probe = 0u; probe <= _TableMask; probe++)
    {
        uint slot = _PairTable[entry];
        if (slot == AVBD_INVALID)
            return false;
        uint4 held = _ContactPairs[slot].ident;
        if (held.x == a && held.y == b)
            return true;
        entry = (entry + 1u) & _TableMask;
    }
    return false;
}

// Takes a free slot of a region for the pair (a, b), with no contacts yet, and returns it. An empty stack wraps the counter below zero: the thread that sees that
// puts it back, and so does every thread that popped after it, so the counter is zero again when they are all done. With no free slot the pair is dropped
// (counted in _NpControl[OVERFLOW]) and tried again next step, and the result is AVBD_INVALID. The stack starts at word `regionStart` of _FreeList, the
// region at slot `regionStart`, and its high-water mark counts from there.
uint PopSlot(uint topWord, uint highWaterWord, uint regionStart, uint capacity, uint a, uint b)
{
    uint top;
    InterlockedAdd(_NpControl[topWord], 0xFFFFFFFFu, top);
    if (top == 0u || top > capacity)
    {
        uint ignored;
        InterlockedAdd(_NpControl[topWord], 1u, ignored);
        InterlockedAdd(_NpControl[AVBD_NP_OVERFLOW], 1u, ignored);
        return AVBD_INVALID;
    }

    uint newSlot = _FreeList[regionStart + top - 1u];
    ContactPairRecord fresh = FreeContactPair();
    fresh.ident = uint4(a, b, 0u, 0u);
    _ContactPairs[newSlot] = fresh;
    InterlockedMax(_NpControl[highWaterWord], newSlot - regionStart + 1u);
    return newSlot;
}

// Takes a slot for a pair of bodies.
void TakeSlot(uint a, uint b)
{
    PopSlot(AVBD_NP_FREE_TOP, AVBD_NP_HIGH_WATER, 0u, _SlotCapacity, a, b);
}

// Takes a slot of the ground for the pair (a, b) of the terrain and the body `body`, which has none.
void TakeGroundSlot(uint a, uint b, uint body)
{
    uint slot = PopSlot(AVBD_NP_GROUND_FREE_TOP, AVBD_NP_GROUND_HIGH_WATER, _SlotCapacity, _GroundSlotCapacity, a, b);
    if (slot != AVBD_INVALID)
        _GroundSlot[body] = slot;
}

// The end of the narrow phase of a slot, after the collision left `count` (above zero) contacts in the statics of AvbdBoxCollision.hlsl: merges them with the manifold of the last step
// (`oldCount` points and `oldStick` bits, still in the slot; the reference solver's Manifold.Initialize), writes the points and the pair record. The kernels that call it collide at the
// start-of-step poses, which are in g_posA and the others.
void WriteManifold(uint slot, uint a, uint b, uint oldCount, uint oldStick, uint count, float frictionA, float frictionB)
{
    uint firstPoint = slot * AVBD_MAX_CONTACTS;
    g_oldCount = (int)oldCount;
    for (uint k = 0; k < oldCount; k++)
    {
        ContactPointRecord old = _ContactPoints[firstPoint + k];
        g_oldKey[k] = ContactPointKey(old);
        g_oldRA[k] = old.anchorA.xyz;
        g_oldRB[k] = old.anchorB.xyz;
        g_oldPenalty[k] = ContactPointPenalty(old);
        g_oldLambda[k] = ContactPointLambda(old);
        g_oldStick[k] = (oldStick & (1u << k)) != 0u;
    }

    AvbdInitContacts(AVBD_ALPHA, AVBD_GAMMA, AVBD_PENALTY_MIN, AVBD_PENALTY_MAX);

    uint stickBits = 0u;
    for (uint i = 0; i < count; i++)
    {
        _ContactPoints[firstPoint + i] = MakeContactPoint(g_contactRA[i], g_contactRB[i], g_contactKey[i], g_contactC0[i], g_contactPenalty[i], g_contactLambda[i]);
        if (g_contactStick[i])
            stickBits |= 1u << i;
    }

    ContactPairRecord written;
    written.ident = uint4(a, b, count, stickBits);
    written.normalFriction = float4(g_normalBA, sqrt(frictionA * frictionB));
    _ContactPairs[slot] = written;
}

#endif // MCKRILL_AVBD_MANIFOLD_POOL_INCLUDED
