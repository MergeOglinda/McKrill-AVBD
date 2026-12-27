#ifndef MCKRILL_AVBD_MANIFOLD_POOL_INCLUDED
#define MCKRILL_AVBD_MANIFOLD_POOL_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdBodyRecords.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContactRecords.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdSolverParams.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContactWarmStart.hlsl"

// The pool of manifold slots of stage N, for the kernels that take slots from it and fill them: AvbdNarrowphase.compute (boxes and spheres, over the pairs of the broadphase) and
// AvbdHeightfieldNarrowphase.compute (the terrain, over the bodies). Both declare the same buffers, so the host binds them the same way (AvbdSolver.DispatchNarrowphase).
// The layout of a slot, the pair table and the free stack are described in AvbdNarrowphase.compute.

RWStructuredBuffer<ContactPairRecord>  _ContactPairs;  // per manifold slot: the bodies (AVBD_INVALID: free slot), the contact count, the stick bits, the normal and the friction
RWStructuredBuffer<ContactPointRecord> _ContactPoints; // AVBD_MAX_CONTACTS points per slot
RWStructuredBuffer<uint>               _PairTable;     // pair hash table: a slot index, or AVBD_INVALID
RWStructuredBuffer<uint>               _FreeList;      // stack of free slots
RWStructuredBuffer<uint>               _NpControl;     // AVBD_NP_*
RWStructuredBuffer<uint>               _TerrainSlots;  // the slots of the heightfield body, AVBD_NP_TERRAIN_COUNT of them: written by Narrowphase, read by HfNarrowphase

uint _SlotCapacity; // manifold slots
uint _TableMask;    // size of _PairTable (a power of two) minus one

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

// Slots a dispatch has to cover: below the high-water mark every used slot is.
uint SlotsInUse()
{
    return _NpControl[AVBD_NP_HIGH_WATER];
}

// Gives a slot back: no pair, no contacts, and it goes on the free stack. Only the kernels of stage N push, and never in a dispatch that pops.
void FreeSlot(uint slot)
{
    _ContactPairs[slot] = FreeContactPair();
    uint top;
    InterlockedAdd(_NpControl[AVBD_NP_FREE_TOP], 1u, top);
    _FreeList[top] = slot;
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

// Takes a free slot for the pair (a, b), with no contacts yet. An empty stack wraps the counter below zero: the thread that sees that puts it back, and so does every thread
// that popped after it, so the counter is zero again when they are all done. With no free slot the pair is dropped (counted in _NpControl[OVERFLOW]) and tried again next step.
void TakeSlot(uint a, uint b)
{
    uint top;
    InterlockedAdd(_NpControl[AVBD_NP_FREE_TOP], 0xFFFFFFFFu, top);
    if (top == 0u || top > _SlotCapacity)
    {
        uint ignored;
        InterlockedAdd(_NpControl[AVBD_NP_FREE_TOP], 1u, ignored);
        InterlockedAdd(_NpControl[AVBD_NP_OVERFLOW], 1u, ignored);
        return;
    }

    uint newSlot = _FreeList[top - 1u];
    ContactPairRecord fresh = FreeContactPair();
    fresh.ident = uint4(a, b, 0u, 0u);
    _ContactPairs[newSlot] = fresh;
    InterlockedMax(_NpControl[AVBD_NP_HIGH_WATER], newSlot + 1u);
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
