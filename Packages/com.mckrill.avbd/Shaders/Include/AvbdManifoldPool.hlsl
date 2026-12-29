#ifndef MCKRILL_AVBD_MANIFOLD_POOL_INCLUDED
#define MCKRILL_AVBD_MANIFOLD_POOL_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdBodyRecords.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContactRecords.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdSolverParams.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContactWarmStart.hlsl"

RWStructuredBuffer<ContactPairRecord>  _ContactPairs;
RWStructuredBuffer<ContactPointRecord> _ContactPoints;
RWStructuredBuffer<uint>               _PairTable;
RWStructuredBuffer<uint>               _FreeList;
RWStructuredBuffer<uint>               _NpControl;
RWStructuredBuffer<uint>               _GroundSlot;

uint _SlotCapacity;
uint _GroundSlotCapacity;
uint _TableMask;

uint HashPair(uint a, uint b)
{
    uint h = (a * 0x9E3779B1u) ^ ((b + 0x7F4A7C15u) * 0x85EBCA6Bu);
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    return h & _TableMask;
}

uint SlotsInUse()
{
    return _NpControl[AVBD_NP_HIGH_WATER];
}

uint GroundSlotsInUse()
{
    return _NpControl[AVBD_NP_GROUND_HIGH_WATER];
}

void PushSlot(uint topWord, uint stackStart, uint slot)
{
    _ContactPairs[slot] = FreeContactPair();
    uint top;
    InterlockedAdd(_NpControl[topWord], 1u, top);
    _FreeList[stackStart + top] = slot;
}

void FreeSlot(uint slot)
{
    PushSlot(AVBD_NP_FREE_TOP, 0u, slot);
}

void FreeGroundSlot(uint slot)
{
    uint4 ident = _ContactPairs[slot].ident;
    _GroundSlot[ident.x] = AVBD_INVALID;
    _GroundSlot[ident.y] = AVBD_INVALID;
    PushSlot(AVBD_NP_GROUND_FREE_TOP, _SlotCapacity, slot);
}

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

void TakeSlot(uint a, uint b)
{
    PopSlot(AVBD_NP_FREE_TOP, AVBD_NP_HIGH_WATER, 0u, _SlotCapacity, a, b);
}

void TakeGroundSlot(uint a, uint b, uint body)
{
    uint slot = PopSlot(AVBD_NP_GROUND_FREE_TOP, AVBD_NP_GROUND_HIGH_WATER, _SlotCapacity, _GroundSlotCapacity, a, b);
    if (slot != AVBD_INVALID)
        _GroundSlot[body] = slot;
}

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

#endif
