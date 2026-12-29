#ifndef MCKRILL_AVBD_CONTACTS_INCLUDED
#define MCKRILL_AVBD_CONTACTS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"

#define AVBD_MAX_CONTACTS 8u

#define AVBD_COLLISION_MARGIN  0.01
#define AVBD_STICK_THRESHOLD   0.00001

#define AVBD_SPHERE_FEATURE    (3 << 24)

#define AVBD_NP_FREE_TOP          0
#define AVBD_NP_OVERFLOW          1
#define AVBD_NP_HIGH_WATER        2
#define AVBD_NP_GROUND_FREE_TOP   3
#define AVBD_NP_GROUND_HIGH_WATER 4
#define AVBD_NP_CONTROL_WORDS     5

#define AVBD_NP_ARGS_RETIRE            0
#define AVBD_NP_ARGS_ALLOCATE_DYNAMIC  1
#define AVBD_NP_ARGS_ALLOCATE_STATIC   2
#define AVBD_NP_ARGS_NARROWPHASE       3
#define AVBD_NP_ARGS_DUAL              4
#define AVBD_NP_ARGS_GROUND            5
#define AVBD_NP_ARGS_COUNT             6

uint AvbdSlotOfItem(uint item, uint pairHighWater, uint groundStart)
{
    return item < pairHighWater ? item : groundStart + (item - pairHighWater);
}

uint AvbdPairIndex(uint a, uint b)
{
    return (a * (a - 1u)) / 2u + b;
}

uint2 AvbdPairBodies(uint pair)
{
    uint a = (uint)((1.0 + sqrt(1.0 + 8.0 * (float)pair)) * 0.5);
    while ((a * (a - 1u)) / 2u > pair)
        a--;
    while (((a + 1u) * a) / 2u <= pair)
        a++;
    return uint2(a, pair - (a * (a - 1u)) / 2u);
}

float3 AvbdContactTangent1(float3 n)
{
    float3 t = abs(n.x) > abs(n.z) ? float3(-n.y, n.x, 0.0) : float3(0.0, -n.z, n.y);
    return normalize(t);
}

#endif
