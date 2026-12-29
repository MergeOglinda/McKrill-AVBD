#ifndef MCKRILL_AVBD_HEIGHTFIELD_COLLISION_INCLUDED
#define MCKRILL_AVBD_HEIGHTFIELD_COLLISION_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdHeightfield.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdSphereCollision.hlsl"

float3 AvbdHfCorner(uint k, float3 half)
{
    return float3((k & 1u) != 0u ? half.x : -half.x, (k & 2u) != 0u ? half.y : -half.y, (k & 4u) != 0u ? half.z : -half.z);
}

int AvbdCollideHeightfield(bool hfIsA, bool boxOther, float3 posA, float4 rotA, float3 sizeA, float3 posB, float4 rotB, float3 sizeB)
{
    g_contactCount = 0;
    g_posA = posA;
    g_rotA = rotA;
    g_posB = posB;
    g_rotB = rotB;

    float3 posH = hfIsA ? posA : posB;
    float4 rotH = hfIsA ? rotA : rotB;
    float3 posX = hfIsA ? posB : posA;
    float4 rotX = hfIsA ? rotB : rotA;
    float3 sizeX = hfIsA ? sizeB : sizeA;
    float4 invH = AvbdQuatConjugate(rotH);

    HfGrid grid = AvbdHfLoad();
    float height;

    if (!boxOther)
    {
        float radius = sizeX.x * 0.5;
        float3 c = AvbdQuatRotate(invH, posX - posH);
        if (!AvbdHfHeight(grid, c.x, c.z, height))
            return 0;
        float3 nLocal = AvbdHfNormal(grid, c.x, c.z);
        float d = nLocal.y * (c.y - height);
        if (!(d <= radius))
            return 0;

        float3 n = AvbdQuatRotate(rotH, nLocal);
        float3 onSphere = posX - n * radius;
        float3 onTerrain = posX - n * d;
        if (hfIsA)
        {
            g_normalBA = -n;
            AvbdAddContact(onTerrain, onSphere, AVBD_SPHERE_FEATURE);
        }
        else
        {
            g_normalBA = n;
            AvbdAddContact(onSphere, onTerrain, AVBD_SPHERE_FEATURE);
        }
        return g_contactCount;
    }

    float3 half = sizeX * 0.5;

    float bestDepth = -1.0;
    float2 deepest = float2(0.0, 0.0);
    [unroll]
    for (uint k = 0u; k < 8u; k++)
    {
        float3 corner = posX + AvbdQuatRotate(rotX, AvbdHfCorner(k, half));
        float3 c = AvbdQuatRotate(invH, corner - posH);
        if (AvbdHfHeight(grid, c.x, c.z, height))
        {
            float depth = height - c.y;
            if (depth >= 0.0 && depth > bestDepth)
            {
                bestDepth = depth;
                deepest = c.xz;
            }
        }
    }
    if (bestDepth < 0.0)
        return 0;

    float3 n = AvbdQuatRotate(rotH, AvbdHfNormal(grid, deepest.x, deepest.y));
    g_normalBA = hfIsA ? -n : n;

    [unroll]
    for (uint k2 = 0u; k2 < 8u; k2++)
    {
        float3 corner = posX + AvbdQuatRotate(rotX, AvbdHfCorner(k2, half));
        float3 c = AvbdQuatRotate(invH, corner - posH);
        if (AvbdHfHeight(grid, c.x, c.z, height) && c.y <= height)
        {
            float3 surface = posH + AvbdQuatRotate(rotH, float3(c.x, height, c.z));
            float3 onTerrain = corner - n * dot(n, corner - surface);
            if (hfIsA)
                AvbdAddContact(onTerrain, corner, (int)k2);
            else
                AvbdAddContact(corner, onTerrain, (int)k2);
        }
    }
    return g_contactCount;
}

#endif
