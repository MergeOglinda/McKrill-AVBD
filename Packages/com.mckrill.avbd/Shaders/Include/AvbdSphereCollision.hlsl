#ifndef MCKRILL_AVBD_SPHERE_COLLISION_INCLUDED
#define MCKRILL_AVBD_SPHERE_COLLISION_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdContacts.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdBoxCollision.hlsl"

int AvbdCollideSpheres(float3 posA, float4 rotA, float radiusA, float3 posB, float4 rotB, float radiusB)
{
    g_contactCount = 0;
    g_posA = posA;
    g_rotA = rotA;
    g_posB = posB;
    g_rotB = rotB;

    float3 d = posB - posA;
    float dist = length(d);
    if (!(dist <= radiusA + radiusB))
        return 0;

    float3 nAB = dist > 0.0 ? d / dist : float3(0.0, 0.0, 1.0);
    g_normalBA = -nAB;
    AvbdAddContact(posA + nAB * radiusA, posB - nAB * radiusB, AVBD_SPHERE_FEATURE);
    return g_contactCount;
}

int AvbdCollideSphereBox(bool sphereIsA, float3 posA, float4 rotA, float3 sizeA, float3 posB, float4 rotB, float3 sizeB)
{
    g_contactCount = 0;
    g_posA = posA;
    g_rotA = rotA;
    g_posB = posB;
    g_rotB = rotB;

    float3 sphereCenter = sphereIsA ? posA : posB;
    float radius = (sphereIsA ? sizeA.x : sizeB.x) * 0.5;
    float3 boxCenter = sphereIsA ? posB : posA;
    float4 boxRotation = sphereIsA ? rotB : rotA;
    float3 boxHalf = (sphereIsA ? sizeB : sizeA) * 0.5;

    float3 p = AvbdQuatRotate(AvbdQuatConjugate(boxRotation), sphereCenter - boxCenter);
    float3 q = clamp(p, -boxHalf, boxHalf);
    float3 onBoxLocal = q;
    float3 nLocal;

    if (any(p != q))
    {
        float3 d = p - q;
        float dist = length(d);
        if (!(dist <= radius))
            return 0;
        nLocal = d / dist;
    }
    else
    {
        float3 depth = boxHalf - abs(p);
        bool yBeatsX = depth.y < depth.x;
        bool zBeatsBest = depth.z < (yBeatsX ? depth.y : depth.x);
        float3 axis = zBeatsBest ? float3(0.0, 0.0, 1.0) : (yBeatsX ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0));
        float s = dot(p, axis) >= 0.0 ? 1.0 : -1.0;
        nLocal = axis * s;
        onBoxLocal = onBoxLocal * (float3(1.0, 1.0, 1.0) - axis) + axis * (s * dot(boxHalf, axis));
    }

    float3 n = AvbdQuatRotate(boxRotation, nLocal);
    float3 onBox = boxCenter + AvbdQuatRotate(boxRotation, onBoxLocal);
    float3 onSphere = sphereCenter - n * radius;

    if (sphereIsA)
    {
        g_normalBA = n;
        AvbdAddContact(onSphere, onBox, AVBD_SPHERE_FEATURE);
    }
    else
    {
        g_normalBA = -n;
        AvbdAddContact(onBox, onSphere, AVBD_SPHERE_FEATURE);
    }
    return g_contactCount;
}

#endif
