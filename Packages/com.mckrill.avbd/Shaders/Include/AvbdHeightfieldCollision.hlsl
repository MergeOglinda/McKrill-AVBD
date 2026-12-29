#ifndef MCKRILL_AVBD_HEIGHTFIELD_COLLISION_INCLUDED
#define MCKRILL_AVBD_HEIGHTFIELD_COLLISION_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdHeightfield.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdSphereCollision.hlsl"

// Narrow phase for the heightfield body (AvbdHeightfield.hlsl) against a sphere or a box, into the same statics as AvbdCollideBoxes (g_contactCount, g_contactRA, g_contactRB,
// g_contactKey, g_normalBA and the poses). The terrain is solid below its surface without a bottom, so anything that is pushed through is pushed back out along the normal.
// Mirrored by Reference/Stages/CpuHeightfieldCollision.cs.
//
// A sphere gets one contact (the key AVBD_SPHERE_FEATURE): the surface under its center, the normal there, and the distance from the center to the tangent plane at that point
// against the radius. A center outside the grid has no contact.
// A box gets one contact for every corner that is below the surface (at most 8, the corner index 0 to 7 as the feature key: bit 0 = +x, bit 1 = +y, bit 2 = +z of the box's frame, so a
// warm start finds the same corner again). The normal of the manifold is the normal of the surface under the deepest corner; the point on the terrain of a corner is the point of
// the surface under it, moved onto the tangent plane of the normal through the corner, so that a corner that has just touched has no tangential error and the friction holds it where it
// is. A box edge or face that crosses a ridge with no corner under the surface has no contact.
// The anchor of the terrain side is the contact point in the frame of the heightfield body, like the anchors of every contact.

// The corner k of a box (its frame): the signs of bits 0, 1 and 2.
float3 AvbdHfCorner(uint k, float3 half)
{
    return float3((k & 1u) != 0u ? half.x : -half.x, (k & 2u) != 0u ? half.y : -half.y, (k & 4u) != 0u ? half.z : -half.z);
}

// Collides the heightfield with a sphere or a box. `hfIsA`: the heightfield is body A of the pair (else B); `boxOther`: the other body is a box (else a sphere). Poses are the start-of-step
// ones; sizes are the full sizes of the shape records of the two bodies.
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
    float3 nLocal; // the normal of the triangle under a point, in the terrain's frame

    if (!boxOther)
    {
        float radius = sizeX.x * 0.5;
        float3 c = AvbdQuatRotate(invH, posX - posH);
        if (!AvbdHfSample(grid, c.x, c.z, height, nLocal))
            return 0;
        float d = nLocal.y * (c.y - height); // the distance of the center from the tangent plane under it (negative below it)
        if (!(d <= radius))
            return 0;

        float3 n = AvbdQuatRotate(rotH, nLocal); // from the terrain toward the sphere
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

    // The deepest corner (the lowest above the surface, by the height difference) gives the normal.
    float bestDepth = -1.0;
    float3 deepest = float3(0.0, 1.0, 0.0); // the normal of the surface under that corner
    [unroll]
    for (uint k = 0u; k < 8u; k++)
    {
        float3 corner = posX + AvbdQuatRotate(rotX, AvbdHfCorner(k, half));
        float3 c = AvbdQuatRotate(invH, corner - posH);
        if (AvbdHfSample(grid, c.x, c.z, height, nLocal))
        {
            float depth = height - c.y;
            if (depth >= 0.0 && depth > bestDepth)
            {
                bestDepth = depth;
                deepest = nLocal;
            }
        }
    }
    if (bestDepth < 0.0)
        return 0;

    float3 n = AvbdQuatRotate(rotH, deepest); // from the terrain toward the box
    g_normalBA = hfIsA ? -n : n;

    [unroll]
    for (uint k2 = 0u; k2 < 8u; k2++)
    {
        float3 corner = posX + AvbdQuatRotate(rotX, AvbdHfCorner(k2, half));
        float3 c = AvbdQuatRotate(invH, corner - posH);
        if (AvbdHfSample(grid, c.x, c.z, height, nLocal) && c.y <= height)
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

#endif // MCKRILL_AVBD_HEIGHTFIELD_COLLISION_INCLUDED
