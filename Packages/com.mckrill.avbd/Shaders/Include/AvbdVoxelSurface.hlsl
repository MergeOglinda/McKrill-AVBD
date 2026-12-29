#ifndef MCKRILL_AVBD_VOXEL_SURFACE_INCLUDED
#define MCKRILL_AVBD_VOXEL_SURFACE_INCLUDED

#define AVBD_SURFACE_NO_VOXEL 0xFFFFFFFFu

StructuredBuffer<uint> _AvbdVoxelOfSlot;
StructuredBuffer<float4> _AvbdSurfaceCornerPositions;
struct AvbdSurfaceFrame
{
    uint4 a;
    uint b;
};
StructuredBuffer<AvbdSurfaceFrame> _AvbdSurfaceCornerFrames;
int _AvbdSurfaceSmoothLighting;
StructuredBuffer<uint> _AvbdSurfaceHiddenFaces;

bool AvbdSurfaceFaceHidden(uint voxel, uint bit)
{
    return (_AvbdSurfaceHiddenFaces[voxel] & (1u << bit)) != 0u;
}

StructuredBuffer<uint4> _AvbdSurfaceBoxVertices;
StructuredBuffer<uint4> _AvbdSurfaceChunkVertices;
int _AvbdSurfaceBoxVertexCount;
int _AvbdSurfaceChunkVertexCount;

uint AvbdSurfacePackNormal(float3 n)
{
    uint3 q = uint3(round(clamp(n, -1.0, 1.0) * 511.0) + 511.0);
    return q.x | (q.y << 10u) | (q.z << 20u);
}

float3 AvbdSurfaceUnpackNormal(uint packed)
{
    return (float3(packed & 1023u, (packed >> 10u) & 1023u, (packed >> 20u) & 1023u) - 511.0) / 511.0;
}

uint4 AvbdSurfaceFinishedVertex(float3 positionWS, float3 normalWS)
{
    return uint4(asuint(positionWS), AvbdSurfacePackNormal(normalWS));
}

void AvbdSurfaceReadVertex(uint4 vertex, out float3 positionWS, out float3 normalWS)
{
    positionWS = asfloat(vertex.xyz);
    normalWS = AvbdSurfaceUnpackNormal(vertex.w);
}

uint AvbdSurfaceBoxFace(float3 normal)
{
    float3 a = abs(normal);
    if (a.x > 0.5)
        return normal.x > 0.0 ? 1u : 0u;
    if (a.y > 0.5)
        return normal.y > 0.0 ? 3u : 2u;
    return normal.z > 0.0 ? 5u : 4u;
}

void AvbdSurfaceVertex(uint voxel, float3 position, float3 normal, out float3 positionWS, out float3 normalWS, out float3 u)
{
    uint first = voxel * 8u;
    float4 p0 = _AvbdSurfaceCornerPositions[first + 0u];
    float4 p1 = _AvbdSurfaceCornerPositions[first + 1u];
    float4 p2 = _AvbdSurfaceCornerPositions[first + 2u];
    float4 p3 = _AvbdSurfaceCornerPositions[first + 3u];
    float4 p4 = _AvbdSurfaceCornerPositions[first + 4u];
    float4 p5 = _AvbdSurfaceCornerPositions[first + 5u];
    float4 p6 = _AvbdSurfaceCornerPositions[first + 6u];
    float4 p7 = _AvbdSurfaceCornerPositions[first + 7u];

    u = position / p0.w + 0.5;
    float3 t = clamp(u, -0.5, 1.5);

    float3 x00 = lerp(p0.xyz, p1.xyz, t.x);
    float3 x10 = lerp(p2.xyz, p3.xyz, t.x);
    float3 x01 = lerp(p4.xyz, p5.xyz, t.x);
    float3 x11 = lerp(p6.xyz, p7.xyz, t.x);
    float3 y0 = lerp(x00, x10, t.y);
    float3 y1 = lerp(x01, x11, t.y);

    float3 du = lerp(lerp(p1.xyz - p0.xyz, p3.xyz - p2.xyz, t.y), lerp(p5.xyz - p4.xyz, p7.xyz - p6.xyz, t.y), t.z);
    float3 dv = lerp(x10 - x00, x11 - x01, t.z);
    float3 dw = y1 - y0;

    float3 beyond = u - t;
    positionWS = lerp(y0, y1, t.z) + du * beyond.x + dv * beyond.y + dw * beyond.z;
    float3 n = cross(dv, dw) * normal.x + cross(dw, du) * normal.y + cross(du, dv) * normal.z;
    normalWS = n * rsqrt(max(dot(n, n), 1e-30));
}

void AvbdSurfaceFrameEdges(uint index, out float3 ex, out float3 ey, out float3 ez)
{
    AvbdSurfaceFrame frame = _AvbdSurfaceCornerFrames[index];
    float4 low = f16tof32(frame.a);
    float4 high = f16tof32(frame.a >> 16u);
    ex = float3(low.x, high.x, low.y);
    ey = float3(high.y, low.z, high.z);
    ez = float3(low.w, high.w, f16tof32(frame.b));
}

float3 AvbdSurfaceCofactorNormal(float3 x, float3 y, float3 z, float3 normal)
{
    float3 n = cross(y, z) * normal.x + cross(z, x) * normal.y + cross(x, y) * normal.z;
    return n * rsqrt(max(dot(n, n), 1e-30));
}

bool AvbdSurfaceSmoothLightingOn()
{
    return _AvbdSurfaceSmoothLighting != 0;
}

float3 AvbdSurfaceSmoothNormal(uint voxel, float3 u, float3 normal)
{
    float3 t = saturate(u);
    float3 ex = float3(0.0, 0.0, 0.0);
    float3 ey = float3(0.0, 0.0, 0.0);
    float3 ez = float3(0.0, 0.0, 0.0);
    for (uint c = 0u; c < 8u; c++)
    {
        float weight = ((c & 1u) != 0u ? t.x : 1.0 - t.x) * ((c & 2u) != 0u ? t.y : 1.0 - t.y) * ((c & 4u) != 0u ? t.z : 1.0 - t.z);
        float3 x, y, z;
        AvbdSurfaceFrameEdges(voxel * 8u + c, x, y, z);
        ex += x * weight;
        ey += y * weight;
        ez += z * weight;
    }
    return AvbdSurfaceCofactorNormal(ex, ey, ez, normal);
}

#endif
