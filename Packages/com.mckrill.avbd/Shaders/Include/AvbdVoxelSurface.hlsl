#ifndef MCKRILL_AVBD_VOXEL_SURFACE_INCLUDED
#define MCKRILL_AVBD_VOXEL_SURFACE_INCLUDED

// The deformed vertices of AvbdVoxelSurface: a voxel is drawn as the deformed cube of its 8 shared corners. The vertices are deformed once per frame by the compute
// shader (Compute/AvbdVoxelSurface.compute, with the functions here); the draw shaders (with the keyword AVBD_VOXEL_SURFACE) only read the finished ones
// (AvbdSurfaceBoxVertex, AvbdSurfaceChunkVertex), in the main and in every shadow pass. A vertex is given as it is for a rigid draw, by its position and normal in the frame of the body. Its place in the cell is
// u = position / cellSize + 0.5, and it is put at the trilinear interpolation of the corners at u. A rigid motion of an object therefore moves every vertex
// exactly as the pose of its body does.
//
// Faces that nothing can see are left out (AvbdSurfaceFaceHidden): a box face, or a cut face of a chunk, against a voxel that is still joined across it with no
// gap open between them.
//
// No other include is needed, so the file works in HLSLPROGRAM and CGPROGRAM.

#define AVBD_SURFACE_NO_VOXEL 0xFFFFFFFFu

StructuredBuffer<uint> _AvbdVoxelOfSlot;               // body slot -> voxel of the surface, AVBD_SURFACE_NO_VOXEL for a body that is drawn rigidly
StructuredBuffer<float4> _AvbdSurfaceCornerPositions;  // at voxel * 8 + corner: xyz = world position, w = cell size
// At voxel * 8 + corner: the world edges along x, y, z per meter at rest, as 9 half floats (x.xyz, y.xyz, z.xyz from the low half of a.x on; the high half of b is unused).
struct AvbdSurfaceFrame
{
    uint4 a;
    uint b;
};
StructuredBuffer<AvbdSurfaceFrame> _AvbdSurfaceCornerFrames;
int _AvbdSurfaceSmoothLighting;                        // AvbdVoxelSurface.SmoothLighting: 0 = keep the normal of AvbdSurfaceVertex and do not read the frames
StructuredBuffer<uint> _AvbdSurfaceHiddenFaces;        // per voxel: bit f for a cut face of a chunk, bit 8 + f for a face of a box

// Whether the face of a voxel with that bit is left out. A vertex shader puts all vertices of such a face at one point, so its triangles cover nothing.
bool AvbdSurfaceFaceHidden(uint voxel, uint bit)
{
    return (_AvbdSurfaceHiddenFaces[voxel] & (1u << bit)) != 0u;
}

// A finished vertex: xyz = the bits of the world position, w = the world normal as 3 x 10 bits.
StructuredBuffer<uint4> _AvbdSurfaceBoxVertices;       // at voxel * _AvbdSurfaceBoxVertexCount + the vertex of the box mesh
StructuredBuffer<uint4> _AvbdSurfaceChunkVertices;     // at the vertex of the chunk mesh
int _AvbdSurfaceBoxVertexCount;                        // vertices of the box mesh, 0: none was given (AvbdVoxelSurface.SetBoxMesh), so boxes are drawn rigidly
int _AvbdSurfaceChunkVertexCount;                      // the same for the chunk mesh (AvbdVoxelSurface.SetChunkVertices)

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

// The face (0 to 5: -x, +x, -y, +y, -z, +z) of a unit cube that has the vertex normal `normal`.
uint AvbdSurfaceBoxFace(float3 normal)
{
    float3 a = abs(normal);
    if (a.x > 0.5)
        return normal.x > 0.0 ? 1u : 0u;
    if (a.y > 0.5)
        return normal.y > 0.0 ? 3u : 2u;
    return normal.z > 0.0 ? 5u : 4u;
}

// The world position of a vertex, and the normal that the vertex gets from the shape of its own cell. `u` is returned for AvbdSurfaceSmoothNormal.
//
// A vertex that reaches out of its cell (a smooth chunk can) is extrapolated. Up to half a cell it follows the trilinear map, which two voxels that share a face
// agree on; beyond that it goes on in a straight line, so a far piece does not curl up.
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

    // The derivatives by u, v and w.
    float3 du = lerp(lerp(p1.xyz - p0.xyz, p3.xyz - p2.xyz, t.y), lerp(p5.xyz - p4.xyz, p7.xyz - p6.xyz, t.y), t.z);
    float3 dv = lerp(x10 - x00, x11 - x01, t.z);
    float3 dw = y1 - y0;

    float3 beyond = u - t;
    positionWS = lerp(y0, y1, t.z) + du * beyond.x + dv * beyond.y + dw * beyond.z;
    // A normal goes with the cofactor matrix of the derivative.
    float3 n = cross(dv, dw) * normal.x + cross(dw, du) * normal.y + cross(du, dv) * normal.z;
    normalWS = n * rsqrt(max(dot(n, n), 1e-30));
}

// The 3 edges of the frame of one voxel corner.
void AvbdSurfaceFrameEdges(uint index, out float3 ex, out float3 ey, out float3 ez)
{
    AvbdSurfaceFrame frame = _AvbdSurfaceCornerFrames[index];
    float4 low = f16tof32(frame.a);          // x.x, x.z, y.y, z.x
    float4 high = f16tof32(frame.a >> 16u);  // x.y, y.x, y.z, z.y
    ex = float3(low.x, high.x, low.y);
    ey = float3(high.y, low.z, high.z);
    ez = float3(low.w, high.w, f16tof32(frame.b));
}

// The normal of the deformation with the edges x, y, z: a normal goes with the cofactor matrix.
float3 AvbdSurfaceCofactorNormal(float3 x, float3 y, float3 z, float3 normal)
{
    float3 n = cross(y, z) * normal.x + cross(z, x) * normal.y + cross(x, y) * normal.z;
    return n * rsqrt(max(dot(n, n), 1e-30));
}

// Whether the normals come from the frames of the corners (AvbdSurfaceSmoothNormal).
bool AvbdSurfaceSmoothLightingOn()
{
    return _AvbdSurfaceSmoothLighting != 0;
}

// The normal of a vertex from the frames of the corners, which voxels that are joined share: the shading is continuous across them.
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

#endif // MCKRILL_AVBD_VOXEL_SURFACE_INCLUDED
