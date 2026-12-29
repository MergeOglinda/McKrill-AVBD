#ifndef MCKRILL_AVBD_HEIGHTFIELD_INCLUDED
#define MCKRILL_AVBD_HEIGHTFIELD_INCLUDED

// The terrain of the heightfield body (AVBD_KIND_HEIGHTFIELD): a grid of heights in the body's local frame. Mirrors Runtime/Edits/HeightfieldData.cs, which holds the heights.
//
// There is at most one heightfield body, so its heights are not per-body records: one R32_FLOAT texture, _Heightfield, with a texel per vertex (texel (i, j) is the height of
// vertex (i, j)), and two uniforms that describe the grid, all bound next to the body arrays (AvbdBodyBuffers.BindTo):
//   _HeightfieldGrid:  vertices along x, vertices along z, cell size along x, cell size along z
//   _HeightfieldRange: origin x, origin z, highest height, reach scale
// (the counts are floats). Vertex (i, j) is at the local position (originX + i * cellX, height, originZ + j * cellZ). Every cell is two flat triangles, split by the diagonal from
// vertex (i, j) to vertex (i + 1, j + 1), which are the triangles of a Unity terrain. The heights are read as texels (Load, no filtering) and the normal is that of the triangle,
// so the collision, the ray cast and HeightfieldData.TrySample see the same surface. The terrain is solid below the surface without a bottom, and does not exist outside the grid.
// With no heightfield body the vertex counts are 0 and the texture is a placeholder that nothing reads.
// The reach scale is the largest 1 / normal.y of the triangles (1 for flat ground): the center of a sphere can be that much further than its radius above the surface under it
// and still touch it, which the broadphase has to allow for.
// A kernel that includes this file declares the texture, and the host has to bind it if the kernel reads it.

// The most vertices that the broadphase visits to find the highest point under a footprint; a larger footprint takes the highest vertex of the whole grid.
#define AVBD_HF_MAX_VISITS 256.0

Texture2D<float> _Heightfield;
float4 _HeightfieldGrid;
float4 _HeightfieldRange;

struct HfGrid
{
    float countX;
    float countZ;
    float2 cell;
    float2 origin;
    float maxHeight;
    float reach;
};

HfGrid AvbdHfLoad()
{
    HfGrid g;
    g.countX = _HeightfieldGrid.x;
    g.countZ = _HeightfieldGrid.y;
    g.cell = _HeightfieldGrid.zw;
    g.origin = _HeightfieldRange.xy;
    g.maxHeight = _HeightfieldRange.z;
    g.reach = _HeightfieldRange.w;
    return g;
}

// The height of vertex (i, j), as floats that are whole numbers.
float AvbdHfVertex(HfGrid g, float i, float j)
{
    return _Heightfield.Load(int3((int)i, (int)j, 0));
}

// The surface at the local position (x, z): its height and the unit normal (pointing up) of the triangle there. False outside the grid (and for a NaN).
// HeightfieldData.TrySample is the same arithmetic.
bool AvbdHfSample(HfGrid g, float x, float z, out float height, out float3 normal)
{
    height = 0.0;
    normal = float3(0.0, 1.0, 0.0);
    float u = (x - g.origin.x) / g.cell.x;
    float v = (z - g.origin.y) / g.cell.y;
    if (!(u >= 0.0 && u <= g.countX - 1.0 && v >= 0.0 && v <= g.countZ - 1.0))
        return false;

    float i = min(floor(u), g.countX - 2.0);
    float j = min(floor(v), g.countZ - 2.0);
    float fu = u - i;
    float fv = v - j;
    float h00 = AvbdHfVertex(g, i, j);
    float h11 = AvbdHfVertex(g, i + 1.0, j + 1.0);
    float2 rise; // of the triangle, across a whole cell along x and along z
    if (fu > fv)
    {
        float h10 = AvbdHfVertex(g, i + 1.0, j);
        rise = float2(h10 - h00, h11 - h10);
    }
    else
    {
        float h01 = AvbdHfVertex(g, i, j + 1.0);
        rise = float2(h11 - h01, h01 - h00);
    }
    height = h00 + rise.x * fu + rise.y * fv;
    float2 slope = rise / g.cell;
    normal = normalize(float3(-slope.x, 1.0, -slope.y));
    return true;
}

// An upper bound of the surface over the box [xMin, xMax] x [zMin, zMax] (local): the highest vertex of the cells that it touches, or the highest vertex of the grid if that
// is more than AVBD_HF_MAX_VISITS vertices. A box that misses the grid gives a very low number. The same as HeightfieldData.MaxOver.
float AvbdHfMaxOver(HfGrid g, float xMin, float xMax, float zMin, float zMax)
{
    float i0 = max(floor((xMin - g.origin.x) / g.cell.x), 0.0);
    float i1 = min(floor((xMax - g.origin.x) / g.cell.x) + 1.0, g.countX - 1.0);
    float j0 = max(floor((zMin - g.origin.y) / g.cell.y), 0.0);
    float j1 = min(floor((zMax - g.origin.y) / g.cell.y) + 1.0, g.countZ - 1.0);
    if (i0 > i1 || j0 > j1)
        return -3.0e38;
    if (!((i1 - i0 + 1.0) * (j1 - j0 + 1.0) <= AVBD_HF_MAX_VISITS))
        return g.maxHeight;

    float top = -3.0e38;
    [loop]
    for (float j = j0; j <= j1; j += 1.0)
    {
        [loop]
        for (float i = i0; i <= i1; i += 1.0)
            top = max(top, AvbdHfVertex(g, i, j));
    }
    return top;
}

#endif // MCKRILL_AVBD_HEIGHTFIELD_INCLUDED
