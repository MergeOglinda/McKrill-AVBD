#ifndef MCKRILL_AVBD_HEIGHTFIELD_INCLUDED
#define MCKRILL_AVBD_HEIGHTFIELD_INCLUDED

// The terrain of the heightfield body (AVBD_KIND_HEIGHTFIELD): a grid of heights in the body's local frame. Mirrors Runtime/Edits/HeightfieldData.cs, which builds the buffer.
//
// There is at most one heightfield body, so its heights are not per-body records: one R32_FLOAT texture, _Heightfield, with a texel per vertex (texel (i, j) is the height of
// vertex (i, j)), and two uniforms that describe the grid, all bound next to the body arrays (AvbdBodyBuffers.BindTo):
//   _HeightfieldGrid:  vertices along x, vertices along z, cell size, origin x
//   _HeightfieldRange: origin z, lowest height, highest height, reach scale
// (the counts are floats). Vertex (i, j) is at the local position (originX + i * cell, height, originZ + j * cell). A cell is two triangles, split along the diagonal from
// vertex (i + 1, j) to vertex (i, j + 1). The terrain is solid below the surface without a bottom, and does not exist outside the grid. With no heightfield body the vertex counts
// are 0 and the texture is a placeholder that nothing reads.
// The reach scale is the largest 1 / normal.y of any triangle (1 for flat ground): the center of a sphere can be that much further than its radius above a triangle's plane in y
// and still touch it, which the broadphase has to allow for.
// A kernel that includes this file declares _Heightfield, and the host has to bind it to the kernel.

// The most vertices that the broadphase visits to find the highest point under a footprint; a larger footprint takes the highest vertex of the whole grid.
#define AVBD_HF_MAX_VISITS 256.0

Texture2D<float> _Heightfield;
float4 _HeightfieldGrid;
float4 _HeightfieldRange;

struct HfGrid
{
    float countX;
    float countZ;
    float cell;
    float2 origin;
    float minHeight;
    float maxHeight;
    float reach;
};

HfGrid AvbdHfLoad()
{
    HfGrid g;
    g.countX = _HeightfieldGrid.x;
    g.countZ = _HeightfieldGrid.y;
    g.cell = _HeightfieldGrid.z;
    g.origin = float2(_HeightfieldGrid.w, _HeightfieldRange.x);
    g.minHeight = _HeightfieldRange.y;
    g.maxHeight = _HeightfieldRange.z;
    g.reach = _HeightfieldRange.w;
    return g;
}

// The height of vertex (i, j), as floats that are whole numbers.
float AvbdHfVertex(HfGrid g, float i, float j)
{
    return _Heightfield.Load(int3((int)i, (int)j, 0));
}

// The surface at the local position (x, z): its height and the unit normal of the triangle there (pointing up). False outside the grid (and for a NaN). The same arithmetic as
// HeightfieldData.TrySample.
bool AvbdHfSample(HfGrid g, float x, float z, out float height, out float3 normal)
{
    height = 0.0;
    normal = float3(0.0, 1.0, 0.0);
    float u = (x - g.origin.x) / g.cell;
    float v = (z - g.origin.y) / g.cell;
    float maxU = g.countX - 1.0;
    float maxV = g.countZ - 1.0;
    if (!(u >= 0.0 && u <= maxU && v >= 0.0 && v <= maxV))
        return false;

    float iu = min(floor(u), maxU - 1.0);
    float iv = min(floor(v), maxV - 1.0);
    float fu = u - iu;
    float fv = v - iv;
    float h00 = AvbdHfVertex(g, iu, iv);
    float h10 = AvbdHfVertex(g, iu + 1.0, iv);
    float h01 = AvbdHfVertex(g, iu, iv + 1.0);
    float h11 = AvbdHfVertex(g, iu + 1.0, iv + 1.0);

    float dx;
    float dz;
    if (fu + fv <= 1.0)
    {
        height = h00 + fu * (h10 - h00) + fv * (h01 - h00);
        dx = (h10 - h00) / g.cell;
        dz = (h01 - h00) / g.cell;
    }
    else
    {
        height = h11 + (1.0 - fu) * (h01 - h11) + (1.0 - fv) * (h10 - h11);
        dx = (h11 - h01) / g.cell;
        dz = (h11 - h10) / g.cell;
    }
    normal = normalize(float3(-dx, 1.0, -dz));
    return true;
}

// An upper bound of the surface over the box [xMin, xMax] x [zMin, zMax] (local): the highest vertex of the cells that it touches, or the highest vertex of the grid if that
// is more than AVBD_HF_MAX_VISITS vertices. A box that misses the grid gives a very low number. The same as HeightfieldData.MaxOver.
float AvbdHfMaxOver(HfGrid g, float xMin, float xMax, float zMin, float zMax)
{
    float i0 = max(floor((xMin - g.origin.x) / g.cell), 0.0);
    float i1 = min(floor((xMax - g.origin.x) / g.cell) + 1.0, g.countX - 1.0);
    float j0 = max(floor((zMin - g.origin.y) / g.cell), 0.0);
    float j1 = min(floor((zMax - g.origin.y) / g.cell) + 1.0, g.countZ - 1.0);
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
