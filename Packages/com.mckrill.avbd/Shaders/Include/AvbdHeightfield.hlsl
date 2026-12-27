#ifndef MCKRILL_AVBD_HEIGHTFIELD_INCLUDED
#define MCKRILL_AVBD_HEIGHTFIELD_INCLUDED

// The terrain of the heightfield body (AVBD_KIND_HEIGHTFIELD): a grid of heights in the body's local frame. Mirrors Runtime/Edits/HeightfieldData.cs, which holds the heights.
//
// There is at most one heightfield body, so its heights are not per-body records: one R32_FLOAT texture, _Heightfield, with a texel per vertex (texel (i, j) is the height of
// vertex (i, j)), and two uniforms that describe the grid, all bound next to the body arrays (AvbdBodyBuffers.BindTo):
//   _HeightfieldGrid:  vertices along x, vertices along z, cell size, origin x
//   _HeightfieldRange: origin z, lowest height, highest height, reach scale
// (the counts are floats). Vertex (i, j) is at the local position (originX + i * cell, height, originZ + j * cell). Inside a cell the surface is the bilinear
// interpolation of its four heights. The height is read with a linear-clamp SampleLevel, which GPUs filter with 8-bit fractions of a cell, so on a slope it moves in steps of up to
// 1/256 of the height difference across the cell. The normal and the ray cast read the texels themselves. The terrain is solid below the surface without a bottom, and does not exist outside the grid. With no heightfield body the vertex counts
// are 0 and the texture is a placeholder that nothing reads.
// The reach scale is the largest 1 / normal.y of the surface (1 for flat ground): the center of a sphere can be that much further than its radius above the surface under it
// and still touch it, which the broadphase has to allow for.
// A kernel that includes this file declares _Heightfield, and the host has to bind it to the kernel.

// The most vertices that the broadphase visits to find the highest point under a footprint; a larger footprint takes the highest vertex of the whole grid.
#define AVBD_HF_MAX_VISITS 256.0

Texture2D<float> _Heightfield;
float4 _HeightfieldGrid;
float4 _HeightfieldRange;
SamplerState sampler_LinearClamp;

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

// The height of the surface at the local position (x, z), by the bilinear filter of the texture: texel (i, j) is at the uv ((i + 0.5) / countX, (j + 0.5) / countZ). False outside
// the grid (and for a NaN). HeightfieldData.TrySampleFiltered is the same arithmetic, with the 8-bit fractions of the filter.
bool AvbdHfHeight(HfGrid g, float x, float z, out float height)
{
    height = 0.0;
    float u = (x - g.origin.x) / g.cell;
    float v = (z - g.origin.y) / g.cell;
    if (!(u >= 0.0 && u <= g.countX - 1.0 && v >= 0.0 && v <= g.countZ - 1.0))
        return false;
    height = _Heightfield.SampleLevel(sampler_LinearClamp, (float2(u, v) + 0.5) / float2(g.countX, g.countZ), 0.0);
    return true;
}

// The unit normal (pointing up) of the surface at (x, z), a position inside the grid: the gradient of the bilinear patch of the cell there, from its four texels.
float3 AvbdHfNormal(HfGrid g, float x, float z)
{
    float u = (x - g.origin.x) / g.cell;
    float v = (z - g.origin.y) / g.cell;
    float iu = clamp(floor(u), 0.0, g.countX - 2.0);
    float iv = clamp(floor(v), 0.0, g.countZ - 2.0);
    float fu = u - iu;
    float fv = v - iv;
    // Gathered at the corner that the texels (iu .. iu + 1, iv .. iv + 1) share: x = (iu, iv + 1), y = (iu + 1, iv + 1), z = (iu + 1, iv), w = (iu, iv).
    float4 q = _Heightfield.GatherRed(sampler_LinearClamp, (float2(iu, iv) + 1.0) / float2(g.countX, g.countZ));
    float dx = lerp(q.z - q.w, q.y - q.x, fv) / g.cell;
    float dz = lerp(q.x - q.w, q.y - q.z, fu) / g.cell;
    return normalize(float3(-dx, 1.0, -dz));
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
