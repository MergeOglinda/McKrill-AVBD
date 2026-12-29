#ifndef MCKRILL_AVBD_HEIGHTFIELD_INCLUDED
#define MCKRILL_AVBD_HEIGHTFIELD_INCLUDED

#define AVBD_HF_MAX_VISITS 256.0

Texture2D<float> _Heightfield;
Texture2D<float2> _HeightfieldSlopes;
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

float AvbdHfVertex(HfGrid g, float i, float j)
{
    return _Heightfield.Load(int3((int)i, (int)j, 0));
}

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

float3 AvbdHfNormal(HfGrid g, float x, float z)
{
    float2 uv = (float2(x - g.origin.x, z - g.origin.y) / g.cell + 0.5) / float2(g.countX, g.countZ);
    float2 slope = _HeightfieldSlopes.SampleLevel(sampler_LinearClamp, uv, 0.0);
    return normalize(float3(-slope.x, 1.0, -slope.y));
}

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

#endif
