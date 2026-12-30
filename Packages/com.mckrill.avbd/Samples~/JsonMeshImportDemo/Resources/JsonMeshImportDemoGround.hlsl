// The blend of the terrain layers for JsonMeshImportDemoGround.shader. JsonMeshImportDemo.CreateGroundMaterial binds everything.
#ifndef AVBD_DEMO_GROUND_INCLUDED
#define AVBD_DEMO_GROUND_INCLUDED

#if defined(AVBD_GROUND_8_LAYERS)
#define GROUND_LAYERS 8
#else
#define GROUND_LAYERS 4
#endif

Texture2D _Control0, _Control1; // the terrain's alphamaps: the weights of the layers 0 to 3 and 4 to 7
Texture2D _Diffuse0, _Diffuse1, _Diffuse2, _Diffuse3, _Diffuse4, _Diffuse5, _Diffuse6, _Diffuse7;
Texture2D _Normal0, _Normal1, _Normal2, _Normal3, _Normal4, _Normal5, _Normal6, _Normal7;
SamplerState sampler_linear_clamp;
SamplerState sampler_trilinear_repeat_aniso8;

float4 _GroundPosition;  // xyz: the terrain's position
float4 _ControlTiling;   // xy: scale, zw: offset from meters on the terrain to the alphamap's UV
float4 _LayerTiling[8];  // xy: 1 / tile size, zw: tile offset / tile size
float4 _LayerTint[8];    // rgb: the layer's color tint, w: the scale of its normal map (0 = none)
float _LayerCount;

// Adds layer `layer` with the given weight: its color, and its normal in the tangent plane (x along +x, y along +z of the terrain).
void GroundLayer(Texture2D diffuse, Texture2D normalMap, int layer, float weight, float2 meters, float2 dx, float2 dy, inout float3 albedo, inout float2 bump)
{
    float2 scale = _LayerTiling[layer].xy;
    float2 uv = meters * scale + _LayerTiling[layer].zw;
    albedo += diffuse.SampleGrad(sampler_trilinear_repeat_aniso8, uv, dx * scale, dy * scale).rgb * _LayerTint[layer].rgb * weight;
    float4 packed = normalMap.SampleGrad(sampler_trilinear_repeat_aniso8, uv, dx * scale, dy * scale);
    bump += (float2(packed.x * packed.w, packed.y) * 2.0 - 1.0) * (_LayerTint[layer].w * weight); // DXT5nm and two-channel maps alike
}

// The color of the ground at positionWS, and the normal n bent by the layers' normal maps.
void GroundSurface(float3 positionWS, inout float3 n, out float3 albedo)
{
    float2 meters = positionWS.xz - _GroundPosition.xz;
    float2 dx = ddx(meters);
    float2 dy = ddy(meters);
    float2 controlUv = meters * _ControlTiling.xy + _ControlTiling.zw;

    float4 w0 = _Control0.Sample(sampler_linear_clamp, controlUv) * saturate(_LayerCount - float4(0.0, 1.0, 2.0, 3.0));
    float total = dot(w0, 1.0);
#if GROUND_LAYERS == 8
    float4 w1 = _Control1.Sample(sampler_linear_clamp, controlUv) * saturate(_LayerCount - float4(4.0, 5.0, 6.0, 7.0));
    total += dot(w1, 1.0);
#endif
    if (total < 0.001)
    {
        w0 = float4(1.0, 0.0, 0.0, 0.0); // nothing painted: the first layer
        total = 1.0;
    }

    albedo = float3(0.0, 0.0, 0.0);
    float2 bump = float2(0.0, 0.0);
    GroundLayer(_Diffuse0, _Normal0, 0, w0.x, meters, dx, dy, albedo, bump);
    GroundLayer(_Diffuse1, _Normal1, 1, w0.y, meters, dx, dy, albedo, bump);
    GroundLayer(_Diffuse2, _Normal2, 2, w0.z, meters, dx, dy, albedo, bump);
    GroundLayer(_Diffuse3, _Normal3, 3, w0.w, meters, dx, dy, albedo, bump);
#if GROUND_LAYERS == 8
    GroundLayer(_Diffuse4, _Normal4, 4, w1.x, meters, dx, dy, albedo, bump);
    GroundLayer(_Diffuse5, _Normal5, 5, w1.y, meters, dx, dy, albedo, bump);
    GroundLayer(_Diffuse6, _Normal6, 6, w1.z, meters, dx, dy, albedo, bump);
    GroundLayer(_Diffuse7, _Normal7, 7, w1.w, meters, dx, dy, albedo, bump);
#endif
    albedo /= total;
    bump /= total;

    float3 tangent = normalize(cross(n, float3(0.0, 0.0, 1.0)));
    float3 bitangent = cross(tangent, n);
    n = normalize(tangent * bump.x + bitangent * bump.y + n * sqrt(saturate(1.0 - dot(bump, bump))));
}

#endif
