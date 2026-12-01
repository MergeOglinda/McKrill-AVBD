#ifndef MCKRILL_AVBD_URP_SHADOWS_INCLUDED
#define MCKRILL_AVBD_URP_SHADOWS_INCLUDED

// Shadows for the draw shaders (AvbdInstancedBoxes, AvbdBlockChunks) in the Universal Render Pipeline. Include it after URP's Core.hlsl and Lighting.hlsl.
//
// Casting: a pass with LightMode "ShadowCaster" defines AVBD_SHADOW_CASTER_PASS before including this file and returns AvbdShadowCasterClip(world position,
// world normal) as its clip position. URP sets _LightDirection (the unit vector towards the light) and _ShadowBias for every shadow map slice, and
// _LightPosition for a spot or point light.
//
// Receiving: the lit pass takes AvbdVertexShadowCoord in the vertex shader and AvbdMainLightShadow in the fragment shader. The result is 1 where the main
// light reaches the point and 0 where it is in shadow (soft near the edge, faded out at the shadow distance), and 1 when the main light casts no shadows.
// Only the main light is looked up, as the draw shaders have only one light. The lit pass needs these keywords:
//   #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
//   #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH

#if defined(AVBD_SHADOW_CASTER_PASS)

float3 _LightDirection;
float3 _LightPosition;

float4 AvbdShadowCasterClip(float3 positionWS, float3 normalWS)
{
#if defined(_CASTING_PUNCTUAL_LIGHT_SHADOW)
    float3 lightDirectionWS = normalize(_LightPosition - positionWS);
#else
    float3 lightDirectionWS = _LightDirection;
#endif

    float4 positionCS = TransformWorldToHClip(ApplyShadowBias(positionWS, normalWS, lightDirectionWS));

    // Keep what is in front of the light's near plane: it still has to shadow what is behind it.
#if UNITY_REVERSED_Z
    positionCS.z = min(positionCS.z, UNITY_NEAR_CLIP_VALUE);
#else
    positionCS.z = max(positionCS.z, UNITY_NEAR_CLIP_VALUE);
#endif
    return positionCS;
}

#else

// The shadow coordinate of a vertex. With cascades it is computed per pixel instead (the cascade can change inside a triangle, and the ground is one big
// quad), so this one is not used then.
float4 AvbdVertexShadowCoord(float3 positionWS, float4 positionCS)
{
    VertexPositionInputs inputs;
    inputs.positionWS = positionWS;
    inputs.positionVS = float3(0.0, 0.0, 0.0);
    inputs.positionCS = positionCS;
    inputs.positionNDC = float4(0.0, 0.0, 0.0, 0.0);
    return GetShadowCoord(inputs);
}

half AvbdMainLightShadow(float3 positionWS, float4 vertexShadowCoord)
{
#if defined(_MAIN_LIGHT_SHADOWS) || defined(_MAIN_LIGHT_SHADOWS_CASCADE) || defined(_MAIN_LIGHT_SHADOWS_SCREEN)
    #if defined(_MAIN_LIGHT_SHADOWS_CASCADE)
        float4 shadowCoord = TransformWorldToShadowCoord(positionWS);
    #else
        float4 shadowCoord = vertexShadowCoord;
    #endif
    half shadow = MainLightRealtimeShadow(shadowCoord);
    return lerp(shadow, half(1.0), GetMainLightShadowFade(positionWS)); // fades out towards the shadow distance
#else
    return half(1.0);
#endif
}

#endif

#endif
