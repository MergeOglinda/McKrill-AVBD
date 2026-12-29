#ifndef MCKRILL_AVBD_URP_SHADOWS_INCLUDED
#define MCKRILL_AVBD_URP_SHADOWS_INCLUDED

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

#if UNITY_REVERSED_Z
    positionCS.z = min(positionCS.z, UNITY_NEAR_CLIP_VALUE);
#else
    positionCS.z = max(positionCS.z, UNITY_NEAR_CLIP_VALUE);
#endif
    return positionCS;
}

#else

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
    return lerp(shadow, half(1.0), GetMainLightShadowFade(positionWS));
#else
    return half(1.0);
#endif
}

#endif

#endif
