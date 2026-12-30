// The demo's own drawing of the ground (JsonMeshImportDemo.demoGroundRendering): a mesh of the terrain's heights in world space, colored with the layers of
// the Unity terrain. The layers' diffuse textures (with their tint) and normal maps are blended by the terrain's alphamaps, with each layer's tile size and
// offset, as the terrain does. Mask maps, smoothness, metallic and height-based blending are not used: the lighting is the one of the demo's objects (ambient
// plus one directional light). The Universal Render Pipeline SubShader casts and receives the shadows of the main light. At most 8 layers.
Shader "McKrill/AVBD Demo Ground"
{
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" "RenderPipeline" = "UniversalPipeline" }

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode" = "UniversalForward" }

            Cull Back
            ZWrite On
            ZTest LEqual

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_fragment _ AVBD_GROUND_8_LAYERS
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdUrpShadows.hlsl"
            #include "JsonMeshImportDemoGround.hlsl"

            float4 _LightDirection; // xyz: unit vector towards the light
            float4 _LightColor;
            float4 _AmbientColor;

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 normalWS : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                float4 shadowCoord : TEXCOORD2;
            };

            Varyings Vert(float3 vertex : POSITION, float3 normal : NORMAL)
            {
                Varyings o;
                o.positionCS = TransformWorldToHClip(vertex); // the vertices are in world space
                o.normalWS = normal;
                o.positionWS = vertex;
                o.shadowCoord = AvbdVertexShadowCoord(vertex, o.positionCS);
                return o;
            }

            float4 Frag(Varyings i) : SV_Target
            {
                float3 n = normalize(i.normalWS);
                float3 albedo;
                GroundSurface(i.positionWS, n, albedo);
                float shadow = AvbdMainLightShadow(i.positionWS, i.shadowCoord);
                float3 light = _AmbientColor.rgb * (0.75 + 0.25 * n.y) + _LightColor.rgb * (saturate(dot(n, _LightDirection.xyz)) * shadow);
                return float4(albedo * light, 1.0);
            }
            ENDHLSL
        }

        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }

            Cull Back
            ZWrite On
            ZTest LEqual
            ColorMask 0

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            #define AVBD_SHADOW_CASTER_PASS
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdUrpShadows.hlsl"

            float4 Vert(float3 vertex : POSITION, float3 normal : NORMAL) : SV_POSITION
            {
                return AvbdShadowCasterClip(vertex, normal);
            }

            half4 Frag() : SV_Target
            {
                return half4(0.0, 0.0, 0.0, 0.0);
            }
            ENDHLSL
        }
    }

    // The built-in pipeline: no shadows, as for the demo's objects.
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }

        Pass
        {
            Cull Back
            ZWrite On
            ZTest LEqual

            CGPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_fragment _ AVBD_GROUND_8_LAYERS

            #include "UnityCG.cginc"
            #include "JsonMeshImportDemoGround.hlsl"

            float4 _LightDirection; // xyz: unit vector towards the light
            float4 _LightColor;
            float4 _AmbientColor;

            struct Varyings
            {
                float4 position : SV_POSITION;
                float3 normalWS : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
            };

            Varyings Vert(float3 vertex : POSITION, float3 normal : NORMAL)
            {
                Varyings o;
                o.position = mul(UNITY_MATRIX_VP, float4(vertex, 1.0));
                o.normalWS = normal;
                o.positionWS = vertex;
                return o;
            }

            float4 Frag(Varyings i) : SV_Target
            {
                float3 n = normalize(i.normalWS);
                float3 albedo;
                GroundSurface(i.positionWS, n, albedo);
                float3 light = _AmbientColor.rgb * (0.75 + 0.25 * n.y) + _LightColor.rgb * saturate(dot(n, _LightDirection.xyz));
                return float4(albedo * light, 1.0);
            }
            ENDCG
        }
    }

    Fallback Off
}
