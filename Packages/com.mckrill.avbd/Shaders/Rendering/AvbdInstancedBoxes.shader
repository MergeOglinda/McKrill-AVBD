Shader "McKrill/AVBD Instanced Boxes"
{
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" "RenderPipeline" = "UniversalPipeline" }

        HLSLINCLUDE
            struct AvbdPose
            {
                float4 position;
                float4 rotation;
                float4 startPosition;
                float4 startRotation;
            };

            struct AvbdInstance
            {
                uint slot;
                float sizeX;
                float sizeY;
                float sizeZ;
                float4 color;
            };

            StructuredBuffer<AvbdPose> _Poses;
            StructuredBuffer<AvbdInstance> _Instances;

            float3 AvbdRotate(float4 q, float3 v)
            {
                return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
            }

        #if defined(AVBD_VOXEL_SURFACE)
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdVoxelSurface.hlsl"
        #endif

            bool AvbdPlaceBox(uint instanceId, uint vertexId, float3 vertex, float3 normal, out float3 positionWS, out float3 normalWS, out float4 color)
            {
                AvbdInstance instance = _Instances[instanceId];
                float3 local = vertex * float3(instance.sizeX, instance.sizeY, instance.sizeZ);
                color = instance.color;

        #if defined(AVBD_VOXEL_SURFACE)
                uint voxel = _AvbdVoxelOfSlot[instance.slot];
                if (voxel != AVBD_SURFACE_NO_VOXEL && _AvbdSurfaceBoxVertexCount != 0)
                {
                    [branch] if (instance.sizeX <= 0.0 || AvbdSurfaceFaceHidden(voxel, 8u + AvbdSurfaceBoxFace(normal)))
                    {
                        positionWS = float3(0.0, 0.0, 0.0);
                        normalWS = normal;
                        return false;
                    }
                    AvbdSurfaceReadVertex(_AvbdSurfaceBoxVertices[voxel * (uint)_AvbdSurfaceBoxVertexCount + vertexId], positionWS, normalWS);
                    return true;
                }
        #endif

                AvbdPose pose = _Poses[instance.slot];
                positionWS = AvbdRotate(pose.rotation, local) + pose.position.xyz;
                normalWS = AvbdRotate(pose.rotation, normal);
                return true;
            }
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode" = "UniversalForward" }

            Cull Back
            ZWrite On
            ZTest LEqual

            HLSLPROGRAM
            #pragma use_dxc d3d12
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_vertex _ AVBD_VOXEL_SURFACE
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdUrpShadows.hlsl"

            float4 _LightDirection;
            float4 _LightColor;
            float4 _AmbientColor;

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 normalWS : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                float4 shadowCoord : TEXCOORD2;
                float4 color : COLOR0;
            };

            Varyings Vert(float4 vertex : POSITION, float3 normal : NORMAL, uint instanceId : SV_InstanceID, uint vertexId : SV_VertexID)
            {
                float3 positionWS;
                float3 normalWS;
                float4 color;
                bool visible = AvbdPlaceBox(instanceId, vertexId, vertex.xyz, normal, positionWS, normalWS, color);

                Varyings o;
                o.positionCS = visible ? TransformWorldToHClip(positionWS) : float4(0.0, 0.0, 0.0, 0.0);
                o.normalWS = normalWS;
                o.positionWS = positionWS;
                o.shadowCoord = AvbdVertexShadowCoord(positionWS, o.positionCS);
                o.color = color;
                return o;
            }

            float4 Frag(Varyings i) : SV_Target
            {
                float3 n = normalize(i.normalWS);
                float shadow = AvbdMainLightShadow(i.positionWS, i.shadowCoord);
                float3 light = _AmbientColor.rgb * (0.75 + 0.25 * n.y) + _LightColor.rgb * (saturate(dot(n, _LightDirection.xyz)) * shadow);
                return float4(i.color.rgb * light, 1.0);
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
            #pragma use_dxc d3d12
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_vertex _ AVBD_VOXEL_SURFACE
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            #define AVBD_SHADOW_CASTER_PASS
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdUrpShadows.hlsl"

            float4 Vert(float4 vertex : POSITION, float3 normal : NORMAL, uint instanceId : SV_InstanceID, uint vertexId : SV_VertexID) : SV_POSITION
            {
                float3 positionWS;
                float3 normalWS;
                float4 color;
                if (!AvbdPlaceBox(instanceId, vertexId, vertex.xyz, normal, positionWS, normalWS, color))
                    return float4(0.0, 0.0, 0.0, 0.0);
                return AvbdShadowCasterClip(positionWS, normalWS);
            }

            half4 Frag() : SV_Target
            {
                return half4(0.0, 0.0, 0.0, 0.0);
            }
            ENDHLSL
        }
    }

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
            #pragma multi_compile_vertex _ AVBD_VOXEL_SURFACE

            #include "UnityCG.cginc"
        #if defined(AVBD_VOXEL_SURFACE)
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdVoxelSurface.hlsl"
        #endif

            struct Pose
            {
                float4 position;
                float4 rotation;
                float4 startPosition;
                float4 startRotation;
            };

            struct Instance
            {
                uint slot;
                float sizeX;
                float sizeY;
                float sizeZ;
                float4 color;
            };

            StructuredBuffer<Pose> _Poses;
            StructuredBuffer<Instance> _Instances;

            float4 _LightDirection;
            float4 _LightColor;
            float4 _AmbientColor;

            struct Varyings
            {
                float4 position : SV_POSITION;
                float3 normal : TEXCOORD0;
                float4 color : COLOR0;
            };

            float3 Rotate(float4 q, float3 v)
            {
                return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
            }

            Varyings Vert(float4 vertex : POSITION, float3 normal : NORMAL, uint instanceId : SV_InstanceID, uint vertexId : SV_VertexID)
            {
                Instance instance = _Instances[instanceId];
                Pose pose = _Poses[instance.slot];

                float3 local = vertex.xyz * float3(instance.sizeX, instance.sizeY, instance.sizeZ);
                float3 world = Rotate(pose.rotation, local) + pose.position.xyz;
                float3 worldNormal = Rotate(pose.rotation, normal);
                bool visible = true;
        #if defined(AVBD_VOXEL_SURFACE)
                uint voxel = _AvbdVoxelOfSlot[instance.slot];
                if (voxel != AVBD_SURFACE_NO_VOXEL && _AvbdSurfaceBoxVertexCount != 0)
                {
                    visible = instance.sizeX > 0.0 && !AvbdSurfaceFaceHidden(voxel, 8u + AvbdSurfaceBoxFace(normal));
                    if (visible)
                        AvbdSurfaceReadVertex(_AvbdSurfaceBoxVertices[voxel * (uint)_AvbdSurfaceBoxVertexCount + vertexId], world, worldNormal);
                }
        #endif

                Varyings o;
                o.position = visible ? mul(UNITY_MATRIX_VP, float4(world, 1.0)) : float4(0.0, 0.0, 0.0, 0.0);
                o.normal = worldNormal;
                o.color = instance.color;
                return o;
            }

            float4 Frag(Varyings i) : SV_Target
            {
                float3 n = normalize(i.normal);
                float3 light = _AmbientColor.rgb * (0.75 + 0.25 * n.y) + _LightColor.rgb * saturate(dot(n, _LightDirection.xyz));
                return float4(i.color.rgb * light, 1.0);
            }
            ENDCG
        }
    }

    Fallback Off
}
