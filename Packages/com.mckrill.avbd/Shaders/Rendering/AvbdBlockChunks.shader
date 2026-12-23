// Draws the smooth surface pieces ("chunks") of blocks straight from the solver's body state buffer, in one draw call for all blocks.
//
// A chunk is a closed piece of the smooth surface of an object that belongs to one block (see Tools/Voxelize/smooth_chunks.py). All chunks are in one
// mesh. Every vertex has its position and normal relative to the center of its block, and the number of its block (a 32-bit integer in TEXCOORD0). The
// vertex shader reads _Instances[block] (the body slot and the color of the block, the same 32 B record as AvbdInstancedBoxes; the sizes are not used)
// and then _Poses[slot] (the pose the solver wrote), and moves the vertex rigidly with the body: rotation, then translation. A block that breaks off an
// object takes its chunk with it. Draw it with Graphics.RenderMeshPrimitives(params, mesh, 0) and bind the two buffers on the material.
//
// The lighting is the one of AvbdInstancedBoxes (one fixed directional light plus ambient), so chunks and plain boxes match, and as there the Universal
// Render Pipeline SubShader casts and receives the shadows of the main light (the other SubShader, for the built-in pipeline, does neither; see
// AvbdInstancedBoxes for what the draw has to ask for). The colors in _Instances are the final colors: convert them to linear first when the project
// uses the linear color space.
//
// With the keyword AVBD_VOXEL_SURFACE (set by AvbdVoxelSurface.Bind) the chunk of a voxel of a surface is deformed to the corners that the voxel shares with
// its neighbors (Include/AvbdVoxelSurface.hlsl), so the chunks of joined voxels stay one surface when the voxels move against each other.
Shader "McKrill/AVBD Block Chunks"
{
    // The Universal Render Pipeline: the same drawing, with shadows from the main light (see Include/AvbdUrpShadows.hlsl). The names carry the prefix Avbd so
    // that they cannot clash with URP's own.
    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" "RenderPipeline" = "UniversalPipeline" }

        HLSLINCLUDE
            struct AvbdPose
            {
                float4 position;
                float4 rotation; // x, y, z, w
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

            // The world position and normal and the color of a vertex of the chunk of the block with the number block. smoothNormal: the normal is shaded with
            // (false in the shadow pass, where it only feeds the bias); it makes a difference for a voxel of a surface only.
            void AvbdPlaceChunkVertex(uint block, float3 vertex, float3 normal, bool smoothNormal, out float3 positionWS, out float3 normalWS, out float4 color)
            {
                AvbdInstance instance = _Instances[block];
                color = instance.color;

        #if defined(AVBD_VOXEL_SURFACE)
                uint voxel = _AvbdVoxelOfSlot[instance.slot];
                if (voxel != AVBD_SURFACE_NO_VOXEL)
                {
                    float3 u;
                    AvbdSurfaceVertex(voxel, vertex, normal, positionWS, normalWS, u);
                    if (smoothNormal)
                        normalWS = AvbdSurfaceSmoothNormal(voxel, u, normal);
                    return;
                }
        #endif

                AvbdPose pose = _Poses[instance.slot];
                positionWS = AvbdRotate(pose.rotation, vertex) + pose.position.xyz;
                normalWS = AvbdRotate(pose.rotation, normal); // a rigid motion: the normal needs only the rotation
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
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_vertex _ AVBD_VOXEL_SURFACE
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdUrpShadows.hlsl"

            float4 _LightDirection; // xyz: unit vector towards the light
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

            Varyings Vert(float3 vertex : POSITION, float3 normal : NORMAL, uint block : TEXCOORD0)
            {
                float3 positionWS;
                float3 normalWS;
                float4 color;
                AvbdPlaceChunkVertex(block, vertex, normal, true, positionWS, normalWS, color);

                Varyings o;
                o.positionCS = TransformWorldToHClip(positionWS);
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
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_vertex _ AVBD_VOXEL_SURFACE
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            #define AVBD_SHADOW_CASTER_PASS
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdUrpShadows.hlsl"

            float4 Vert(float3 vertex : POSITION, float3 normal : NORMAL, uint block : TEXCOORD0) : SV_POSITION
            {
                float3 positionWS;
                float3 normalWS;
                float4 color;
                AvbdPlaceChunkVertex(block, vertex, normal, false, positionWS, normalWS, color);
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

            // The first two float4 of the 64 B body state record (the other two are not read here).
            struct Pose
            {
                float4 position;
                float4 rotation; // x, y, z, w
                float4 startPosition;
                float4 startRotation;
            };

            // 32 B, as in AvbdInstancedBoxes.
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

            float4 _LightDirection; // xyz: unit vector towards the light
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

            Varyings Vert(float3 vertex : POSITION, float3 normal : NORMAL, uint block : TEXCOORD0)
            {
                Instance instance = _Instances[block];
                Pose pose = _Poses[instance.slot];

                float3 world = Rotate(pose.rotation, vertex) + pose.position.xyz;
                float3 worldNormal = Rotate(pose.rotation, normal); // a rigid motion: the normal needs only the rotation
        #if defined(AVBD_VOXEL_SURFACE)
                uint voxel = _AvbdVoxelOfSlot[instance.slot];
                if (voxel != AVBD_SURFACE_NO_VOXEL)
                {
                    float3 u;
                    AvbdSurfaceVertex(voxel, vertex, normal, world, worldNormal, u);
                    worldNormal = AvbdSurfaceSmoothNormal(voxel, u, normal);
                }
        #endif

                Varyings o;
                o.position = mul(UNITY_MATRIX_VP, float4(world, 1.0));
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
