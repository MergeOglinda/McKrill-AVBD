// Draws boxes straight from the solver's body state buffer: one instance per box, no readback, no per-box object.
//
// The vertex shader reads, for instance i, _Instances[i] (the body slot, the size of the box and its color) and then _Poses[slot] (the pose the
// solver wrote: position and rotation, the first two float4 of a body state record, see the design doc, section 3). The mesh is a unit cube
// (-0.5 to 0.5). Draw it with Graphics.RenderMeshPrimitives(params, mesh, 0, instanceCount) and bind the two buffers on the material.
//
// The shader is plain unlit-style code with one fixed directional light plus ambient. It has two SubShaders. The one for the Universal Render Pipeline
// has a lit pass (UniversalForward) and a ShadowCaster pass: the boxes cast shadows, and receive the shadows of the main light, which only darken the
// directional term, so with no shadow it renders as the other one. The other SubShader, for the built-in pipeline, has one pass with no LightMode tag,
// no shadow pass, and it receives no shadows. The draw has to ask for them: RenderParams.shadowCastingMode = On, receiveShadows = true. The colors
// in _Instances are the final colors: convert them to linear first when the project uses the linear color space.
//
// With the keyword AVBD_VOXEL_SURFACE (set by AvbdVoxelSurface.Bind) a box that is a voxel of a surface is drawn as the cube deformed to the corners that it
// shares with its neighbors (Include/AvbdVoxelSurface.hlsl); the other boxes are drawn as without it. Such a box fills its whole cell (the gap between voxels
// is closed; a box of size 0 stays one), and its faces against voxels that are joined to it are left out.
Shader "McKrill/AVBD Instanced Boxes"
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

            // The world position and normal and the color of a vertex of the box with the instance number instanceId. smoothNormal: the normal is shaded with
            // (false in the shadow pass, where it only feeds the bias); it makes a difference for a voxel of a surface only. Returns false for a vertex of a face
            // that is left out: the caller puts it at one point.
            bool AvbdPlaceBox(uint instanceId, float3 vertex, float3 normal, bool smoothNormal, out float3 positionWS, out float3 normalWS, out float4 color)
            {
                AvbdInstance instance = _Instances[instanceId];
                float3 local = vertex * float3(instance.sizeX, instance.sizeY, instance.sizeZ);
                color = instance.color;

        #if defined(AVBD_VOXEL_SURFACE)
                uint voxel = _AvbdVoxelOfSlot[instance.slot];
                if (voxel != AVBD_SURFACE_NO_VOXEL)
                {
                    [branch] if (AvbdSurfaceFaceHidden(voxel, 8u + AvbdSurfaceBoxFace(normal)))
                    {
                        positionWS = float3(0.0, 0.0, 0.0);
                        normalWS = normal;
                        return false;
                    }
                    // The whole cell, so that the faces that two joined voxels leave out leave no hole. A block that is drawn as a chunk has size 0.
                    local = vertex * (instance.sizeX > 0.0 ? AvbdSurfaceCellSize(voxel) : 0.0);
                    float3 u;
                    AvbdSurfaceVertex(voxel, local, normal, positionWS, normalWS, u);
                    if (smoothNormal && AvbdSurfaceSmoothLightingOn())
                        normalWS = AvbdSurfaceSmoothNormal(voxel, u, normal);
                    return true;
                }
        #endif

                AvbdPose pose = _Poses[instance.slot];
                positionWS = AvbdRotate(pose.rotation, local) + pose.position.xyz;
                normalWS = AvbdRotate(pose.rotation, normal); // a rigid motion and a box: the normal needs only the rotation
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

            Varyings Vert(float4 vertex : POSITION, float3 normal : NORMAL, uint instanceId : SV_InstanceID)
            {
                float3 positionWS;
                float3 normalWS;
                float4 color;
                bool visible = AvbdPlaceBox(instanceId, vertex.xyz, normal, true, positionWS, normalWS, color);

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
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_vertex _ AVBD_VOXEL_SURFACE
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            #define AVBD_SHADOW_CASTER_PASS
            #include "Packages/com.mckrill.avbd/Shaders/Include/AvbdUrpShadows.hlsl"

            float4 Vert(float4 vertex : POSITION, float3 normal : NORMAL, uint instanceId : SV_InstanceID) : SV_POSITION
            {
                float3 positionWS;
                float3 normalWS;
                float4 color;
                if (!AvbdPlaceBox(instanceId, vertex.xyz, normal, false, positionWS, normalWS, color))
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

            // The first two float4 of the 64 B body state record (the other two, the pose at the start of the step, are not read here).
            struct Pose
            {
                float4 position;
                float4 rotation; // x, y, z, w
                float4 startPosition;
                float4 startRotation;
            };

            // 32 B: only 4-byte scalars before the float4, so the layout is the same in every graphics API.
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

            Varyings Vert(float4 vertex : POSITION, float3 normal : NORMAL, uint instanceId : SV_InstanceID)
            {
                Instance instance = _Instances[instanceId];
                Pose pose = _Poses[instance.slot];

                float3 local = vertex.xyz * float3(instance.sizeX, instance.sizeY, instance.sizeZ);
                float3 world = Rotate(pose.rotation, local) + pose.position.xyz;
                // The faces of a box keep their directions under a non-uniform scale, so the normal needs only the rotation.
                float3 worldNormal = Rotate(pose.rotation, normal);
                bool visible = true;
        #if defined(AVBD_VOXEL_SURFACE)
                uint voxel = _AvbdVoxelOfSlot[instance.slot];
                if (voxel != AVBD_SURFACE_NO_VOXEL)
                {
                    visible = !AvbdSurfaceFaceHidden(voxel, 8u + AvbdSurfaceBoxFace(normal));
                    local = vertex.xyz * (instance.sizeX > 0.0 ? AvbdSurfaceCellSize(voxel) : 0.0); // the whole cell, as in the URP sub-shader
                    float3 u;
                    AvbdSurfaceVertex(voxel, local, normal, world, worldNormal, u);
                    if (AvbdSurfaceSmoothLightingOn())
                        worldNormal = AvbdSurfaceSmoothNormal(voxel, u, normal);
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
