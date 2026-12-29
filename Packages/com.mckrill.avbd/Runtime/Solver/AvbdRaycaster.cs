using System;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace McKrill.Avbd
{
    public sealed class AvbdRaycaster : IDisposable
    {
        internal const int ResultWords = 8;
        internal const uint NoBody = 0xFFFFFFFFu;

        readonly AvbdBodyBuffers bodies;
        readonly ComputeShader shader;
        readonly int clearKernel;
        readonly int castKernel;
        readonly int castBodyKernel;
        readonly int finishKernel;
        GraphicsBuffer result;

        static readonly int RayHitId = Shader.PropertyToID("_RayHit");
        static readonly int RayOriginId = Shader.PropertyToID("_RayOrigin");
        static readonly int RayDirectionId = Shader.PropertyToID("_RayDirection");
        static readonly int RaySpheresAsBoxesId = Shader.PropertyToID("_RaySpheresAsBoxes");

        public bool SpheresAsBoxes { get; set; }

        public AvbdRaycaster(AvbdBodyBuffers bodies, AvbdShaderSet shaderSet = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            shader = shaders.Raycast != null ? shaders.Raycast : throw new InvalidOperationException("The AvbdShaderSet has no raycast shader.");
            clearKernel = shader.FindKernel("Clear");
            castKernel = shader.FindKernel("Cast");
            castBodyKernel = shader.FindKernel("CastBody");
            finishKernel = shader.FindKernel("Finish");
            result = new GraphicsBuffer(GraphicsBuffer.Target.Structured, ResultWords, sizeof(uint));
        }

        public void Cast(float3 origin, float3 direction, float maxDistance, Action<bool, float> onResult)
        {
            if (onResult == null)
                throw new ArgumentNullException(nameof(onResult));
            Cast(origin, direction, maxDistance, hit => onResult(hit.hit, hit.distance));
        }

        public void Cast(float3 origin, float3 direction, float maxDistance, Action<AvbdRayHit> onResult)
        {
            if (onResult == null)
                throw new ArgumentNullException(nameof(onResult));
            DispatchCast(origin, direction, maxDistance);

            float max = maxDistance;
            uint removals = bodies.RemovalSerial;
            AsyncGPUReadback.Request(result, request =>
            {
                if (result == null || request.hasError)
                    return;
                Unity.Collections.NativeArray<uint> words = request.GetData<uint>();
                onResult(Decode(words, max, bodies, removals));
            });
        }

        internal static AvbdRayHit Decode(Unity.Collections.NativeArray<uint> words, float maxDistance, AvbdBodyBuffers bodies, uint removalsAtCast)
        {
            uint distanceBits = words[0];
            if (distanceBits == math.asuint(maxDistance))
                return new AvbdRayHit(false, maxDistance, BodyHandle.Invalid, float3.zero, float3.zero);

            BodyHandle body = BodyHandle.Invalid;
            float3 localPoint = float3.zero;
            float3 localDirection = float3.zero;
            if (words[1] != NoBody && bodies != null && bodies.TryGetHandleSince((int)words[1], removalsAtCast, out BodyHandle found))
            {
                body = found;
                localPoint = new float3(math.asfloat(words[2]), math.asfloat(words[3]), math.asfloat(words[4]));
                localDirection = new float3(math.asfloat(words[5]), math.asfloat(words[6]), math.asfloat(words[7]));
            }
            return new AvbdRayHit(true, math.asfloat(distanceBits), body, localPoint, localDirection);
        }

        internal void DispatchCast(float3 origin, float3 direction, float maxDistance)
        {
            if (result == null)
                throw new ObjectDisposedException(nameof(AvbdRaycaster));
            if (!math.all(math.isfinite(origin)) || !math.all(math.isfinite(direction)) || !float.IsFinite(maxDistance))
                throw new ArgumentException("A ray needs finite values.");
            if (!(maxDistance > 0f))
                throw new ArgumentException("The maximum distance of a ray must be above zero.", nameof(maxDistance));
            float length = math.length(direction);
            if (!(length > 1e-9f))
                throw new ArgumentException("The direction of a ray must not be zero.", nameof(direction));

            bodies.ApplyEdits();
            shader.SetVector(RayOriginId, new Vector4(origin.x, origin.y, origin.z, maxDistance));
            float3 unit = direction / length;
            shader.SetVector(RayDirectionId, new Vector4(unit.x, unit.y, unit.z, 0f));
            shader.SetInt(RaySpheresAsBoxesId, SpheresAsBoxes ? 1 : 0);

            shader.SetBuffer(clearKernel, RayHitId, result);
            shader.Dispatch(clearKernel, 1, 1, 1);

            bodies.BindTo(shader, castKernel);
            shader.SetBuffer(castKernel, RayHitId, result);
            AvbdDispatch.Linear(shader, castKernel, bodies.HighWaterMark);

            bodies.BindTo(shader, castBodyKernel);
            shader.SetBuffer(castBodyKernel, RayHitId, result);
            AvbdDispatch.Linear(shader, castBodyKernel, bodies.HighWaterMark);

            bodies.BindTo(shader, finishKernel);
            shader.SetBuffer(finishKernel, RayHitId, result);
            shader.Dispatch(finishKernel, 1, 1, 1);
        }

        internal GraphicsBuffer ResultBuffer => result;

        public void Dispose()
        {
            result?.Release();
            result = null;
        }
    }

    public readonly struct AvbdRayHit
    {
        public readonly bool hit;

        public readonly float distance;

        public readonly BodyHandle body;

        public readonly float3 localPoint;

        public readonly float3 localDirection;

        internal AvbdRayHit(bool hit, float distance, BodyHandle body, float3 localPoint, float3 localDirection)
        {
            this.hit = hit;
            this.distance = distance;
            this.body = body;
            this.localPoint = localPoint;
            this.localDirection = localDirection;
        }
    }
}
