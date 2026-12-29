using System;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    public sealed class AvbdGroupLabeler : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly ComputeShader shader;
        readonly int labelKernel;
        bool disposed;

        static readonly int LabelCenterId = Shader.PropertyToID("_LabelCenter");
        static readonly int LabelBitsId = Shader.PropertyToID("_LabelBits");
        static readonly int BodyMetaId = Shader.PropertyToID("_BodyMeta");

        public AvbdGroupLabeler(AvbdBodyBuffers bodies, AvbdShaderSet shaderSet = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            shader = shaders.GroupLabel != null ? shaders.GroupLabel : throw new InvalidOperationException("The AvbdShaderSet has no group label shader.");
            labelKernel = shader.FindKernel("Label");
        }

        public void Label(float3 center, float radius, uint setBits, uint clearBits)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupLabeler));
            if (!math.all(math.isfinite(center)) || !float.IsFinite(radius) || radius < 0f)
                throw new ArgumentException("The center must be finite and the radius finite and not negative.");

            bodies.ApplyEdits();
            shader.SetVector(LabelCenterId, new Vector4(center.x, center.y, center.z, radius));
            shader.SetInts(LabelBitsId, (int)setBits, (int)clearBits, 0, 0);
            bodies.BindTo(shader, labelKernel);
            AvbdDispatch.Linear(shader, labelKernel, bodies.HighWaterMark);
        }

        public void ClearAll(uint bits)
        {
            Label(float3.zero, 1e18f, 0u, bits);
        }

        public void Dispose()
        {
            disposed = true;
        }
    }
}
