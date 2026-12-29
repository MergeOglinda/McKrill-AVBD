using System;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    [Flags]
    public enum GroupMoveFields : uint
    {
        None = 0,

        Position = 1u << 0,

        LinearVelocity = 1u << 1,

        AngularVelocity = 1u << 2,
    }

    public sealed class AvbdGroupMover : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly ComputeShader shader;
        readonly int moveKernel;
        readonly int holdCaptureKernel;
        readonly int holdApplyKernel;
        readonly int setDrivenKernel;
        GraphicsBuffer holdOffsets;
        bool disposed;

        static readonly int MoveTranslationId = Shader.PropertyToID("_MoveTranslation");
        static readonly int MoveLinearId = Shader.PropertyToID("_MoveLinear");
        static readonly int MoveAngularId = Shader.PropertyToID("_MoveAngular");
        static readonly int MoveControlId = Shader.PropertyToID("_MoveControl");
        static readonly int HoldOffsetsId = Shader.PropertyToID("_HoldOffsets");
        static readonly int HoldPointId = Shader.PropertyToID("_HoldPoint");

        public AvbdGroupMover(AvbdBodyBuffers bodies, AvbdShaderSet shaderSet = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            shader = shaders.GroupMove != null ? shaders.GroupMove : throw new InvalidOperationException("The AvbdShaderSet has no group move shader.");
            moveKernel = shader.FindKernel("Move");
            holdCaptureKernel = shader.FindKernel("HoldCapture");
            holdApplyKernel = shader.FindKernel("HoldApply");
            setDrivenKernel = shader.FindKernel("SetDriven");
        }

        public void Move(uint groupMask, GroupMoveFields fields, float3 translation, float3 linearVelocity, float3 angularVelocity)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupMover));
            if ((fields & GroupMoveFields.Position) != 0 && !math.all(math.isfinite(translation)))
                throw new ArgumentException("The translation must be finite.", nameof(translation));
            if ((fields & GroupMoveFields.LinearVelocity) != 0 && !math.all(math.isfinite(linearVelocity)))
                throw new ArgumentException("The linear velocity must be finite.", nameof(linearVelocity));
            if ((fields & GroupMoveFields.AngularVelocity) != 0 && !math.all(math.isfinite(angularVelocity)))
                throw new ArgumentException("The angular velocity must be finite.", nameof(angularVelocity));
            if (fields == GroupMoveFields.None || groupMask == 0u)
                return;

            bodies.ApplyEdits();
            shader.SetVector(MoveTranslationId, new Vector4(translation.x, translation.y, translation.z, 0f));
            shader.SetVector(MoveLinearId, new Vector4(linearVelocity.x, linearVelocity.y, linearVelocity.z, 0f));
            shader.SetVector(MoveAngularId, new Vector4(angularVelocity.x, angularVelocity.y, angularVelocity.z, 0f));
            shader.SetInts(MoveControlId, (int)groupMask, (int)fields, 0, 0);
            bodies.BindTo(shader, moveKernel);
            AvbdDispatch.Linear(shader, moveKernel, bodies.HighWaterMark);
        }

        public void SetDriven(uint groupMask, bool driven)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupMover));
            if (groupMask == 0u)
                return;

            bodies.ApplyEdits();
            shader.SetInts(MoveControlId, (int)groupMask, driven ? 1 : 0, 0, 0);
            bodies.BindTo(shader, setDrivenKernel);
            AvbdDispatch.Linear(shader, setDrivenKernel, bodies.HighWaterMark);
        }

        public void MoveWithVelocity(uint groupMask, float3 translation, float3 linearVelocity)
        {
            Move(groupMask, GroupMoveFields.Position | GroupMoveFields.LinearVelocity, translation, linearVelocity, float3.zero);
        }

        public void Translate(uint groupMask, float3 translation)
        {
            Move(groupMask, GroupMoveFields.Position, translation, float3.zero, float3.zero);
        }

        public void SetVelocity(uint groupMask, float3 linearVelocity, float3 angularVelocity)
        {
            Move(groupMask, GroupMoveFields.LinearVelocity | GroupMoveFields.AngularVelocity, float3.zero, linearVelocity, angularVelocity);
        }

        public void BeginHold(uint groupMask, float3 point)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupMover));
            if (!math.all(math.isfinite(point)))
                throw new ArgumentException("The point must be finite.", nameof(point));
            if (groupMask == 0u)
                return;

            bodies.ApplyEdits();
            if (holdOffsets == null)
            {
                holdOffsets = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodies.Capacity, 4 * sizeof(float));
                holdOffsets.SetData(new Vector4[bodies.Capacity]);
            }
            shader.SetVector(HoldPointId, new Vector4(point.x, point.y, point.z, 0f));
            shader.SetInts(MoveControlId, (int)groupMask, 0, 0, 0);
            shader.SetBuffer(holdCaptureKernel, HoldOffsetsId, holdOffsets);
            bodies.BindTo(shader, holdCaptureKernel);
            AvbdDispatch.Linear(shader, holdCaptureKernel, bodies.Capacity);
        }

        public void Hold(uint groupMask, float3 point, float3 linearVelocity)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupMover));
            if (!math.all(math.isfinite(point)))
                throw new ArgumentException("The point must be finite.", nameof(point));
            if (!math.all(math.isfinite(linearVelocity)))
                throw new ArgumentException("The linear velocity must be finite.", nameof(linearVelocity));
            if (groupMask == 0u || holdOffsets == null)
                return;

            bodies.ApplyEdits();
            shader.SetVector(HoldPointId, new Vector4(point.x, point.y, point.z, 0f));
            shader.SetVector(MoveLinearId, new Vector4(linearVelocity.x, linearVelocity.y, linearVelocity.z, 0f));
            shader.SetInts(MoveControlId, (int)groupMask, 0, 0, 0);
            shader.SetBuffer(holdApplyKernel, HoldOffsetsId, holdOffsets);
            bodies.BindTo(shader, holdApplyKernel);
            AvbdDispatch.Linear(shader, holdApplyKernel, bodies.HighWaterMark);
        }

        public void Dispose()
        {
            disposed = true;
            if (holdOffsets != null) holdOffsets.Release();
            holdOffsets = null;
        }
    }
}
