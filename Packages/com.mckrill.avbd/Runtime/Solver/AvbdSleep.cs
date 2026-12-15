using System;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// Stage Z: sleeping, per body (<c>AvbdSleep.compute</c>; the rules are in its header). Owns what the stage needs besides the body arrays: the residual of the last primal
    /// sweep (the measure of the unbalanced force on a body, written by <c>AvbdPrimal.compute</c> and read by the velocity update, which counts the steps a body is quiet) and the
    /// taint flags of the sleep test, and the reference poses (anchors) of the quiet test. Both only exist with <see cref="AvbdSolverSettings.enableSleeping"/>; without it the residual is a one-element buffer that the
    /// kernels need bound and never touch. Every dispatch is recordable (<see cref="Cs"/>) and needs no readback.
    /// </summary>
    internal sealed class AvbdSleep : IDisposable
    {
        static readonly int BodyResidualId = Shader.PropertyToID("_BodyResidual");
        static readonly int TaintId = Shader.PropertyToID("_SleepTaint");
        static readonly int RecordsId = Shader.PropertyToID("_Constraints");
        static readonly int ContactPairsId = Shader.PropertyToID("_ContactPairs");
        static readonly int NpControlId = Shader.PropertyToID("_NpControl");
        static readonly int ExplosionsId = Shader.PropertyToID("_Explosions");
        static readonly int ExplosionCountId = Shader.PropertyToID("_ExplosionCount");
        static readonly int ForceFieldsId = Shader.PropertyToID("_ForceFields");
        static readonly int ForceFieldCountId = Shader.PropertyToID("_ForceFieldCount");
        static readonly int SlotCapacityId = Shader.PropertyToID("_SlotCapacity");

        readonly ComputeShader shader; // null if the shader set has none: sleeping cannot be turned on then
        readonly int taintClearKernel = -1;
        readonly int taintJointsKernel = -1;
        readonly int taintContactsKernel = -1;
        readonly int sleepApplyKernel = -1;
        readonly int wakeBlastsKernel = -1;
        readonly int wakeFieldsKernel = -1;
        readonly int wakeJointsKernel = -1;
        readonly int wakeApplyKernel = -1;

        GraphicsBuffer residual;      // float2 per body: x = linear (m/s), y = angular (rad/s)
        GraphicsBuffer taint;         // uint per body
        GraphicsBuffer anchor;        // two float4 per body: the position and the rotation that the sleep test compares the body with (zeros until the body is first seen)
        readonly GraphicsBuffer dummyResidual;
        readonly GraphicsBuffer dummyAnchor;
        int capacity;
        bool disposed;

        public AvbdSleep(ComputeShader sleepShader)
        {
            shader = sleepShader;
            dummyResidual = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, 2 * sizeof(float));
            dummyResidual.SetData(new float[2]);
            dummyAnchor = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 2, 4 * sizeof(float));
            dummyAnchor.SetData(new float[8]);
            if (shader == null)
                return;
            taintClearKernel = shader.FindKernel("TaintClear");
            taintJointsKernel = shader.FindKernel("TaintJoints");
            taintContactsKernel = shader.FindKernel("TaintContacts");
            sleepApplyKernel = shader.FindKernel("SleepApply");
            wakeBlastsKernel = shader.FindKernel("WakeBlasts");
            wakeFieldsKernel = shader.FindKernel("WakeFields");
            wakeJointsKernel = shader.FindKernel("WakeJoints");
            wakeApplyKernel = shader.FindKernel("WakeApply");
        }

        /// <summary>The buffer the primal sweep writes and the velocity update reads: the real one with sleeping on, a dummy otherwise.</summary>
        public GraphicsBuffer Residual => residual ?? dummyResidual;

        /// <summary>The buffer of reference poses that the velocity update writes (see <c>AvbdVelocity.compute</c>): the real one with sleeping on, a dummy otherwise.</summary>
        public GraphicsBuffer Anchor => anchor ?? dummyAnchor;

        /// <summary>Makes the buffers for <paramref name="bodyCapacity"/> bodies when sleeping is on (zeroed: a new buffer is never assumed to be). Does nothing once they exist.</summary>
        public void Prepare(bool enabled, int bodyCapacity)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdSleep));
            if (!enabled)
                return;
            if (shader == null)
                throw new InvalidOperationException("The AvbdShaderSet has no sleep shader: sleeping cannot be turned on.");
            if (residual != null && capacity == bodyCapacity)
                return;

            residual?.Release();
            taint?.Release();
            anchor?.Release();
            capacity = bodyCapacity;
            residual = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, 2 * sizeof(float));
            residual.SetData(new float[2 * bodyCapacity]);
            taint = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, sizeof(uint));
            taint.SetData(new uint[bodyCapacity]);
            anchor = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 2 * bodyCapacity, 4 * sizeof(float));
            anchor.SetData(new float[8 * bodyCapacity]);
        }

        // Everything a kernel of this shader reads: the solver constants (with the thresholds of the sleep test) and the body arrays.
        void Bind(AvbdBodyBuffers bodies, in AvbdSolverSettings settings, int kernel)
        {
            bodies.BindTo(shader, kernel);
            shader.SetBuffer(kernel, TaintId, taint);
        }

        /// <summary>
        /// Before the predict of a step: applies the requests to wake bodies (made by the broadphase and the edits since the last application), adds the bodies that an
        /// explosion or a force field of this step reaches, and spreads the wake over the joints, <see cref="AvbdSolverSettings.sleepWakeRounds"/> times. The explosion
        /// centers must be resolved (an anchored explosion has its world center).
        /// </summary>
        public void DispatchWake(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, in AvbdSolverSettings settings,
                                 GraphicsBuffer explosions, int explosionCount, GraphicsBuffer forceFields, int forceFieldSlots)
        {
            Prepare(true, bodies.Capacity);
            int count = bodies.HighWaterMark;
            if (count <= 0)
                return;

            Cs cs = shader;
            SolverUniforms.Bind(cs, settings);

            if (explosions != null && explosionCount > 0)
            {
                Bind(bodies, settings, wakeBlastsKernel);
                cs.SetBuffer(wakeBlastsKernel, ExplosionsId, explosions);
                cs.SetInt(ExplosionCountId, explosionCount);
                AvbdDispatch.Linear(cs, wakeBlastsKernel, count);
            }
            if (forceFields != null && forceFieldSlots > 0)
            {
                Bind(bodies, settings, wakeFieldsKernel);
                cs.SetBuffer(wakeFieldsKernel, ForceFieldsId, forceFields);
                cs.SetInt(ForceFieldCountId, forceFieldSlots);
                AvbdDispatch.Linear(cs, wakeFieldsKernel, count);
            }

            Bind(bodies, settings, wakeApplyKernel);
            AvbdDispatch.Linear(cs, wakeApplyKernel, count);

            if (constraints != null && constraints.RecordCount > 0)
            {
                for (int round = 0; round < settings.sleepWakeRounds; round++)
                {
                    Bind(bodies, settings, wakeJointsKernel);
                    cs.SetBuffer(wakeJointsKernel, RecordsId, constraints.Records);
                    AvbdDispatch.Linear(cs, wakeJointsKernel, constraints.RecordCount);

                    Bind(bodies, settings, wakeApplyKernel);
                    AvbdDispatch.Linear(cs, wakeApplyKernel, count);
                }
            }
        }

        /// <summary>
        /// After the velocity update: the sleep test. Marks the candidates that have an awake neighbor that is not one, and puts the others to sleep. No kernel waits for
        /// another one to be read back: the dispatches are in order, and the arguments of the contact kernel were planned by the narrow phase of this step.
        /// </summary>
        public void DispatchSleep(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, in AvbdSolverSettings settings)
        {
            Prepare(true, bodies.Capacity);
            int count = bodies.HighWaterMark;
            if (count <= 0)
                return;

            Cs cs = shader;
            SolverUniforms.Bind(cs, settings);

            Bind(bodies, settings, taintClearKernel);
            AvbdDispatch.Linear(cs, taintClearKernel, count);

            if (constraints != null && constraints.RecordCount > 0)
            {
                Bind(bodies, settings, taintJointsKernel);
                cs.SetBuffer(taintJointsKernel, RecordsId, constraints.Records);
                AvbdDispatch.Linear(cs, taintJointsKernel, constraints.RecordCount);
            }
            if (constraints != null && constraints.HasContacts)
            {
                Bind(bodies, settings, taintContactsKernel);
                cs.SetBuffer(taintContactsKernel, ContactPairsId, constraints.ContactPairsBuffer);
                cs.SetBuffer(taintContactsKernel, NpControlId, constraints.PoolControlBuffer);
                cs.SetInt(SlotCapacityId, constraints.ContactCapacity);
                cs.DispatchIndirect(taintContactsKernel, constraints.NpArgsBuffer, (uint)(ContactLayout.PoolArgsDual * AvbdIndirect.ArgsStride));
            }

            Bind(bodies, settings, sleepApplyKernel);
            AvbdDispatch.Linear(cs, sleepApplyKernel, count);
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            residual?.Release();
            residual = null;
            taint?.Release();
            taint = null;
            anchor?.Release();
            anchor = null;
            dummyResidual.Release();
            dummyAnchor.Release();
        }
    }
}
