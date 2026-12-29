using System;
using UnityEngine;

namespace McKrill.Avbd
{
    internal sealed class AvbdSleep : IDisposable
    {
        static readonly int BodyResidualId = Shader.PropertyToID("_BodyResidual");
        static readonly int IslandId = Shader.PropertyToID("_SleepIsland");
        static readonly int IslandLabelId = Shader.PropertyToID("_IslandLabel");
        static readonly int RecordsId = Shader.PropertyToID("_Constraints");
        static readonly int ExplosionsId = Shader.PropertyToID("_Explosions");
        static readonly int ExplosionCountId = Shader.PropertyToID("_ExplosionCount");
        static readonly int ForceFieldsId = Shader.PropertyToID("_ForceFields");
        static readonly int ForceFieldCountId = Shader.PropertyToID("_ForceFieldCount");

        readonly ComputeShader shader;
        readonly int islandClearKernel = -1;
        readonly int islandReadyKernel = -1;
        readonly int wakeIslandsKernel = -1;
        readonly int taintJointsKernel = -1;
        readonly int sleepApplyKernel = -1;
        readonly int wakeBlastsKernel = -1;
        readonly int wakeFieldsKernel = -1;
        readonly int wakeJointsKernel = -1;
        readonly int wakeApplyKernel = -1;

        GraphicsBuffer residual;
        GraphicsBuffer islands;
        AvbdIslands labelSource;
        GraphicsBuffer anchor;
        readonly GraphicsBuffer dummyResidual;
        readonly GraphicsBuffer dummyAnchor;
        int capacity;
        bool disposed;

        public AvbdSleep(ComputeShader sleepShader)
        {
            shader = sleepShader;
            dummyResidual = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, 2 * sizeof(float));
            dummyResidual.SetData(new float[2]);
            dummyAnchor = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, 4 * sizeof(float));
            dummyAnchor.SetData(new float[4]);
            if (shader == null)
                return;
            islandClearKernel = shader.FindKernel("IslandClear");
            islandReadyKernel = shader.FindKernel("IslandReady");
            wakeIslandsKernel = shader.FindKernel("WakeIslands");
            taintJointsKernel = shader.FindKernel("TaintJoints");
            sleepApplyKernel = shader.FindKernel("SleepApply");
            wakeBlastsKernel = shader.FindKernel("WakeBlasts");
            wakeFieldsKernel = shader.FindKernel("WakeFields");
            wakeJointsKernel = shader.FindKernel("WakeJoints");
            wakeApplyKernel = shader.FindKernel("WakeApply");
        }

        public GraphicsBuffer Residual => residual ?? dummyResidual;

        public GraphicsBuffer Anchor => anchor ?? dummyAnchor;

        public void Prepare(bool enabled, AvbdBodyBuffers bodies)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdSleep));
            if (!enabled)
                return;
            if (shader == null)
                throw new InvalidOperationException("The AvbdShaderSet has no sleep shader: sleeping cannot be turned on.");

            int bodyCapacity = bodies.Capacity;
            if (residual == null || capacity != bodyCapacity)
            {
                residual?.Release();
                islands?.Release();
                anchor?.Release();
                capacity = bodyCapacity;
                residual = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, 2 * sizeof(float));
                residual.SetData(new float[2 * bodyCapacity]);
                islands = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, sizeof(uint));
                islands.SetData(new uint[bodyCapacity]);
                anchor = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, 4 * sizeof(float));
                anchor.SetData(new float[4 * bodyCapacity]);
            }
        }

        void Bind(AvbdBodyBuffers bodies, in AvbdSolverSettings settings, int kernel)
        {
            bodies.BindTo(shader, kernel);
            shader.SetBuffer(kernel, IslandId, islands);
            shader.SetBuffer(kernel, IslandLabelId, labelSource.ContactLabels);
        }

        public void DispatchWake(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, in AvbdSolverSettings settings,
                                 AvbdIslands islandSet, GraphicsBuffer explosions, int explosionCount, GraphicsBuffer forceFields, int forceFieldSlots)
        {
            Prepare(true, bodies);
            int count = bodies.HighWaterMark;
            if (count <= 0)
                return;

            Cs cs = shader;
            labelSource = islandSet;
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

            DispatchWakeApply(bodies, settings, count);

            if (constraints != null && constraints.RecordCount > 0)
            {
                for (int round = 0; round < settings.sleepWakeRounds; round++)
                {
                    Bind(bodies, settings, wakeJointsKernel);
                    cs.SetBuffer(wakeJointsKernel, RecordsId, constraints.Records);
                    AvbdDispatch.Linear(cs, wakeJointsKernel, constraints.RecordCount);

                    DispatchWakeApply(bodies, settings, count);
                }
            }
        }

        void DispatchWakeApply(AvbdBodyBuffers bodies, in AvbdSolverSettings settings, int count)
        {
            Cs cs = shader;
            Bind(bodies, settings, islandClearKernel);
            AvbdDispatch.Linear(cs, islandClearKernel, count);
            Bind(bodies, settings, wakeIslandsKernel);
            AvbdDispatch.Linear(cs, wakeIslandsKernel, count);
            Bind(bodies, settings, wakeApplyKernel);
            AvbdDispatch.Linear(cs, wakeApplyKernel, count);
        }

        public void DispatchSleep(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, in AvbdSolverSettings settings, AvbdIslands islandSet)
        {
            Prepare(true, bodies);
            int count = bodies.HighWaterMark;
            if (count <= 0)
                return;

            Cs cs = shader;
            labelSource = islandSet;
            SolverUniforms.Bind(cs, settings);

            Bind(bodies, settings, islandClearKernel);
            AvbdDispatch.Linear(cs, islandClearKernel, count);
            Bind(bodies, settings, islandReadyKernel);
            AvbdDispatch.Linear(cs, islandReadyKernel, count);

            if (constraints != null && constraints.RecordCount > 0)
            {
                Bind(bodies, settings, taintJointsKernel);
                cs.SetBuffer(taintJointsKernel, RecordsId, constraints.Records);
                AvbdDispatch.Linear(cs, taintJointsKernel, constraints.RecordCount);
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
            islands?.Release();
            islands = null;
            anchor?.Release();
            anchor = null;
            dummyResidual.Release();
            dummyAnchor.Release();
        }
    }
}
