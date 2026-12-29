using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace McKrill.Avbd
{
    public sealed class AvbdSolver : System.IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdShaderSet shaders;
        AvbdConstraintBuffers constraints;
        bool ownsConstraints;
        AvbdBroadphase broadphase;
        readonly AvbdSleep sleep;
        long sleepStepCounter;
        bool sleepRebase;
        readonly int predictKernel;
        readonly int predictExplosionsKernel;
        readonly int resolveExplosionsKernel;
        readonly int predictForcesKernel;
        readonly int predictForcesExplosionsKernel;
        readonly int forceFieldClearKernel;
        readonly int forceFieldAccumulateKernel;
        readonly int solveHeaderKernel;
        readonly int primalKernel;
        readonly int initKernel;
        readonly int dualKernel;
        readonly int velocityKernel;
        readonly int velocityContactKernel;
        readonly int narrowphaseKernel = -1;
        readonly int npClearKernel = -1;
        readonly int npPlanKernel = -1;
        readonly int npRetireKernel = -1;
        readonly int npAllocateKernel = -1;
        readonly int hfAllocateKernel = -1;
        readonly int hfNarrowphaseKernel = -1;
        readonly int dualContactKernel = -1;
        AvbdSolverSettings settings;
        internal const uint MaxSweepId = ContactCodec.MarkMask;

        uint dualSweepCounter;
        uint lastDualSweep;

        public bool FuseDualUpdate { get; set; } = true;

        public bool OverlapTailWithRendering { get; set; }

        public bool OverlapStepWithRendering { get; set; }

        public static bool AsyncComputeSupported => SystemInfo.supportsAsyncCompute && SystemInfo.supportsGraphicsFence;

        public bool LastStepUsedAsyncTail { get; private set; }

        public bool LastStepUsedAsyncStep { get; private set; }

        CommandBuffer asyncCommands;
        readonly CommandBufferRecorder cmdRecorder = new CommandBufferRecorder();

        const string PlasticKeyword = "AVBD_PLASTIC_JOINTS";
        const string FusedDualKeyword = "AVBD_FUSED_DUAL";
        static readonly int PlasticHotId = Shader.PropertyToID("_PlasticHot");
        static readonly int PlasticColdId = Shader.PropertyToID("_PlasticCold");
        static readonly int RecordsId = Shader.PropertyToID("_Constraints");
        static readonly int ListId = Shader.PropertyToID("_ConstraintList");
        static readonly int ColorBodiesId = Shader.PropertyToID("_ColorBodies");
        static readonly int ColorWorkId = Shader.PropertyToID("_ColorWork");
        static readonly int ColorId = Shader.PropertyToID("_Color");
        static readonly int DualSweepId = Shader.PropertyToID("_DualSweep");
        static readonly int ClearMarksId = Shader.PropertyToID("_ClearMarks");
        static readonly int LastSweepId = Shader.PropertyToID("_LastSweep");
        static readonly int FinalUpdatesId = Shader.PropertyToID("_FinalUpdates");
        static readonly int StatusId = Shader.PropertyToID("_Status");
        static readonly int BodyResidualId = Shader.PropertyToID("_BodyResidual");
        static readonly int ResidualWriteId = Shader.PropertyToID("_ResidualWrite");
        static readonly int SleepAnchorId = Shader.PropertyToID("_SleepAnchor");
        static readonly int SleepRebaseId = Shader.PropertyToID("_SleepRebase");
        static readonly int ContactPairsId = Shader.PropertyToID("_ContactPairs");
        static readonly int ContactPointsId = Shader.PropertyToID("_ContactPoints");
        static readonly int PairTableId = Shader.PropertyToID("_PairTable");
        static readonly int FreeListId = Shader.PropertyToID("_FreeList");
        static readonly int NpControlId = Shader.PropertyToID("_NpControl");
        static readonly int PairsId = Shader.PropertyToID("_Pairs");
        static readonly int BpControlId = Shader.PropertyToID("_BpControl");
        static readonly int NpArgsId = Shader.PropertyToID("_NpArgs");
        static readonly int GroundSlotId = Shader.PropertyToID("_GroundSlot");
        static readonly int GroundSlotCapacityId = Shader.PropertyToID("_GroundSlotCapacity");
        static readonly int GroundSlotStartId = Shader.PropertyToID("_GroundSlotStart");
        static readonly int BinId = Shader.PropertyToID("_Bin");
        static readonly int SlotCapacityId = Shader.PropertyToID("_SlotCapacity");
        static readonly int TableMaskId = Shader.PropertyToID("_TableMask");
        static readonly int DynamicPairCapacityId = Shader.PropertyToID("_DynamicPairCapacity");
        static readonly int StaticPairCapacityId = Shader.PropertyToID("_StaticPairCapacity");
        static readonly int DirtySlotsId = Shader.PropertyToID("_DirtySlots");
        static readonly int ConstraintOtherId = Shader.PropertyToID("_ConstraintOther");
        static readonly int HeightfieldBodyId = Shader.PropertyToID("_HeightfieldBody");
        static readonly int ExplosionsId = Shader.PropertyToID("_Explosions");
        static readonly int ExplosionCountId = Shader.PropertyToID("_ExplosionCount");
        static readonly int ForceFieldsId = Shader.PropertyToID("_ForceFields");
        static readonly int ForceFieldCountId = Shader.PropertyToID("_ForceFieldCount");
        static readonly int ForceFieldAccumId = Shader.PropertyToID("_ForceFieldAccum");

        public const int MaxExplosionsPerStep = 16;

        readonly ExplosionRecord[] pendingExplosions = new ExplosionRecord[MaxExplosionsPerStep];
        int pendingExplosionCount;
        int pendingAnchoredCount;
        uint explosionSeed;
        GraphicsBuffer explosionBuffer;

        public const int MaxForceFields = 16;

        readonly ForceFieldRecord[] forceFieldRecords = new ForceFieldRecord[MaxForceFields];
        readonly uint[] forceFieldGenerations = new uint[MaxForceFields];
        readonly bool[] forceFieldUsed = new bool[MaxForceFields];
        int forceFieldCount;
        int forceFieldSlots;
        bool forceFieldsDirty;
        GraphicsBuffer forceFieldBuffer;
        GraphicsBuffer forceFieldAccumBuffer;
        int springCount;

        public AvbdSolver(AvbdBodyBuffers bodies, AvbdSolverSettings settings, AvbdShaderSet shaderSet = null, AvbdConstraintBuffers constraints = null)
        {
            this.bodies = bodies ?? throw new System.ArgumentNullException(nameof(bodies));
            this.constraints = constraints;
            settings.Validate();
            this.settings = settings;

            shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new System.InvalidOperationException("The AvbdShaderSet asset was not found.");
            if (shaders.Predict == null)
                throw new System.InvalidOperationException("The AvbdShaderSet has no predict shader.");

            sleep = new AvbdSleep(shaders.Sleep);
            bodies.SleepingEnabled = settings.enableSleeping;

            predictKernel = shaders.Predict.FindKernel("Predict");
            predictExplosionsKernel = shaders.Predict.FindKernel("PredictExplosions");
            resolveExplosionsKernel = shaders.Predict.FindKernel("ResolveExplosions");
            predictForcesKernel = shaders.Predict.FindKernel("PredictForces");
            predictForcesExplosionsKernel = shaders.Predict.FindKernel("PredictForcesExplosions");
            forceFieldClearKernel = shaders.Predict.FindKernel("ForceFieldClear");
            forceFieldAccumulateKernel = shaders.Predict.FindKernel("ForceFieldAccumulate");
            solveHeaderKernel = shaders.Predict.FindKernel("BuildSolveHeader");

            if (shaders.Primal == null)
                throw new System.InvalidOperationException("The AvbdShaderSet has no primal shader.");
            primalKernel = shaders.Primal.FindKernel("Primal");

            if (shaders.Dual == null)
                throw new System.InvalidOperationException("The AvbdShaderSet has no dual shader.");
            initKernel = shaders.Dual.FindKernel("ConstraintInit");
            dualKernel = shaders.Dual.FindKernel("Dual");

            if (shaders.Velocity == null)
                throw new System.InvalidOperationException("The AvbdShaderSet has no velocity shader.");
            velocityKernel = shaders.Velocity.FindKernel("Velocity");
            velocityContactKernel = shaders.Velocity.FindKernel("VelocityContact");

            dualContactKernel = shaders.Dual.FindKernel("DualContact");
            if (shaders.Narrowphase != null)
            {
                npClearKernel = shaders.Narrowphase.FindKernel("NpClearTable");
                npPlanKernel = shaders.Narrowphase.FindKernel("NpPlan");
                npRetireKernel = shaders.Narrowphase.FindKernel("NpRetire");
                npAllocateKernel = shaders.Narrowphase.FindKernel("NpAllocate");
                narrowphaseKernel = shaders.Narrowphase.FindKernel("Narrowphase");
            }
            if (shaders.HeightfieldNarrowphase != null)
            {
                hfAllocateKernel = shaders.HeightfieldNarrowphase.FindKernel("HfAllocate");
                hfNarrowphaseKernel = shaders.HeightfieldNarrowphase.FindKernel("HfNarrowphase");
            }
            if (constraints != null && constraints.HasContacts)
            {
                if (shaders.Narrowphase == null)
                    throw new System.InvalidOperationException("The AvbdShaderSet has no narrowphase shader.");
                if (shaders.Broadphase == null)
                    throw new System.InvalidOperationException("The AvbdShaderSet has no broadphase shader.");
            }
        }

        public AvbdSolverSettings Settings
        {
            get => settings;
            set
            {
                value.Validate();
                settings = value;
                bodies.SleepingEnabled = value.enableSleeping;
            }
        }

        public void Step()
        {
            bodies.WaitForAsyncWork();
            sleep.Prepare(settings.enableSleeping, bodies);
            bodies.ApplyEdits();
            if (constraints == null)
            {
                constraints = new AvbdConstraintBuffers(bodies, 1, shaders);
                ownsConstraints = true;
            }
            if (constraints.NeedsRebuild)
                constraints.Rebuild();
            if (IslandsWanted)
                constraints.Islands.Prepare();

            bool delayedRendering = OverlapStepWithRendering && AsyncComputeSupported;
            bodies.SetRenderStateCopy(delayedRendering);

            LastStepUsedAsyncStep = delayedRendering && constraints.CanColorWithoutWaiting();
            LastStepUsedRenderGraph = false;
            if (LastStepUsedAsyncStep && AvbdRenderGraphStep.FeatureCount > 0 && RenderStateReady == null)
            {
                QueueGraphStep();
                LastStepUsedAsyncTail = true;
                return;
            }
            bodies.UpdateRenderState();
            if (LastStepUsedAsyncStep)
            {
                StepOnComputeQueue();
                LastStepUsedAsyncTail = true;
                return;
            }
            if (delayedRendering)
                RenderStateReady?.Invoke();
            RunStages(false, OverlapTailWithRendering && AsyncComputeSupported && BeforeVelocityUpdate == null);
        }

        public System.Action RenderStateReady { get; set; }

        public bool LastStepUsedRenderGraph { get; private set; }

        bool graphStepQueued;

        void QueueGraphStep()
        {
            if (constraints.HasContacts)
                constraints.PrepareContacts();
            PreparePredictInputs();
            graphStepQueued = true;
            AvbdRenderGraphStep.Queue(this);
            bodies.SetPendingStepFlush(FlushGraphStep);
        }

        void FlushGraphStep()
        {
            if (!graphStepQueued)
                return;
            graphStepQueued = false;
            AvbdRenderGraphStep.Unqueue(this);
            bodies.UpdateRenderState();
            StepOnComputeQueue(true);
        }

        internal bool TakeQueuedGraphStep()
        {
            if (!graphStepQueued)
                return false;
            graphStepQueued = false;
            bodies.SetPendingStepFlush(null);
            LastStepUsedRenderGraph = true;
            return true;
        }

        internal void RecordRenderStateCopy(AvbdRecorder recorder)
        {
            AvbdRecording.Current = recorder;
            try
            {
                bodies.UpdateRenderState();
            }
            finally
            {
                AvbdRecording.Current = null;
            }
        }

        internal void RecordStepInRenderGraph(AvbdRecorder recorder)
        {
            AvbdRecording.Current = recorder;
            try
            {
                RunStages(true, false);
            }
            finally
            {
                AvbdRecording.Current = null;
            }
            LastStepUsedAsyncTail = true;
            bodies.SetAsyncWorkInRenderGraph(constraints.IssueDeferredColoringStatistics);
        }

        internal GraphicsBuffer RenderStateBuffer => bodies.RenderState;

        void RunStages(bool uploadsDone, bool asyncTail)
        {
            DispatchBroadphase();

            DispatchPredict();
            if (constraints.HasContacts)
            {
                if (!uploadsDone)
                    constraints.PrepareContacts();
                DispatchNarrowphase();
                constraints.RefreshContactTopology();
            }
            DispatchConstraintInit();
            DispatchSolveHeader();
            bool sleepNow = false;
            sleepRebase = false;
            if (settings.enableSleeping)
            {
                long step = sleepStepCounter++;
                long period = 2L * settings.sleepMinSteps;
                sleepRebase = step % period == 0;
                sleepNow = step % settings.sleepCheckInterval == 0 || step % period == period - 1;
            }
            bool fused = FuseDualUpdate && (constraints.RecordCount > 0 || constraints.HasContacts);
            lastDualSweep = 0u;
            for (int it = 0; it < settings.iterations; it++)
            {
                if (it == 0)
                    BindPrimalSweep(fused);
                DispatchBoundPrimalSweep(fused && it > 0, it == settings.iterations - 1);
                if (!fused)
                {
                    DispatchDual();
                    DispatchDualContacts(false);
                }
            }
            bool finalDual = fused && settings.iterations > 0;
            LastStepUsedAsyncTail = asyncTail;
            if (asyncTail)
            {
                DispatchTailAsync(finalDual, sleepNow);
                return;
            }
            if (finalDual)
                DispatchFinalDual();
            DispatchIslands();
            try
            {
                BeforeVelocityUpdate?.Invoke();
            }
            finally
            {
                DispatchVelocity();
            }
            if (sleepNow)
                DispatchSleep();
        }

        void StepOnComputeQueue(bool uploadsDone = false)
        {
            if (!uploadsDone)
            {
                if (constraints.HasContacts)
                    constraints.PrepareContacts();
                PreparePredictInputs();
            }
            GraphicsFence ready = Graphics.CreateGraphicsFence(GraphicsFenceType.AsyncQueueSynchronisation, SynchronisationStageFlags.ComputeProcessing);

            RenderStateReady?.Invoke();

            CommandBuffer cmd = BeginAsyncCommands(ready);
            AvbdRecording.Current = cmdRecorder;
            try
            {
                RunStages(true, false);
            }
            finally
            {
                AvbdRecording.Current = null;
            }
            EndAsyncCommands(cmd, constraints.IssueDeferredColoringStatistics);
        }

        CommandBuffer BeginAsyncCommands(GraphicsFence ready)
        {
            asyncCommands ??= new CommandBuffer { name = "AVBD step (async)" };
            CommandBuffer cmd = asyncCommands;
            cmdRecorder.Cmd = cmd;
            cmd.Clear();
            cmd.SetExecutionFlags(CommandBufferExecutionFlags.AsyncCompute);
            cmd.WaitOnAsyncGraphicsFence(ready);
            return cmd;
        }

        void EndAsyncCommands(CommandBuffer cmd, System.Action afterWait)
        {
            GraphicsFence done = cmd.CreateGraphicsFence(GraphicsFenceType.AsyncQueueSynchronisation, SynchronisationStageFlags.ComputeProcessing);
            Graphics.ExecuteCommandBufferAsync(cmd, ComputeQueueType.Default);
            bodies.SetAsyncWork(done, afterWait);
        }

        public event System.Action BeforeVelocityUpdate;

        internal bool HasBeforeVelocityUpdateHandler => BeforeVelocityUpdate != null;

        public bool Explode(float3 center, float radius, float impulse)
        {
            if (!math.all(math.isfinite(center)) || !float.IsFinite(radius) || !float.IsFinite(impulse))
                throw new System.ArgumentException("An explosion needs finite values.");
            if (!(radius > 0f))
                throw new System.ArgumentException("The radius of an explosion must be above zero.", nameof(radius));
            if (pendingExplosionCount >= MaxExplosionsPerStep)
                return false;

            pendingExplosions[pendingExplosionCount++] = new ExplosionRecord
            {
                centerRadius = new float4(center, radius),
                impulse = impulse,
                seed = explosionSeed++,
            };
            return true;
        }

        public bool Explode(BodyHandle body, float3 localCenter, float radius, float impulse)
        {
            if (!math.all(math.isfinite(localCenter)) || !float.IsFinite(radius) || !float.IsFinite(impulse))
                throw new System.ArgumentException("An explosion needs finite values.");
            if (!(radius > 0f))
                throw new System.ArgumentException("The radius of an explosion must be above zero.", nameof(radius));
            if (!bodies.IsAlive(body))
                return false;
            if (pendingExplosionCount >= MaxExplosionsPerStep)
                return false;

            pendingExplosions[pendingExplosionCount++] = new ExplosionRecord
            {
                centerRadius = new float4(float3.zero, radius),
                impulse = impulse,
                seed = explosionSeed++,
                anchorSlot = (uint)body.Slot + 1u,
                anchorLocal = new float4(localCenter, 0f),
            };
            pendingAnchoredCount++;
            return true;
        }

        public ForceFieldHandle AddForceField(in ForceFieldDescriptor field)
        {
            field.Validate();
            for (int slot = 0; slot < MaxForceFields; slot++)
            {
                if (forceFieldUsed[slot])
                    continue;

                forceFieldUsed[slot] = true;
                forceFieldGenerations[slot]++;
                forceFieldRecords[slot] = field.ToRecord();
                forceFieldCount++;
                if (field.kind == ForceKind.Spring)
                    springCount++;
                forceFieldSlots = System.Math.Max(forceFieldSlots, slot + 1);
                forceFieldsDirty = true;
                return new ForceFieldHandle(slot, forceFieldGenerations[slot]);
            }
            return ForceFieldHandle.Invalid;
        }

        public bool UpdateForceField(ForceFieldHandle handle, in ForceFieldDescriptor field)
        {
            field.Validate();
            if (!IsForceFieldAlive(handle))
                return false;

            forceFieldRecords[handle.Slot] = field.ToRecord();
            forceFieldsDirty = true;
            return true;
        }

        public bool RemoveForceField(ForceFieldHandle handle)
        {
            if (!IsForceFieldAlive(handle))
                return false;

            int slot = handle.Slot;
            if (forceFieldRecords[slot].ident.x == (uint)ForceKind.Spring)
                springCount--;
            forceFieldUsed[slot] = false;
            forceFieldRecords[slot] = default;
            forceFieldCount--;
            while (forceFieldSlots > 0 && !forceFieldUsed[forceFieldSlots - 1])
                forceFieldSlots--;
            forceFieldsDirty = true;
            return true;
        }

        public bool IsForceFieldAlive(ForceFieldHandle handle)
        {
            return handle.IsValid && handle.Slot < MaxForceFields && forceFieldUsed[handle.Slot] && forceFieldGenerations[handle.Slot] == handle.Generation;
        }

        public int ForceFieldCount => forceFieldCount;

        public int PendingExplosionCount => pendingExplosionCount;

        public bool BroadphaseEnabled => broadphase != null;

        public void EnableBroadphase(int dynamicPairCapacity, int staticPairCapacity = 1024)
        {
            if (shaders.Broadphase == null)
                throw new System.InvalidOperationException("The AvbdShaderSet has no broadphase shader.");
            broadphase?.Dispose();
            broadphase = new AvbdBroadphase(shaders.Broadphase, bodies.Capacity, dynamicPairCapacity, staticPairCapacity);
        }

        public void DisableBroadphase()
        {
            if (constraints != null && constraints.HasContacts)
                throw new System.InvalidOperationException("The narrow phase reads the pairs of the broadphase; it cannot be disabled with contacts.");
            broadphase?.Dispose();
            broadphase = null;
        }

        internal AvbdBroadphase Broadphase => broadphase;

        public void Dispose()
        {
            if (graphStepQueued)
            {
                graphStepQueued = false;
                AvbdRenderGraphStep.Unqueue(this);
                bodies.SetPendingStepFlush(null);
            }
            bodies.WaitForAsyncWork();
            asyncCommands?.Release();
            asyncCommands = null;
            BeforeVelocityUpdate = null;
            broadphase?.Dispose();
            broadphase = null;
            sleep.Dispose();
            explosionBuffer?.Release();
            explosionBuffer = null;
            pendingExplosionCount = 0;
            pendingAnchoredCount = 0;
            forceFieldBuffer?.Release();
            forceFieldBuffer = null;
            forceFieldAccumBuffer?.Release();
            forceFieldAccumBuffer = null;
            if (ownsConstraints)
                constraints.Dispose();
            constraints = null;
            ownsConstraints = false;
        }

        GraphicsBuffer ResidualBuffer()
        {
            sleep.Prepare(settings.enableSleeping, bodies);
            return sleep.Residual;
        }

        bool IslandsWanted => constraints != null && (settings.enableSleeping || constraints.HasIslandUsers);

        internal void DispatchIslands()
        {
            if (!IslandsWanted)
                return;
            AvbdIslands islands = constraints.Islands;
            if (settings.islandIterations > 0)
                islands.MaxIterations = settings.islandIterations;
            islands.Compute(constraints, settings.enableSleeping);
        }

        internal void DispatchSleep()
        {
            if (!settings.enableSleeping || constraints == null)
                return;
            sleep.DispatchSleep(bodies, constraints, settings, constraints.Islands);
        }

        void DispatchSleepWake(bool blasts, bool forces)
        {
            if (!settings.enableSleeping || constraints == null)
                return;
            sleep.DispatchWake(bodies, constraints, settings, constraints.Islands,
                               blasts ? explosionBuffer : null, blasts ? pendingExplosionCount : 0,
                               forces ? forceFieldBuffer : null, forces ? forceFieldSlots : 0);
        }

        internal void DispatchPredict()
        {
            PreparePredictInputs();

            Cs shader = shaders.Predict;
            SolverUniforms.Bind(shader, settings);

            bool forces = forceFieldCount > 0;
            bool blasts = pendingExplosionCount > 0;
            int kernel = forces ? (blasts ? predictForcesExplosionsKernel : predictForcesKernel) : (blasts ? predictExplosionsKernel : predictKernel);

            if (blasts && pendingAnchoredCount > 0)
            {
                shader.SetInt(ExplosionCountId, pendingExplosionCount);
                shader.SetBuffer(resolveExplosionsKernel, ExplosionsId, explosionBuffer);
                bodies.BindTo(shader, resolveExplosionsKernel);
                shader.Dispatch(resolveExplosionsKernel, 1, 1, 1);
            }
            DispatchSleepWake(blasts, forces);

            if (forces)
            {
                shader.SetBuffer(kernel, ForceFieldsId, forceFieldBuffer);
                shader.SetInt(ForceFieldCountId, forceFieldSlots);

                shader.SetBuffer(kernel, ForceFieldAccumId, forceFieldAccumBuffer);

                if (springCount > 0)
                {
                    shader.SetBuffer(forceFieldClearKernel, ForceFieldAccumId, forceFieldAccumBuffer);
                    shader.Dispatch(forceFieldClearKernel, 1, 1, 1);

                    shader.SetBuffer(forceFieldAccumulateKernel, ForceFieldsId, forceFieldBuffer);
                    shader.SetInt(ForceFieldCountId, forceFieldSlots);
                    shader.SetBuffer(forceFieldAccumulateKernel, ForceFieldAccumId, forceFieldAccumBuffer);
                    bodies.BindTo(shader, forceFieldAccumulateKernel);
                    AvbdDispatch.Linear(shader, forceFieldAccumulateKernel, bodies.HighWaterMark);
                }
            }

            if (blasts)
            {
                shader.SetInt(ExplosionCountId, pendingExplosionCount);
                shader.SetBuffer(kernel, ExplosionsId, explosionBuffer);
                pendingExplosionCount = 0;
                pendingAnchoredCount = 0;
                explosionsUploaded = false;
            }

            bodies.BindTo(shader, kernel);
            AvbdDispatch.Linear(shader, kernel, bodies.HighWaterMark);
        }

        bool explosionsUploaded;

        void PreparePredictInputs()
        {
            if (forceFieldCount > 0)
            {
                if (forceFieldBuffer == null)
                {
                    forceFieldBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, MaxForceFields, Unity.Collections.LowLevel.Unsafe.UnsafeUtility.SizeOf<ForceFieldRecord>());
                    forceFieldsDirty = true;
                }
                if (forceFieldsDirty)
                {
                    forceFieldBuffer.SetData(forceFieldRecords);
                    forceFieldsDirty = false;
                }
                if (forceFieldAccumBuffer == null)
                    forceFieldAccumBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, MaxForceFields * 4, sizeof(uint));
            }

            if (pendingExplosionCount > 0 && !explosionsUploaded)
            {
                if (explosionBuffer == null)
                    explosionBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, MaxExplosionsPerStep, Unity.Collections.LowLevel.Unsafe.UnsafeUtility.SizeOf<ExplosionRecord>());
                explosionBuffer.SetData(pendingExplosions, 0, 0, pendingExplosionCount);
                explosionsUploaded = true;
            }
        }

        internal void DispatchVelocity()
        {
            Cs shader = shaders.Velocity;
            SolverUniforms.Bind(shader, settings);
            bool damping = (settings.sphereContactLinearDamping > 0f || settings.sphereContactAngularDamping > 0f) && constraints != null && constraints.HasContacts;
            int kernel = damping ? velocityContactKernel : velocityKernel;
            bodies.BindTo(shader, kernel);
            shader.SetBuffer(kernel, BodyResidualId, ResidualBuffer());
            shader.SetBuffer(kernel, SleepAnchorId, sleep.Anchor);
            shader.SetInt(SleepRebaseId, sleepRebase ? 1 : 0);
            if (damping)
            {
                shader.SetBuffer(kernel, ListId, constraints.List);
                shader.SetBuffer(kernel, ContactPairsId, constraints.ContactPairsBuffer);
            }
            AvbdDispatch.Linear(shader, kernel, bodies.HighWaterMark);
        }

        void DispatchTailAsync(bool finalDual, bool sleepNow)
        {
            GraphicsFence sweepsDone = Graphics.CreateGraphicsFence(GraphicsFenceType.AsyncQueueSynchronisation, SynchronisationStageFlags.ComputeProcessing);
            CommandBuffer cmd = BeginAsyncCommands(sweepsDone);
            AvbdRecording.Current = cmdRecorder;
            try
            {
                if (finalDual)
                    DispatchFinalDual();
                DispatchIslands();
                DispatchVelocity();
                if (sleepNow)
                    DispatchSleep();
            }
            finally
            {
                AvbdRecording.Current = null;
            }
            EndAsyncCommands(cmd, null);
        }

        internal void DispatchPrimalSweep(bool fusedDual = false, bool dualOfPreviousSweep = false)
        {
            BindPrimalSweep(fusedDual);
            DispatchBoundPrimalSweep(fusedDual && dualOfPreviousSweep);
        }

        void BindPrimalSweep(bool fusedDual)
        {
            if (constraints == null)
                return;

            Cs shader = shaders.Primal;
            if (fusedDual)
                shader.EnableKeyword(FusedDualKeyword);
            else
                shader.DisableKeyword(FusedDualKeyword);
            SolverUniforms.Bind(shader, settings);
            bodies.BindTo(shader, primalKernel);
            shader.SetBuffer(primalKernel, RecordsId, constraints.Records);
            BindPlastic(shader, primalKernel);
            shader.SetBuffer(primalKernel, ContactPairsId, constraints.ContactPairsBuffer);
            shader.SetBuffer(primalKernel, ContactPointsId, constraints.ContactPointsBuffer);
            shader.SetBuffer(primalKernel, ListId, constraints.List);
            shader.SetBuffer(primalKernel, ColorBodiesId, constraints.ColorBodies);
            shader.SetBuffer(primalKernel, ColorWorkId, constraints.ColorWork);
            shader.SetBuffer(primalKernel, StatusId, constraints.Status);
            shader.SetBuffer(primalKernel, BodyResidualId, ResidualBuffer());
        }

        void DispatchBoundPrimalSweep(bool runsDual, bool lastSweep = false)
        {
            if (constraints == null)
                return;

            Cs shader = shaders.Primal;
            uint sweepId = 0u;
            if (runsDual)
            {
                dualSweepCounter = dualSweepCounter >= MaxSweepId ? 1u : dualSweepCounter + 1u;
                sweepId = dualSweepCounter;
                lastDualSweep = sweepId;
            }
            shader.SetInt(DualSweepId, (int)sweepId);
            shader.SetInt(ResidualWriteId, settings.enableSleeping && lastSweep ? 1 : 0);
            for (int color = 0; color < constraints.ColorCount; color++)
            {
                shader.SetInt(ColorId, color);
                shader.DispatchIndirect(primalKernel, constraints.ColorArgs, (uint)(color * AvbdGraphColoring.ArgsStride));
            }
        }

        internal void DispatchSolveHeader()
        {
            if (constraints == null)
                return;

            Cs shader = shaders.Predict;
            bodies.BindTo(shader, solveHeaderKernel);
            AvbdDispatch.Linear(shader, solveHeaderKernel, bodies.HighWaterMark);
        }

        internal void DispatchConstraintInit()
        {
            DispatchConstraintKernel(initKernel);
        }

        internal void DispatchDual()
        {
            DispatchConstraintKernel(dualKernel, false);
        }

        void SetFinalDualUniforms(bool final)
        {
            Cs shader = shaders.Dual;
            shader.SetInt(ClearMarksId, final ? 1 : 0);
            shader.SetInt(LastSweepId, final ? (int)lastDualSweep : 0);
            shader.SetInt(FinalUpdatesId, final ? settings.iterations : 0);
        }

        internal void DispatchFinalDual()
        {
            DispatchConstraintKernel(dualKernel, true);
            DispatchDualContacts(true);
        }

        internal void DispatchBroadphase()
        {
            if (broadphase == null && constraints != null && constraints.HasContacts)
                broadphase = new AvbdBroadphase(shaders.Broadphase, bodies.Capacity, constraints.CandidateCapacity, constraints.StaticCandidateCapacity);
            broadphase?.Run(bodies, constraints);
        }

        internal void DispatchNarrowphase()
        {
            if (constraints == null || !constraints.HasContacts)
                return;
            if (broadphase == null)
                throw new System.InvalidOperationException("The narrow phase needs the pairs of the broadphase: run DispatchBroadphase first.");

            Cs shader = shaders.Narrowphase;
            int slots = constraints.ContactCapacity;
            foreach (int kernel in new[] { npClearKernel, npPlanKernel, npRetireKernel, npAllocateKernel, narrowphaseKernel })
            {
                bodies.BindTo(shader, kernel);
                shader.SetBuffer(kernel, ContactPairsId, constraints.ContactPairsBuffer);
                shader.SetBuffer(kernel, ContactPointsId, constraints.ContactPointsBuffer);
                shader.SetBuffer(kernel, PairTableId, constraints.PairTableBuffer);
                shader.SetBuffer(kernel, FreeListId, constraints.FreeListBuffer);
                shader.SetBuffer(kernel, NpControlId, constraints.PoolControlBuffer);
                shader.SetBuffer(kernel, DirtySlotsId, constraints.DirtySlotsBuffer);
                shader.SetBuffer(kernel, PairsId, broadphase.Pairs);
                shader.SetBuffer(kernel, BpControlId, broadphase.Control);
                shader.SetBuffer(kernel, NpArgsId, constraints.NpArgsBuffer);
                shader.SetBuffer(kernel, GroundSlotId, constraints.GroundSlotBuffer);
            }
            SolverUniforms.Bind(shader, settings);
            shader.SetInt(SlotCapacityId, slots);
            shader.SetInt(TableMaskId, constraints.PairTableSize - 1);
            shader.SetInt(DynamicPairCapacityId, broadphase.DynamicPairCapacity);
            shader.SetInt(StaticPairCapacityId, broadphase.StaticPairCapacity);

            AvbdDispatch.Linear(shader, npClearKernel, constraints.PairTableSize);
            shader.Dispatch(npPlanKernel, 1, 1, 1);
            shader.DispatchIndirect(npRetireKernel, constraints.NpArgsBuffer, NpArgsOffset(ContactLayout.PoolArgsRetire));

            shader.SetInt(BinId, 0);
            shader.DispatchIndirect(npAllocateKernel, constraints.NpArgsBuffer, NpArgsOffset(ContactLayout.PoolArgsAllocateDynamic));
            shader.SetInt(BinId, 1);
            shader.DispatchIndirect(npAllocateKernel, constraints.NpArgsBuffer, NpArgsOffset(ContactLayout.PoolArgsAllocateStatic));

            bool terrain = bodies.HeightfieldBody.IsValid && bodies.IsAlive(bodies.HeightfieldBody);
            if (terrain)
                DispatchHeightfieldAllocate();

            shader.Dispatch(npPlanKernel, 1, 1, 1);
            shader.DispatchIndirect(narrowphaseKernel, constraints.NpArgsBuffer, NpArgsOffset(ContactLayout.PoolArgsNarrowphase));
            if (terrain)
                DispatchHeightfieldNarrowphase();
        }

        Cs HeightfieldShader()
        {
            ComputeShader shader = shaders.HeightfieldNarrowphase;
            if (shader == null)
                throw new System.InvalidOperationException("The AvbdShaderSet has no heightfield narrowphase shader, and there is a heightfield body.");
            return shader;
        }

        void BindHeightfieldStage(Cs shader, int kernel)
        {
            bodies.BindTo(shader, kernel);
            shader.SetBuffer(kernel, ContactPairsId, constraints.ContactPairsBuffer);
            shader.SetBuffer(kernel, ContactPointsId, constraints.ContactPointsBuffer);
            shader.SetBuffer(kernel, FreeListId, constraints.FreeListBuffer);
            shader.SetBuffer(kernel, NpControlId, constraints.PoolControlBuffer);
            shader.SetBuffer(kernel, ConstraintOtherId, constraints.ListOther);
            shader.SetBuffer(kernel, GroundSlotId, constraints.GroundSlotBuffer);
        }

        void SetHeightfieldUniforms(Cs shader)
        {
            SolverUniforms.Bind(shader, settings);
            shader.SetInt(SlotCapacityId, constraints.ContactCapacity);
            shader.SetInt(GroundSlotCapacityId, constraints.GroundContactCapacity);
            shader.SetInt(HeightfieldBodyId, bodies.HeightfieldBody.Slot);
        }

        void DispatchHeightfieldAllocate()
        {
            Cs shader = HeightfieldShader();
            BindHeightfieldStage(shader, hfAllocateKernel);
            SetHeightfieldUniforms(shader);
            AvbdDispatch.Linear(shader, hfAllocateKernel, bodies.HighWaterMark);
        }

        void DispatchHeightfieldNarrowphase()
        {
            Cs shader = HeightfieldShader();
            BindHeightfieldStage(shader, hfNarrowphaseKernel);
            SetHeightfieldUniforms(shader);
            shader.DispatchIndirect(hfNarrowphaseKernel, constraints.NpArgsBuffer, NpArgsOffset(ContactLayout.PoolArgsGround));
        }

        static uint NpArgsOffset(int entry) => (uint)(entry * AvbdIndirect.ArgsStride);

        internal void DispatchDualContacts(bool final = false)
        {
            if (constraints == null || !constraints.HasContacts)
                return;

            Cs shader = shaders.Dual;
            SetFinalDualUniforms(final);
            SolverUniforms.Bind(shader, settings);
            bodies.BindTo(shader, dualContactKernel);
            shader.SetBuffer(dualContactKernel, ContactPairsId, constraints.ContactPairsBuffer);
            shader.SetBuffer(dualContactKernel, ContactPointsId, constraints.ContactPointsBuffer);
            shader.SetBuffer(dualContactKernel, NpControlId, constraints.PoolControlBuffer);
            shader.SetInt(GroundSlotStartId, constraints.ContactCapacity);
            shader.DispatchIndirect(dualContactKernel, constraints.NpArgsBuffer, NpArgsOffset(ContactLayout.PoolArgsDual));
        }

        void DispatchConstraintKernel(int kernel, bool final = false)
        {
            if (constraints == null || constraints.RecordCount == 0)
                return;

            Cs shader = shaders.Dual;
            if (kernel == dualKernel)
                SetFinalDualUniforms(final);
            SolverUniforms.Bind(shader, settings);
            bodies.BindTo(shader, kernel);
            shader.SetBuffer(kernel, RecordsId, constraints.Records);
            BindPlastic(shader, kernel);
            AvbdDispatch.Linear(shader, kernel, constraints.RecordCount);
        }

        void BindPlastic(Cs shader, int kernel)
        {
            if (constraints.HasPlasticJoints)
            {
                shader.EnableKeyword(PlasticKeyword);
                shader.SetBuffer(kernel, PlasticHotId, constraints.PlasticHotBuffer);
                shader.SetBuffer(kernel, PlasticColdId, constraints.PlasticColdBuffer);
            }
            else
            {
                shader.DisableKeyword(PlasticKeyword);
            }
        }
    }
}
