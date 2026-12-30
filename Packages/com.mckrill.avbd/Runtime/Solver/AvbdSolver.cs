using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace McKrill.Avbd
{
    /// <summary>
    /// Runs the solver stages on the GPU for the bodies of one <see cref="AvbdBodyBuffers"/>.
    /// The solver does not own the body or constraint buffers; dispose them separately. Without constraint buffers it creates an
    /// empty set of its own at the first step (so that free bodies still get their primal solve), and <see cref="Dispose"/> releases that one.
    /// <see cref="Step"/> runs a whole step: edits, constraint rebuild, predict, the iterations and the velocity update.
    /// Joints and springs come from an optional <see cref="AvbdConstraintBuffers"/>, which also owns the manifold pool if it was created with
    /// a contact capacity: then every step runs the broadphase (stage B) and the narrow phase (stage N) on the pairs it finds.
    /// </summary>
    public sealed class AvbdSolver : System.IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdShaderSet shaders;
        AvbdConstraintBuffers constraints;
        bool ownsConstraints;
        AvbdBroadphase broadphase;
        readonly AvbdSleep sleep;             // stage Z
        long sleepStepCounter;                // steps recorded or run with sleeping on, for sleepCheckInterval and the rebase
        bool sleepRebase;                     // the step being run or recorded moves the sleep anchors and restarts the quiet counters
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
        /// <summary>The largest id of a sweep that runs a fused dual update. It must fit the mark of a contact pair (<c>AVBD_CONTACT_MARK_MASK</c>, 24 bits above the stick bits); the ids count up and wrap to 1.</summary>
        internal const uint MaxSweepId = ContactCodec.MarkMask;

        uint dualSweepCounter; // ids of the sweeps that run a fused dual update: 1, 2, ..., MaxSweepId, never 0 (see DispatchPrimalSweep)
        uint lastDualSweep;    // the id of the last of them in this step, 0 if the step has none

        /// <summary>
        /// Run the dual update of the joints inside the primal sweeps (default true), not in a dispatch of its own after every sweep. The update after sweep k
        /// then happens at the start of sweep k + 1, in the thread of the first body of the joint that is solved (the one of the lower color, so that
        /// neither body has moved yet and the joint sees the poses of the end of sweep k), and one dual dispatch after the last sweep does the rest: with
        /// 30 iterations that is 1 dual dispatch instead of 30, and 29 fewer reads of every joint record and of both of its poses. The result is the same as
        /// without, to rounding (a joint that no solved body touches, such as one between two static bodies, gets all its updates in the last dispatch, one
        /// after the other). It adds the update to the register-bound primal kernel, so it is a switch: compare both in a GPU trace. Takes effect at the
        /// next step. The contacts do the same: the first solved body of a manifold runs the dual update of its points in the stamp, and marks the pair in
        /// <c>ident.w</c> (above the stick bits); <c>DualContact</c> runs once after the last sweep instead of after every one.
        /// </summary>
        public bool FuseDualUpdate { get; set; } = true;

        /// <summary>
        /// Run the last two dispatches of a step, the final dual update and the velocity update (the "tail"), on the GPU's async compute queue, so that they can
        /// overlap the work that the graphics queue does next: with shadows on, that is the URP shadow pass, which draws the bodies from the poses of this step
        /// while the tail only reads those poses (it writes the velocities, the joint records and the contact pairs, which the renderer does not read). Set it from
        /// whether the shadows are on; it is false by default and takes effect at the next <see cref="Step"/>.
        ///
        /// How it works: after the last primal sweep the graphics queue signals a fence, the tail is recorded into a command buffer that waits for it and runs on
        /// the compute queue, and <see cref="AvbdBodyBuffers.WaitForAsyncWork"/> makes the graphics queue wait for the tail's own fence. The next
        /// <see cref="Step"/> and everything that writes the body buffers through this package (<see cref="AvbdBodyBuffers.ApplyEdits()"/>, the group mover and
        /// labeler) call it first. The CPU never waits. Nothing is changed for a platform without async compute and graphics fences
        /// (<see cref="AsyncComputeSupported"/>), where the tail runs inline as usual. If you read the velocities, the constraints or the contacts back, or write
        /// the body buffers yourself, call <see cref="AvbdBodyBuffers.WaitForAsyncWork"/> first. The poses can be drawn at once.
        /// Whether it is faster depends on the GPU and the scene: an async queue shares the shader cores with the graphics queue. Compare in a GPU trace.
        /// </summary>
        public bool OverlapTailWithRendering { get; set; }

        /// <summary>
        /// Run the whole of every step on the GPU's async compute queue, while the graphics queue draws the previous step: rendering runs one frame behind the physics.
        /// Set it from a toggle; it is false by default and takes effect at the next <see cref="Step"/>. It replaces <see cref="OverlapTailWithRendering"/> when both are set.
        ///
        /// How it works: <see cref="Step"/> first does what must be done on the CPU or on the graphics queue (the edits, a rebuild of the constraints, the uploads of the
        /// contacts, force fields and explosions), copies the poses into <see cref="AvbdBodyBuffers.RenderState"/> (the poses of the end of the step before: what
        /// rendering has to read, not <see cref="AvbdBodyBuffers.State"/>), signals a graphics fence, and records every dispatch of the step (the broadphase, predict,
        /// narrow phase, constraint lists, coloring, the sweeps, the dual updates and the velocity update) into one command buffer that waits for that fence and runs
        /// on the compute queue. The graphics queue draws the copy meanwhile, and waits for the step's own fence at the next <see cref="AvbdBodyBuffers.WaitForAsyncWork"/>,
        /// which the next <see cref="Step"/>, <see cref="AvbdBodyBuffers.ApplyEdits()"/> (so the group mover, labeler and raycaster) and the reads and writes of the constraint
        /// buffers call first. The CPU never waits for the step.
        ///
        /// A step that needs the CPU to wait runs as before, on the graphics queue, before the rendering of its frame: the step after a rebuild of the constraints (they are
        /// colored from scratch and read back), a step with contacts that has to color from scratch (the first one, every <see cref="AvbdConstraintBuffers.PersistentColoring"/> off,
        /// a coloring order other than hashed, or more bodies than the persistent coloring takes), and every step on a platform without async compute and graphics fences
        /// (<see cref="AsyncComputeSupported"/>), which also keeps the copy of the poses from being made. <see cref="LastStepUsedAsyncStep"/> says what the last step did.
        /// If you read anything back, or write a body buffer yourself, call <see cref="AvbdBodyBuffers.WaitForAsyncWork"/> first; draw from
        /// <see cref="AvbdBodyBuffers.RenderState"/>, bound to the materials every frame. The picture is one frame behind the physics, and so is what you see of anything you
        /// do to the bodies (the physics acts on it in the next step, the picture shows it one frame after that).
        /// Whether it is faster depends on the GPU and the scene, and how much of the frame the rendering takes: the two queues share the shader cores and the memory
        /// bandwidth. Compare in a GPU trace.
        ///
        /// With the URP renderer feature (<c>AvbdRenderGraphFeature</c>, Add Renderer Feature > AVBD Step) the copy of the poses and the step are not issued from <see cref="Step"/> but
        /// from the render graph of the next camera that renders, right in front of the shadow pass: the copy on the graphics queue, the step on the compute queue, and a join
        /// pass at the end of the frame that makes the graphics queue wait for the step in the frame (no fence is kept across frames). <see cref="Step"/> only does the CPU work
        /// then (edits, rebuild, uploads) and queues the step. If no camera renders before the next <see cref="Step"/> or the next call that needs the buffers
        /// (<see cref="AvbdBodyBuffers.WaitForAsyncWork"/>), the step runs from there as described above. <see cref="LastStepUsedRenderGraph"/> says whether a camera ran it.
        /// </summary>
        public bool OverlapStepWithRendering { get; set; }

        /// <summary>True if the GPU and graphics API support an async compute queue and graphics fences, which <see cref="OverlapTailWithRendering"/> and <see cref="OverlapStepWithRendering"/> need.</summary>
        public static bool AsyncComputeSupported => SystemInfo.supportsAsyncCompute && SystemInfo.supportsGraphicsFence;

        /// <summary>True if the last <see cref="Step"/> ran its tail on the async compute queue (which a step that ran entirely on it did too).</summary>
        public bool LastStepUsedAsyncTail { get; private set; }

        /// <summary>True if the last <see cref="Step"/> ran entirely on the async compute queue (<see cref="OverlapStepWithRendering"/>).</summary>
        public bool LastStepUsedAsyncStep { get; private set; }

        CommandBuffer asyncCommands;
        readonly CommandBufferRecorder cmdRecorder = new CommandBufferRecorder();

        // Keyword of the variants of the primal and dual shaders that read the plastic array (AvbdPlasticRecords.hlsl).
        const string PlasticKeyword = "AVBD_PLASTIC_JOINTS";
        // Keyword of the variant of the primal shader that runs the dual update of the joints itself (see FuseDualUpdate).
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

        /// <summary>Most explosions one <see cref="Step"/> applies (<see cref="Explode"/> returns false for more). Mirrors AVBD_MAX_EXPLOSIONS in AvbdExplosions.hlsl.</summary>
        public const int MaxExplosionsPerStep = 16;

        // Explosions queued for the next step, and the buffer they are uploaded to (made at the first explosion).
        readonly ExplosionRecord[] pendingExplosions = new ExplosionRecord[MaxExplosionsPerStep];
        int pendingExplosionCount;
        int pendingAnchoredCount; // of those, the ones whose center is relative to a body
        uint explosionSeed;
        GraphicsBuffer explosionBuffer;

        /// <summary>Most force fields a solver holds at once (<see cref="AddForceField"/> returns an invalid handle for more). Mirrors AVBD_MAX_FORCE_FIELDS in AvbdForceFields.hlsl.</summary>
        public const int MaxForceFields = 16;

        // The force fields: a small table, kept here and uploaded when it changes (made at the first use; 16 records of 64 B). An empty slot has kind 0.
        readonly ForceFieldRecord[] forceFieldRecords = new ForceFieldRecord[MaxForceFields];
        readonly uint[] forceFieldGenerations = new uint[MaxForceFields];
        readonly bool[] forceFieldUsed = new bool[MaxForceFields];
        int forceFieldCount;     // fields in use
        int forceFieldSlots;     // one past the last slot in use: what the shader loops over
        bool forceFieldsDirty;
        GraphicsBuffer forceFieldBuffer;
        GraphicsBuffer forceFieldAccumBuffer; // 4 words per field: the centroid sums of the spring fields (made with the first force field)
        int springCount;                      // spring fields in use

        /// <param name="constraints">Joints and springs, or null for a solver of free bodies only.</param>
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

            // The contact kernels are only needed with contacts, but an asset that has the dual shader has the kernel.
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

        /// <summary>Solver constants. Takes effect at the next step. Throws ArgumentException for out-of-range values.</summary>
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

        /// <summary>
        /// Runs one whole step. Applies pending body edits (stage E) and constraint changes, then runs the broadphase (B) and predict (P), with
        /// contacts the narrow phase (N), the constraint warm start (D), per iteration a primal sweep (V) and the dual update (D), and finally the
        /// velocity update (U).
        /// The constraint lists (stage G) are built and the graph is colored (stage C) on the GPU. With contacts, both are rebuilt every step after the
        /// narrow phase; neither waits for the GPU: the lists need no readback, and the coloring keeps the colors of the step before and is tuned from statistics that
        /// arrive a few frames late (<see cref="AvbdConstraintBuffers.PersistentColoring"/>). A rebuild (constraints or bodies added) still colors from scratch and waits.
        /// With <see cref="AvbdSolverSettings.enableSleeping"/>, stage Z lets quiet bodies sleep after the velocity update and wakes them before the predict of a step.
        /// Stages S and R do not exist yet; the constraints come from <see cref="AvbdConstraintBuffers"/>.
        /// Must be called from the main thread. The previous step's results are the next step's input, so call it once per time step.
        /// </summary>
        public void Step()
        {
            bodies.WaitForAsyncWork(); // the step (or the tail of the step) before may still be running on the compute queue
            sleep.Prepare(settings.enableSleeping, bodies); // makes the buffers (an upload): before anything of the step is recorded
            bodies.ApplyEdits();
            if (constraints == null)
            {
                constraints = new AvbdConstraintBuffers(bodies, 1, shaders);
                ownsConstraints = true;
            }
            if (constraints.NeedsRebuild)
                constraints.Rebuild();
            if (IslandsWanted)
                constraints.Islands.Prepare(); // makes the buffers (an upload): before anything of the step is recorded

            // The renderer reads a copy of the poses made here, before this step moves anything: one frame behind, and free of the step's writes.
            bool delayedRendering = OverlapStepWithRendering && AsyncComputeSupported;
            bodies.SetRenderStateCopy(delayedRendering);

            LastStepUsedAsyncStep = delayedRendering && constraints.CanColorWithoutWaiting();
            LastStepUsedRenderGraph = false;
            if (LastStepUsedAsyncStep && AvbdRenderGraphStep.FeatureCount > 0 && RenderStateReady == null)
            {
                // The URP renderer feature does the copy of the poses and the step itself, from the render graph, right in front of the shadow pass (QueueGraphStep).
                // Until it does, or if no camera renders before the next call that needs the buffers, FlushGraphStep runs the step as below.
                QueueGraphStep();
                LastStepUsedAsyncTail = true;
                return;
            }
            bodies.UpdateRenderState();
            if (LastStepUsedAsyncStep)
            {
                StepOnComputeQueue(); // calls RenderStateReady when the graphics queue has done its part
                LastStepUsedAsyncTail = true; // the tail is part of what ran there
                return;
            }
            if (delayedRendering)
                RenderStateReady?.Invoke(); // a step that runs inline: the copy is made, the stages are still to be issued
            // A handler of BeforeVelocityUpdate moves bodies (writes poses) in the tail, which the renderer reads while the tail runs on the async queue: with a handler the tail runs inline.
            RunStages(false, OverlapTailWithRendering && AsyncComputeSupported && BeforeVelocityUpdate == null && !RollingResistanceActive);
        }

        /// <summary>
        /// Called by <see cref="Step"/> at the point where the rendering of the frame can be issued: with <see cref="OverlapStepWithRendering"/>, after the copy of the poses
        /// (<see cref="AvbdBodyBuffers.RenderState"/>) and the uploads of the step have been issued and the fence that the step's commands wait for has been created, and before the
        /// step's dispatches are recorded, which takes CPU time. Whatever the handler issues, typically the draw calls and <c>Camera.Render()</c> of the camera that shows the bodies,
        /// goes to the graphics queue right behind the copy, so the GPU starts on the rendering while the CPU is still recording the step, and the step runs on the compute queue
        /// beside it. The poses it draws are the copy, not the poses that the step writes. The handler must not call anything that waits for, writes or reads back the body or
        /// constraint buffers (<see cref="AvbdBodyBuffers.ApplyEdits()"/>, <see cref="AvbdBodyBuffers.WaitForAsyncWork"/>, readbacks): the step is not issued yet. It is called once per
        /// <see cref="Step"/>, so a handler that renders a frame has to render once per frame itself. Only called when the option is in effect (supported and on). While it is set,
        /// the URP renderer feature does not take the step.
        /// </summary>
        public System.Action RenderStateReady { get; set; }

        // ---- the step inside the URP render graph (AvbdRenderGraphFeature) ----------------------------------------------------------------------------------------------------

        /// <summary>True if the last <see cref="Step"/> was left to the URP renderer feature, which has run it in the render graph of a camera (it is false again while the step is only queued).</summary>
        public bool LastStepUsedRenderGraph { get; private set; }

        bool graphStepQueued;

        // What the CPU has to do before the step's dispatches goes first (the uploads), then the step is put on the list that the renderer feature takes from.
        void QueueGraphStep()
        {
            if (constraints.HasContacts)
                constraints.PrepareContacts();
            PreparePredictInputs();
            graphStepQueued = true;
            AvbdRenderGraphStep.Queue(this);
            bodies.SetPendingStepFlush(FlushGraphStep);
        }

        // The step was queued for the render graph and nothing ran it: does what Step does without the feature (the copy of the poses, then the step on the compute queue).
        // Called by the body buffers when something needs the buffers (WaitForAsyncWork), and so at the start of the next Step.
        void FlushGraphStep()
        {
            if (!graphStepQueued)
                return;
            graphStepQueued = false;
            AvbdRenderGraphStep.Unqueue(this);
            bodies.UpdateRenderState();
            StepOnComputeQueue(true);
        }

        /// <summary>For the URP renderer feature: takes the queued step, if there is one. Returns false if none is queued (or it was flushed already).</summary>
        internal bool TakeQueuedGraphStep()
        {
            if (!graphStepQueued)
                return false;
            graphStepQueued = false;
            bodies.SetPendingStepFlush(null);
            LastStepUsedRenderGraph = true;
            return true;
        }

        /// <summary>For the URP renderer feature, graphics queue pass: the copy of the poses for rendering, recorded into <paramref name="recorder"/>.</summary>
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

        /// <summary>
        /// For the URP renderer feature, async compute pass: every dispatch of the step, recorded into <paramref name="recorder"/>. The render graph makes the pass wait for the
        /// copy of the poses and the graphics queue wait for the pass at the join pass, so no fence of ours is involved: the body buffers only have to run the statistics request
        /// of the coloring when they are next asked to wait.
        /// </summary>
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

        /// <summary>For the URP renderer feature: the buffer that the copy of the poses writes, for the render graph's dependency tracking.</summary>
        internal GraphicsBuffer RenderStateBuffer => bodies.RenderState;

        // The stages of a step, from the broadphase to the velocity update, as dispatches or, while AvbdRecording.Current is set, as commands in a buffer.
        // `uploadsDone`: the CPU-side inputs of the contacts and of predict have been uploaded already (StepOnComputeQueue does it before its fence).
        // `asyncTail`: the last two dispatches go to the compute queue (OverlapTailWithRendering).
        void RunStages(bool uploadsDone, bool asyncTail)
        {
            // Stage B, on the poses of the end of the previous step, like the reference solver's broadphase.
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
                // The last step before a rebase is tested whatever the interval: with an interval above sleepMinSteps + 1 the other tests can all miss the steps of a period in which
                // the counters are high enough.
                sleepNow = step % settings.sleepCheckInterval == 0 || step % period == period - 1;
            }
            bool fused = FuseDualUpdate && (constraints.RecordCount > 0 || constraints.HasContacts);
            lastDualSweep = 0u;
            for (int it = 0; it < settings.iterations; it++)
            {
                if (it == 0)
                    BindPrimalSweep(fused); // once for all the sweeps of the step
                DispatchBoundPrimalSweep(fused && it > 0, it == settings.iterations - 1); // the first sweep has no dual update before it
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
                DispatchFinalDual(); // the update of the last sweep, which no sweep follows, and the marks of the sweeps
            DispatchIslands(); // after the last dual update, where a joint breaks: what BeforeVelocityUpdate (the rotation driver) and the sleep test of this step read
            try
            {
                BeforeVelocityUpdate?.Invoke();
            }
            finally
            {
                DispatchVelocity(); // runs even if a handler threw, so the step is never left without its velocity update
            }
            if (sleepNow)
                DispatchSleep();
        }

        // The whole step on the async compute queue (OverlapStepWithRendering). What has to be done on the CPU, or by commands on the graphics queue, comes first; a fence
        // made after it is what the compute queue waits for, so the dispatches that follow see it all. Nothing in the recorded part reads back or uploads (see
        // AvbdConstraintBuffers.CanColorWithoutWaiting), and the statistics request of the coloring, which needs the finished step, is made when the graphics queue has waited for it.
        void StepOnComputeQueue(bool uploadsDone = false)
        {
            if (!uploadsDone)
            {
                if (constraints.HasContacts)
                    constraints.PrepareContacts();
                PreparePredictInputs();
            }
            GraphicsFence ready = Graphics.CreateGraphicsFence(GraphicsFenceType.AsyncQueueSynchronisation, SynchronisationStageFlags.ComputeProcessing);

            // The graphics queue has done everything the step's commands wait for (the copy of the poses, the uploads). What is issued from here on is queued behind it, and
            // the commands below do not wait for it: the rendering can start on the graphics queue while the step is recorded and runs on the compute queue.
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

        // An empty command buffer for the compute queue that starts by waiting for `ready`.
        CommandBuffer BeginAsyncCommands(GraphicsFence ready)
        {
            asyncCommands ??= new CommandBuffer { name = "AVBD step (async)" };
            CommandBuffer cmd = asyncCommands;
            cmdRecorder.Cmd = cmd;
            cmd.Clear();
            cmd.SetExecutionFlags(CommandBufferExecutionFlags.AsyncCompute); // on an empty buffer, after every Clear, in case Clear resets the flags
            cmd.WaitOnAsyncGraphicsFence(ready);
            return cmd;
        }

        // Signals a fence at the end of the commands, runs them on the compute queue and hands the fence to the body buffers, which make the graphics queue wait for it.
        void EndAsyncCommands(CommandBuffer cmd, System.Action afterWait)
        {
            GraphicsFence done = cmd.CreateGraphicsFence(GraphicsFenceType.AsyncQueueSynchronisation, SynchronisationStageFlags.ComputeProcessing);
            Graphics.ExecuteCommandBufferAsync(cmd, ComputeQueueType.Default);
            bodies.SetAsyncWork(done, afterWait);
        }

        /// <summary>
        /// Raised in every <see cref="Step"/> after the last sweep and the last dual update (the constraints have been solved and the fractures of the step are in the joint flags) and before the velocity
        /// update (stage U). A handler may move bodies here, with the start pose left alone (<see cref="GroupRotateOptions.KeepStart"/>): the velocity update then derives each body's velocity from
        /// the whole move of the step, the handler's move included (<see cref="AvbdGroupRotationDriver"/> turns groups of bodies this way). Handlers run on the main thread, in the step; they must not
        /// call <see cref="Step"/>, and a handler that adds or removes bodies or constraints finds them applied at the start of the next step, not in this one. If a handler throws, the velocity update
        /// still runs and the exception then leaves <see cref="Step"/>.
        /// <para>
        /// With <see cref="OverlapStepWithRendering"/> (and in the URP render graph) the step is recorded, and the handler runs while it is recorded, not in <see cref="Step"/> (the render graph feature records it
        /// when a camera renders, or <see cref="AvbdBodyBuffers.WaitForAsyncWork"/> flushes it): what it issues has to be recorded too. The dispatches of the group rotator and of
        /// <see cref="AvbdConnectivity"/> do that by themselves; a handler must not wait for the GPU, read anything back, upload, or call what waits for the step (<see cref="AvbdBodyBuffers.ApplyEdits()"/>). While the event
        /// has a handler, <see cref="OverlapTailWithRendering"/> is not used (the tail runs inline): the tail would write poses that the renderer is drawing. Subscribe only while there is something to do.
        /// </para>
        /// </summary>
        public event System.Action BeforeVelocityUpdate;

        /// <summary>True while <see cref="BeforeVelocityUpdate"/> has a handler.</summary>
        internal bool HasBeforeVelocityUpdateHandler => BeforeVelocityUpdate != null;

        /// <summary>
        /// Queues an explosion for the next <see cref="Step"/>: a one-shot radial impulse. In that step's predict stage every solved body (not
        /// static, not kinematic) whose center of mass is closer than <paramref name="radius"/> to <paramref name="center"/> has its velocity changed by
        /// <c>impulse * (1 - distance / radius)^2 / mass</c> along the line from the center, so a light body flies faster than a heavy one and
        /// nothing is moved at the edge. The impulse acts a little off the center of mass (a quarter of the body's radius, in a direction hashed from the
        /// slot and the explosion), so a body is also given a small spin. There is no upward bias and no shock wave: every body in range is hit in the same step.
        /// The constraints and contacts solve the step like any other, so a jointed structure is loaded through its joints.
        /// </summary>
        /// <param name="center">World position of the explosion.</param>
        /// <param name="radius">Reach in meters; above zero.</param>
        /// <param name="impulse">Impulse in N s that a body at the center would receive. May be negative (an implosion).</param>
        /// <returns>False if <see cref="MaxExplosionsPerStep"/> explosions are already queued for the next step; the explosion is dropped.</returns>
        /// <exception cref="System.ArgumentException">A value is not finite, or the radius is not above zero.</exception>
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

        /// <summary>
        /// As <see cref="Explode(float3, float, float)"/>, with the center given relative to a body: <paramref name="localCenter"/> is in the frame of
        /// <paramref name="body"/> (origin at its center of mass, along its axes). At the start of the step that applies it, the GPU turns it into the world
        /// position of that point of the body from the pose the last step left, so an explosion that was asked for a few frames ago (a ray cast answers late)
        /// goes off where that point of the body is now, not where it was. A body that was removed before the step applies it gives no explosion.
        /// </summary>
        /// <param name="body">The body the center is relative to.</param>
        /// <param name="localCenter">The center in the frame of the body, in meters.</param>
        /// <returns>False if the body is not alive, or if <see cref="MaxExplosionsPerStep"/> explosions are already queued for the next step; the explosion is dropped.</returns>
        /// <exception cref="System.ArgumentException">A value is not finite, or the radius is not above zero.</exception>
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
                centerRadius = new float4(float3.zero, radius), // the center is resolved on the GPU
                impulse = impulse,
                seed = explosionSeed++,
                anchorSlot = (uint)body.Slot + 1u,
                anchorLocal = new float4(localCenter, 0f),
            };
            pendingAnchoredCount++;
            return true;
        }

        /// <summary>
        /// Adds a force that acts on a group of bodies in every <see cref="Step"/> from now on, until it is removed: stage P adds its acceleration to the
        /// inertial target (the same place as gravity), so contacts and joints resist it like gravity. The group is the bodies whose group mask has a bit
        /// in common with the mask of the field; the label is the group mask that every body already has, so no per-body data is added. A body in
        /// several groups gets the sum of their fields. Examples: <c>AddForceField(ForceFieldDescriptor.Wing(wings, up, area))</c> gives lift to the blocks
        /// labelled <c>wings</c> only; <c>ForceFieldDescriptor.GravityScale(light, 0.3f)</c> makes the bodies labelled <c>light</c> fall slowly.
        /// Static and kinematic bodies are never moved. A step without fields runs the plain predict kernel.
        /// </summary>
        /// <returns>The handle of the field, or <see cref="ForceFieldHandle.Invalid"/> if <see cref="MaxForceFields"/> fields exist already.</returns>
        /// <exception cref="System.ArgumentException">A value is not valid for the kind of the field (see <see cref="ForceFieldDescriptor"/>).</exception>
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

        /// <summary>Replaces what a field does (its kind may change too), for example to change a thrust or a gravity scale while it runs. The new values apply from the next step.</summary>
        /// <returns>False if the handle is stale or invalid.</returns>
        /// <exception cref="System.ArgumentException">A value is not valid for the kind of the field.</exception>
        public bool UpdateForceField(ForceFieldHandle handle, in ForceFieldDescriptor field)
        {
            field.Validate();
            if (!IsForceFieldAlive(handle))
                return false;

            forceFieldRecords[handle.Slot] = field.ToRecord();
            forceFieldsDirty = true;
            return true;
        }

        /// <summary>Removes a force field. Its slot can be given to a new field; the old handle stays stale.</summary>
        /// <returns>False if the handle is stale or invalid.</returns>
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

        /// <summary>True if the handle is of a force field that has not been removed.</summary>
        public bool IsForceFieldAlive(ForceFieldHandle handle)
        {
            return handle.IsValid && handle.Slot < MaxForceFields && forceFieldUsed[handle.Slot] && forceFieldGenerations[handle.Slot] == handle.Generation;
        }

        /// <summary>Number of force fields in use.</summary>
        public int ForceFieldCount => forceFieldCount;

        /// <summary>Number of explosions queued for the next <see cref="Step"/>.</summary>
        public int PendingExplosionCount => pendingExplosionCount;

        /// <summary>True if <see cref="Step"/> runs the broadphase (stage B).</summary>
        public bool BroadphaseEnabled => broadphase != null;

        /// <summary>
        /// Makes <see cref="Step"/> run the broadphase (stage B) on the poses of the end of the previous step. The pairs stay in a GPU buffer.
        /// With contacts the solver runs the broadphase anyway (the narrow phase reads its pairs), with capacities derived from the contact
        /// capacity; this replaces it with one of the given capacities. Without contacts nothing reads the pairs, so this only costs time and is
        /// for tools and tests. Calling it again replaces the broadphase.
        /// </summary>
        /// <param name="dynamicPairCapacity">Pairs of two solved bodies that can be stored; more are counted and dropped.</param>
        /// <param name="staticPairCapacity">Pairs of a solved body and a static or kinematic one that can be stored.</param>
        public void EnableBroadphase(int dynamicPairCapacity, int staticPairCapacity = 1024)
        {
            if (shaders.Broadphase == null)
                throw new System.InvalidOperationException("The AvbdShaderSet has no broadphase shader.");
            broadphase?.Dispose();
            broadphase = new AvbdBroadphase(shaders.Broadphase, bodies.Capacity, dynamicPairCapacity, staticPairCapacity);
        }

        /// <summary>Stops running the broadphase and releases its buffers. Not possible with contacts: the narrow phase needs its pairs.</summary>
        public void DisableBroadphase()
        {
            if (constraints != null && constraints.HasContacts)
                throw new System.InvalidOperationException("The narrow phase reads the pairs of the broadphase; it cannot be disabled with contacts.");
            broadphase?.Dispose();
            broadphase = null;
        }

        /// <summary>The broadphase, or null if there are no contacts and <see cref="EnableBroadphase"/> has not been called.</summary>
        internal AvbdBroadphase Broadphase => broadphase;

        /// <summary>Releases the constraint buffers the solver created for itself, if any, and the broadphase. Safe to call more than once.</summary>
        public void Dispose()
        {
            if (graphStepQueued)
            {
                // A step that was queued for the render graph is dropped, not run: the solver is going away.
                graphStepQueued = false;
                AvbdRenderGraphStep.Unqueue(this);
                bodies.SetPendingStepFlush(null);
            }
            bodies.WaitForAsyncWork(); // the tail may still use the buffers that are released below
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

        // The residual buffer for the kernels that declare it: made here if sleeping is on and it does not exist yet (a dispatch alone, outside Step), a dummy otherwise.
        GraphicsBuffer ResidualBuffer()
        {
            sleep.Prepare(settings.enableSleeping, bodies);
            return sleep.Residual;
        }

        // Whether the islands are computed every step: sleeping reads them, and so does every AvbdConnectivity of the constraint buffers.
        bool IslandsWanted => constraints != null && (settings.enableSleeping || constraints.HasIslandUsers);

        // The islands (AvbdIslands): the connected components of the joint graph (and, for sleeping, of the joints and contacts), from scratch, once per step, with no check for a change. After the last dual update of the step (where a joint
        // can break) and before the velocity update, so that the sleep test of the step and the AvbdConnectivity.Refresh of BeforeVelocityUpdate see the joints as the solve left them.
        internal void DispatchIslands()
        {
            if (!IslandsWanted)
                return;
            AvbdIslands islands = constraints.Islands;
            if (settings.islandIterations > 0)
                islands.MaxIterations = settings.islandIterations;
            islands.Compute(constraints, settings.enableSleeping); // sleeping reads the contact islands
        }

        // Stage Z, after the velocity update: the sleep test. Does nothing without sleeping.
        internal void DispatchSleep()
        {
            if (!settings.enableSleeping || constraints == null)
                return;
            sleep.DispatchSleep(bodies, constraints, settings, constraints.Islands);
        }

        // Stage Z, before the predict: applies the requests to wake bodies and adds the bodies that the explosions and the force fields of this step reach (their world
        // centers must be resolved already). Does nothing without sleeping.
        void DispatchSleepWake(bool blasts, bool forces)
        {
            if (!settings.enableSleeping || constraints == null)
                return;
            sleep.DispatchWake(bodies, constraints, settings, constraints.Islands,
                               blasts ? explosionBuffer : null, blasts ? pendingExplosionCount : 0,
                               forces ? forceFieldBuffer : null, forces ? forceFieldSlots : 0);
        }

        // Stage P over every slot that has ever been used. With explosions queued it runs the variant that applies them first, and the queue is emptied. With
        // force fields it runs the variant that adds their acceleration.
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
                // Centers relative to a body become world positions first, from the poses before this predict moves anything. (Before stage Z wakes the bodies they reach.)
                shader.SetInt(ExplosionCountId, pendingExplosionCount);
                shader.SetBuffer(resolveExplosionsKernel, ExplosionsId, explosionBuffer);
                bodies.BindTo(shader, resolveExplosionsKernel);
                shader.Dispatch(resolveExplosionsKernel, 1, 1, 1);
            }
            DispatchSleepWake(blasts, forces); // before the spring sums below, which count the bodies that the predict moves

            if (forces)
            {
                shader.SetBuffer(kernel, ForceFieldsId, forceFieldBuffer);
                shader.SetInt(ForceFieldCountId, forceFieldSlots);

                // The kernel declares the sums of the springs even when no spring exists, so the buffer is always bound (256 bytes).
                shader.SetBuffer(kernel, ForceFieldAccumId, forceFieldAccumBuffer);

                if (springCount > 0)
                {
                    // The spring fields pull the centroid of their group: sum it first, over the poses at the start of the step.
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

        // The part of stage P that is done on the CPU: makes the buffers of the force fields and the explosions and uploads what changed. Idempotent, so
        // DispatchPredict can call it again; StepOnComputeQueue calls it before the fence that the recorded dispatches wait for (an upload cannot be recorded).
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

        // With rolling resistance the velocity update also writes poses, which the renderer may be reading while an asynchronous tail runs.
        bool RollingResistanceActive => settings.sphereRollingResistance > 0f && constraints != null && constraints.HasContacts
            && bodies.HeightfieldBody.IsValid && bodies.IsAlive(bodies.HeightfieldBody); // it acts on contacts with the ground only

        // Stage U over every slot that has ever been used. Reads the pose and the start-of-step pose, writes the Motion record.
        // With rolling resistance, the kernel that also applies it to the spheres on the ground (it reads the ground slots, the pairs and the points, which the
        // plain kernel does not need, so the plain one stays the one that every other scene runs).
        internal void DispatchVelocity()
        {
            Cs shader = shaders.Velocity;
            SolverUniforms.Bind(shader, settings);
            bool rolling = RollingResistanceActive;
            int kernel = rolling ? velocityContactKernel : velocityKernel;
            bodies.BindTo(shader, kernel);
            shader.SetBuffer(kernel, BodyResidualId, ResidualBuffer()); // read with sleeping on only, bound always
            shader.SetBuffer(kernel, SleepAnchorId, sleep.Anchor);      // (made by the call above)
            shader.SetInt(SleepRebaseId, sleepRebase ? 1 : 0);
            if (rolling)
            {
                shader.SetBuffer(kernel, GroundSlotId, constraints.GroundSlotBuffer);
                shader.SetBuffer(kernel, ContactPairsId, constraints.ContactPairsBuffer);
                shader.SetBuffer(kernel, ContactPointsId, constraints.ContactPointsBuffer);
            }
            AvbdDispatch.Linear(shader, kernel, bodies.HighWaterMark);
        }

        // The tail of a step (the final dual update, if the step fused it, and the velocity update) on the async compute queue. The graphics queue has just
        // issued the last sweep, so a fence created now is reached when the sweep is done; the commands wait for it on the compute queue, run, and signal a fence
        // of their own, which the body buffers hand to the graphics queue at the next WaitForAsyncWork. Uniforms and buffer bindings are recorded into the
        // commands (AvbdRecording), so the shaders' immediate state is not touched. The poses are not written by anything in here: the renderer can draw them meanwhile.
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

        // Stage V: one primal sweep. One dispatch per color; the dispatches of one sweep run in order, because a body reads the
        // poses that the earlier colors just wrote. Each dispatch is indirect: the size of a color is only known on the GPU, where stage C
        // wrote the arguments, and the host only knows how many colors there are. Does nothing without constraints.
        //
        // `fusedDual` picks the variant of the shader that can run the dual update of the joints itself (AVBD_FUSED_DUAL), and `dualOfPreviousSweep` makes this
        // sweep do it: the sweep then updates every joint that a solved body touches, with the poses of the end of the sweep before, so the first sweep of a
        // step does not, and every step that fuses ends with DispatchDual(true). Without fusedDual it is the plain sweep.
        //
        // This binds and dispatches, for a sweep on its own. A step calls the two halves itself: BindPrimalSweep once, then DispatchBoundPrimalSweep per iteration.
        internal void DispatchPrimalSweep(bool fusedDual = false, bool dualOfPreviousSweep = false)
        {
            BindPrimalSweep(fusedDual);
            DispatchBoundPrimalSweep(fusedDual && dualOfPreviousSweep);
        }

        // What every sweep of a step shares: the keywords, the solver uniforms and the buffers. They stay set on the primal shader (or in the commands being
        // recorded) until something sets them again, and nothing between the sweeps of a step uses that shader.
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
            shader.SetBuffer(primalKernel, BodyResidualId, ResidualBuffer()); // written by the last sweep of a step with sleeping on, bound always
        }

        // One sweep with what BindPrimalSweep set: only the id of the sweep and the color change. `runsDual` is only for the fused variant.
        void DispatchBoundPrimalSweep(bool runsDual, bool lastSweep = false)
        {
            if (constraints == null)
                return;

            Cs shader = shaders.Primal;
            uint sweepId = 0u;
            if (runsDual)
            {
                // A joint that a sweep has updated holds this id, so the next sweep does not take it for updated. The marks are cleared at the end of every
                // step, so a wrap-around cannot meet an old one. The ids fit the 24 bits of the mark of a contact pair (and a joint's mark is a float word, so they
                // keep clear of the exponent bits that make a NaN).
                dualSweepCounter = dualSweepCounter >= MaxSweepId ? 1u : dualSweepCounter + 1u;
                sweepId = dualSweepCounter;
                lastDualSweep = sweepId;
            }
            shader.SetInt(DualSweepId, (int)sweepId);
            shader.SetInt(ResidualWriteId, settings.enableSleeping && lastSweep ? 1 : 0); // the sleep test's measure of the force on a body: from the last sweep only
            for (int color = 0; color < constraints.ColorCount; color++)
            {
                shader.SetInt(ColorId, color);
                shader.DispatchIndirect(primalKernel, constraints.ColorArgs, (uint)(color * AvbdGraphColoring.ArgsStride));
            }
        }

        // Stage V, once per step before the first sweep: gathers the flags, the moments and mass and the range in the constraint list of every body into
        // the 32 B record (BodySolveRecord) that the sweeps read, in place of those three arrays. Run it after the edits, the lists, the colors and the
        // predict of the step, and again after anything that changes a body's flags, mass or list before a sweep that is dispatched alone (the tests do).
        internal void DispatchSolveHeader()
        {
            if (constraints == null)
                return;

            Cs shader = shaders.Predict;
            bodies.BindTo(shader, solveHeaderKernel);
            AvbdDispatch.Linear(shader, solveHeaderKernel, bodies.HighWaterMark);
        }

        // Stage D, once per step after stage P: evaluates every joint at the start-of-step pose and warm-starts its variables.
        internal void DispatchConstraintInit()
        {
            DispatchConstraintKernel(initKernel);
        }

        // Stage D, after every primal sweep: multiplier, penalty and fracture update of every joint.
        internal void DispatchDual()
        {
            DispatchConstraintKernel(dualKernel, false);
        }

        // The words that make a dispatch of the Dual or DualContact kernel the last one of a step that fused the dual update (or not): see DispatchFinalDual.
        void SetFinalDualUniforms(bool final)
        {
            Cs shader = shaders.Dual;
            shader.SetInt(ClearMarksId, final ? 1 : 0);
            shader.SetInt(LastSweepId, final ? (int)lastDualSweep : 0);
            shader.SetInt(FinalUpdatesId, final ? settings.iterations : 0);
        }

        // Stage D, after the last sweep of a step that fused the update into the sweeps: the update of that last sweep, the clearing of the marks the sweeps
        // left in the records and in the contact pairs, and for a joint or a manifold that no sweep touched (no solved body is on it) the updates of all the
        // iterations. Joints first, then contacts: they do not depend on each other.
        internal void DispatchFinalDual()
        {
            DispatchConstraintKernel(dualKernel, true);
            DispatchDualContacts(true);
        }

        // Stage B: with contacts it is created at the first step, with capacities that go with the contact capacity. Runs on the poses of the end
        // of the previous step, so call it before predict.
        internal void DispatchBroadphase()
        {
            if (broadphase == null && constraints != null && constraints.HasContacts)
                broadphase = new AvbdBroadphase(shaders.Broadphase, bodies.Capacity, constraints.CandidateCapacity, constraints.StaticCandidateCapacity);
            broadphase?.Run(bodies, constraints);
        }

        // Stage N, after stage B and stage P (it reads the start-of-step poses): frees the slots of recycled bodies, lets the new pairs of the
        // broadphase take slots, and collides every used slot. Every kernel but the first is dispatched indirectly, with sizes that NpPlan computed
        // on the GPU from the pool's high-water mark and the pair counts of the broadphase: the host reads no count, and the work follows the number
        // of manifolds and pairs, not the capacities. NpPlan runs twice: for the first kernels, and again for the sizes that depend on the slots
        // NpAllocate took (Narrowphase, and the dual update of the contacts after every primal sweep).
        internal void DispatchNarrowphase()
        {
            if (constraints == null || !constraints.HasContacts)
                return;
            if (broadphase == null)
                throw new System.InvalidOperationException("The narrow phase needs the pairs of the broadphase: run DispatchBroadphase first.");

            Cs shader = shaders.Narrowphase;
            int slots = constraints.ContactCapacity;
            // The kernels of this shader fill the slots of the pairs of bodies only. NpPlan and NpRetire also visit the ground's region, which the heightfield stage fills.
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

            shader.Dispatch(npPlanKernel, 1, 1, 1); // the high-water mark may have grown
            shader.DispatchIndirect(narrowphaseKernel, constraints.NpArgsBuffer, NpArgsOffset(ContactLayout.PoolArgsNarrowphase));
            if (terrain)
                DispatchHeightfieldNarrowphase();
        }

        // The heightfield stage (AvbdHeightfieldNarrowphase.compute), a separate shader that shares the manifold pool with stage N: HfAllocate takes the slots of the bodies that touch the
        // terrain after NpAllocate, from the pool's ground region, and HfNarrowphase collides the slots of that region (NpPlan sizes its dispatch). Neither is dispatched without a heightfield body.
        Cs HeightfieldShader()
        {
            ComputeShader shader = shaders.HeightfieldNarrowphase; // checked before it becomes a Cs, a struct, which cannot be null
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

        // Stage D for the contacts, after every primal sweep (or, for a step that fused the update into the sweeps, once after the last: `final`, see
        // DispatchFinalDual): one thread per manifold slot below the high-water marks of the pool's two regions (a free slot skips), which updates the points of its pair.
        // Dispatched indirectly with the arguments the narrow phase of this step planned.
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

        // One thread per constraint. Constraints are independent, so there is no coloring and one dispatch covers them all.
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

        // Picks the variant of the shader the constraint buffers need: with a plastic array the kernels that read it, otherwise the kernels without any
        // plastic code (and no extra buffer). The keyword belongs to the shader asset, so every stage sets it for its shader before it dispatches.
        void BindPlastic(Cs shader, int kernel)
        {
            if (constraints.HasPlasticJoints)
            {
                shader.EnableKeyword(PlasticKeyword);
                shader.SetBuffer(kernel, PlasticHotId, constraints.PlasticHotBuffer);
                shader.SetBuffer(kernel, PlasticColdId, constraints.PlasticColdBuffer); // only the kernels that run the dual update declare it
            }
            else
            {
                shader.DisableKeyword(PlasticKeyword);
            }
        }
    }
}
