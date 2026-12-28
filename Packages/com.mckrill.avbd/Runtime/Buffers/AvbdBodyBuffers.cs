using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

namespace McKrill.Avbd
{
    /// <summary>
    /// Owns the per-body GPU arrays and applies edits to them (stage E).
    ///
    /// Spawn, Remove and the Set methods only record edits on the CPU and return at once. ApplyEdits
    /// merges the recorded edits into at most one command per slot, uploads them and runs the edit kernel.
    /// A body is a row in the arrays, never a GameObject. The arrays have a fixed capacity.
    ///
    /// Methods must be called from the main thread. Disposing the object releases every buffer.
    /// </summary>
    public sealed class AvbdBodyBuffers : IDisposable
    {
        /// <summary>Default number of commands uploaded and dispatched at a time.</summary>
        public const int DefaultCommandBatchSize = 1024;

        /// <summary>Largest command batch: keeps one dispatch within the 65535 thread group limit.</summary>
        public const int MaxCommandBatchSize = 65535 * AvbdConst.GroupSize;

        const int MaxGroupsPerDispatch = 65535;

        static readonly int CapacityId = Shader.PropertyToID("_Capacity");
        static readonly int BaseId = Shader.PropertyToID("_Base");
        static readonly int CommandCountId = Shader.PropertyToID("_CommandCount");
        static readonly int CommandsId = Shader.PropertyToID("_Commands");
        static readonly int BodyStateId = Shader.PropertyToID("_BodyState");
        static readonly int RenderStateId = Shader.PropertyToID("_RenderState");
        static readonly int BodyPoseId = Shader.PropertyToID("_BodyPose");
        static readonly int BodyInertialId = Shader.PropertyToID("_BodyInertial");
        static readonly int BodyMassId = Shader.PropertyToID("_BodyMass");
        static readonly int BodyMotionId = Shader.PropertyToID("_BodyMotion");
        static readonly int BodyShapeId = Shader.PropertyToID("_BodyShape");
        static readonly int BodyMetaId = Shader.PropertyToID("_BodyMeta");
        static readonly int BodyRangeId = Shader.PropertyToID("_BodyRange");
        static readonly int BodyFlagsId = Shader.PropertyToID("_BodyFlags");
        static readonly int BodyColorId = Shader.PropertyToID("_BodyColor");
        static readonly int BodySolveId = Shader.PropertyToID("_BodySolve");
        static readonly int HeightfieldId = Shader.PropertyToID("_Heightfield");
        static readonly int HeightfieldSlopesId = Shader.PropertyToID("_HeightfieldSlopes");
        static readonly int HeightfieldGridId = Shader.PropertyToID("_HeightfieldGrid");
        static readonly int HeightfieldRangeId = Shader.PropertyToID("_HeightfieldRange");

        readonly BodyEditQueue queue;
        readonly ComputeShader shader;
        readonly int clearKernel;
        readonly int applyKernel;
        readonly int copyStateKernel;
        readonly int commandBatchSize;
        readonly List<EditCommand> drained = new List<EditCommand>();
        readonly HashSet<int> structuralSlots = new HashSet<int>();

        GraphicsBuffer state;
        GraphicsBuffer pose;
        GraphicsBuffer inertial;
        GraphicsBuffer mass;
        GraphicsBuffer motion;
        GraphicsBuffer shape;
        GraphicsBuffer meta;
        GraphicsBuffer range;
        GraphicsBuffer flags;
        GraphicsBuffer color;
        GraphicsBuffer solve;
        GraphicsBuffer commands;
        Texture2D heightfield;
        Texture2D heightfieldSlopes;
        HeightfieldData heightfieldData;
        BodyHandle heightfieldBody;
        bool disposed;

        /// <summary>Set by the solver from <see cref="AvbdSolverSettings.enableSleeping"/>: the constraint buffers then ask a sleeping body to wake when a joint is added to it.</summary>
        internal bool SleepingEnabled { get; set; }

        /// <param name="capacity">Number of body slots. Fixed for the lifetime of the object.</param>
        /// <param name="commandBatchSize">Commands uploaded per dispatch. Larger edit batches are applied in several dispatches.</param>
        /// <param name="editShader">The edit compute shader. Defaults to the one in the package's shader set.</param>
        public AvbdBodyBuffers(int capacity, int commandBatchSize = DefaultCommandBatchSize, ComputeShader editShader = null)
        {
            BodyBufferCapacity.Validate(capacity);
            if (commandBatchSize < 1 || commandBatchSize > MaxCommandBatchSize)
                throw new ArgumentOutOfRangeException(nameof(commandBatchSize), "Command batch size must be between 1 and " + MaxCommandBatchSize + ".");
            if (!SystemInfo.supportsComputeShaders)
                throw new InvalidOperationException("Compute shaders are not supported on this device.");

            shader = editShader != null ? editShader : AvbdShaderSet.Load()?.BodyEdits;
            if (shader == null)
                throw new InvalidOperationException("The body edit compute shader was not found. Check the AvbdShaderSet asset.");

            this.commandBatchSize = commandBatchSize;
            clearKernel = shader.FindKernel("ClearBodies");
            applyKernel = shader.FindKernel("ApplyEdits");
            copyStateKernel = shader.FindKernel("CopyState");
            queue = new BodyEditQueue(capacity);

            try
            {
                state = Create(capacity, BodyRecordStrides.State);
                pose = Create(capacity, BodyRecordStrides.Pose);
                inertial = Create(capacity, BodyRecordStrides.Inertial);
                mass = Create(capacity, BodyRecordStrides.Mass);
                motion = Create(capacity, BodyRecordStrides.Motion);
                shape = Create(capacity, BodyRecordStrides.Shape);
                meta = Create(capacity, BodyRecordStrides.Meta);
                range = Create(capacity, BodyRecordStrides.Range);
                flags = Create(capacity, BodyRecordStrides.Flags);
                color = Create(capacity, BodyRecordStrides.Color);
                solve = Create(capacity, BodyRecordStrides.Solve);
                commands = Create(commandBatchSize, EditCommandStride.Size);
                ReplaceHeightfield(null);
            }
            catch
            {
                Dispose();
                throw;
            }

            ClearAllSlots();
        }

        static GraphicsBuffer Create(int count, int stride)
        {
            return new GraphicsBuffer(GraphicsBuffer.Target.Structured, count, stride);
        }

        // ---- state ------------------------------------------------------------------------------------

        /// <summary>Number of body slots.</summary>
        public int Capacity => queue.Capacity;

        /// <summary>Bodies alive, counting edits that have not been applied yet.</summary>
        public int AliveCount => queue.AliveCount;

        /// <summary>One past the highest slot ever used. Stage kernels that scan all slots need not go beyond it.</summary>
        public int HighWaterMark => queue.HighWaterMark;

        /// <summary>Spawn calls that failed because every slot was in use.</summary>
        public int OverflowCount => queue.OverflowCount;

        /// <summary>True if edits are waiting for <see cref="ApplyEdits()"/>.</summary>
        public bool HasPendingEdits => queue.PendingSlotCount > 0;

        /// <summary>
        /// Counts the applied batches that changed which bodies the solver solves or how much they weigh: a spawn, a remove, or a
        /// change of shape or of the kinematic flag. The constraint lists and the color buckets depend on it (see <see cref="AvbdConstraintBuffers"/>).
        /// </summary>
        internal int SolvedSetVersion { get; private set; }

        public bool IsAlive(BodyHandle handle) => queue.IsAlive(handle);

        /// <summary>Number of bodies removed so far; see <see cref="TryGetHandleSince"/>.</summary>
        internal uint RemovalSerial => queue.FreeSerial;

        /// <summary>
        /// The handle of the live body in a slot, unless the slot was freed after <paramref name="since"/> (a <see cref="RemovalSerial"/> from the time the
        /// slot number was computed): a result that names a slot is about the body that was in it then, which is gone if the slot was freed since.
        /// </summary>
        internal bool TryGetHandleSince(int slot, uint since, out BodyHandle handle) => queue.TryGetHandleSince(slot, since, out handle);

        /// <summary>
        /// Moves the slots that were spawned or removed since the last call into <paramref name="into"/> (which is not cleared first) and
        /// forgets them. The narrow phase uses it to drop the contact history of a recycled slot.
        /// </summary>
        internal void TakeStructuralSlots(HashSet<int> into)
        {
            into.UnionWith(structuralSlots);
            structuralSlots.Clear();
        }

        // ---- buffers for the other stages ---------------------------------------------------------------
        // Read-only by convention: only stage E writes the fields it owns (design doc, section 1).

        public GraphicsBuffer State => state;

        /// <summary>The current pose of every body (position, rotation), 32 B per body: a copy of the pose in <see cref="State"/> that the kernels that write it keep in step.</summary>
        public GraphicsBuffer Pose => pose;

        public GraphicsBuffer Inertial => inertial;
        public GraphicsBuffer Mass => mass;
        public GraphicsBuffer Motion => motion;
        public GraphicsBuffer Shape => shape;
        public GraphicsBuffer Meta => meta;
        public GraphicsBuffer Range => range;

        /// <summary>The flags word of every body (<see cref="BodyFlagLayout"/>: flags in the low 24 bits, the shape kind in the high 8), one uint per body.</summary>
        public GraphicsBuffer Flags => flags;

        /// <summary>The graph color of every body, one uint per body: <see cref="AvbdConst.Invalid"/> for a body that is not solved.</summary>
        public GraphicsBuffer Color => color;

        /// <summary>The primal sweep's view of every body (<see cref="BodySolveRecord"/>), derived once per step by <see cref="AvbdSolver.DispatchSolveHeader"/>. Stale between edits and that dispatch.</summary>
        public GraphicsBuffer Solve => solve;

        /// <summary>
        /// The heights that the narrow phase and the ray cast read: an R32_SFloat texture with one texel per vertex, texel (i, j) the height of vertex (i, j) (see
        /// AvbdHeightfield.hlsl). One texture for the one heightfield body there can be: while there is none it is a 1 x 1 placeholder, and it is never null. It is a new
        /// texture after a heightfield is spawned or removed, so bind it for every dispatch (<see cref="BindTo"/> does, with the parameters of the grid).
        /// </summary>
        public Texture2D Heightfield => heightfield;

        /// <summary>The precomputed slopes of the terrain, which the narrow phase makes its normals from: R32G32_SFloat, one texel per vertex. It is replaced along with <see cref="Heightfield"/>.</summary>
        internal Texture2D HeightfieldSlopes => heightfieldSlopes;

        /// <summary>The terrain of the heightfield body that is alive, or null.</summary>
        public HeightfieldData HeightfieldTerrain => heightfieldData;

        /// <summary>The handle of the heightfield body, invalid if there is none (and after it was removed).</summary>
        public BodyHandle HeightfieldBody => heightfieldBody;

        void RequireNoHeightfield()
        {
            if (heightfieldBody.IsValid && queue.IsAlive(heightfieldBody))
                throw new InvalidOperationException("There is a heightfield body already: only one can exist at a time. Remove it first.");
        }

        // Checked before the body is spawned: the device must be able to hold the heights in a texture.
        static void RequireHeightfieldTexture(HeightfieldData terrain)
        {
            if (terrain.CountX > SystemInfo.maxTextureSize || terrain.CountZ > SystemInfo.maxTextureSize)
                throw new InvalidOperationException("The heightfield has more vertices along a side than the largest texture of this device (" + SystemInfo.maxTextureSize + ").");
            if (!SystemInfo.IsFormatSupported(GraphicsFormat.R32_SFloat, GraphicsFormatUsage.Linear)
                || !SystemInfo.IsFormatSupported(GraphicsFormat.R32G32_SFloat, GraphicsFormatUsage.Linear))
                throw new InvalidOperationException("This device cannot filter R32_SFloat and R32G32_SFloat textures, which a heightfield needs.");
        }

        // The terrain goes to the GPU when its body is spawned (not with ApplyEdits: the texture is not part of the edit commands). The kernels that read it are not running: the
        // async work is finished first, and a step that is being recorded cannot be changed under its own feet.
        void AttachHeightfield(BodyHandle handle, HeightfieldData terrain)
        {
            if (AvbdRecording.Current != null)
                throw new InvalidOperationException("A heightfield cannot be spawned while the solver records a step for the async compute queue.");
            WaitForAsyncWork();
            heightfieldBody = handle;
            ReplaceHeightfield(terrain);
        }

        // Textures of the size of the terrain; for none, a single texel each (the parameters then say that there are no vertices).
        void ReplaceHeightfield(HeightfieldData terrain)
        {
            int countX = terrain != null ? terrain.CountX : 1;
            int countZ = terrain != null ? terrain.CountZ : 1;
            Texture2D heights = HeightfieldTexture("AVBD heightfield", countX, countZ, TextureFormat.RFloat, terrain != null ? terrain.ToTexels() : new float[1]);
            Texture2D slopes = HeightfieldTexture("AVBD heightfield slopes", countX, countZ, TextureFormat.RGFloat, terrain != null ? terrain.ToSlopeTexels() : new float2[1]);

            ReleaseHeightfield();
            heightfield = heights;
            heightfieldSlopes = slopes;
            heightfieldData = terrain;
        }

        static Texture2D HeightfieldTexture<T>(string name, int width, int height, TextureFormat format, T[] texels)
        {
            var texture = new Texture2D(width, height, format, false, true)
            {
                name = name,
                hideFlags = HideFlags.HideAndDontSave,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
            };
            texture.SetPixelData(texels, 0); // row by row, the row is z
            texture.Apply(false, true); // no mips; the CPU copy is in heightfieldData
            return texture;
        }

        void ReleaseHeightfield()
        {
            DestroyTexture(ref heightfield);
            DestroyTexture(ref heightfieldSlopes);
        }

        static void DestroyTexture(ref Texture2D texture)
        {
            if (texture == null)
                return;
            if (Application.isPlaying)
                UnityEngine.Object.Destroy(texture);
            else
                UnityEngine.Object.DestroyImmediate(texture);
            texture = null;
        }

        // ---- edits (recorded now, applied by ApplyEdits) ------------------------------------------------

        /// <summary>
        /// Reserves a slot for a new body. Returns <see cref="BodyHandle.Invalid"/> if the buffers are full
        /// (and counts it in <see cref="OverflowCount"/>). Throws ArgumentException for non-finite or out-of-range values.
        /// </summary>
        public BodyHandle Spawn(in BodyDescriptor descriptor)
        {
            ThrowIfDisposed();
            if (descriptor.heightfield != null)
            {
                RequireNoHeightfield();
                RequireHeightfieldTexture(descriptor.heightfield);
            }
            BodyHandle handle = queue.Spawn(descriptor);
            if (descriptor.heightfield != null && handle.IsValid)
                AttachHeightfield(handle, descriptor.heightfield);
            return handle;
        }

        /// <summary>
        /// Spawns a scene's bodies in one call: <c>handles[i]</c> is the handle of <c>descriptors[i]</c>, whatever the order of the slots. By default the
        /// bodies are placed in Z-curve order of their positions (<see cref="SpatialOrder"/>), which puts bodies that touch each other near each other in
        /// memory: the solver reads the poses of partners and neighbors by slot, so a pile that was built layer by layer (neighbors thousands of slots
        /// apart) runs faster in this order. Pass false to keep the order of the list. The order is physical and is made once; nothing is moved later.
        /// It matters on a fresh buffer: freed slots are reused first and take bodies wherever they are.
        /// Every descriptor is validated before the first body is spawned (ArgumentException, no slot used). Bodies that do not fit get the invalid
        /// handle and count in <see cref="OverflowCount"/>.
        /// </summary>
        public void SpawnBatch(IReadOnlyList<BodyDescriptor> descriptors, BodyHandle[] handles, bool spatialOrder = true)
        {
            ThrowIfDisposed();
            int heightfields = 0;
            for (int i = 0; i < descriptors.Count; i++)
            {
                if (descriptors[i].heightfield != null)
                {
                    RequireHeightfieldTexture(descriptors[i].heightfield);
                    heightfields++;
                }
            }
            if (heightfields > 1)
                throw new ArgumentException("A batch can hold only one heightfield.", nameof(descriptors));
            if (heightfields == 1)
                RequireNoHeightfield();

            queue.SpawnBatch(descriptors, handles, spatialOrder);

            if (heightfields == 1)
            {
                for (int i = 0; i < descriptors.Count; i++)
                {
                    if (descriptors[i].heightfield != null && handles[i].IsValid)
                        AttachHeightfield(handles[i], descriptors[i].heightfield);
                }
            }
        }

        /// <summary>Frees the body. Returns false for an invalid or stale handle.</summary>
        public bool Remove(BodyHandle handle)
        {
            ThrowIfDisposed();
            bool removed = queue.Remove(handle);
            if (removed && handle == heightfieldBody)
            {
                WaitForAsyncWork();
                heightfieldBody = BodyHandle.Invalid;
                ReplaceHeightfield(null);
            }
            return removed;
        }

        /// <summary>Teleports the body; also resets its step-start pose. Returns false for an invalid or stale handle.</summary>
        public bool SetPose(BodyHandle handle, float3 position, quaternion rotation)
        {
            ThrowIfDisposed();
            return queue.SetPose(handle, position, rotation);
        }

        /// <summary>Sets the velocities; also resets the previous velocity used by the adaptive warm start.</summary>
        public bool SetVelocity(BodyHandle handle, float3 linear, float3 angular)
        {
            ThrowIfDisposed();
            return queue.SetVelocity(handle, linear, angular);
        }

        /// <summary>Sets the box size and recomputes mass and inertia from the density. Density 0 makes the body static. For box bodies; see <see cref="SetRadius"/> for spheres.</summary>
        public bool SetShape(BodyHandle handle, float3 size, float density)
        {
            ThrowIfDisposed();
            if (handle == heightfieldBody && handle.IsValid)
                return false; // the shape of a terrain is its heights: spawn another heightfield
            return queue.SetShape(handle, size, density);
        }

        /// <summary>Sets the radius of a sphere body (a body spawned with <see cref="BodyDescriptor.Sphere"/>) and recomputes mass and inertia from the density.</summary>
        public bool SetRadius(BodyHandle handle, float radius, float density)
        {
            ThrowIfDisposed();
            if (handle == heightfieldBody && handle.IsValid)
                return false;
            return queue.SetRadius(handle, radius, density);
        }

        public bool SetFriction(BodyHandle handle, float friction)
        {
            ThrowIfDisposed();
            return queue.SetFriction(handle, friction);
        }

        public bool SetGroupMask(BodyHandle handle, uint groupMask)
        {
            ThrowIfDisposed();
            return queue.SetGroupMask(handle, groupMask);
        }

        public bool SetAppearanceId(BodyHandle handle, uint appearanceId)
        {
            ThrowIfDisposed();
            return queue.SetAppearanceId(handle, appearanceId);
        }

        public bool SetKinematic(BodyHandle handle, bool kinematic)
        {
            ThrowIfDisposed();
            return queue.SetKinematic(handle, kinematic);
        }

        /// <summary>
        /// Asks a sleeping body to wake up before the next step (see <see cref="AvbdSolverSettings.enableSleeping"/>). Does nothing to a body that is awake. Editing a sleeping
        /// body (anything but its appearance) wakes it too; moving it with the group mover does not.
        /// </summary>
        public bool Wake(BodyHandle handle)
        {
            ThrowIfDisposed();
            return queue.Wake(handle);
        }

        // ---- stage E ----------------------------------------------------------------------------------

        /// <summary>Uploads the recorded edits and runs the edit kernel. Returns the number of commands applied.</summary>
        public int ApplyEdits() => ApplyEdits(null);

        // Tests pass a list to receive the commands, to replay them on the CPU oracle.
        internal int ApplyEdits(List<EditCommand> applied)
        {
            ThrowIfDisposed();
            WaitForAsyncWork(); // the edit kernel, and the group movers and labelers that call this first, write what the async work reads
            if (AvbdRecording.Current != null && queue.PendingSlotCount > 0)
                throw new InvalidOperationException("Body edits cannot be applied while the solver records a step for the async compute queue: apply them before it (Step does).");

            drained.Clear();
            int total = queue.Drain(drained);
            if (applied != null)
                applied.AddRange(drained);
            if (total == 0)
                return 0;

            if (ChangesSolvedSet(drained))
                SolvedSetVersion++;
            for (int i = 0; i < drained.Count; i++)
            {
                uint kind = drained[i].header.x;
                if (kind == (uint)EditKind.Spawn || kind == (uint)EditKind.Remove)
                    structuralSlots.Add(drained[i].Slot);
            }

            BindBodyBuffers(applyKernel);
            shader.SetBuffer(applyKernel, CommandsId, commands);
            shader.SetInt(CapacityId, Capacity);

            for (int offset = 0; offset < total; offset += commandBatchSize)
            {
                int count = Math.Min(commandBatchSize, total - offset);
                commands.SetData(drained, offset, 0, count);
                shader.SetInt(CommandCountId, count);
                shader.Dispatch(applyKernel, (count + AvbdConst.GroupSize - 1) / AvbdConst.GroupSize, 1, 1);
            }
            return total;
        }

        static bool ChangesSolvedSet(List<EditCommand> commands)
        {
            const uint structural = (uint)(EditFields.Shape | EditFields.Kinematic);
            for (int i = 0; i < commands.Count; i++)
            {
                uint kind = commands[i].header.x;
                if (kind == (uint)EditKind.Spawn || kind == (uint)EditKind.Remove)
                    return true;
                if (kind == (uint)EditKind.Set && (commands[i].header.z & structural) != 0u)
                    return true;
            }
            return false;
        }

        // Puts every slot into the free state (rule P9: new buffers are never assumed to be zeroed).
        void ClearAllSlots()
        {
            BindBodyBuffers(clearKernel);
            shader.SetInt(CapacityId, Capacity);

            int groups = (Capacity + AvbdConst.GroupSize - 1) / AvbdConst.GroupSize;
            for (int firstGroup = 0; firstGroup < groups; firstGroup += MaxGroupsPerDispatch)
            {
                int count = Math.Min(MaxGroupsPerDispatch, groups - firstGroup);
                shader.SetInt(BaseId, firstGroup * AvbdConst.GroupSize);
                shader.Dispatch(clearKernel, count, 1, 1);
            }
        }

        void BindBodyBuffers(int kernel) => BindTo(shader, kernel);

        // ---- work on the async compute queue ------------------------------------------------------------

        GraphicsFence asyncFence;
        bool asyncPending;
        Action asyncDone; // runs on the CPU once the graphics queue has been made to wait for the async work: what has to follow it on the graphics queue

        /// <summary>True while the solver has work on the async compute queue that reads these buffers (see <see cref="AvbdSolver.OverlapTailWithRendering"/>) and nobody has made the graphics queue wait for it.</summary>
        public bool HasAsyncWork => asyncPending;

        /// <summary>
        /// Makes the GPU's graphics queue wait for the work that the solver put on the async compute queue (the final dual update and the velocity update of the last
        /// <see cref="AvbdSolver.Step"/>), if there is any. It returns at once on the CPU and does nothing when there is no such work. Everything that is dispatched or
        /// copied afterwards sees the finished results. The solver calls it at the start of every step and <see cref="ApplyEdits()"/>, <see cref="AvbdGroupMover"/> and
        /// <see cref="AvbdGroupLabeler"/> call it before they write the body buffers; call it yourself before any other GPU work that writes them or reads the velocities,
        /// and before reading a buffer back. Drawing the poses needs no wait: the async work does not write them.
        /// </summary>
        public void WaitForAsyncWork()
        {
            if (pendingStepFlush != null)
            {
                // A step was queued for the URP render graph and no camera has run it: it has to run now, before whatever called this touches the buffers.
                Action flush = pendingStepFlush;
                pendingStepFlush = null;
                flush();
            }
            if (!asyncPending)
                return;
            asyncPending = false;
            if (!asyncInRenderGraph)
                Graphics.WaitOnAsyncGraphicsFence(asyncFence);
            asyncInRenderGraph = false;
            Action done = asyncDone;
            asyncDone = null;
            done?.Invoke();
        }

        Action pendingStepFlush;
        bool asyncInRenderGraph; // the async work was run by the render graph, which made the graphics queue wait for it in the same frame: there is no fence to wait for

        // The solver has queued a step for the render graph; `flush` runs it by other means if something needs the buffers before a camera has run it. Null clears it.
        internal void SetPendingStepFlush(Action flush) => pendingStepFlush = flush;

        // The render graph ran the step on the async compute queue and joins it with the graphics queue within the frame (the join pass of the renderer feature), so the next
        // WaitForAsyncWork has no fence to wait for; it only runs `done` (the statistics request of the coloring), which is ordered after the frame's commands.
        internal void SetAsyncWorkInRenderGraph(Action done)
        {
            asyncPending = true;
            asyncInRenderGraph = true;
            asyncDone = done;
        }

        // The solver hands over the fence that the async work signals when it is done, and what to do on the graphics queue right after waiting for it
        // (the statistics readback of the coloring, which has to read what the async work wrote).
        internal void SetAsyncWork(GraphicsFence fence, Action done = null)
        {
            asyncFence = fence;
            asyncPending = true;
            asyncInRenderGraph = false;
            asyncDone = done;
        }

        // ---- the poses for rendering, one frame behind --------------------------------------------------

        GraphicsBuffer renderState;
        bool renderStateInUse;

        /// <summary>
        /// The buffer that rendering should read the poses from (<see cref="BodyStateRecord"/>, same layout as <see cref="State"/>). With
        /// <see cref="AvbdSolver.OverlapStepWithRendering"/> it is a copy of <see cref="State"/> that every <see cref="AvbdSolver.Step"/> makes before the physics of that step
        /// starts, so it holds the poses of the end of the step before and the GPU can draw it while the physics of the step runs on the compute queue (one frame behind).
        /// Otherwise it is <see cref="State"/> itself. The buffer changes when the option is switched, so bind it to the materials every frame (or when
        /// <see cref="RenderStateIsCopy"/> changes), not once.
        /// </summary>
        public GraphicsBuffer RenderState => renderStateInUse ? renderState : state;

        /// <summary>True if <see cref="RenderState"/> is the copy made by the solver, not <see cref="State"/>.</summary>
        public bool RenderStateIsCopy => renderStateInUse;

        // The solver switches the copy on and off with OverlapStepWithRendering. Switching on makes the buffer; it is filled by the first UpdateRenderState.
        internal void SetRenderStateCopy(bool enabled)
        {
            ThrowIfDisposed();
            if (enabled && renderState == null)
                renderState = Create(Capacity, BodyRecordStrides.State);
            renderStateInUse = enabled;
        }

        // Copies the poses of every slot in use into the render copy, in order with the graphics queue's work: call it after WaitForAsyncWork and before the
        // fence that the next async work waits for, so the copy sees the finished step and the next step starts after the copy.
        internal void UpdateRenderState()
        {
            ThrowIfDisposed();
            if (!renderStateInUse)
                return;
            int count = HighWaterMark;
            if (count <= 0)
                return;
            Cs cs = shader; // through Cs, so that the copy is recorded when the render graph feature does it
            cs.SetBuffer(copyStateKernel, BodyStateId, state);
            cs.SetBuffer(copyStateKernel, RenderStateId, renderState);
            cs.SetInt(CapacityId, Capacity);
            AvbdDispatch.Linear(cs, copyStateKernel, count);
        }

        /// <summary>
        /// Binds all eleven body arrays to a kernel under the standard names (_BodyState, _BodyPose, _BodyInertial, _BodyMass,
        /// _BodyMotion, _BodyShape, _BodyMeta, _BodyRange, _BodyFlags, _BodyColor, _BodySolve), and the terrain as the textures _Heightfield and _HeightfieldSlopes with the parameters of its grid. A kernel that does not declare one of them ignores it.
        /// </summary>
        internal void BindTo(Cs target, int kernel)
        {
            target.SetBuffer(kernel, BodyStateId, state);
            target.SetBuffer(kernel, BodyPoseId, pose);
            target.SetBuffer(kernel, BodyInertialId, inertial);
            target.SetBuffer(kernel, BodyMassId, mass);
            target.SetBuffer(kernel, BodyMotionId, motion);
            target.SetBuffer(kernel, BodyShapeId, shape);
            target.SetBuffer(kernel, BodyMetaId, meta);
            target.SetBuffer(kernel, BodyRangeId, range);
            target.SetBuffer(kernel, BodyFlagsId, flags);
            target.SetBuffer(kernel, BodyColorId, color);
            target.SetBuffer(kernel, BodySolveId, solve);
            target.SetTexture(kernel, HeightfieldId, heightfield);
            target.SetTexture(kernel, HeightfieldSlopesId, heightfieldSlopes);
            target.SetVector(HeightfieldGridId, heightfieldData != null ? heightfieldData.GridParams : Vector4.zero);
            target.SetVector(HeightfieldRangeId, heightfieldData != null ? heightfieldData.RangeParams : Vector4.zero);
        }

        void ThrowIfDisposed()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdBodyBuffers));
        }

        public void Dispose()
        {
            if (disposed)
                return;
            WaitForAsyncWork();
            disposed = true;
            Release(ref renderState);
            renderStateInUse = false;

            Release(ref state);
            Release(ref pose);
            Release(ref inertial);
            Release(ref mass);
            Release(ref motion);
            Release(ref shape);
            Release(ref meta);
            Release(ref range);
            Release(ref flags);
            Release(ref color);
            Release(ref solve);
            Release(ref commands);
            ReleaseHeightfield();
        }

        static void Release(ref GraphicsBuffer buffer)
        {
            buffer?.Release();
            buffer = null;
        }
    }
}
