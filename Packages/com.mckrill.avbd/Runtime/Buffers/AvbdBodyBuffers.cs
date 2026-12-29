using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;

namespace McKrill.Avbd
{
    public sealed class AvbdBodyBuffers : IDisposable
    {
        public const int DefaultCommandBatchSize = 1024;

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

        internal bool SleepingEnabled { get; set; }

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

        public int Capacity => queue.Capacity;

        public int AliveCount => queue.AliveCount;

        public int HighWaterMark => queue.HighWaterMark;

        public int OverflowCount => queue.OverflowCount;

        public bool HasPendingEdits => queue.PendingSlotCount > 0;

        internal int SolvedSetVersion { get; private set; }

        public bool IsAlive(BodyHandle handle) => queue.IsAlive(handle);

        internal uint RemovalSerial => queue.FreeSerial;

        internal bool TryGetHandleSince(int slot, uint since, out BodyHandle handle) => queue.TryGetHandleSince(slot, since, out handle);

        internal void TakeStructuralSlots(HashSet<int> into)
        {
            into.UnionWith(structuralSlots);
            structuralSlots.Clear();
        }

        public GraphicsBuffer State => state;

        public GraphicsBuffer Pose => pose;

        public GraphicsBuffer Inertial => inertial;
        public GraphicsBuffer Mass => mass;
        public GraphicsBuffer Motion => motion;
        public GraphicsBuffer Shape => shape;
        public GraphicsBuffer Meta => meta;
        public GraphicsBuffer Range => range;

        public GraphicsBuffer Flags => flags;

        public GraphicsBuffer Color => color;

        public GraphicsBuffer Solve => solve;

        public Texture2D Heightfield => heightfield;

        internal Texture2D HeightfieldSlopes => heightfieldSlopes;

        public HeightfieldData HeightfieldTerrain => heightfieldData;

        public BodyHandle HeightfieldBody => heightfieldBody;

        void RequireNoHeightfield()
        {
            if (heightfieldBody.IsValid && queue.IsAlive(heightfieldBody))
                throw new InvalidOperationException("There is a heightfield body already: only one can exist at a time. Remove it first.");
        }

        static void RequireHeightfieldTexture(HeightfieldData terrain)
        {
            if (terrain.CountX > SystemInfo.maxTextureSize || terrain.CountZ > SystemInfo.maxTextureSize)
                throw new InvalidOperationException("The heightfield has more vertices along a side than the largest texture of this device (" + SystemInfo.maxTextureSize + ").");
            if (!SystemInfo.IsFormatSupported(GraphicsFormat.R32_SFloat, GraphicsFormatUsage.Linear)
                || !SystemInfo.IsFormatSupported(GraphicsFormat.R32G32_SFloat, GraphicsFormatUsage.Linear))
                throw new InvalidOperationException("This device cannot filter R32_SFloat and R32G32_SFloat textures, which a heightfield needs.");
        }

        void AttachHeightfield(BodyHandle handle, HeightfieldData terrain)
        {
            if (AvbdRecording.Current != null)
                throw new InvalidOperationException("A heightfield cannot be spawned while the solver records a step for the async compute queue.");
            WaitForAsyncWork();
            heightfieldBody = handle;
            ReplaceHeightfield(terrain);
        }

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
            texture.SetPixelData(texels, 0);
            texture.Apply(false, true);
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

        public bool SetPose(BodyHandle handle, float3 position, quaternion rotation)
        {
            ThrowIfDisposed();
            return queue.SetPose(handle, position, rotation);
        }

        public bool SetVelocity(BodyHandle handle, float3 linear, float3 angular)
        {
            ThrowIfDisposed();
            return queue.SetVelocity(handle, linear, angular);
        }

        public bool SetShape(BodyHandle handle, float3 size, float density)
        {
            ThrowIfDisposed();
            if (handle == heightfieldBody && handle.IsValid)
                return false;
            return queue.SetShape(handle, size, density);
        }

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

        public bool Wake(BodyHandle handle)
        {
            ThrowIfDisposed();
            return queue.Wake(handle);
        }

        public int ApplyEdits() => ApplyEdits(null);

        internal int ApplyEdits(List<EditCommand> applied)
        {
            ThrowIfDisposed();
            WaitForAsyncWork();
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

        GraphicsFence asyncFence;
        bool asyncPending;
        Action asyncDone;

        public bool HasAsyncWork => asyncPending;

        public void WaitForAsyncWork()
        {
            if (pendingStepFlush != null)
            {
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
        bool asyncInRenderGraph;

        internal void SetPendingStepFlush(Action flush) => pendingStepFlush = flush;

        internal void SetAsyncWorkInRenderGraph(Action done)
        {
            asyncPending = true;
            asyncInRenderGraph = true;
            asyncDone = done;
        }

        internal void SetAsyncWork(GraphicsFence fence, Action done = null)
        {
            asyncFence = fence;
            asyncPending = true;
            asyncInRenderGraph = false;
            asyncDone = done;
        }

        GraphicsBuffer renderState;
        bool renderStateInUse;

        public GraphicsBuffer RenderState => renderStateInUse ? renderState : state;

        public bool RenderStateIsCopy => renderStateInUse;

        internal void SetRenderStateCopy(bool enabled)
        {
            ThrowIfDisposed();
            if (enabled && renderState == null)
                renderState = Create(Capacity, BodyRecordStrides.State);
            renderStateInUse = enabled;
        }

        internal void UpdateRenderState()
        {
            ThrowIfDisposed();
            if (!renderStateInUse)
                return;
            int count = HighWaterMark;
            if (count <= 0)
                return;
            Cs cs = shader;
            cs.SetBuffer(copyStateKernel, BodyStateId, state);
            cs.SetBuffer(copyStateKernel, RenderStateId, renderState);
            cs.SetInt(CapacityId, Capacity);
            AvbdDispatch.Linear(cs, copyStateKernel, count);
        }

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
