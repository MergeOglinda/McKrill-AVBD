using System;
using UnityEngine;

namespace McKrill.Avbd
{
    public sealed class AvbdIslands : IDisposable
    {
        static readonly int ParentId = Shader.PropertyToID("_IslandParent");
        static readonly int LabelId = Shader.PropertyToID("_IslandLabel");
        static readonly int StateId = Shader.PropertyToID("_IslandState");
        static readonly int MarksId = Shader.PropertyToID("_IslandMarks");
        static readonly int MarkStateId = Shader.PropertyToID("_IslandMarkState");
        static readonly int ControlId = Shader.PropertyToID("_IslandControl");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");
        static readonly int ContactLabelId = Shader.PropertyToID("_IslandContactLabel");
        static readonly int ContactPairsId = Shader.PropertyToID("_ContactPairs");
        static readonly int NpControlId = Shader.PropertyToID("_NpControl");
        static readonly int SlotCapacityId = Shader.PropertyToID("_SlotCapacity");

        const int StateWords = 8;

        readonly AvbdBodyBuffers bodies;
        readonly Cs shader;
        readonly int beginKernel, initKernel, hookKernel, hookUpdateKernel, compressKernel, checkKernel, publishKernel, marksKernel;
        readonly int beginContactsKernel, hookContactsKernel, hookUpdateContactsKernel, publishContactsKernel;
        GraphicsBuffer parent;
        GraphicsBuffer labels;
        GraphicsBuffer contactLabels;
        GraphicsBuffer state;
        int bufferCapacity;
        int users;
        bool disposed;

        internal AvbdIslands(AvbdBodyBuffers bodies, AvbdShaderSet shaderSet)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            shader = shaders.Islands != null ? shaders.Islands : throw new InvalidOperationException("The AvbdShaderSet has no islands shader.");
            beginKernel = shader.FindKernel("IslandBegin");
            initKernel = shader.FindKernel("IslandInit");
            hookKernel = shader.FindKernel("IslandHook");
            compressKernel = shader.FindKernel("IslandCompress");
            checkKernel = shader.FindKernel("IslandCheck");
            publishKernel = shader.FindKernel("IslandPublish");
            marksKernel = shader.FindKernel("IslandMarks");
            hookUpdateKernel = shader.FindKernel("IslandHookUpdate");
            beginContactsKernel = shader.FindKernel("IslandBeginContacts");
            hookContactsKernel = shader.FindKernel("IslandHookContacts");
            hookUpdateContactsKernel = shader.FindKernel("IslandHookUpdateContacts");
            publishContactsKernel = shader.FindKernel("IslandPublishContacts");
        }

        public int MaxIterations
        {
            get => maxIterations;
            set => maxIterations = Math.Max(1, value);
        }
        int maxIterations = 3;

        public int CompressPasses
        {
            get => compressPasses;
            set => compressPasses = Math.Max(1, value);
        }
        int compressPasses = 4;

        internal int ComputeCount { get; private set; }

        internal int Users => users;

        internal void AddUser() => users++;

        internal void RemoveUser() => users = Math.Max(0, users - 1);

        internal void Prepare()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
        }

        internal GraphicsBuffer Labels
        {
            get
            {
                EnsureBuffers();
                return labels;
            }
        }

        internal GraphicsBuffer ContactLabels
        {
            get
            {
                EnsureBuffers();
                return contactLabels;
            }
        }

        internal GraphicsBuffer State
        {
            get
            {
                EnsureBuffers();
                return state;
            }
        }

        public void Compute(AvbdConstraintBuffers constraints, bool contacts = false)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            if (constraints == null)
                throw new ArgumentNullException(nameof(constraints));

            int capacity = bodies.Capacity;
            if (capacity <= 0)
                return;
            EnsureBuffers();
            ComputeCount++;

            int records = constraints.RecordCount;
            shader.SetInts(ControlId, capacity, capacity, 0, 0);
            int[] kernels = { beginKernel, initKernel, hookKernel, hookUpdateKernel, compressKernel, checkKernel, publishKernel };
            foreach (int kernel in kernels)
                Bind(constraints, kernel);

            shader.Dispatch(beginKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, initKernel, capacity);
            for (int iteration = 0; iteration < maxIterations; iteration++)
            {
                AvbdDispatch.Linear(shader, iteration == 0 ? hookKernel : hookUpdateKernel, records);
                CompressAndCheck(capacity);
            }
            AvbdDispatch.Linear(shader, publishKernel, capacity);

            if (!contacts)
                return;

            bool hasManifolds = constraints.HasContacts;
            Bind(constraints, beginContactsKernel);
            Bind(constraints, publishContactsKernel);
            if (hasManifolds)
            {
                foreach (int kernel in new[] { hookContactsKernel, hookUpdateContactsKernel })
                {
                    Bind(constraints, kernel);
                    shader.SetBuffer(kernel, ContactPairsId, constraints.ContactPairsBuffer);
                    shader.SetBuffer(kernel, NpControlId, constraints.PoolControlBuffer);
                }
                shader.SetInt(SlotCapacityId, constraints.ContactCapacity);
            }

            shader.Dispatch(beginContactsKernel, 1, 1, 1);
            for (int iteration = 0; iteration < maxIterations; iteration++)
            {
                AvbdDispatch.Linear(shader, iteration == 0 ? hookKernel : hookUpdateKernel, records);
                if (hasManifolds)
                {
                    shader.DispatchIndirect(iteration == 0 ? hookContactsKernel : hookUpdateContactsKernel, constraints.NpArgsBuffer,
                                            (uint)(ContactLayout.PoolArgsDual * AvbdIndirect.ArgsStride));
                }
                CompressAndCheck(capacity);
            }
            AvbdDispatch.Linear(shader, publishContactsKernel, capacity);
        }

        void Bind(AvbdConstraintBuffers constraints, int kernel)
        {
            bodies.BindTo(shader, kernel);
            shader.SetBuffer(kernel, ConstraintsId, constraints.Records);
            shader.SetBuffer(kernel, ParentId, parent);
            shader.SetBuffer(kernel, LabelId, labels);
            shader.SetBuffer(kernel, ContactLabelId, contactLabels);
            shader.SetBuffer(kernel, StateId, state);
        }

        void CompressAndCheck(int capacity)
        {
            for (int pass = 0; pass < compressPasses; pass++)
                AvbdDispatch.Linear(shader, compressKernel, capacity);
            shader.Dispatch(checkKernel, 1, 1, 1);
        }

        internal void RecordMarks(int masterSlot, GraphicsBuffer marks, GraphicsBuffer markState)
        {
            EnsureBuffers();
            int capacity = bodies.Capacity;
            shader.SetInts(ControlId, capacity, masterSlot, 0, 0);
            bodies.BindTo(shader, marksKernel);
            shader.SetBuffer(marksKernel, LabelId, labels);
            shader.SetBuffer(marksKernel, StateId, state);
            shader.SetBuffer(marksKernel, MarksId, marks);
            shader.SetBuffer(marksKernel, MarkStateId, markState);
            AvbdDispatch.Linear(shader, marksKernel, marks.count);
        }

        public uint[] ReadLabels()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
            var result = new uint[labels.count];
            labels.GetData(result);
            return result;
        }

        public uint[] ReadContactLabels()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
            var result = new uint[contactLabels.count];
            contactLabels.GetData(result);
            return result;
        }

        public (bool lastDone, bool ranOut) ReadContactStatus()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
            var words = new uint[StateWords];
            state.GetData(words);
            return (words[3] != 0u, words[6] != 0u);
        }

        public (bool published, bool lastDone, bool ranOut) ReadStatus()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
            var words = new uint[StateWords];
            state.GetData(words);
            return (words[0] != 0u, words[1] != 0u, words[2] != 0u);
        }

        void EnsureBuffers()
        {
            int capacity = Math.Max(1, bodies.Capacity);
            if (labels != null && bufferCapacity == capacity)
                return;

            parent?.Release();
            labels?.Release();
            contactLabels?.Release();
            state?.Release();
            bufferCapacity = capacity;
            parent = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, sizeof(uint));
            labels = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, sizeof(uint));
            contactLabels = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, sizeof(uint));
            state = new GraphicsBuffer(GraphicsBuffer.Target.Structured, StateWords, sizeof(uint));
            var identity = new uint[capacity];
            for (int i = 0; i < capacity; i++)
                identity[i] = (uint)i;
            parent.SetData(identity);
            labels.SetData(identity);
            contactLabels.SetData(identity);
            state.SetData(new uint[StateWords]);
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            parent?.Release();
            parent = null;
            labels?.Release();
            labels = null;
            contactLabels?.Release();
            contactLabels = null;
            state?.Release();
            state = null;
        }
    }
}
