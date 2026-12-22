using System;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// The islands of a scene, found on the GPU, of two kinds. The <b>joint islands</b> are the connected components of the joint graph: two bodies are in the same one if a chain of intact
    /// joints leads from one to the other. The <b>contact islands</b> also follow the contacts: a chain of intact joints and manifolds with contact points, so a pile of bodies is one island.
    /// Only edges between dynamic bodies count (a joint to or a contact with the world, a static or kinematic body, or a free slot holds nothing together), and springs are not edges. A body
    /// without an edge is an island of its own.
    /// The result is a <b>label</b> per body slot: the smallest slot of the bodies of its island. Two bodies are in the same island if they have the same label.
    ///
    /// <see cref="Compute"/> does the whole computation every time it is called, with no check for a change of the topology (<c>AvbdIslands.compute</c> has the method). The solver calls it
    /// once per <see cref="AvbdSolver.Step"/>, after the final dual update (where a joint can break), when something uses the islands: sleeping (<see cref="AvbdSolverSettings.enableSleeping"/>,
    /// which reads the contact islands) or an <see cref="AvbdConnectivity"/> (which reads the joint islands). There is no readback. Without a step, call it yourself.
    ///
    /// A pass may run out of <see cref="MaxIterations"/> before it has verified that it is done; <see cref="ReadStatus"/> (or <see cref="ReadContactStatus"/>) says so. The <b>joint</b> labels
    /// are published all the same: bodies with the same label are always joined, but a part of an island may still have a label of its own. The <b>contact</b> labels are those of the last pass
    /// that was done, and sleeping does not put a body to sleep on a step that has no new ones.
    /// One instance per set of constraint buffers: <see cref="AvbdConstraintBuffers.Islands"/>.
    /// </summary>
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
        readonly Cs shader; // the calls are recorded into the step while the solver records one (AvbdRecording)
        readonly int beginKernel, initKernel, hookKernel, hookUpdateKernel, compressKernel, checkKernel, publishKernel, marksKernel;
        readonly int beginContactsKernel, hookContactsKernel, hookUpdateContactsKernel, publishContactsKernel;
        GraphicsBuffer parent;  // the forest of the pass, one word per body slot
        GraphicsBuffer labels;  // the published joint labels, one word per body slot
        GraphicsBuffer contactLabels; // the published contact labels, one word per body slot
        GraphicsBuffer state;   // StateWords words, see AvbdIslands.compute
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

        /// <summary>
        /// How many iterations of hook, compress and check each pass of <see cref="Compute"/> issues (the first hooks with IslandHook, the others with IslandHookUpdate; no-ops once the pass is
        /// done). The last iteration that hooks something is not the last one that is needed (the check needs a hook that finds nothing to do). A pass is done in a few of them in practice when
        /// the slots follow the places of the bodies; with slots in no order it can take more (not proven, not measured on a GPU). See the class remarks for what a pass that runs out
        /// publishes. At least 1; default 3.
        /// </summary>
        public int MaxIterations
        {
            get => maxIterations;
            set => maxIterations = Math.Max(1, value);
        }
        int maxIterations = 3;

        /// <summary>
        /// How many passes of pointer jumping follow the hooks of each iteration. A pass halves the depth of every tree, so 4 take a chain of 16 to a single step; the next hook sees parents that
        /// are mostly roots. More is only dispatches (the result does not depend on it: the check is made on the parents as they are). At least 1; default 4.
        /// </summary>
        public int CompressPasses
        {
            get => compressPasses;
            set => compressPasses = Math.Max(1, value);
        }
        int compressPasses = 4;

        /// <summary>How many times <see cref="Compute"/> has recorded its dispatches (for tests of callers that must not compute twice).</summary>
        internal int ComputeCount { get; private set; }

        /// <summary>How many things need the islands to be computed every step: sleeping aside, an <see cref="AvbdConnectivity"/> counts as one.</summary>
        internal int Users => users;

        internal void AddUser() => users++;

        internal void RemoveUser() => users = Math.Max(0, users - 1);

        /// <summary>Makes the buffers if they do not exist or the capacity of the body arrays changed (an upload, so not while commands are being recorded). <see cref="Compute"/> needs them.</summary>
        internal void Prepare()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
        }

        /// <summary>The published labels, one word per body slot (the smallest slot of the island). Valid once <see cref="Compute"/> has run; the buffer is made on the first call and is the same until the body capacity changes.</summary>
        internal GraphicsBuffer Labels
        {
            get
            {
                EnsureBuffers();
                return labels;
            }
        }

        /// <summary>The published contact labels, one word per body slot. Valid once <see cref="Compute"/> has run with the contact islands; like <see cref="Labels"/>.</summary>
        internal GraphicsBuffer ContactLabels
        {
            get
            {
                EnsureBuffers();
                return contactLabels;
            }
        }

        /// <summary>The words of the state, see <c>AvbdIslands.compute</c>: [1] (joint islands) and [3] (contact islands) are 1 if that pass of the last <see cref="Compute"/> was done.</summary>
        internal GraphicsBuffer State
        {
            get
            {
                EnsureBuffers();
                return state;
            }
        }

        /// <summary>
        /// Finds the islands: records the dispatches of the computation, in order with the work before and after it (apply the pending body edits and rebuild the constraint buffers first: what
        /// they hold is what is used). The joint islands are always found. With <paramref name="contacts"/> the contact islands are found after them, from their result and the manifolds of the
        /// last narrow phase. Does nothing if there are no bodies. About 3 + 7 x <see cref="MaxIterations"/> small dispatches for each of the two. <see cref="Prepare"/> makes the buffers (an
        /// upload), so it has to run before anything is recorded: the solver does that at the start of a step.
        /// </summary>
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

        /// <summary>
        /// Records the dispatch that marks the bodies that are in the island of a master body (for <see cref="AvbdConnectivity"/>): one bit per body slot in <paramref name="marks"/> (the
        /// layout of <see cref="BodySelection"/>), and in <paramref name="markState"/> (2 words) whether labels exist and whether the last pass ran out of iterations.
        /// </summary>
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

        /// <summary>The joint labels of the last <see cref="Compute"/>, one per body slot (the smallest slot of the bodies of the island, if the pass was done). Reads the GPU, so it waits: for tests and diagnostics, not for every frame.</summary>
        public uint[] ReadLabels()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
            var result = new uint[labels.count];
            labels.GetData(result);
            return result;
        }

        /// <summary>The contact labels of the last contact pass that was done, one per body slot. Reads the GPU, so it waits: for tests and diagnostics, not for every frame.</summary>
        public uint[] ReadContactLabels()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
            var result = new uint[contactLabels.count];
            contactLabels.GetData(result);
            return result;
        }

        /// <summary>Whether the contact islands of the last <see cref="Compute"/> were done (their labels are published), and whether they ran out of <see cref="MaxIterations"/>. Both false if it did not ask for them. Reads the GPU, so it waits.</summary>
        public (bool lastDone, bool ranOut) ReadContactStatus()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
            var words = new uint[StateWords];
            state.GetData(words);
            return (words[3] != 0u, words[6] != 0u);
        }

        /// <summary>
        /// Whether joint labels have been published at all, whether the joint pass of the last <see cref="Compute"/> was done (verified), and whether it ran out of <see cref="MaxIterations"/>
        /// (its labels are published then too, and may be too fine).
        /// Reads the GPU, so it waits.
        /// </summary>
        public (bool published, bool lastDone, bool ranOut) ReadStatus()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdIslands));
            EnsureBuffers();
            var words = new uint[StateWords];
            state.GetData(words);
            return (words[0] != 0u, words[1] != 0u, words[2] != 0u);
        }

        // The buffers follow the capacity of the body arrays. New ones are made like the bodies' own: the labels are the slots (every body an island), the state is 0 (nothing published).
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
