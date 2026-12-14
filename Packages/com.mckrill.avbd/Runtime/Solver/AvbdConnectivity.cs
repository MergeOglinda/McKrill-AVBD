using System;
using System.Collections.Generic;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// Which bodies of an object are still joined to its <b>master</b> body. An object (the F-18 of the demo) has one master body, a voxel in its core (the cockpit), and a list of the joints that
    /// hold the object together. <see cref="Refresh"/> finds the bodies that are connected to the master through the intact joints of the list and marks them; the rest of the object, such as a
    /// plate that has broken off, is not marked. <see cref="AvbdGroupRotator.RotateConnectedAboutLocalAxis"/> then rotates only the marked bodies of the plate it is given, and does no walk of its own.
    ///
    /// <b>Refresh</b> is a series of compute dispatches over all the threads of the GPU, with no readback: a connected components computation (min-label hooking with pointer jumping, see
    /// AvbdGroupRotate.compute) that does not depend on the shape of the object, in a number of iterations that is fixed on the CPU (<see cref="MaxIterations"/>); an iteration after the one that
    /// finished does nothing. It first counts the links that are no longer intact (broken, to a free slot) and looks at whether the master is alive: if that is what the marks were made for, nothing
    /// has broken since and the rest of the dispatches leave at once. Call it before the rotations of a frame, after the steps that may have broken joints (the GPU runs it in order with them). A body
    /// that was removed since, or a joint that broke after the last <see cref="Refresh"/>, is not seen until the next one: the marks are a snapshot.
    ///
    /// One instance per object. Several objects in one scene have their own instance, each with its own master and its own list.
    /// </summary>
    public sealed class AvbdConnectivity : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        readonly Cs shader; // the calls are recorded into the step while the solver records one (AvbdRecording)
        readonly int beginKernel, countKernel, decideKernel, initKernel, hookKernel, hookUpdateKernel, compressKernel, checkKernel, finishKernel;
        GraphicsBuffer marks;   // one bit per body slot, same layout as BodySelection.Words
        GraphicsBuffer links;   // the joints of the object
        GraphicsBuffer parent;  // the forest of the components computation, one word per body slot
        GraphicsBuffer state;   // eight words, see _RotateFlood in AvbdGroupRotate.compute: [0] the marks are valid, [1] the signature of what they were made for, [2] the iterations ran out
        uint[] linkStaging = new uint[0];
        int linkCount;
        BodyHandle master;
        bool hasObject;
        bool disposed;

        static readonly int MarksId = Shader.PropertyToID("_RotateMarksRW");
        static readonly int ParentId = Shader.PropertyToID("_RotateParent");
        static readonly int LinksId = Shader.PropertyToID("_RotateLinks");
        static readonly int FloodId = Shader.PropertyToID("_RotateFlood");
        static readonly int FloodControlId = Shader.PropertyToID("_RotateFloodControl");
        static readonly int JointControlId = Shader.PropertyToID("_RotateJointControl");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");

        /// <param name="bodies">The bodies of the object (and the scene).</param>
        /// <param name="constraints">The joints of the object.</param>
        public AvbdConnectivity(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, AvbdShaderSet shaderSet = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            this.constraints = constraints ?? throw new ArgumentNullException(nameof(constraints));
            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            shader = shaders.GroupRotate != null ? shaders.GroupRotate : throw new InvalidOperationException("The AvbdShaderSet has no group rotate shader.");
            beginKernel = shader.FindKernel("MarkBegin");
            countKernel = shader.FindKernel("MarkCountDead");
            decideKernel = shader.FindKernel("MarkDecide");
            initKernel = shader.FindKernel("MarkInit");
            hookKernel = shader.FindKernel("MarkHook");
            hookUpdateKernel = shader.FindKernel("MarkHookUpdate");
            compressKernel = shader.FindKernel("MarkCompress");
            checkKernel = shader.FindKernel("MarkCheck");
            finishKernel = shader.FindKernel("MarkFinish");
        }

        /// <summary>
        /// How many iterations of hook, compress and check <see cref="Refresh"/> issues (the first hooks with MarkHook, the others with MarkHookUpdate; no-ops once the work is done). An object is done
        /// in a few of them in practice (not proven, not measured); if the iterations run out first the marks are a subset of the connected bodies and <see cref="ReadStatus"/> says so. At least 1; default 32.
        /// </summary>
        public int MaxIterations
        {
            get => maxIterations;
            set => maxIterations = Math.Max(1, value);
        }
        int maxIterations = 32;

        /// <summary>
        /// How many passes of pointer jumping follow each hook. A pass halves the depth of every tree, so 4 take a chain of 16 to a single step; the next hook sees parents that are mostly roots. More is
        /// only dispatches (the result does not depend on it: the check is made on the parents as they are). At least 1; default 4.
        /// </summary>
        public int CompressPasses
        {
            get => compressPasses;
            set => compressPasses = Math.Max(1, value);
        }
        int compressPasses = 4;

        /// <summary>The master body that the last <see cref="SetObject"/> was given.</summary>
        public BodyHandle Master => master;

        /// <summary>Whether <see cref="SetObject"/> has been called.</summary>
        public bool HasObject => hasObject && !disposed;

        internal AvbdBodyBuffers Bodies => bodies;
        internal GraphicsBuffer Marks => marks;

        /// <summary>
        /// Sets the object: its master body and the joints that hold it together. Nothing is marked until <see cref="Refresh"/>; the marks that were there are cleared. Call it again to change the
        /// master or the list (after joints were added: they need a <see cref="AvbdConstraintBuffers.Rebuild"/> first).
        /// </summary>
        /// <param name="master">A body in the core of the object. It must be alive. If it is removed later nothing is marked any more.</param>
        /// <param name="joints">Constraint indices of every joint the walk may follow: the joints inside the object, all of them (the ones of a plate and the ones between the plate and the fuselage). Springs and joints to the world are ignored by the walk.</param>
        public void SetObject(BodyHandle master, IReadOnlyList<int> joints)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (joints == null)
                throw new ArgumentNullException(nameof(joints));
            if (!master.IsValid || !bodies.IsAlive(master))
                throw new ArgumentException("The master body is invalid or stale.", nameof(master));
            if (constraints.HasPendingChanges)
                throw new InvalidOperationException("Rebuild the constraint buffers first: the joints that were added since are not on the GPU yet.");

            linkCount = joints.Count;
            if (linkStaging.Length < linkCount)
                linkStaging = new uint[linkCount];
            for (int i = 0; i < linkCount; i++)
            {
                int joint = joints[i];
                if ((uint)joint >= (uint)constraints.RecordCount)
                    throw new ArgumentOutOfRangeException(nameof(joints), "Joint " + joint + " is not a constraint of the buffers (" + constraints.RecordCount + " are built).");
                linkStaging[i] = (uint)joint;
            }

            EnsureBuffers(linkCount);
            if (linkCount > 0)
                links.SetData(linkStaging, 0, 0, linkCount);
            state.SetData(new uint[StateWords]);
            marks.SetData(new uint[marks.count]);
            this.master = master;
            hasObject = true;
        }

        /// <summary>How many times <see cref="Refresh"/> has run its dispatches (for tests of the callers that share one Refresh).</summary>
        internal int RefreshCount { get; private set; }

        /// <summary>
        /// Walks from the master over the intact joints and marks the bodies it reaches (see the class remarks). One dispatch, in order with the work submitted before it; cheap if nothing broke
        /// since the last call. Applies the pending body edits first, so a master that was removed is seen.
        /// </summary>
        public void Refresh()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (!hasObject)
                throw new InvalidOperationException("Call SetObject first.");
            if (constraints.HasPendingChanges)
                throw new InvalidOperationException("Rebuild the constraint buffers first: the joints that were added since are not on the GPU yet.");

            RefreshCount++;
            if (AvbdRecording.Current == null)
                bodies.ApplyEdits(); // not while a step is recorded: ApplyEdits waits for the step, which is being recorded
            int capacity = bodies.Capacity;
            int masterSlot = master.IsValid && bodies.IsAlive(master) ? master.Slot : capacity; // the capacity: no master, nothing is marked

            shader.SetInts(FloodControlId, linkCount, 0, masterSlot, capacity);
            shader.SetInts(JointControlId, 0, 0, constraints.RecordCount, 0);
            int wordCount = marks.count;
            int[] kernels = { beginKernel, countKernel, decideKernel, initKernel, hookKernel, hookUpdateKernel, compressKernel, checkKernel, finishKernel };
            foreach (int kernel in kernels)
            {
                bodies.BindTo(shader, kernel); // _BodyFlags
                shader.SetBuffer(kernel, ConstraintsId, constraints.Records);
                shader.SetBuffer(kernel, LinksId, links);
                shader.SetBuffer(kernel, MarksId, marks);
                shader.SetBuffer(kernel, ParentId, parent);
                shader.SetBuffer(kernel, FloodId, state);
            }

            shader.Dispatch(beginKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, countKernel, linkCount);
            shader.Dispatch(decideKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, initKernel, capacity);
            for (int iteration = 0; iteration < maxIterations; iteration++)
            {
                AvbdDispatch.Linear(shader, iteration == 0 ? hookKernel : hookUpdateKernel, linkCount);
                for (int pass = 0; pass < compressPasses; pass++)
                    AvbdDispatch.Linear(shader, compressKernel, capacity);
                shader.Dispatch(checkKernel, 1, 1, 1);
            }
            AvbdDispatch.Linear(shader, finishKernel, wordCount);
        }

        /// <summary>The bodies that the last <see cref="Refresh"/> marked as connected to the master. Reads the GPU, so it waits: for tests and diagnostics, not for every frame.</summary>
        public BodySelection ReadMarks()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            var selection = new BodySelection(bodies.Capacity);
            if (marks != null)
                marks.GetData(selection.Words);
            return selection;
        }

        /// <summary>Whether the marks are valid (a <see cref="Refresh"/> has run) and whether the walk hit its safety limit of rounds, in which case the marks may be incomplete (not expected). Reads the GPU, so it waits.</summary>
        public (bool valid, bool limitHit) ReadStatus()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (state == null)
                return (false, false);
            var words = new uint[StateWords];
            state.GetData(words);
            return (words[0] != 0u, words[2] != 0u);
        }

        const int StateWords = 8;

        void EnsureBuffers(int count)
        {
            int words = Math.Max(1, (bodies.Capacity + 31) / 32);
            if (marks == null || marks.count != words)
            {
                marks?.Release();
                marks = new GraphicsBuffer(GraphicsBuffer.Target.Structured, words, sizeof(uint));
            }
            if (state == null)
                state = new GraphicsBuffer(GraphicsBuffer.Target.Structured, StateWords, sizeof(uint));
            if (parent == null || parent.count != bodies.Capacity)
            {
                parent?.Release();
                parent = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, bodies.Capacity), sizeof(uint));
            }
            if (links == null || links.count < count)
            {
                int size = Math.Max(Math.Max(64, links != null ? links.count * 2 : 0), count);
                links?.Release();
                links = new GraphicsBuffer(GraphicsBuffer.Target.Structured, size, sizeof(uint));
            }
        }

        public void Dispose()
        {
            disposed = true;
            marks?.Release();
            marks = null;
            parent?.Release();
            parent = null;
            links?.Release();
            links = null;
            state?.Release();
            state = null;
        }
    }
}
