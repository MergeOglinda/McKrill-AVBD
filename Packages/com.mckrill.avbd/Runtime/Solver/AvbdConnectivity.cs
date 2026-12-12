using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// Which bodies of an object are still joined to its <b>master</b> body. An object (the F-18 of the demo) has one master body, a voxel in its core (the cockpit), and a list of the joints that
    /// hold the object together. <see cref="Refresh"/> walks from the master over the intact joints of the list and marks every body it reaches as connected; the rest of the object, such as a plate
    /// that has broken off, is not marked. <see cref="AvbdGroupRotator.RotateConnectedAboutLocalAxis"/> then rotates only the marked bodies of the plate it is given, and does no walk of its own.
    ///
    /// <b>Refresh</b> is a breadth-first search on the GPU, with no readback, in one dispatch of <see cref="WalkGroups"/> thread groups that work through a queue of bodies until every body that can
    /// be marked is (no rounds, no barrier, and no count that the CPU has to guess). Each body is looked at once, from its own links, so the search is about two visits per link. It first counts the
    /// links that are no longer intact (broken, to a free slot) and looks at whether the master is alive: if that is what the marks were made for, nothing has broken since and every later dispatch of
    /// the call leaves at once, after one parallel pass over the list. Otherwise it clears the marks and searches again.
    /// The threads that wait for work spin on atomics, and a GPU is not required to let a thread group that spins make way for the one that has the work. A thread that has waited for a long time
    /// (131072 reads) leaves instead and <see cref="ReadStatus"/> says so: the marks are then some of the connected bodies, never a disconnected one. Not expected on a desktop GPU; not tested on any.
    /// Call it before the rotations of a frame, after the steps that may have broken joints (the GPU runs it in order with them). A body that was removed since, or a joint that broke after the
    /// last <see cref="Refresh"/>, is not seen until the next one: the marks are a snapshot.
    ///
    /// One instance per object. Several objects in one scene have their own instance, each with its own master and its own list.
    /// </summary>
    public sealed class AvbdConnectivity : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        readonly ComputeShader shader;
        readonly int beginKernel, countKernel, decideKernel, initKernel, seedKernel, walkKernel, finishKernel;
        GraphicsBuffer marks;   // one bit per body slot, same layout as BodySelection.Words
        GraphicsBuffer links;   // the links of the object: (body a, body b, joint, 0) for each joint between two slots
        GraphicsBuffer state;   // nine words, see _RotateFlood in AvbdGroupRotate.compute: [0] the marks are valid, [1] the signature of what they were made for, [2] the walk gave up
        GraphicsBuffer adjStart; // by body slot: where the links of the body start in adj (capacity + 1 words)
        GraphicsBuffer adj;      // the links of the object by body: (the body at the other end, joint)
        GraphicsBuffer queue;    // the bodies in the order they were marked: one entry per body at the most
        uint[] linkStaging = new uint[0];
        int linkCount;
        BodyHandle master;
        bool hasObject;
        bool disposed;

        static readonly int MarksId = Shader.PropertyToID("_RotateMarksRW");
        static readonly int LinksId = Shader.PropertyToID("_RotateLinks");
        static readonly int FloodId = Shader.PropertyToID("_RotateFlood");
        static readonly int FloodControlId = Shader.PropertyToID("_RotateFloodControl");
        static readonly int JointControlId = Shader.PropertyToID("_RotateJointControl");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");
        static readonly int AdjStartId = Shader.PropertyToID("_RotateAdjStart");
        static readonly int AdjId = Shader.PropertyToID("_RotateAdj");
        static readonly int QueueId = Shader.PropertyToID("_RotateQueue");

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
            seedKernel = shader.FindKernel("MarkSeed");
            walkKernel = shader.FindKernel("MarkWalk");
            finishKernel = shader.FindKernel("MarkFinish");
        }

        /// <summary>
        /// The thread groups of the one dispatch that does the search (64 threads each; every thread works on one body at a time). A body of the search is worked on by one thread, so the groups can
        /// only be as busy as the search is wide (the most bodies one joint further from the master than the last, in a voxel airplane a few hundred), and more groups than that only wait. At least 1; default 128.
        /// </summary>
        public int WalkGroups
        {
            get => walkGroups;
            set => walkGroups = Math.Max(1, value);
        }
        int walkGroups = 128;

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

            EnsureBuffers();
            state.SetData(new uint[StateWords]);
            marks.SetData(new uint[marks.count]);
            BuildGraph();
            this.master = master;
            hasObject = true;
        }

        /// <summary>
        /// Finds the bodies joined to the master through the intact joints and marks them (see the class remarks). Seven dispatches, one of them the search, in order with the work submitted before
        /// them; cheap if nothing broke since the last call. Applies the pending body edits first, so a master that was removed is seen.
        /// </summary>
        public void Refresh()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (!hasObject)
                throw new InvalidOperationException("Call SetObject first.");
            if (constraints.HasPendingChanges)
                throw new InvalidOperationException("Rebuild the constraint buffers first: the joints that were added since are not on the GPU yet.");

            bodies.ApplyEdits();
            int capacity = bodies.Capacity;
            int masterSlot = master.IsValid && bodies.IsAlive(master) ? master.Slot : capacity; // the capacity: no master, nothing is marked

            shader.SetInts(FloodControlId, linkCount, 0, masterSlot, capacity);
            shader.SetInts(JointControlId, 0, 0, constraints.RecordCount, 0);
            int[] kernels = { beginKernel, countKernel, decideKernel, initKernel, seedKernel, walkKernel, finishKernel };
            foreach (int kernel in kernels)
            {
                bodies.BindTo(shader, kernel); // _BodyFlags
                shader.SetBuffer(kernel, ConstraintsId, constraints.Records);
                shader.SetBuffer(kernel, LinksId, links);
                shader.SetBuffer(kernel, MarksId, marks);
                shader.SetBuffer(kernel, FloodId, state);
                shader.SetBuffer(kernel, AdjStartId, adjStart);
                shader.SetBuffer(kernel, AdjId, adj);
                shader.SetBuffer(kernel, QueueId, queue);
            }

            shader.Dispatch(beginKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, countKernel, linkCount);
            shader.Dispatch(decideKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, initKernel, capacity); // a thread per body slot: the marks are the first words, the queue is all of it
            shader.Dispatch(seedKernel, 1, 1, 1);
            shader.Dispatch(walkKernel, walkGroups, 1, 1);
            shader.Dispatch(finishKernel, 1, 1, 1);
        }

        // Makes the links of the object from the CPU copy of its joints (the bodies and the kind of a record never change; the broken flag is the GPU's): the link list (body a, body b, joint) and the
        // links by body (adjStart, adj: at each body the body at the other end and the joint) and uploads them. A listed
        // constraint that is not a joint, or has a body that is not a slot, or is joined to itself, is dropped here: it is in no list, and the kernels never look at it.
        void BuildGraph()
        {
            int capacity = bodies.Capacity;

            var linkData = new uint4[linkCount];
            int kept = 0;
            var start = new uint[capacity + 1];
            for (int i = 0; i < linkCount; i++)
            {
                uint joint = linkStaging[i];
                ConstraintRecord r = constraints.CpuRecord((int)joint);
                if (ConstraintFlagLayout.KindOf(r.ident.z) != ConstraintKind.Joint || r.ident.x >= (uint)capacity || r.ident.y >= (uint)capacity || r.ident.x == r.ident.y)
                    continue;
                linkData[kept++] = new uint4(r.ident.x, r.ident.y, joint, 0u);
                start[r.ident.x + 1]++;
                start[r.ident.y + 1]++;
            }
            linkCount = kept;
            for (int b = 0; b < capacity; b++)
                start[b + 1] += start[b];
            var list = new uint2[Math.Max(1, 2 * kept)];
            var fill = new uint[capacity];
            for (int i = 0; i < kept; i++)
            {
                uint4 link = linkData[i];
                list[start[link.x] + fill[link.x]++] = new uint2(link.y, link.z);
                list[start[link.y] + fill[link.y]++] = new uint2(link.x, link.z);
            }

            if (links == null || links.count < kept)
            {
                links?.Release();
                links = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(64, kept), 16);
            }
            if (adjStart == null || adjStart.count != capacity + 1)
            {
                adjStart?.Release();
                adjStart = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity + 1, sizeof(uint));
            }
            if (adj == null || adj.count < list.Length)
            {
                adj?.Release();
                adj = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(64, list.Length), 8);
            }
            if (kept > 0)
                links.SetData(linkData, 0, 0, kept);
            adjStart.SetData(start);
            adj.SetData(list, 0, 0, list.Length);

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

        /// <summary>Whether the marks are valid (a <see cref="Refresh"/> has run) and whether the walk gave up (a thread waited too long, see the class remarks), in which case the marks may be incomplete (not expected). Reads the GPU, so it waits.</summary>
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

        const int StateWords = 9;

        void EnsureBuffers()
        {
            int words = Math.Max(1, (bodies.Capacity + 31) / 32);
            if (marks == null || marks.count != words)
            {
                marks?.Release();
                marks = new GraphicsBuffer(GraphicsBuffer.Target.Structured, words, sizeof(uint));
            }
            if (state == null)
                state = new GraphicsBuffer(GraphicsBuffer.Target.Structured, StateWords, sizeof(uint));
            if (queue == null || queue.count != Math.Max(1, bodies.Capacity))
            {
                queue?.Release();
                queue = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, bodies.Capacity), sizeof(uint));
            }
        }

        public void Dispose()
        {
            disposed = true;
            marks?.Release();
            marks = null;
            links?.Release();
            links = null;
            state?.Release();
            state = null;
            adjStart?.Release();
            adjStart = null;
            adj?.Release();
            adj = null;
            queue?.Release();
            queue = null;
        }
    }
}
