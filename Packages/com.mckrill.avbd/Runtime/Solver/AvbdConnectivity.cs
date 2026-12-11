using System;
using System.Collections.Generic;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// Which bodies of an object are still joined to its <b>master</b> body. An object (the F-18 of the demo) has one master body, a voxel in its core (the cockpit), and a list of the joints that
    /// hold the object together. <see cref="Refresh"/> walks from the master over the intact joints of the list and marks every body it reaches as connected; the rest of the object, such as a plate
    /// that has broken off, is not marked. <see cref="AvbdGroupRotator.RotateConnectedAboutLocalAxis"/> then rotates only the marked bodies of the plate it is given, and does no walk of its own.
    ///
    /// <b>Refresh</b> is a breadth-first search on the GPU with a frontier, with no readback: one indirect dispatch per round over the bodies that the last round marked, so over all the thread
    /// groups of the GPU (the end of a dispatch is the barrier between two rounds). Each body is looked at once, from its list of links (made by <see cref="SetObject"/>), so the work of the whole
    /// search is about two visits per link, not a scan of all the links per round. It first counts the links that are no longer intact (broken, to a free slot) and looks at whether the master is
    /// alive: if that is what the marks were made for, nothing has broken since and every later dispatch of the call leaves at once, after one parallel pass over the list. Otherwise it clears the
    /// marks and searches again.
    /// The CPU never reads anything back, so it issues a fixed number of rounds: <see cref="SetObject"/> measures the depth of the object's own graph from the master (a breadth-first search on the
    /// CPU, over the joints as they were built) and the rounds are <c>depth + 1</c> times <see cref="RoundMargin"/> plus <see cref="ExtraRounds"/>, because broken joints can make the paths
    /// longer. Once the frontier is empty the rounds that follow launch no thread group. If the rounds run out first, <see cref="ReadStatus"/> says so, and the marks are the bodies within that many
    /// joints of the master: some connected bodies missing, never a disconnected one marked.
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
        readonly int beginKernel, countKernel, decideKernel, initKernel, seedKernel, roundKernel, nextKernel, finishKernel;
        int depth;              // the depth of the graph of the object from the master, measured by SetObject
        GraphicsBuffer marks;   // one bit per body slot, same layout as BodySelection.Words
        GraphicsBuffer links;   // the joints of the object
        GraphicsBuffer state;   // eight words, see _RotateFlood in AvbdGroupRotate.compute: [0] the marks are valid, [1] the signature of what they were made for, [2] the rounds ran out
        GraphicsBuffer adjStart; // by body slot: where the links of the body start in adj (capacity + 1 words)
        GraphicsBuffer adj;      // the links of the object by body: items of the link list
        GraphicsBuffer frontier; // two lists of at most capacity bodies
        GraphicsBuffer args;     // the indirect arguments of a round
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
        static readonly int FrontierId = Shader.PropertyToID("_RotateFrontier");
        static readonly int ArgsId = Shader.PropertyToID("_RotateArgs");
        static readonly int RoundId = Shader.PropertyToID("_RotateRound");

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
            roundKernel = shader.FindKernel("MarkRound");
            nextKernel = shader.FindKernel("MarkNext");
            finishKernel = shader.FindKernel("MarkFinish");
        }

        /// <summary>The rounds <see cref="Refresh"/> issues are <c>(depth + 1) * RoundMargin + ExtraRounds</c>, where the depth is the one <see cref="SetObject"/> measured. At least 1; default 2: a joint that breaks can lengthen the path to a body (a detour), and the margin is what that may add.</summary>
        public float RoundMargin
        {
            get => roundMargin;
            set => roundMargin = Math.Max(1f, value);
        }
        float roundMargin = 2f;

        /// <summary>Rounds added to the margin: the paths of a small object can double many times over by a few broken joints. At least 0; default 8.</summary>
        public int ExtraRounds
        {
            get => extraRounds;
            set => extraRounds = Math.Max(0, value);
        }
        int extraRounds = 8;

        /// <summary>The rounds that the next <see cref="Refresh"/> issues (see <see cref="RoundMargin"/>).</summary>
        public int Rounds => Math.Max(1, (int)Math.Ceiling((depth + 1) * roundMargin) + extraRounds);

        /// <summary>The depth of the graph of the object from the master (the most joints on a shortest path to a body), measured on the CPU by the last <see cref="SetObject"/> over the joints as they were built.</summary>
        public int Depth => depth;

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
            depth = BuildGraph(master.Slot);
            this.master = master;
            hasObject = true;
        }

        /// <summary>
        /// Finds the bodies joined to the master through the intact joints and marks them (see the class remarks). Two dispatches per round, in order with the work submitted before them; cheap if
        /// nothing broke since the last call. Applies the pending body edits first, so a master that was removed is seen.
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
            int[] kernels = { beginKernel, countKernel, decideKernel, initKernel, seedKernel, roundKernel, nextKernel, finishKernel };
            foreach (int kernel in kernels)
            {
                bodies.BindTo(shader, kernel); // _BodyFlags
                shader.SetBuffer(kernel, ConstraintsId, constraints.Records);
                shader.SetBuffer(kernel, LinksId, links);
                shader.SetBuffer(kernel, MarksId, marks);
                shader.SetBuffer(kernel, FloodId, state);
                shader.SetBuffer(kernel, AdjStartId, adjStart);
                shader.SetBuffer(kernel, AdjId, adj);
                shader.SetBuffer(kernel, FrontierId, frontier);
                shader.SetBuffer(kernel, ArgsId, args);
            }

            shader.Dispatch(beginKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, countKernel, linkCount);
            shader.Dispatch(decideKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, initKernel, marks.count);
            shader.Dispatch(seedKernel, 1, 1, 1);
            int rounds = Rounds;
            int last = 0;
            for (int round = 0; round < rounds; round++)
            {
                // The lists take turns: the frontier of a round is the next list of the one before. Their counts are words 4 and 5 of the state.
                int current = round & 1;
                last = 1 - current;
                shader.SetInts(RoundId, current * capacity, last * capacity, 4 + current, 4 + last);
                shader.DispatchIndirect(roundKernel, args, 0);
                shader.Dispatch(nextKernel, 1, 1, 1);
            }
            shader.Dispatch(finishKernel, 1, 1, 1); // _RotateRound is still the one of the last round
        }

        // Builds the links of the object by body (adjStart, adj: the items of the link list at each body) over the links as they were built (the CPU copy: the bodies and the kind, never the broken flag,
        // which is the GPU's), uploads them, and returns the most joints on a shortest path from the master to a body.
        int BuildGraph(int masterSlot)
        {
            int capacity = bodies.Capacity;

            // The adjacency of the bodies, in the compact form: start[b] .. start[b + 1] of the entries. A link that is not a joint, or has a body that is not a slot, is in no list.
            var start = new uint[capacity + 1];
            var ends = new int[2 * linkCount];
            int entries = 0;
            for (int i = 0; i < linkCount; i++)
            {
                ConstraintRecord r = constraints.CpuRecord((int)linkStaging[i]);
                if (ConstraintFlagLayout.KindOf(r.ident.z) != ConstraintKind.Joint || r.ident.x >= (uint)capacity || r.ident.y >= (uint)capacity || r.ident.x == r.ident.y)
                {
                    ends[2 * i] = ends[2 * i + 1] = -1;
                    continue;
                }
                ends[2 * i] = (int)r.ident.x;
                ends[2 * i + 1] = (int)r.ident.y;
                start[r.ident.x + 1]++;
                start[r.ident.y + 1]++;
                entries += 2;
            }
            for (int b = 0; b < capacity; b++)
                start[b + 1] += start[b];
            var list = new uint[Math.Max(1, entries)];
            var fill = new uint[capacity];
            for (int i = 0; i < linkCount; i++)
            {
                int a = ends[2 * i], b = ends[2 * i + 1];
                if (a < 0)
                    continue;
                list[start[a] + fill[a]++] = (uint)i;
                list[start[b] + fill[b]++] = (uint)i;
            }

            if (adjStart == null || adjStart.count != capacity + 1)
            {
                adjStart?.Release();
                adjStart = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity + 1, sizeof(uint));
            }
            if (adj == null || adj.count < list.Length)
            {
                adj?.Release();
                adj = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(64, list.Length), sizeof(uint));
            }
            adjStart.SetData(start);
            adj.SetData(list, 0, 0, list.Length);

            if ((uint)masterSlot >= (uint)capacity)
                return 0;
            var distance = new int[capacity];
            for (int b = 0; b < capacity; b++)
                distance[b] = -1;
            var queue = new int[capacity];
            int head = 0, tail = 0, deepest = 0;
            distance[masterSlot] = 0;
            queue[tail++] = masterSlot;
            while (head < tail)
            {
                int b = queue[head++];
                deepest = distance[b];
                for (uint n = start[b]; n < start[b + 1]; n++)
                {
                    int item = (int)list[n];
                    int other = ends[2 * item] == b ? ends[2 * item + 1] : ends[2 * item];
                    if (distance[other] >= 0)
                        continue;
                    distance[other] = distance[b] + 1;
                    queue[tail++] = other;
                }
            }
            return deepest; // the queue is in order of distance: the last body taken is the deepest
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
            if (frontier == null || frontier.count != 2 * bodies.Capacity)
            {
                frontier?.Release();
                frontier = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(2, 2 * bodies.Capacity), sizeof(uint));
            }
            if (args == null)
            {
                args = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw, 3, sizeof(uint));
                args.SetData(new uint[] { 0u, 1u, 1u });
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
            links?.Release();
            links = null;
            state?.Release();
            state = null;
            adjStart?.Release();
            adjStart = null;
            adj?.Release();
            adj = null;
            frontier?.Release();
            frontier = null;
            args?.Release();
            args = null;
        }
    }
}
