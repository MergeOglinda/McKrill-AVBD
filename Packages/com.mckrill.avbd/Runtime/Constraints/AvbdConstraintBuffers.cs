using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// Owns the GPU arrays of joints and springs and the per-step schedule the primal stage needs: each solved body's constraint
    /// list and the bodies bucketed by graph color.
    ///
    /// AddJoint and AddSpring only record the constraint on the CPU. <see cref="Rebuild"/> (which <see cref="AvbdSolver.Step"/>
    /// calls when constraints are pending) applies the pending body edits, completes and uploads the records, builds the per-body lists
    /// (stage G) and colors the graph and buckets the bodies (stage C), both on the GPU.
    ///
    /// Contacts: with a nonzero <c>contactCapacity</c> the object also owns the manifold pool of stage N (see <see cref="ContactLayout"/>):
    /// <c>contactCapacity</c> slots, each holding the manifold of one pair of bodies as a 32 B pair record and up to 8 contact points of 64 B. The pairs come
    /// from the broadphase (stage B), which <see cref="AvbdSolver"/> runs when there are contacts. After those slots the pool has a region of
    /// <c>groundContactCapacity</c> slots for the contacts of bodies with the ground (the heightfield body), which is not in the broadphase. After the narrow phase,
    /// <see cref="RefreshContactTopology"/> rebuilds the lists (stage G) and the coloring (stage C), because they change every step. The lists
    /// are built from the pool and the records where they are, with no readback. The coloring keeps the colors of the step before and recolors
    /// only the bodies that now clash (<see cref="PersistentColoring"/>), so the host never waits for it: the number of colors the sweep dispatches
    /// is a cap that follows statistics read back a few frames late, and the size of every color stays on the GPU (see <see cref="AvbdGraphColoring"/>).
    /// <see cref="Rebuild"/> colors from scratch and waits, which gives the exact number of colors.
    ///
    /// Limits of this version: constraints cannot be removed, and removing a body that has constraints is not supported.
    /// The arrays have a fixed capacity. Methods must be called from the main thread.
    /// </summary>
    public sealed class AvbdConstraintBuffers : IDisposable
    {
        /// <summary>Largest constraint count: keeps constraint ids below the tag bit (rule P6) and the buffer below 2 GB.</summary>
        public const int MaxConstraints = 10_000_000;

        /// <summary>
        /// Most manifold slots. Each takes a pair record of 32 B and 8 contact points of 64 B, so this many take 272 MB, and a scene needs a few
        /// slots per touching pair of bodies: a body in a stack or pyramid touches about three others.
        /// </summary>
        public const int MaxContactManifolds = 500_000;

        /// <summary>Candidate pairs the broadphase can hold per manifold slot (a body's bounding sphere is larger than the body, so more pairs are candidates than touch).</summary>
        internal const int CandidatePairsPerSlot = 8;

        const int StatusWords = 4;

        struct Spec
        {
            public ConstraintKind kind;
            public uint slotA;
            public uint slotB;
            public float3 rA;
            public float3 rB;
            public float stiffnessLin; // joint: linear stiffness. spring: stiffness
            public float stiffnessAng;
            public float fractureOrRest; // joint: fracture threshold. spring: rest length, negative = current distance
            public float yield;          // joint: angular multiplier norm above which it yields, +infinity = not plastic
            public float bendLimit;      // joint: radians of bend above which a plastic joint breaks, +infinity = none
            public float fractureLinear; // joint: linear multiplier norm above which it breaks, +infinity = never
            public float yieldLinear;    // joint: linear multiplier norm above which it yields, +infinity = not plastic in the linear row
            public float stretchLimit;   // joint: meters of stretch above which a linearly plastic joint breaks, +infinity = none
            public float4 rest;          // joint with an angular yield: the rest rotation it starts with, zero = the identity
        }

        readonly AvbdBodyBuffers bodies;
        readonly ConstraintRecord[] records;     // the CPU form of every record (the master of everything but the solver state, which the GPU owns)
        GpuConstraintRecord[] packStaging;         // packs a chunk of records for an upload, and unpacks one on a read-back
        readonly List<Spec> pending = new List<Spec>();
        readonly AvbdGraphColoring coloring;
        readonly AvbdConstraintLists lists;
        int colorCount;
        ColorSchedule schedule;   // read back on demand, for tests and tools: the sweep itself never needs it on the CPU
        bool scheduleValid;
        GraphColoringOrder coloringOrder = GraphColoringOrder.Hashed;

        GraphicsBuffer recordBuffer;
        GraphicsBuffer listBuffer;
        GraphicsBuffer colorBuffer;
        GraphicsBuffer statusBuffer;
        GraphicsBuffer contactPairBuffer;  // per manifold slot: the pair of bodies (AVBD_INVALID for a free slot), the contact count, the stick bits, the normal and the friction
        GraphicsBuffer contactPointBuffer; // ContactLayout.MaxContactsPerPair contact points per manifold slot
        GraphicsBuffer pairTableBuffer;    // hash table from a pair of bodies to its slot (scratch of stage N)
        GraphicsBuffer freeListBuffer;     // two stacks of free manifold slots: of the pairs of bodies, then of the ground
        GraphicsBuffer poolControlBuffer;  // AVBD_NP_*
        GraphicsBuffer groundSlotBuffer;   // per body: the slot of its manifold with the ground, or AVBD_INVALID
        GraphicsBuffer npArgsBuffer;       // indirect dispatch arguments of stage N and of the contacts' dual update, AVBD_NP_ARGS_*
        GraphicsBuffer dirtyBuffer;        // bit per body slot: spawned or removed since the last narrow phase
        GraphicsBuffer plasticHotBuffer;   // PlasticHotRecord (rest, limits) of every joint, at the joint's index; null without a plastic capacity
        GraphicsBuffer plasticColdBuffer;  // PlasticColdRecord (restStart, reserved) per plastic joint, by plastic slot (ident.w); null without a plastic capacity
        readonly PlasticRecord[] plasticRecords;     // the plastic joints' state in the CPU form, by plastic slot (the oracles' form)
        readonly PlasticHotRecord[] plasticHot;      // the hot halves as uploaded, by joint index (the non-plastic joints hold NotPlastic); null without a plastic capacity
        readonly PlasticColdRecord[] plasticCold;    // the cold halves as uploaded, by plastic slot
        readonly int[] plasticJoints;                // the index of the joint that holds each plastic slot
        readonly int plasticSlots;
        int plasticCount;                  // plastic records in the CPU array
        int plasticUploaded;               // plastic records already on the GPU
        int plasticReserved;               // plastic joints added, counting those that are not built yet
        bool warnedFractureBelowYield;
        bool warnedFractureLinearBelowYield;

        readonly int contactSlots;       // manifold slots of the pairs of bodies, [0, contactSlots)
        readonly int groundContactSlots; // manifold slots of the ground, the contactSlots + groundContactSlots after them
        readonly int tableSize;
        readonly uint[] dirtyBits;
        readonly HashSet<int> dirtySlots = new HashSet<int>();
        bool dirtyUploaded;

        int recordCount;   // records in the CPU array
        int uploadedCount; // records already on the GPU
        bool topologyDirty;
        int builtSolvedSetVersion;
        int brokenCountVersion = -1; // list build that BrokenCount was last read for
        int brokenCount;
        bool disposed;

        /// <param name="bodies">The body arrays the constraints refer to.</param>
        /// <param name="capacity">Number of joints and springs. Fixed for the lifetime of the object.</param>
        /// <param name="shaderSet">The compute shaders; null loads the package's shader set.</param>
        /// <param name="contactCapacity">Number of manifold slots (pairs of touching bodies that can have contacts at once), or 0 for no
        /// contacts. At most <see cref="MaxContactManifolds"/>. Pairs that find no free slot get no contacts until one is free
        /// (<see cref="ReadContacts"/> reports it). The contacts with the ground do not take these slots.</param>
        /// <param name="plasticCapacity">Number of joints that can be plastic (see <see cref="AddJoint"/>'s yield), or 0 for none: then no plastic
        /// array is allocated and the solver runs the joint kernels without the plastic code. At most <paramref name="capacity"/>.</param>
        /// <param name="groundContactCapacity">Number of manifold slots of the ground (bodies that can touch the heightfield body at once: one slot each), or 0
        /// for none, which saves the memory in a world without a heightfield. Null: the smaller of <paramref name="contactCapacity"/> and the body capacity.
        /// At most <see cref="MaxContactManifolds"/>, and 0 without contacts.</param>
        public AvbdConstraintBuffers(AvbdBodyBuffers bodies, int capacity, AvbdShaderSet shaderSet = null, int contactCapacity = 0, int plasticCapacity = 0,
            int? groundContactCapacity = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            if (capacity < 1 || capacity > MaxConstraints)
                throw new ArgumentOutOfRangeException(nameof(capacity), "Constraint capacity must be between 1 and " + MaxConstraints + ".");
            if (contactCapacity < 0 || contactCapacity > MaxContactManifolds)
                throw new ArgumentOutOfRangeException(nameof(contactCapacity), "contactCapacity must be between 0 and " + MaxContactManifolds + ".");
            if (plasticCapacity < 0 || plasticCapacity > capacity)
                throw new ArgumentOutOfRangeException(nameof(plasticCapacity), "plasticCapacity must be between 0 and the constraint capacity.");
            int groundCapacity = groundContactCapacity ?? Math.Min(contactCapacity, bodies.Capacity);
            if (groundCapacity < 0 || groundCapacity > (contactCapacity == 0 ? 0 : MaxContactManifolds))
                throw new ArgumentOutOfRangeException(nameof(groundContactCapacity), "groundContactCapacity must be between 0 and " + MaxContactManifolds + ", and 0 without contacts.");
            if (!SystemInfo.supportsComputeShaders)
                throw new InvalidOperationException("Compute shaders are not supported on this device.");

            plasticSlots = plasticCapacity;
            plasticRecords = new PlasticRecord[plasticCapacity];
            plasticJoints = new int[plasticCapacity];
            if (plasticCapacity > 0)
            {
                plasticHot = new PlasticHotRecord[capacity];
                plasticCold = new PlasticColdRecord[plasticCapacity];
            }
            contactSlots = contactCapacity;
            groundContactSlots = groundCapacity;
            int allSlots = contactSlots + groundContactSlots;
            int tableEntries = 64;
            while (tableEntries < contactSlots * 2)
                tableEntries <<= 1;
            tableSize = tableEntries;
            int slotCount = Math.Max(1, allSlots);
            var freePairs = new ContactPairRecord[slotCount];
            for (int s = 0; s < freePairs.Length; s++)
                freePairs[s].ident = new uint4(AvbdConst.Invalid, AvbdConst.Invalid, 0u, 0u);
            dirtyBits = new uint[Math.Max(1, (bodies.Capacity + 31) / 32)];
            records = new ConstraintRecord[capacity];

            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            islandShaders = shaders;
            coloring = new AvbdGraphColoring(shaders.Coloring);
            lists = new AvbdConstraintLists(shaders.Lists, bodies.Capacity, (capacity + allSlots) * 2); // a joint or a manifold is listed for at most two bodies

            try
            {
                recordBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, ConstraintRecordStrides.Constraint);
                listBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (capacity + allSlots) * 2, sizeof(uint));
                contactPairBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, slotCount, ContactRecordStrides.Pair);
                contactPointBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, slotCount * ContactLayout.MaxContactsPerPair, ContactRecordStrides.Point);
                pairTableBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, tableSize, sizeof(uint));
                freeListBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, slotCount, sizeof(uint));
                poolControlBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, ContactLayout.PoolControlWords, sizeof(uint));
                groundSlotBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodies.Capacity, sizeof(uint));
                // Written by a compute shader (a raw byte-address buffer) and read by DispatchIndirect.
                npArgsBuffer = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw,
                    ContactLayout.PoolArgsCount * AvbdIndirect.ArgsStride / sizeof(uint), sizeof(uint));
                dirtyBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, dirtyBits.Length, sizeof(uint));
                colorBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodies.Capacity, sizeof(uint));
                statusBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, StatusWords, sizeof(uint));
                if (plasticSlots > 0)
                {
                    plasticHotBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, capacity, PlasticRecordStrides.Hot);
                    plasticColdBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, plasticSlots, PlasticRecordStrides.Cold);
                }
            }
            catch
            {
                Dispose();
                throw;
            }

            // Rule P9: nothing is assumed to be zeroed. The contact points are the exception: a point is read only if its pair's count says it
            // exists, and the pair records (all free) are initialized here.
            UploadRecords(0, capacity);
            if (plasticHotBuffer != null)
            {
                for (int i = 0; i < plasticRecords.Length; i++)
                {
                    plasticRecords[i].rest = plasticRecords[i].restStart = new float4(0f, 0f, 0f, 1f);
                    plasticCold[i] = PlasticRecordCodec.Cold(plasticRecords[i]);
                }
                for (int i = 0; i < plasticHot.Length; i++)
                    plasticHot[i] = PlasticRecordCodec.NotPlastic;
                plasticHotBuffer.SetData(plasticHot);
                plasticColdBuffer.SetData(plasticCold);
            }
            listBuffer.SetData(new uint[(capacity + allSlots) * 2]);
            contactPairBuffer.SetData(freePairs);
            pairTableBuffer.SetData(new uint[tableSize]);
            var freeList = new uint[slotCount];
            for (int i = 0; i < contactSlots; i++)
                freeList[i] = (uint)(contactSlots - 1 - i); // the stack pops slot 0 first
            for (int i = 0; i < groundContactSlots; i++)
                freeList[contactSlots + i] = (uint)(allSlots - 1 - i); // and the ground's stack the first slot of its region
            freeListBuffer.SetData(freeList);
            var control = new uint[ContactLayout.PoolControlWords]; // all slots free, nothing dropped, no slot taken yet
            control[ContactLayout.PoolFreeTopWord] = (uint)contactSlots;
            control[ContactLayout.PoolGroundFreeTopWord] = (uint)groundContactSlots;
            poolControlBuffer.SetData(control);
            var noGroundSlot = new uint[bodies.Capacity];
            for (int i = 0; i < noGroundSlot.Length; i++)
                noGroundSlot[i] = AvbdConst.Invalid;
            groundSlotBuffer.SetData(noGroundSlot);
            var emptyArgs = new uint[ContactLayout.PoolArgsCount * 3];
            for (int i = 0; i < ContactLayout.PoolArgsCount; i++)
            {
                emptyArgs[i * 3 + 1] = 1u; // 0 x 1 x 1 groups: nothing, until stage N has planned
                emptyArgs[i * 3 + 2] = 1u;
            }
            npArgsBuffer.SetData(emptyArgs);
            dirtyBuffer.SetData(dirtyBits);
            colorBuffer.SetData(new uint[bodies.Capacity]);
            ClearStatus();
        }

        // ---- state ------------------------------------------------------------------------------------

        public int Capacity => records.Length;

        /// <summary>Constraints added, counting those that are not uploaded yet.</summary>
        public int Count => recordCount + pending.Count;

        /// <summary>Add calls that failed because every slot was in use.</summary>
        public int OverflowCount { get; private set; }

        /// <summary>True if constraints were added since the last <see cref="Rebuild"/>.</summary>
        public bool HasPendingChanges => topologyDirty;

        readonly AvbdShaderSet islandShaders;
        AvbdIslands islands;

        // Whether something needs the islands every step besides sleeping (an AvbdConnectivity registers itself).
        internal bool HasIslandUsers => islands != null && islands.Users > 0;

        /// <summary>
        /// The islands of these bodies and joints (the connected components of the joint graph, found on the GPU): made on the first use. <see cref="AvbdSolver.Step"/> computes them every step
        /// when sleeping is on or an <see cref="AvbdConnectivity"/> uses them; sleeping and <see cref="AvbdConnectivity"/> read the labels it leaves, and nothing computes them a second time.
        /// </summary>
        public AvbdIslands Islands => islands ?? (islands = new AvbdIslands(bodies, islandShaders));

        /// <summary>
        /// True if the lists or the color buckets are out of date: constraints were added, or bodies were spawned, removed or
        /// changed in a way that decides whether the primal stage solves them (see <see cref="AvbdBodyBuffers.SolvedSetVersion"/>).
        /// </summary>
        internal bool NeedsRebuild => topologyDirty || builtSolvedSetVersion != bodies.SolvedSetVersion;

        /// <summary>True if the object owns a contact region (it was created with a contactCapacity above 0).</summary>
        public bool HasContacts => contactSlots > 0;

        /// <summary>Number of manifold slots: the pairs of bodies that can have contacts at once.</summary>
        public int ContactCapacity => contactSlots;

        /// <summary>Number of manifold slots of the ground: the bodies that can have contacts with the heightfield body at once. They follow the <see cref="ContactCapacity"/> slots.</summary>
        public int GroundContactCapacity => groundContactSlots;

        /// <summary>
        /// True if the object has a plastic array (it was created with a plastic capacity above 0). <see cref="AvbdSolver"/> then runs the variants of the
        /// joint kernels that read it; without it they are the kernels of a solver that has no plastic joints.
        /// </summary>
        public bool HasPlasticJoints => plasticSlots > 0;

        /// <summary>Number of joints that can be plastic.</summary>
        public int PlasticCapacity => plasticSlots;

        /// <summary>Plastic joints added, counting those that are not built yet.</summary>
        public int PlasticCount => plasticReserved;

        /// <summary>
        /// The hot halves of the plastic records, <see cref="PlasticHotRecord"/>: an element for every joint, at the joint's index (a joint that is not plastic holds the
        /// identity and zero limits). Null if <see cref="HasPlasticJoints"/> is false.
        /// </summary>
        internal GraphicsBuffer PlasticHotBuffer => plasticHotBuffer;

        /// <summary>The cold halves of the plastic records, <see cref="PlasticColdRecord"/>: an element per plastic joint, at its plastic slot (ident.w). Null if <see cref="HasPlasticJoints"/> is false.</summary>
        internal GraphicsBuffer PlasticColdBuffer => plasticColdBuffer;

        /// <summary>The plastic records as the GPU holds them (the two halves joined), in the order the plastic joints were added. Waits for the GPU.</summary>
        internal PlasticRecord[] ReadPlastic()
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            var used = new PlasticRecord[plasticCount];
            if (plasticHotBuffer == null || plasticCount == 0)
                return used;
            var hot = new PlasticHotRecord[plasticHot.Length];
            var cold = new PlasticColdRecord[plasticSlots];
            plasticHotBuffer.GetData(hot);
            plasticColdBuffer.GetData(cold);
            for (int s = 0; s < plasticCount; s++)
                used[s] = PlasticRecordCodec.Join(hot[plasticJoints[s]], cold[s]);
            return used;
        }

        /// <summary>
        /// Number of joints and springs that have fractured, as of the last list build (stage G): every step with contacts, otherwise
        /// <see cref="Rebuild"/>. Reading it waits for the GPU the first time after a build, so do not read it every frame in a hot loop.
        /// </summary>
        public int BrokenCount
        {
            get
            {
                ThrowIfDisposed();
                if (brokenCountVersion != lists.Version)
                {
                    brokenCount = lists.ReadControl().Broken;
                    brokenCountVersion = lists.Version;
                }
                return brokenCount;
            }
        }

        /// <summary>
        /// The joints that are still intact, as pairs of body slots (<see cref="BodyHandle.Slot"/>): every joint (springs do not count) that has not
        /// fractured and joins two bodies. Joints to the world are left out. <paramref name="links"/> is cleared first; it gets one entry per joint, x
        /// and y being the slots of its two bodies. It reads the constraint records back, so it waits for the GPU and costs a copy of every
        /// constraint: use it for a click, not every frame. Joints added since the last <see cref="Rebuild"/> are uploaded first. Returns the number of joints.
        /// </summary>
        /// <remarks>With the slots of the bodies a caller can walk the joint graph on the CPU, for example to find every body that is held to another one.</remarks>
        public int ReadIntactJointLinks(List<int2> links)
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            if (links == null)
                throw new ArgumentNullException(nameof(links));
            links.Clear();
            if (pending.Count > 0)
                Rebuild();
            if (uploadedCount == 0)
                return 0;

            var all = new GpuConstraintRecord[uploadedCount]; // only the ident is needed, so there is nothing to unpack
            recordBuffer.GetData(all, 0, 0, uploadedCount);
            for (int i = 0; i < all.Length; i++)
            {
                GpuConstraintRecord r = all[i];
                if (ConstraintFlagLayout.KindOf(r.ident.z) != ConstraintKind.Joint || (ConstraintFlagLayout.FlagsOf(r.ident.z) & ConstraintFlags.Broken) != 0)
                    continue;
                if (r.ident.x == AvbdConst.Invalid || r.ident.y == AvbdConst.Invalid)
                    continue;
                links.Add(new int2((int)r.ident.x, (int)r.ident.y));
            }
            return links.Count;
        }

        /// <summary>What the last list build counted: entries, and fractured joints left out. Waits for the GPU.</summary>
        internal ConstraintListControl ReadListControl()
        {
            ThrowIfDisposed();
            return lists.ReadControl();
        }

        /// <summary>Size of the pair hash table of stage N: a power of two, at least twice the number of slots.</summary>
        internal int PairTableSize => tableSize;

        /// <summary>Capacity of the broadphase's dynamic-dynamic bin that goes with this contact capacity.</summary>
        internal int CandidateCapacity => contactSlots * CandidatePairsPerSlot + 1024;

        /// <summary>Capacity of the broadphase's dynamic-static bin that goes with this contact capacity.</summary>
        internal int StaticCandidateCapacity => contactSlots + 1024;

        /// <summary>
        /// Number of graph colors the primal stage dispatches per iteration (each dispatch is indirect). After <see cref="Rebuild"/> it is the exact
        /// number of colors; after a step with contacts and <see cref="PersistentColoring"/> it is the cap, which is a few above the colors in use.
        /// </summary>
        public int ColorCount => colorCount;

        /// <summary>
        /// With contacts, keep the colors of the step before and recolor only the bodies that clash with a neighbor, without waiting for the GPU
        /// (the default). Off: color from scratch every step and wait for it, which is the coloring of <see cref="CpuGraphColoring"/>. Applies to
        /// <see cref="GraphColoringOrder.Hashed"/> only: <see cref="GraphColoringOrder.SlotOrder"/> promises the reference solver's coloring.
        /// </summary>
        public bool PersistentColoring { get; set; } = true;

        /// <summary>Steps with persistent colors between two colorings from scratch (see <see cref="AvbdGraphColoring.FreshInterval"/>).</summary>
        public int ColoringFreshInterval
        {
            get => coloring.FreshInterval;
            set => coloring.FreshInterval = Math.Max(0, value);
        }

        /// <summary>The statistics of the newest persistent coloring step that has come back from the GPU.</summary>
        internal ColoringSample LastColoringSample => coloring.LastSample;
        internal int ColoringSamplesSeen => coloring.SamplesSeen;
        internal int ColoringRounds => coloring.Tuner.RoundsFor(false);

        /// <summary>Takes in the coloring statistics that are in flight, waiting for them (for tests and tools).</summary>
        internal void FlushColoringStatistics() => coloring.PollStatistics(true);

        /// <summary>
        /// Which body colors first (see <see cref="GraphColoringOrder"/>). The default is <see cref="GraphColoringOrder.Hashed"/> (few rounds);
        /// <see cref="GraphColoringOrder.SlotOrder"/> gives the reference solver's coloring. Changing it recolors at the next <see cref="Rebuild"/>.
        /// </summary>
        public GraphColoringOrder ColoringOrder
        {
            get => coloringOrder;
            set
            {
                if (value != coloringOrder)
                {
                    coloringOrder = value;
                    topologyDirty = true;
                }
            }
        }

        /// <summary>
        /// Passes of color reduction after every coloring from scratch (<see cref="AvbdGraphColoring.ReductionPasses"/>); zero, the default, is off. Fewer
        /// colors are fewer dispatches of the primal sweep, which on a few thousand bodies per color is dominated by the latency of one body and not by its work.
        /// A lattice of voxels goes from 12 to 17 colors to about a sixth fewer in 4 passes. The coloring is no longer exactly <see cref="CpuGraphColoring.Color"/>
        /// (it is <see cref="CpuGraphColoring.Reduce"/> of it). Changing it recolors at the next <see cref="Rebuild"/>.
        /// </summary>
        public int ColoringReductionPasses
        {
            get => coloring.ReductionPasses;
            set
            {
                value = Math.Max(0, value);
                if (value != coloring.ReductionPasses)
                {
                    coloring.ReductionPasses = value;
                    topologyDirty = true;
                }
            }
        }

        /// <summary>Rounds the last coloring needed. Fewer is faster; see <see cref="GraphColoringOrder"/>.</summary>
        public int LastColoringRounds => coloring.LastRounds;

        // ---- buffers for the solver stages -----------------------------------------------------------------

        /// <summary>Constraints on the GPU: those added before the last <see cref="Rebuild"/>.</summary>
        internal int RecordCount => uploadedCount;

        /// <summary>The joints and springs (the contacts are in <see cref="ContactPairsBuffer"/> and <see cref="ContactPointsBuffer"/>).</summary>
        /// <remarks>
        /// The records are in the 128 B GPU form, <see cref="GpuConstraintRecord"/>, not <see cref="ConstraintRecord"/>: read them back with <see cref="ReadRecords(ConstraintRecord[], int, int)"/>
        /// and write them with <see cref="WriteRecords(ConstraintRecord[], int, int)"/>, which convert.
        /// </remarks>
        internal GraphicsBuffer Records => recordBuffer;

        /// <summary>
        /// Reads records [first, first + count) back from the GPU in the CPU form, into the same places of <paramref name="destination"/>. Waits for the GPU.
        /// The angular fracture threshold of a joint with a soft angular row, which the GPU record does not hold (it cannot break), comes from the CPU copy.
        /// </summary>
        internal void ReadRecords(ConstraintRecord[] destination, int first, int count)
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            const int Chunk = 1 << 16;
            for (int done = 0; done < count; done += Chunk)
            {
                int n = Math.Min(Chunk, count - done);
                EnsureStaging(n);
                recordBuffer.GetData(packStaging, 0, first + done, n);
                for (int i = 0; i < n; i++)
                {
                    ConstraintRecord r = ConstraintRecordCodec.Unpack(packStaging[i]);
                    ConstraintFlags flags = ConstraintFlagLayout.FlagsOf(r.ident.z);
                    if ((flags & ConstraintFlags.Fracturable) != 0 && (flags & ConstraintFlags.HardAngular) == 0)
                        r.c0Ang.w = records[first + done + i].c0Ang.w;
                    destination[first + done + i] = r;
                }
            }
        }

        /// <summary>
        /// The CPU copy of the record at <paramref name="index"/>, as it was when the joint was built: no readback. Only what the GPU never changes can be trusted in it: the bodies, the
        /// kind, the creation flags (not <see cref="ConstraintFlags.Broken"/>), the stiffness words. The anchors, the plastic state and the solver state are the GPU's.
        /// </summary>
        internal ConstraintRecord CpuRecord(int index)
        {
            ThrowIfDisposed();
            if ((uint)index >= (uint)recordCount)
                throw new ArgumentOutOfRangeException(nameof(index));
            return records[index];
        }

        /// <summary>Reads the first <paramref name="destination"/>.Length records back in the CPU form (<see cref="ReadRecords(ConstraintRecord[], int, int)"/>).</summary>
        internal void ReadRecords(ConstraintRecord[] destination) => ReadRecords(destination, 0, destination.Length);

        /// <summary>
        /// Writes records [first, first + count) of <paramref name="source"/> to the GPU (and the CPU copy), packed. For tests that change records the GPU holds.
        /// Nothing is rebuilt: the lists and the coloring stay as they are.
        /// </summary>
        internal void WriteRecords(ConstraintRecord[] source, int first, int count)
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            Array.Copy(source, first, records, first, count);
            UploadRecords(first, count);
        }

        /// <summary>Writes the first <paramref name="source"/>.Length records (<see cref="WriteRecords(ConstraintRecord[], int, int)"/>).</summary>
        internal void WriteRecords(ConstraintRecord[] source) => WriteRecords(source, 0, source.Length);

        void EnsureStaging(int count)
        {
            if (packStaging == null || packStaging.Length < count)
                packStaging = new GpuConstraintRecord[count];
        }

        // Packs records [first, first + count) of the CPU array into the GPU form (the fracture thresholds go into the record, see ConstraintRecordCodec.Pack)
        // and uploads them, in chunks (the staging array stays small).
        void UploadRecords(int first, int count)
        {
            if (count <= 0)
                return;
            const int Chunk = 1 << 16;
            for (int done = 0; done < count; done += Chunk)
            {
                int n = Math.Min(Chunk, count - done);
                EnsureStaging(n);
                for (int i = 0; i < n; i++)
                {
                    int index = first + done + i;
                    packStaging[i] = ConstraintRecordCodec.Pack(records[index]);
                }
                recordBuffer.SetData(packStaging, 0, first + done, n);
            }
        }
        internal GraphicsBuffer List => listBuffer;
        internal GraphicsBuffer ColorBodies => colorBuffer;

        /// <summary>The coloring's work buffer, which holds the start and size of every color on the GPU (AVBD_COLOR_COUNTS_OFFSET and _STARTS_OFFSET).</summary>
        /// <summary>For each entry of <see cref="List"/>, the body on the other side of the constraint (AVBD_INVALID for a world pin).</summary>
        internal GraphicsBuffer ListOther => lists.Other;

        internal GraphicsBuffer ColorWork => coloring.Work;

        /// <summary>Indirect dispatch arguments of the primal sweep, <see cref="AvbdGraphColoring.ArgsStride"/> bytes per color.</summary>
        internal GraphicsBuffer ColorArgs => coloring.Args;
        internal GraphicsBuffer Status => statusBuffer;

        /// <summary>The manifold pool's pair records, one per slot (<see cref="ContactPairRecord"/>). Never null: without contacts it holds one free slot.</summary>
        internal GraphicsBuffer ContactPairsBuffer => contactPairBuffer;

        /// <summary>The manifold pool's contact points, <see cref="ContactLayout.MaxContactsPerPair"/> per slot (<see cref="ContactPointRecord"/>).</summary>
        internal GraphicsBuffer ContactPointsBuffer => contactPointBuffer;
        internal GraphicsBuffer PairTableBuffer => pairTableBuffer;
        internal GraphicsBuffer FreeListBuffer => freeListBuffer;
        internal GraphicsBuffer PoolControlBuffer => poolControlBuffer;
        internal GraphicsBuffer GroundSlotBuffer => groundSlotBuffer;

        /// <summary>Indirect dispatch arguments of stage N and of the dual update of the contacts, <see cref="AvbdIndirect.ArgsStride"/> bytes per entry (<c>ContactLayout.PoolArgs*</c>).</summary>
        internal GraphicsBuffer NpArgsBuffer => npArgsBuffer;
        internal GraphicsBuffer DirtySlotsBuffer => dirtyBuffer;

        /// <summary>
        /// The start and size of every color and the indirect arguments of its sweep, read back from the GPU (this waits for the GPU; the result is
        /// kept until the next coloring). For tests and tools: the solver never reads them.
        /// </summary>
        internal ColorSchedule ReadColorSchedule()
        {
            ThrowIfDisposed();
            if (!scheduleValid)
            {
                schedule = coloring.ReadSchedule(colorCount);
                scheduleValid = true;
            }
            return schedule;
        }

        /// <summary>Start of a color in the bucket array (<see cref="ColorBodies"/>). Reads the GPU, see <see cref="ReadColorSchedule"/>.</summary>
        internal int ColorOffset(int color) => ReadColorSchedule().Starts[color];

        /// <summary>Number of bodies of a color. Reads the GPU, see <see cref="ReadColorSchedule"/>.</summary>
        internal int ColorSize(int color) => ReadColorSchedule().Counts[color];

        /// <summary>The bucket array read back: the solved body slots grouped by color. Order inside a color is unspecified.</summary>
        internal uint[] ReadColorBodies()
        {
            ThrowIfDisposed();
            var all = new uint[colorBuffer.count];
            colorBuffer.GetData(all);
            var used = new uint[ReadColorSchedule().Starts[colorCount]];
            Array.Copy(all, used, used.Length);
            return used;
        }

        // ---- adding constraints ----------------------------------------------------------------------------

        /// <summary>
        /// Adds a ball-socket joint with an optional angle lock, like upstream's Joint. Pass an invalid <paramref name="bodyA"/> to pin
        /// bodyB to the world-space point rA. Stiffness is a number above or equal to zero, or +infinity for a hard constraint.
        /// A stiffnessAng of 0 disables the angle lock. fracture is the norm of the angular multiplier above which the joint breaks (+infinity: never).
        ///
        /// A finite <paramref name="yield"/> makes the joint plastic: when the angular multiplier is above it, the multiplier is held at it and the joint
        /// gives way, keeping the bend it ends up with (it does not spring back). That needs a hard angular row (stiffnessAng = +infinity) and
        /// buffers made with a plastic capacity. A finite <paramref name="bendLimit"/> (radians, up to pi) breaks a plastic joint once it has bent
        /// further than that from its original rest rotation. A fracture value above the yield value only catches loads that jump past it within one step.
        ///
        /// The linear row has the same three: <paramref name="fractureLinear"/> is the norm of the linear multiplier above which the joint breaks,
        /// <paramref name="yieldLinear"/> the norm above which the linear row gives way (the multiplier is held at it and the joint keeps the stretch it ends
        /// up with: the anchor on body A moves to the anchor on body B, so the joint does not pull the bodies back), and <paramref name="stretchLimit"/> the
        /// meters the anchor on body A may move from where it started before such a joint breaks. They need a **hard linear row** (stiffnessLin = +infinity),
        /// because only a hard row stores a multiplier to test: the multiplier of a soft row is always zero, and testing its spring force instead would add
        /// work to every joint. A joint that needs a spring-like linear row and must also break or yield cannot have both; give it a hard row, or a spring
        /// (<see cref="AddSpring"/>) next to the joint. Yielding needs buffers made with a plastic capacity, linear fracture does not.
        /// Returns the constraint index, or -1 if the buffers are full (or the plastic capacity is used up).
        /// </summary>
        public int AddJoint(
            BodyHandle bodyA, BodyHandle bodyB, float3 rA, float3 rB,
            float stiffnessLin = float.PositiveInfinity, float stiffnessAng = 0f, float fracture = float.PositiveInfinity,
            float yield = float.PositiveInfinity, float bendLimit = float.PositiveInfinity,
            float fractureLinear = float.PositiveInfinity, float yieldLinear = float.PositiveInfinity, float stretchLimit = float.PositiveInfinity)
        {
            ThrowIfDisposed();
            if (bodyA.IsValid && !bodies.IsAlive(bodyA)) throw new ArgumentException("bodyA is stale.", nameof(bodyA));
            if (!bodies.IsAlive(bodyB)) throw new ArgumentException("bodyB is invalid or stale.", nameof(bodyB));
            if (bodyA == bodyB) throw new ArgumentException("A joint needs two different bodies.");
            RequireFinite(rA, nameof(rA));
            RequireFinite(rB, nameof(rB));
            RequireStiffness(stiffnessLin, nameof(stiffnessLin));
            RequireStiffness(stiffnessAng, nameof(stiffnessAng));
            if (!(fracture >= 0f)) throw new ArgumentException("fracture must be zero or more, or +infinity.", nameof(fracture));

            if (!(fractureLinear >= 0f)) throw new ArgumentException("fractureLinear must be zero or more, or +infinity.", nameof(fractureLinear));
            if (!float.IsPositiveInfinity(fractureLinear) && !float.IsPositiveInfinity(stiffnessLin))
                throw new ArgumentException("A linear fracture value needs a hard linear row: stiffnessLin must be +infinity. A soft row has no multiplier to test.", nameof(fractureLinear));

            bool plasticAngular = !float.IsPositiveInfinity(yield);
            if (plasticAngular)
            {
                if (!(yield > 0f)) throw new ArgumentException("yield must be above zero, or +infinity for a rigid joint.", nameof(yield));
                if (!float.IsPositiveInfinity(stiffnessAng)) throw new ArgumentException("A plastic joint needs a hard angular row: stiffnessAng must be +infinity.", nameof(stiffnessAng));
                if (fracture <= yield && !warnedFractureBelowYield)
                {
                    warnedFractureBelowYield = true; // once per set of buffers: a wall adds thousands of joints with the same values
                    Debug.LogWarning("AddJoint: fracture (" + fracture + ") is not above yield (" + yield + "): such a joint breaks before it can yield. Raise fracture or pass +infinity. (Shown once.)");
                }
            }
            bool plasticLinear = !float.IsPositiveInfinity(yieldLinear);
            if (plasticLinear)
            {
                if (!(yieldLinear > 0f)) throw new ArgumentException("yieldLinear must be above zero, or +infinity for a rigid joint.", nameof(yieldLinear));
                if (!float.IsPositiveInfinity(stiffnessLin)) throw new ArgumentException("A linearly plastic joint needs a hard linear row: stiffnessLin must be +infinity. A soft row has no multiplier to clamp.", nameof(stiffnessLin));
                if (fractureLinear <= yieldLinear && !warnedFractureLinearBelowYield)
                {
                    warnedFractureLinearBelowYield = true;
                    Debug.LogWarning("AddJoint: fractureLinear (" + fractureLinear + ") is not above yieldLinear (" + yieldLinear + "): such a joint breaks before it can yield. Raise fractureLinear or pass +infinity. (Shown once.)");
                }
            }
            bool plastic = plasticAngular || plasticLinear;
            if (plastic && plasticSlots == 0) throw new InvalidOperationException("The buffers were made without a plastic capacity (plasticCapacity), so no joint can yield.");
            if (!float.IsPositiveInfinity(bendLimit))
            {
                if (!plasticAngular) throw new ArgumentException("bendLimit needs a finite yield: only a plastic joint bends.", nameof(bendLimit));
                if (!(bendLimit > 0f && bendLimit <= math.PI)) throw new ArgumentException("bendLimit must be above 0 and at most pi radians, or +infinity.", nameof(bendLimit));
            }
            if (!float.IsPositiveInfinity(stretchLimit))
            {
                if (!plasticLinear) throw new ArgumentException("stretchLimit needs a finite yieldLinear: only a linearly plastic joint stretches.", nameof(stretchLimit));
                if (!(stretchLimit > 0f) || !math.isfinite(stretchLimit)) throw new ArgumentException("stretchLimit must be above 0 and finite, or +infinity.", nameof(stretchLimit));
            }
            if (plastic && plasticReserved >= plasticSlots)
            {
                OverflowCount++;
                return -1;
            }

            int index = Enqueue(new Spec
            {
                kind = ConstraintKind.Joint,
                slotA = bodyA.IsValid ? (uint)bodyA.Slot : AvbdConst.Invalid,
                slotB = (uint)bodyB.Slot,
                rA = rA,
                rB = rB,
                stiffnessLin = stiffnessLin,
                stiffnessAng = stiffnessAng,
                fractureOrRest = fracture,
                yield = yield,
                bendLimit = bendLimit,
                fractureLinear = fractureLinear,
                yieldLinear = yieldLinear,
                stretchLimit = stretchLimit,
            });
            if (index >= 0 && plastic)
                plasticReserved++;
            if (index >= 0)
                WakeEnds(bodyA, bodyB);
            return index;
        }

        /// <summary>
        /// Adds a <b>hinge</b>: two ball-socket joints (no angle lock) whose anchors are two points of a line, the hinge axis. Two points that two bodies have in common cannot move apart, so the
        /// bodies can only turn about the line through them, relative to each other, and nothing else of their relative motion is free. There is no angle limit, no motor and no damping: unless
        /// it has <paramref name="friction"/>, the hinge turns freely, under inertia, gravity, drag and contacts. (A limit is a new kind of row; the constraint set has none.)
        ///
        /// The axis is given in world space together with the pose each body has <b>now</b> (the buffers do not read the bodies back): the anchors are the two points in the frame of each body, so
        /// the joints start satisfied. A body A that is not valid is the world (the axis points are then its anchors as they are). The anchors may be anywhere, also far from the bodies; the two
        /// points should be well apart (the further apart, the stiffer the hinge about the other axes). Several hinges with the same two points between different pairs of bodies are consistent:
        /// they share the load (a plate that hangs on a whole row of voxels, say). Needs room for two joints; returns an invalid <see cref="HingeJoints"/> (and adds nothing) if there is not.
        /// </summary>
        /// <param name="stiffness">Stiffness of the two linear rows, or +infinity for hard.</param>
        /// <param name="fractureLinear">Norm of the linear multiplier above which a joint of the hinge breaks (+infinity: never); needs hard rows. Each of the two joints is tested on its own; a broken joint leaves the other one, which is a ball joint. A hinge has no angular fracture and no bend limit.</param>
        /// <param name="yieldLinear">As in <see cref="AddJoint"/>: norm of the linear multiplier above which each joint stretches (plastic); needs hard rows and buffers made with a plastic capacity.</param>
        /// <param name="stretchLimit">As in <see cref="AddJoint"/>: distance a plastically stretched joint may be pulled apart before it breaks; needs a finite <paramref name="yieldLinear"/>.</param>
        /// <param name="friction">Friction of the hinge, 0 = none. Above 0, the first of the two joints also gets a hard angular row with this angular yield value and no bend limit: the hinge holds its
        /// angle until the angular multiplier reaches the value, then turns against that resistance. It is on the scale of the <c>yield</c> of <see cref="AddJoint"/>. The row is not limited to the
        /// axis (the two anchors hold the other directions), so a load across the axis uses part of the value. Needs buffers made with a plastic capacity (one plastic joint per hinge); works with soft and hard hinges.</param>
        public HingeJoints AddHinge(
            BodyHandle bodyA, float3 positionA, quaternion rotationA, BodyHandle bodyB, float3 positionB, quaternion rotationB,
            float3 axisPoint1, float3 axisPoint2, float stiffness = float.PositiveInfinity, float fractureLinear = float.PositiveInfinity,
            float yieldLinear = float.PositiveInfinity, float stretchLimit = float.PositiveInfinity, float friction = 0f)
        {
            ThrowIfDisposed();
            if (!(friction >= 0f) || !math.isfinite(friction))
                throw new ArgumentException("friction must be zero or more, and finite.", nameof(friction));
            RequireFinite(positionA, nameof(positionA));
            RequireFinite(positionB, nameof(positionB));
            RequireFinite(axisPoint1, nameof(axisPoint1));
            RequireFinite(axisPoint2, nameof(axisPoint2));
            RequireUnitRotation(rotationA, nameof(rotationA));
            RequireUnitRotation(rotationB, nameof(rotationB));
            if (!(math.distance(axisPoint1, axisPoint2) > 1e-4f))
                throw new ArgumentException("The two points of the hinge axis are the same point: they do not define an axis.", nameof(axisPoint2));
            if (Capacity - Count < 2)
                return HingeJoints.None;
            // Plastic slots for both joints (a linear yield) or for the first (friction), so no half hinge is left behind.
            int plasticNeeded = !float.IsPositiveInfinity(yieldLinear) ? 2 : friction > 0f ? 1 : 0;
            if (plasticSlots > 0 && plasticSlots - plasticReserved < plasticNeeded)
            {
                OverflowCount++;
                return HingeJoints.None;
            }

            float3 InFrame(BodyHandle body, float3 position, quaternion rotation, float3 point)
            {
                return body.IsValid ? math.mul(math.inverse(math.normalize(rotation)), point - position) : point;
            }

            bool hasFriction = friction > 0f;
            int first = AddJoint(bodyA, bodyB, InFrame(bodyA, positionA, rotationA, axisPoint1), InFrame(bodyB, positionB, rotationB, axisPoint1), stiffness,
                hasFriction ? float.PositiveInfinity : 0f, yield: hasFriction ? friction : float.PositiveInfinity,
                fractureLinear: fractureLinear, yieldLinear: yieldLinear, stretchLimit: stretchLimit);
            if (first < 0)
                return HingeJoints.None;
            if (hasFriction)
            {
                // The angular row starts at rest in the pose the bodies have now, whatever their rotations are.
                Spec spec = pending[pending.Count - 1];
                quaternion a = bodyA.IsValid ? math.normalize(rotationA) : quaternion.identity;
                spec.rest = math.normalize(math.mul(math.inverse(a), math.normalize(rotationB))).value;
                pending[pending.Count - 1] = spec;
            }
            int second = AddJoint(bodyA, bodyB, InFrame(bodyA, positionA, rotationA, axisPoint2), InFrame(bodyB, positionB, rotationB, axisPoint2), stiffness, 0f,
                fractureLinear: fractureLinear, yieldLinear: yieldLinear, stretchLimit: stretchLimit);
            return second < 0 ? HingeJoints.None : new HingeJoints(first, second); // (not reached: the room was checked above)
        }

        static void RequireUnitRotation(quaternion rotation, string name)
        {
            float4 q = rotation.value;
            if (!math.all(math.isfinite(q)) || !(math.lengthsq(q) > 1e-12f))
                throw new ArgumentException("The rotation is not a finite, non-zero quaternion.", name);
        }

        /// <summary>
        /// Adds a spring between a point on bodyA and a point on bodyB (both in body space), like upstream's Spring.
        /// A negative rest length means the distance between the two points at the time of <see cref="Rebuild"/>.
        /// Returns the constraint index, or -1 if the buffers are full.
        /// </summary>
        public int AddSpring(BodyHandle bodyA, BodyHandle bodyB, float3 rA, float3 rB, float stiffness, float rest = -1f)
        {
            ThrowIfDisposed();
            if (!bodies.IsAlive(bodyA)) throw new ArgumentException("bodyA is invalid or stale.", nameof(bodyA));
            if (!bodies.IsAlive(bodyB)) throw new ArgumentException("bodyB is invalid or stale.", nameof(bodyB));
            if (bodyA == bodyB) throw new ArgumentException("A spring needs two different bodies.");
            RequireFinite(rA, nameof(rA));
            RequireFinite(rB, nameof(rB));
            if (!(stiffness >= 0f) || !math.isfinite(stiffness)) throw new ArgumentException("stiffness must be finite and not negative.", nameof(stiffness));
            if (!math.isfinite(rest)) throw new ArgumentException("rest must be finite.", nameof(rest));

            int springIndex = Enqueue(new Spec
            {
                kind = ConstraintKind.Spring,
                slotA = (uint)bodyA.Slot,
                slotB = (uint)bodyB.Slot,
                rA = rA,
                rB = rB,
                stiffnessLin = stiffness,
                fractureOrRest = rest,
                yield = float.PositiveInfinity,
                bendLimit = float.PositiveInfinity,
                fractureLinear = float.PositiveInfinity,
                yieldLinear = float.PositiveInfinity,
                stretchLimit = float.PositiveInfinity,
            });
            if (springIndex >= 0)
                WakeEnds(bodyA, bodyB);
            return springIndex;
        }

        // A joint or spring added to a sleeping body wakes it (with sleeping on; the request is applied before the predict of the next step). Without sleeping nothing is queued.
        void WakeEnds(BodyHandle bodyA, BodyHandle bodyB)
        {
            if (!bodies.SleepingEnabled)
                return;
            if (bodyA.IsValid)
                bodies.Wake(bodyA);
            bodies.Wake(bodyB);
        }

        // Adds a finished record (the warm-start state included). For tests, which build records with the CPU oracle.
        internal int AddRecord(in ConstraintRecord record)
        {
            ThrowIfDisposed();
            if (pending.Count > 0)
                throw new InvalidOperationException("Rebuild before adding raw records.");
            if (recordCount >= records.Length)
            {
                OverflowCount++;
                return -1;
            }
            records[recordCount] = record;
            topologyDirty = true;
            return recordCount++;
        }

        // Adds a finished plastic joint record (the warm-start state included) and its plastic record. For tests, which build records with the CPU oracle:
        // the record must name the next plastic slot in ident.w.
        internal int AddRecord(in ConstraintRecord record, in PlasticRecord plastic)
        {
            ThrowIfDisposed();
            if ((ConstraintFlagLayout.FlagsOf(record.ident.z) & (ConstraintFlags.Plastic | ConstraintFlags.PlasticLinear)) == 0)
                throw new ArgumentException("The record is not plastic.", nameof(record));
            if (plasticCount >= plasticSlots)
                throw new InvalidOperationException("The plastic capacity is used up.");
            if (record.ident.w != (uint)plasticCount)
                throw new ArgumentException("The record must name the next plastic slot (" + plasticCount + ") in ident.w.", nameof(record));
            int index = AddRecord(record);
            if (index >= 0)
            {
                RegisterPlastic(index, plastic);
                plasticReserved = plasticCount;
            }
            return index;
        }

        // Takes the plastic state of the joint at `joint` into the next plastic slot: the CPU form, and its two halves for the upload (the hot one at the joint's index).
        void RegisterPlastic(int joint, in PlasticRecord plastic)
        {
            plasticRecords[plasticCount] = plastic;
            plasticHot[joint] = PlasticRecordCodec.Hot(plastic);
            plasticCold[plasticCount] = PlasticRecordCodec.Cold(plastic);
            plasticJoints[plasticCount] = joint;
            plasticCount++;
        }

        int Enqueue(in Spec spec)
        {
            if (Count >= Capacity)
            {
                OverflowCount++;
                return -1;
            }
            pending.Add(spec);
            topologyDirty = true;
            return Count - 1;
        }

        // ---- rebuild ---------------------------------------------------------------------------------------

        /// <summary>
        /// Applies the pending body edits, completes and uploads the new constraints, and rebuilds the per-body lists, the coloring
        /// and the color buckets. It reads back body data, so call it when the constraint set changes, not every frame.
        /// </summary>
        public void Rebuild()
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            bodies.ApplyEdits();

            int bodyCount = bodies.HighWaterMark;
            int capacity = bodies.Capacity;

            if (pending.Count > 0)
            {
                var shape = new BodyShapeRecord[capacity];
                var state = new BodyStateRecord[capacity];
                bodies.Shape.GetData(shape);
                bodies.State.GetData(state);

                for (int i = 0; i < pending.Count; i++)
                {
                    Spec s = pending[i];
                    records[recordCount] = s.kind == ConstraintKind.Joint
                        ? ConstraintRecordFactory.Joint(
                            s.slotA, s.slotB, s.rA, s.rB, s.stiffnessLin, s.stiffnessAng, s.fractureOrRest,
                            TorqueArm(shape, s.slotA, s.slotB), s.fractureLinear)
                        : ConstraintRecordFactory.Spring(
                            s.slotA, s.slotB, s.rA, s.rB, s.stiffnessLin,
                            s.fractureOrRest >= 0f ? s.fractureOrRest : CurrentDistance(state, s));
                    if (s.kind == ConstraintKind.Joint && (!float.IsPositiveInfinity(s.yield) || !float.IsPositiveInfinity(s.yieldLinear)))
                    {
                        PlasticRecord plastic = ConstraintRecordFactory.MakePlastic(
                            ref records[recordCount], (uint)plasticCount, s.yield, s.bendLimit, s.yieldLinear, s.stretchLimit);
                        if (math.lengthsq(s.rest) > 0f)
                            plastic.rest = plastic.restStart = s.rest;
                        RegisterPlastic(recordCount, plastic);
                    }
                    recordCount++;
                }
                pending.Clear();
            }

            if (recordCount > uploadedCount)
            {
                UploadRecords(uploadedCount, recordCount - uploadedCount);
                uploadedCount = recordCount;
            }
            if (plasticHotBuffer != null && plasticCount > plasticUploaded)
            {
                // The hot halves go to the joints' own indices: the range from the first new plastic joint to the last one. Every joint in it is new (the joints are
                // appended, and what the GPU may have changed, the rest rotation of a joint it already had, is below it), and those that are not plastic hold NotPlastic.
                int firstJoint = plasticJoints[plasticUploaded];
                int lastJoint = plasticJoints[plasticCount - 1];
                plasticHotBuffer.SetData(plasticHot, firstJoint, firstJoint, lastJoint - firstJoint + 1);
                plasticColdBuffer.SetData(plasticCold, plasticUploaded, plasticUploaded, plasticCount - plasticUploaded);
                plasticUploaded = plasticCount;
            }

            // Stage G: the per-body lists, then stage C: color the graph and bucket the bodies. Both on the GPU.
            BuildLists(bodyCount);
            Recolor(bodyCount);

            topologyDirty = false;
            builtSolvedSetVersion = bodies.SolvedSetVersion;
        }

        /// <summary>
        /// Before the narrow phase: tells it which body slots were spawned or removed since the last step, so that a recycled slot does
        /// not inherit the contacts of the body that had it. Does nothing without contacts.
        /// </summary>
        internal void PrepareContacts()
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            if (contactSlots == 0)
                return;

            dirtySlots.Clear();
            bodies.TakeStructuralSlots(dirtySlots);
            if (dirtySlots.Count == 0 && !dirtyUploaded)
                return;

            Array.Clear(dirtyBits, 0, dirtyBits.Length);
            foreach (int slot in dirtySlots)
                if ((uint)slot < (uint)bodies.Capacity)
                    dirtyBits[slot >> 5] |= 1u << (slot & 31);
            dirtyBuffer.SetData(dirtyBits);
            dirtyUploaded = dirtySlots.Count > 0;
        }

        /// <summary>
        /// After the narrow phase: rebuilds the lists (stage G), the coloring and the color buckets (stage C) with the contacts in them. The lists
        /// read the manifold pool and the records on the GPU, so nothing is read back for them. A fractured joint is left out here, which is how the
        /// broadphase of the next step stops excluding its pair (the reference solver removes a broken joint one step after it breaks). Call
        /// <see cref="Rebuild"/> first if constraints were added or the set of solved bodies changed.
        /// </summary>
        internal void RefreshContactTopology()
        {
            ThrowIfDisposed();
            if (contactSlots == 0)
                return;

            int bodyCount = bodies.HighWaterMark;
            BuildLists(bodyCount);
            ColorStep(bodyCount);
        }

        // Whether the coloring of the next step is the persistent one (see ColorStep), which dispatches and reads nothing back.
        bool ColorsPersistently(int bodyCount) =>
            PersistentColoring && coloringOrder == GraphColoringOrder.Hashed && coloring.HasBaseline && bodyCount <= AvbdGraphColoring.MaxPersistentBodies;

        /// <summary>
        /// True if everything the next step does with these buffers can be recorded into a command buffer: it needs no readback and no upload in the middle. A step without
        /// contacts only runs the stored schedule; with contacts the coloring must be the persistent one (<see cref="PersistentColoring"/>, hashed order, a baseline from the
        /// last rebuild, not too many bodies), because coloring from scratch waits for the GPU.
        /// </summary>
        internal bool CanColorWithoutWaiting()
        {
            ThrowIfDisposed();
            return contactSlots == 0 || ColorsPersistently(bodies.HighWaterMark);
        }

        /// <summary>Makes the statistics request of the coloring that its last step could not make because it was recorded (see <see cref="AvbdGraphColoring.IssueDeferredStatistics"/>).</summary>
        internal void IssueDeferredColoringStatistics() => coloring.IssueDeferredStatistics();

        // Stage C of a step with contacts: persistent when it may be, from scratch (and waiting) otherwise.
        void ColorStep(int bodyCount)
        {
            if (ColorsPersistently(bodyCount))
            {
                colorCount = coloring.RunPersistent(bodies, bodyCount, recordBuffer, listBuffer, lists.Other, colorBuffer, coloringOrder);
                scheduleValid = false;
            }
            else
                Recolor(bodyCount);
        }

        /// <summary>For tests: the coloring of a step with contacts, on the lists the last <see cref="Rebuild"/> built.</summary>
        internal void ColorStepForTests()
        {
            ThrowIfDisposed();
            ColorStep(bodies.HighWaterMark);
        }

        /// <summary>For tests: fixes the cap and the number of rounds of the persistent coloring (zero: tuned).</summary>
        internal void PinColoring(int cap, int rounds)
        {
            coloring.Tuner.CapOverride = cap;
            coloring.Tuner.RoundsOverride = rounds;
        }

        // Stage C: colors the graph from scratch and buckets the bodies. The number of colors comes back (this waits for the GPU); the size of each color stays on the GPU.
        void Recolor(int bodyCount)
        {
            colorCount = coloring.Run(bodies, bodyCount, recordBuffer, listBuffer, lists.Other, colorBuffer, coloringOrder);
            scheduleValid = false;
        }

        // Stage G: the lists of the per-body constraints, from the joints and springs on the GPU and the manifold pool.
        void BuildLists(int bodyCount)
        {
            lists.Run(bodies, bodyCount, recordBuffer, uploadedCount, listBuffer, contactPairBuffer, contactSlots + groundContactSlots, contactSlots,
                poolControlBuffer, npArgsBuffer);
        }

        /// <summary>Reads the manifold pool back from the GPU (this waits for the GPU): the pairs, their slots and contact counts, the free slots and the overflow count.</summary>
        internal ContactSnapshot ReadContacts()
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            var pairs = new ContactPairRecord[contactPairBuffer.count];
            var control = new uint[ContactLayout.PoolControlWords];
            contactPairBuffer.GetData(pairs);
            poolControlBuffer.GetData(control);
            var counts = new uint[pairs.Length];
            var bodiesOfSlot = new uint4[pairs.Length];
            for (int s = 0; s < pairs.Length; s++)
            {
                counts[s] = pairs[s].ident.z;
                bodiesOfSlot[s] = new uint4(pairs[s].ident.x, pairs[s].ident.y, 0u, 0u);
            }
            return new ContactSnapshot(counts, bodiesOfSlot, (int)control[ContactLayout.PoolFreeTopWord], (int)control[ContactLayout.PoolOverflowWord],
                (int)control[ContactLayout.PoolHighWaterWord], (int)control[ContactLayout.PoolGroundFreeTopWord], (int)control[ContactLayout.PoolGroundHighWaterWord]);
        }

        /// <summary>
        /// Every contact of the pool in the form the CPU oracle stores (one <see cref="ConstraintRecord"/> per point), at index
        /// <c>slot * ContactLayout.MaxContactsPerPair + k</c>; the entries beyond a slot's contact count are zero. Waits for the GPU. For tests and tools.
        /// </summary>
        internal ConstraintRecord[] ReadContactRecords()
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            var pairs = new ContactPairRecord[contactPairBuffer.count];
            var points = new ContactPointRecord[contactPointBuffer.count];
            contactPairBuffer.GetData(pairs);
            contactPointBuffer.GetData(points);

            var records = new ConstraintRecord[points.Length];
            for (int s = 0; s < pairs.Length; s++)
            {
                if (pairs[s].ident.x == AvbdConst.Invalid)
                    continue;
                int count = (int)Math.Min(pairs[s].ident.z, (uint)ContactLayout.MaxContactsPerPair);
                for (int k = 0; k < count; k++)
                    records[s * ContactLayout.MaxContactsPerPair + k] = ContactCodec.ToRecord(pairs[s], points[s * ContactLayout.MaxContactsPerPair + k], k);
            }
            return records;
        }

        /// <summary>The pair records of the pool, one per manifold slot (a free slot has both bodies <c>AvbdConst.Invalid</c>). Waits for the GPU. For tests.</summary>
        internal ContactPairRecord[] ReadContactPairs()
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            var pairs = new ContactPairRecord[contactPairBuffer.count];
            contactPairBuffer.GetData(pairs);
            return pairs;
        }

        /// <summary>One contact of <see cref="ReadContactRecords"/>. Waits for the GPU. For tests.</summary>
        internal ConstraintRecord ReadContactRecord(int slot, int k)
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            var pair = new ContactPairRecord[1];
            var point = new ContactPointRecord[1];
            contactPairBuffer.GetData(pair, 0, slot, 1);
            contactPointBuffer.GetData(point, 0, slot * ContactLayout.MaxContactsPerPair + k, 1);
            return ContactCodec.ToRecord(pair[0], point[0], k);
        }

        /// <summary>
        /// Overwrites the values of one contact point and its stick bit with those of a CPU-oracle contact record (anchors, feature key, C0, penalty, multiplier,
        /// stick flag). The bodies, the count, the normal and the friction of the pair stay. For tests.
        /// </summary>
        internal void WriteContactRecord(int slot, int k, in ConstraintRecord record)
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            var pair = new ContactPairRecord[1];
            contactPairBuffer.GetData(pair, 0, slot, 1);
            uint bit = 1u << k;
            pair[0].ident.w = (record.ident.z & (uint)ConstraintFlags.Stick) != 0u ? pair[0].ident.w | bit : pair[0].ident.w & ~bit;
            contactPairBuffer.SetData(pair, 0, slot, 1);
            contactPointBuffer.SetData(new[] { ContactCodec.FromRecord(record) }, 0, slot * ContactLayout.MaxContactsPerPair + k, 1);
        }

        /// <summary>
        /// The groups (x, y, z) of every indirect dispatch the last narrow phase planned, in the order of <c>ContactLayout.PoolArgs*</c>: three
        /// words per entry. Waits for the GPU. For tests and tools.
        /// </summary>
        internal uint[] ReadNpArgs()
        {
            ThrowIfDisposed();
            var words = new uint[ContactLayout.PoolArgsCount * 3];
            npArgsBuffer.GetData(words);
            return words;
        }

        static float TorqueArm(BodyShapeRecord[] shape, uint slotA, uint slotB)
        {
            float3 sizeA = slotA != AvbdConst.Invalid ? shape[slotA].sizeFriction.xyz : float3.zero;
            float3 sizeB = shape[slotB].sizeFriction.xyz;
            return math.lengthsq(sizeA + sizeB);
        }

        static float CurrentDistance(BodyStateRecord[] state, in Spec s)
        {
            BodyStateRecord a = state[s.slotA];
            BodyStateRecord b = state[s.slotB];
            float3 pA = math.rotate(new quaternion(a.rotation), s.rA) + a.position.xyz;
            float3 pB = math.rotate(new quaternion(b.rotation), s.rB) + b.position.xyz;
            return math.length(pA - pB);
        }

        // ---- status ----------------------------------------------------------------------------------------

        /// <summary>Primal solves skipped since the last <see cref="ClearStatus"/> because the 6x6 system was not positive definite.</summary>
        public int ReadSolveFailures()
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            var data = new uint[StatusWords];
            statusBuffer.GetData(data);
            return (int)data[0];
        }

        public void ClearStatus()
        {
            bodies.WaitForAsyncWork(); // the async tail of the last step may still be writing these buffers
            ThrowIfDisposed();
            statusBuffer.SetData(new uint[StatusWords]);
        }

        // ---- helpers ---------------------------------------------------------------------------------------

        static void RequireFinite(float3 v, string name)
        {
            if (!math.all(math.isfinite(v)))
                throw new ArgumentException(name + " must be finite.", name);
        }

        static void RequireStiffness(float k, string name)
        {
            if (!(k >= 0f))
                throw new ArgumentException(name + " must be zero or more, or +infinity.", name);
        }

        void ThrowIfDisposed()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConstraintBuffers));
        }

        public void Dispose()
        {
            if (disposed)
                return;
            bodies.WaitForAsyncWork();
            disposed = true;

            Release(ref recordBuffer);
            Release(ref listBuffer);
            Release(ref colorBuffer);
            Release(ref statusBuffer);
            Release(ref contactPairBuffer);
            Release(ref contactPointBuffer);
            Release(ref pairTableBuffer);
            Release(ref freeListBuffer);
            Release(ref poolControlBuffer);
            Release(ref groundSlotBuffer);
            Release(ref npArgsBuffer);
            Release(ref dirtyBuffer);
            Release(ref plasticHotBuffer);
            Release(ref plasticColdBuffer);
            coloring?.Dispose();
            lists?.Dispose();
            islands?.Dispose();
            islands = null;
        }

        static void Release(ref GraphicsBuffer buffer)
        {
            buffer?.Release();
            buffer = null;
        }
    }

    /// <summary>The two joints of a hinge made by <see cref="AvbdConstraintBuffers.AddHinge"/> (constraint indices).</summary>
    public readonly struct HingeJoints
    {
        /// <summary>The result when there was no room: no joint was added.</summary>
        public static readonly HingeJoints None = new HingeJoints(-1, -1);

        /// <summary>The joint at the first axis point.</summary>
        public readonly int First;

        /// <summary>The joint at the second axis point.</summary>
        public readonly int Second;

        public HingeJoints(int first, int second)
        {
            First = first;
            Second = second;
        }

        /// <summary>True if the hinge was added.</summary>
        public bool IsValid => First >= 0 && Second >= 0;
    }
}
