using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    public sealed class AvbdConstraintBuffers : IDisposable
    {
        public const int MaxConstraints = 10_000_000;

        public const int MaxContactManifolds = 500_000;

        internal const int CandidatePairsPerSlot = 8;

        const int StatusWords = 4;

        struct Spec
        {
            public ConstraintKind kind;
            public uint slotA;
            public uint slotB;
            public float3 rA;
            public float3 rB;
            public float stiffnessLin;
            public float stiffnessAng;
            public float fractureOrRest;
            public float yield;
            public float bendLimit;
            public float fractureLinear;
            public float yieldLinear;
            public float stretchLimit;
            public float4 rest;
        }

        readonly AvbdBodyBuffers bodies;
        readonly ConstraintRecord[] records;
        GpuConstraintRecord[] packStaging;
        readonly List<Spec> pending = new List<Spec>();
        readonly AvbdGraphColoring coloring;
        readonly AvbdConstraintLists lists;
        int colorCount;
        ColorSchedule schedule;
        bool scheduleValid;
        GraphColoringOrder coloringOrder = GraphColoringOrder.Hashed;

        GraphicsBuffer recordBuffer;
        GraphicsBuffer listBuffer;
        GraphicsBuffer colorBuffer;
        GraphicsBuffer statusBuffer;
        GraphicsBuffer contactPairBuffer;
        GraphicsBuffer contactPointBuffer;
        GraphicsBuffer pairTableBuffer;
        GraphicsBuffer freeListBuffer;
        GraphicsBuffer poolControlBuffer;
        GraphicsBuffer groundSlotBuffer;
        GraphicsBuffer npArgsBuffer;
        GraphicsBuffer dirtyBuffer;
        GraphicsBuffer plasticHotBuffer;
        GraphicsBuffer plasticColdBuffer;
        readonly PlasticRecord[] plasticRecords;
        readonly PlasticHotRecord[] plasticHot;
        readonly PlasticColdRecord[] plasticCold;
        readonly int[] plasticJoints;
        readonly int plasticSlots;
        int plasticCount;
        int plasticUploaded;
        int plasticReserved;
        bool warnedFractureBelowYield;
        bool warnedFractureLinearBelowYield;

        readonly int contactSlots;
        readonly int groundContactSlots;
        readonly int tableSize;
        readonly uint[] dirtyBits;
        readonly HashSet<int> dirtySlots = new HashSet<int>();
        bool dirtyUploaded;

        int recordCount;
        int uploadedCount;
        bool topologyDirty;
        int builtSolvedSetVersion;
        int brokenCountVersion = -1;
        int brokenCount;
        bool disposed;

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
            lists = new AvbdConstraintLists(shaders.Lists, bodies.Capacity, (capacity + allSlots) * 2);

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
                freeList[i] = (uint)(contactSlots - 1 - i);
            for (int i = 0; i < groundContactSlots; i++)
                freeList[contactSlots + i] = (uint)(allSlots - 1 - i);
            freeListBuffer.SetData(freeList);
            var control = new uint[ContactLayout.PoolControlWords];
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
                emptyArgs[i * 3 + 1] = 1u;
                emptyArgs[i * 3 + 2] = 1u;
            }
            npArgsBuffer.SetData(emptyArgs);
            dirtyBuffer.SetData(dirtyBits);
            colorBuffer.SetData(new uint[bodies.Capacity]);
            ClearStatus();
        }

        public int Capacity => records.Length;

        public int Count => recordCount + pending.Count;

        public int OverflowCount { get; private set; }

        public bool HasPendingChanges => topologyDirty;

        readonly AvbdShaderSet islandShaders;
        AvbdIslands islands;

        internal bool HasIslandUsers => islands != null && islands.Users > 0;

        public AvbdIslands Islands => islands ?? (islands = new AvbdIslands(bodies, islandShaders));

        internal bool NeedsRebuild => topologyDirty || builtSolvedSetVersion != bodies.SolvedSetVersion;

        public bool HasContacts => contactSlots > 0;

        public int ContactCapacity => contactSlots;

        public int GroundContactCapacity => groundContactSlots;

        public bool HasPlasticJoints => plasticSlots > 0;

        public int PlasticCapacity => plasticSlots;

        public int PlasticCount => plasticReserved;

        internal GraphicsBuffer PlasticHotBuffer => plasticHotBuffer;

        internal GraphicsBuffer PlasticColdBuffer => plasticColdBuffer;

        internal PlasticRecord[] ReadPlastic()
        {
            bodies.WaitForAsyncWork();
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

        public int ReadIntactJointLinks(List<int2> links)
        {
            bodies.WaitForAsyncWork();
            ThrowIfDisposed();
            if (links == null)
                throw new ArgumentNullException(nameof(links));
            links.Clear();
            if (pending.Count > 0)
                Rebuild();
            if (uploadedCount == 0)
                return 0;

            var all = new GpuConstraintRecord[uploadedCount];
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

        internal ConstraintListControl ReadListControl()
        {
            ThrowIfDisposed();
            return lists.ReadControl();
        }

        internal int PairTableSize => tableSize;

        internal int CandidateCapacity => contactSlots * CandidatePairsPerSlot + 1024;

        internal int StaticCandidateCapacity => contactSlots + 1024;

        public int ColorCount => colorCount;

        public bool PersistentColoring { get; set; } = true;

        public int ColoringFreshInterval
        {
            get => coloring.FreshInterval;
            set => coloring.FreshInterval = Math.Max(0, value);
        }

        internal ColoringSample LastColoringSample => coloring.LastSample;
        internal int ColoringSamplesSeen => coloring.SamplesSeen;
        internal int ColoringRounds => coloring.Tuner.RoundsFor(false);

        internal void FlushColoringStatistics() => coloring.PollStatistics(true);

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

        public int LastColoringRounds => coloring.LastRounds;

        internal int RecordCount => uploadedCount;

        internal GraphicsBuffer Records => recordBuffer;

        internal void ReadRecords(ConstraintRecord[] destination, int first, int count)
        {
            bodies.WaitForAsyncWork();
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

        internal ConstraintRecord CpuRecord(int index)
        {
            ThrowIfDisposed();
            if ((uint)index >= (uint)recordCount)
                throw new ArgumentOutOfRangeException(nameof(index));
            return records[index];
        }

        internal void ReadRecords(ConstraintRecord[] destination) => ReadRecords(destination, 0, destination.Length);

        internal void WriteRecords(ConstraintRecord[] source, int first, int count)
        {
            bodies.WaitForAsyncWork();
            ThrowIfDisposed();
            Array.Copy(source, first, records, first, count);
            UploadRecords(first, count);
        }

        internal void WriteRecords(ConstraintRecord[] source) => WriteRecords(source, 0, source.Length);

        void EnsureStaging(int count)
        {
            if (packStaging == null || packStaging.Length < count)
                packStaging = new GpuConstraintRecord[count];
        }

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

        internal GraphicsBuffer ListOther => lists.Other;

        internal GraphicsBuffer ColorWork => coloring.Work;

        internal GraphicsBuffer ColorArgs => coloring.Args;
        internal GraphicsBuffer Status => statusBuffer;

        internal GraphicsBuffer ContactPairsBuffer => contactPairBuffer;

        internal GraphicsBuffer ContactPointsBuffer => contactPointBuffer;
        internal GraphicsBuffer PairTableBuffer => pairTableBuffer;
        internal GraphicsBuffer FreeListBuffer => freeListBuffer;
        internal GraphicsBuffer PoolControlBuffer => poolControlBuffer;
        internal GraphicsBuffer GroundSlotBuffer => groundSlotBuffer;

        internal GraphicsBuffer NpArgsBuffer => npArgsBuffer;
        internal GraphicsBuffer DirtySlotsBuffer => dirtyBuffer;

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

        internal int ColorOffset(int color) => ReadColorSchedule().Starts[color];

        internal int ColorSize(int color) => ReadColorSchedule().Counts[color];

        internal uint[] ReadColorBodies()
        {
            ThrowIfDisposed();
            var all = new uint[colorBuffer.count];
            colorBuffer.GetData(all);
            var used = new uint[ReadColorSchedule().Starts[colorCount]];
            Array.Copy(all, used, used.Length);
            return used;
        }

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
                    warnedFractureBelowYield = true;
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
                Spec spec = pending[pending.Count - 1];
                quaternion a = bodyA.IsValid ? math.normalize(rotationA) : quaternion.identity;
                spec.rest = math.normalize(math.mul(math.inverse(a), math.normalize(rotationB))).value;
                pending[pending.Count - 1] = spec;
            }
            int second = AddJoint(bodyA, bodyB, InFrame(bodyA, positionA, rotationA, axisPoint2), InFrame(bodyB, positionB, rotationB, axisPoint2), stiffness, 0f,
                fractureLinear: fractureLinear, yieldLinear: yieldLinear, stretchLimit: stretchLimit);
            return second < 0 ? HingeJoints.None : new HingeJoints(first, second);
        }

        static void RequireUnitRotation(quaternion rotation, string name)
        {
            float4 q = rotation.value;
            if (!math.all(math.isfinite(q)) || !(math.lengthsq(q) > 1e-12f))
                throw new ArgumentException("The rotation is not a finite, non-zero quaternion.", name);
        }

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

        void WakeEnds(BodyHandle bodyA, BodyHandle bodyB)
        {
            if (!bodies.SleepingEnabled)
                return;
            if (bodyA.IsValid)
                bodies.Wake(bodyA);
            bodies.Wake(bodyB);
        }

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

        public void Rebuild()
        {
            bodies.WaitForAsyncWork();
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
                int firstJoint = plasticJoints[plasticUploaded];
                int lastJoint = plasticJoints[plasticCount - 1];
                plasticHotBuffer.SetData(plasticHot, firstJoint, firstJoint, lastJoint - firstJoint + 1);
                plasticColdBuffer.SetData(plasticCold, plasticUploaded, plasticUploaded, plasticCount - plasticUploaded);
                plasticUploaded = plasticCount;
            }

            BuildLists(bodyCount);
            Recolor(bodyCount);

            topologyDirty = false;
            builtSolvedSetVersion = bodies.SolvedSetVersion;
        }

        internal void PrepareContacts()
        {
            bodies.WaitForAsyncWork();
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

        internal void RefreshContactTopology()
        {
            ThrowIfDisposed();
            if (contactSlots == 0)
                return;

            int bodyCount = bodies.HighWaterMark;
            BuildLists(bodyCount);
            ColorStep(bodyCount);
        }

        bool ColorsPersistently(int bodyCount) =>
            PersistentColoring && coloringOrder == GraphColoringOrder.Hashed && coloring.HasBaseline && bodyCount <= AvbdGraphColoring.MaxPersistentBodies;

        internal bool CanColorWithoutWaiting()
        {
            ThrowIfDisposed();
            return contactSlots == 0 || ColorsPersistently(bodies.HighWaterMark);
        }

        internal void IssueDeferredColoringStatistics() => coloring.IssueDeferredStatistics();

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

        internal void ColorStepForTests()
        {
            ThrowIfDisposed();
            ColorStep(bodies.HighWaterMark);
        }

        internal void PinColoring(int cap, int rounds)
        {
            coloring.Tuner.CapOverride = cap;
            coloring.Tuner.RoundsOverride = rounds;
        }

        void Recolor(int bodyCount)
        {
            colorCount = coloring.Run(bodies, bodyCount, recordBuffer, listBuffer, lists.Other, colorBuffer, coloringOrder);
            scheduleValid = false;
        }

        void BuildLists(int bodyCount)
        {
            lists.Run(bodies, bodyCount, recordBuffer, uploadedCount, listBuffer, contactPairBuffer, contactSlots + groundContactSlots, contactSlots,
                poolControlBuffer, npArgsBuffer);
        }

        internal ContactSnapshot ReadContacts()
        {
            bodies.WaitForAsyncWork();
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

        internal ConstraintRecord[] ReadContactRecords()
        {
            bodies.WaitForAsyncWork();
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

        internal ContactPairRecord[] ReadContactPairs()
        {
            bodies.WaitForAsyncWork();
            ThrowIfDisposed();
            var pairs = new ContactPairRecord[contactPairBuffer.count];
            contactPairBuffer.GetData(pairs);
            return pairs;
        }

        internal ConstraintRecord ReadContactRecord(int slot, int k)
        {
            bodies.WaitForAsyncWork();
            ThrowIfDisposed();
            var pair = new ContactPairRecord[1];
            var point = new ContactPointRecord[1];
            contactPairBuffer.GetData(pair, 0, slot, 1);
            contactPointBuffer.GetData(point, 0, slot * ContactLayout.MaxContactsPerPair + k, 1);
            return ContactCodec.ToRecord(pair[0], point[0], k);
        }

        internal void WriteContactRecord(int slot, int k, in ConstraintRecord record)
        {
            bodies.WaitForAsyncWork();
            ThrowIfDisposed();
            var pair = new ContactPairRecord[1];
            contactPairBuffer.GetData(pair, 0, slot, 1);
            uint bit = 1u << k;
            pair[0].ident.w = (record.ident.z & (uint)ConstraintFlags.Stick) != 0u ? pair[0].ident.w | bit : pair[0].ident.w & ~bit;
            contactPairBuffer.SetData(pair, 0, slot, 1);
            contactPointBuffer.SetData(new[] { ContactCodec.FromRecord(record) }, 0, slot * ContactLayout.MaxContactsPerPair + k, 1);
        }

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

        public int ReadSolveFailures()
        {
            bodies.WaitForAsyncWork();
            ThrowIfDisposed();
            var data = new uint[StatusWords];
            statusBuffer.GetData(data);
            return (int)data[0];
        }

        public void ClearStatus()
        {
            bodies.WaitForAsyncWork();
            ThrowIfDisposed();
            statusBuffer.SetData(new uint[StatusWords]);
        }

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

    public readonly struct HingeJoints
    {
        public static readonly HingeJoints None = new HingeJoints(-1, -1);

        public readonly int First;

        public readonly int Second;

        public HingeJoints(int first, int second)
        {
            First = first;
            Second = second;
        }

        public bool IsValid => First >= 0 && Second >= 0;
    }
}
