using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace McKrill.Avbd
{
    public enum GraphColoringOrder
    {
        SlotOrder = 0,

        Hashed = 1,
    }

    internal sealed class AvbdGraphColoring : IDisposable
    {
        public const int MaxColors = 64;

        public const uint Pending = 0xFFFFFFFEu;

        public const int ControlWords = 4;
        public const int ColorCountWord = 2;
        public const int CountsOffset = 4;
        public const int CursorsOffset = 68;
        public const int StartsOffset = 132;

        public const int StatReleased = 196;
        public const int StatLastRound = 197;
        public const int StatFinished = 198;
        public const int WorkWords = 200;

        public const int ExtraRounds = 8;

        public const int MaxPersistentBodies = 65535 * AvbdConst.GroupSize / RoundLanes;

        public const int ArgsStride = AvbdIndirect.ArgsStride;

        public const int RowGroups = AvbdIndirect.RowGroups;

        public const int MaxPrimalLanes = 64;

        public const int PrimalLanesFrom8 = 340;

        public const int PrimalLanesFrom4 = 900;

        public const int PrimalLanesFrom2 = 8192;

        public static int PrimalLanesFor(long bodies) => bodies >= PrimalLanesFrom2 ? 8 : bodies >= PrimalLanesFrom4 ? 16 : bodies >= PrimalLanesFrom8 ? 32 : MaxPrimalLanes;

        public const int RoundLanes = 8;

        public const int BucketSpan = 4;

        const int FirstBatchRounds = 16;
        const int RoundsPerBatch = 8;

        public const int DefaultFreshInterval = 64;

        const int MaxStatsRequests = 3;

        readonly Cs shader;
        readonly int resetKernel, beginKernel, initKernel, keepKernel, markKernel, releaseKernel, roundKernel, roundPlanKernel, forceKernel, countKernel, planKernel, bucketKernel;
        readonly int reduceBeginKernel, reduceRoundKernel, reduceApplyKernel;
        readonly ColoringTuner tuner = new ColoringTuner();
        readonly Queue<StatsRequest> statsRequests = new Queue<StatsRequest>();
        GraphicsBuffer work;
        GraphicsBuffer args;
        GraphicsBuffer scratch;
        GraphicsBuffer finishArgs;
        int scratchCapacity;
        int stepsSincePerfect;
        bool baseline;
        bool disposed;

        struct StatsRequest
        {
            public AsyncGPUReadbackRequest request;
            public bool fresh;
            public int rounds;
            public int cap;
        }

        static readonly int BodyColorId = Shader.PropertyToID("_BodyColor");
        static readonly int BodyFlagsId = Shader.PropertyToID("_BodyFlags");
        static readonly int BodyMassId = Shader.PropertyToID("_BodyMass");
        static readonly int BodyRangeId = Shader.PropertyToID("_BodyRange");
        static readonly int RecordsId = Shader.PropertyToID("_Constraints");
        static readonly int ListId = Shader.PropertyToID("_ConstraintList");
        static readonly int OtherId = Shader.PropertyToID("_ConstraintOther");
        static readonly int ColorBodiesId = Shader.PropertyToID("_ColorBodies");
        static readonly int WorkId = Shader.PropertyToID("_ColorWork");
        static readonly int ArgsId = Shader.PropertyToID("_ColorArgs");
        static readonly int OrderId = Shader.PropertyToID("_Order");
        static readonly int CapId = Shader.PropertyToID("_ColorCap");
        static readonly int RoundId = Shader.PropertyToID("_Round");
        static readonly int ScratchId = Shader.PropertyToID("_ColorScratch");
        static readonly int FinishArgsId = Shader.PropertyToID("_ColorFinishArgs");
        static readonly int BaseId = Shader.PropertyToID("_Base");
        static readonly int CountId = Shader.PropertyToID("_Count");
        static readonly int BucketEndId = Shader.PropertyToID("_BucketEnd");

        public int LastRounds { get; private set; }

        public int FreshInterval { get; set; } = DefaultFreshInterval;

        public int ReductionPasses { get; set; }

        public int Cap => tuner.Cap;

        public bool HasBaseline => baseline;

        internal ColoringSample LastSample { get; private set; }
        public int SamplesSeen { get; private set; }

        internal ColoringTuner Tuner => tuner;

        public GraphicsBuffer Work => work;

        public GraphicsBuffer Args => args;

        public static (uint x, uint y) GroupsFor(long count) => AvbdIndirect.GroupsFor(count * PrimalLanesFor(count));

        public AvbdGraphColoring(ComputeShader shader)
        {
            this.shader = shader != null ? shader : throw new InvalidOperationException("The AvbdShaderSet has no coloring shader.");
            resetKernel = shader.FindKernel("ColorReset");
            beginKernel = shader.FindKernel("ColorBegin");
            initKernel = shader.FindKernel("ColorInit");
            keepKernel = shader.FindKernel("ColorKeep");
            markKernel = shader.FindKernel("ColorMark");
            releaseKernel = shader.FindKernel("ColorRelease");
            roundKernel = shader.FindKernel("ColorRound");
            roundPlanKernel = shader.FindKernel("ColorRoundPlan");
            forceKernel = shader.FindKernel("ColorForce");
            countKernel = shader.FindKernel("ColorCount");
            planKernel = shader.FindKernel("ColorPlan");
            bucketKernel = shader.FindKernel("ColorBucket");
            reduceBeginKernel = shader.FindKernel("ColorReduceBegin");
            reduceRoundKernel = shader.FindKernel("ColorReduceRound");
            reduceApplyKernel = shader.FindKernel("ColorReduceApply");
            work = new GraphicsBuffer(GraphicsBuffer.Target.Structured, WorkWords, sizeof(uint));
            work.SetData(new uint[WorkWords]);

            var initialArgs = new uint[MaxColors * ArgsStride / sizeof(uint)];
            for (int c = 0; c < MaxColors; c++)
            {
                initialArgs[c * 3 + 1] = 1u;
                initialArgs[c * 3 + 2] = 1u;
            }
            args = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw, initialArgs.Length, sizeof(uint));
            args.SetData(initialArgs);

            finishArgs = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw, 3, sizeof(uint));
            finishArgs.SetData(new uint[] { 0u, 1u, 1u });
        }

        public int Run(AvbdBodyBuffers bodies, int bodyCount, GraphicsBuffer records, GraphicsBuffer list, GraphicsBuffer other,
            GraphicsBuffer colorBodies, GraphColoringOrder order)
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdGraphColoring));

            LastRounds = 0;
            PollStatistics(true);
            if (bodyCount <= 0)
            {
                baseline = false;
                return 0;
            }

            BindAll(bodies, records, list, other, colorBodies);
            shader.SetInt(OrderId, (int)order);
            shader.SetInt(CapId, MaxColors);

            AvbdDispatch.Linear(shader, resetKernel, WorkWords);
            AvbdDispatch.Linear(shader, initKernel, bodyCount);

            var control = new uint[ControlWords];
            int limit = bodyCount + FirstBatchRounds;
            int batch = FirstBatchRounds;
            while (true)
            {
                for (int i = 0; i < batch; i++)
                {
                    if (i == batch - 1)
                        shader.Dispatch(beginKernel, 1, 1, 1);
                    shader.SetInt(RoundId, LastRounds + i);
                    AvbdDispatch.Linear(shader, roundKernel, bodyCount * RoundLanes);
                }
                LastRounds += batch;
                batch = RoundsPerBatch;

                work.GetData(control, 0, 0, ControlWords);
                if (control[0] == 0u)
                    break;
                if (LastRounds > limit)
                    throw new InvalidOperationException("Graph coloring did not finish within " + LastRounds + " rounds.");
            }

            if (control[1] != 0u)
                throw new InvalidOperationException(
                    "The constraint graph needs more than " + MaxColors + " colors. Bodies connected to many mutually connected bodies are not supported.");

            int colors = (int)control[ColorCountWord];

            if (ReductionPasses > 0 && colors > 1)
            {
                ReduceColors(bodyCount, colors);
                FinishColoring(bodyCount);
                work.GetData(control, 0, 0, ControlWords);
                colors = (int)control[ColorCountWord];
            }
            else
                FinishColoring(bodyCount);

            baseline = true;
            stepsSincePerfect = FreshInterval;
            tuner.Restart();
            return colors;
        }

        public int RunPersistent(AvbdBodyBuffers bodies, int bodyCount, GraphicsBuffer records, GraphicsBuffer list, GraphicsBuffer other,
            GraphicsBuffer colorBodies, GraphColoringOrder order)
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdGraphColoring));
            if (!baseline)
                throw new InvalidOperationException("RunPersistent needs a coloring from scratch (Run) first.");

            LastRounds = 0;
            PollStatistics(false);
            if (bodyCount <= 0)
                return 0;

            EnsureScratch(bodies.Capacity);
            BindAll(bodies, records, list, other, colorBodies);

            bool fresh = FreshInterval <= 0 || stepsSincePerfect >= FreshInterval;
            int cap = tuner.Cap;
            int rounds = tuner.RoundsFor(fresh);
            shader.SetInt(OrderId, (int)order);
            shader.SetInt(CapId, cap);

            AvbdDispatch.Linear(shader, resetKernel, WorkWords);
            if (fresh)
            {
                AvbdDispatch.Linear(shader, initKernel, bodyCount);
                stepsSincePerfect = 0;
            }
            else
            {
                AvbdDispatch.Linear(shader, keepKernel, bodyCount);
                AvbdDispatch.Linear(shader, markKernel, bodyCount);
                AvbdDispatch.Linear(shader, releaseKernel, bodyCount);
                stepsSincePerfect++;
            }

            for (int i = 0; i < rounds; i++)
            {
                if (i == rounds - 1)
                    shader.Dispatch(beginKernel, 1, 1, 1);
                shader.SetInt(RoundId, i);
                AvbdDispatch.Linear(shader, roundKernel, bodyCount * RoundLanes);
            }
            LastRounds = rounds;

            shader.SetInt(BaseId, 0);
            shader.SetInt(CountId, bodyCount * RoundLanes);
            for (int i = 0; i < ExtraRounds; i++)
            {
                shader.Dispatch(roundPlanKernel, 1, 1, 1);
                shader.SetInt(RoundId, rounds + i);
                shader.DispatchIndirect(roundKernel, finishArgs, 0);
            }
            AvbdDispatch.Linear(shader, forceKernel, bodyCount);

            if (fresh && ReductionPasses > 0 && cap > 1)
                ReduceColors(bodyCount, cap);

            FinishColoring(bodyCount);
            RequestStatistics(fresh, rounds, cap);
            return cap;
        }

        void ReduceColors(int bodyCount, int classes)
        {
            classes = Math.Min(classes, MaxColors);
            for (int pass = 0; pass < ReductionPasses; pass++)
            {
                AvbdDispatch.Linear(shader, reduceBeginKernel, bodyCount);
                for (int c = classes - 1; c >= 0; c--)
                {
                    shader.SetInt(RoundId, c);
                    AvbdDispatch.Linear(shader, reduceRoundKernel, bodyCount);
                }
                AvbdDispatch.Linear(shader, reduceApplyKernel, bodyCount);
            }
        }

        void FinishColoring(int bodyCount)
        {
            AvbdDispatch.Linear(shader, countKernel, bodyCount);
            shader.Dispatch(planKernel, 1, 1, 1);
            shader.SetInt(BucketEndId, bodyCount);
            AvbdDispatch.Linear(shader, bucketKernel, (bodyCount + BucketSpan - 1) / BucketSpan);
        }

        void EnsureScratch(int capacity)
        {
            if (scratch != null && scratchCapacity >= capacity)
                return;
            scratch?.Release();
            scratchCapacity = Math.Max(1, capacity);
            scratch = new GraphicsBuffer(GraphicsBuffer.Target.Structured, scratchCapacity, sizeof(uint));
        }

        void RequestStatistics(bool fresh, int rounds, int cap)
        {
            if (statsRequests.Count >= MaxStatsRequests || deferred.pending)
                return;
            if (AvbdRecording.Current != null)
            {
                deferred = new DeferredStatistics { pending = true, fresh = fresh, rounds = rounds, cap = cap };
                return;
            }
            statsRequests.Enqueue(new StatsRequest
            {
                request = AsyncGPUReadback.Request(work, WorkWords * sizeof(uint), 0),
                fresh = fresh,
                rounds = rounds,
                cap = cap,
            });
        }

        struct DeferredStatistics
        {
            public bool pending;
            public bool fresh;
            public int rounds;
            public int cap;
        }

        DeferredStatistics deferred;

        public void IssueDeferredStatistics()
        {
            if (!deferred.pending || disposed)
                return;
            DeferredStatistics d = deferred;
            deferred = default;
            if (statsRequests.Count >= MaxStatsRequests)
                return;
            statsRequests.Enqueue(new StatsRequest
            {
                request = AsyncGPUReadback.Request(work, WorkWords * sizeof(uint), 0),
                fresh = d.fresh,
                rounds = d.rounds,
                cap = d.cap,
            });
        }

        public void PollStatistics(bool wait)
        {
            while (statsRequests.Count > 0)
            {
                StatsRequest next = statsRequests.Peek();
                if (wait)
                    next.request.WaitForCompletion();
                else
                {
                    next.request.Update();
                    if (!next.request.done)
                        return;
                }
                statsRequests.Dequeue();
                if (next.request.hasError)
                    continue;

                var words = next.request.GetData<uint>();
                var sample = new ColoringSample
                {
                    fresh = next.fresh,
                    rounds = next.rounds,
                    cap = next.cap,
                    released = words[StatReleased],
                    leftover = words[StatFinished],
                    forced = words[1],
                    colors = words[ColorCountWord],
                    lastRound = words[StatLastRound],
                };
                LastSample = sample;
                SamplesSeen++;
                tuner.Observe(sample);
            }
        }

        public ColorSchedule ReadSchedule(int colors)
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdGraphColoring));

            colors = Math.Max(0, Math.Min(colors, MaxColors));
            var words = new uint[WorkWords];
            work.GetData(words);
            var rawArgs = new uint[MaxColors * ArgsStride / sizeof(uint)];
            args.GetData(rawArgs);

            var schedule = new ColorSchedule
            {
                Starts = new int[colors + 1],
                Counts = new int[colors],
                GroupsX = new uint[colors],
                GroupsY = new uint[colors],
                GroupsZ = new uint[colors],
            };
            for (int c = 0; c < colors; c++)
            {
                schedule.Starts[c] = (int)words[StartsOffset + c];
                schedule.Counts[c] = (int)words[CountsOffset + c];
                schedule.GroupsX[c] = rawArgs[c * 3];
                schedule.GroupsY[c] = rawArgs[c * 3 + 1];
                schedule.GroupsZ[c] = rawArgs[c * 3 + 2];
            }
            schedule.Starts[colors] = colors > 0 ? schedule.Starts[colors - 1] + schedule.Counts[colors - 1] : 0;
            return schedule;
        }

        void BindAll(AvbdBodyBuffers bodies, GraphicsBuffer records, GraphicsBuffer list, GraphicsBuffer other, GraphicsBuffer colorBodies)
        {
            EnsureScratch(bodies.Capacity);
            foreach (int kernel in new[] { resetKernel, beginKernel, initKernel, keepKernel, markKernel, releaseKernel, roundKernel, roundPlanKernel, forceKernel, countKernel, planKernel, bucketKernel, reduceBeginKernel, reduceRoundKernel, reduceApplyKernel })
                Bind(kernel, bodies, records, list, other, colorBodies);
        }

        void Bind(int kernel, AvbdBodyBuffers bodies, GraphicsBuffer records, GraphicsBuffer list, GraphicsBuffer other, GraphicsBuffer colorBodies)
        {
            shader.SetBuffer(kernel, BodyColorId, bodies.Color);
            shader.SetBuffer(kernel, BodyFlagsId, bodies.Flags);
            shader.SetBuffer(kernel, BodyMassId, bodies.Mass);
            shader.SetBuffer(kernel, BodyRangeId, bodies.Range);
            shader.SetBuffer(kernel, RecordsId, records);
            shader.SetBuffer(kernel, ListId, list);
            shader.SetBuffer(kernel, OtherId, other);
            shader.SetBuffer(kernel, ColorBodiesId, colorBodies);
            shader.SetBuffer(kernel, WorkId, work);
            shader.SetBuffer(kernel, ArgsId, args);
            shader.SetBuffer(kernel, ScratchId, scratch);
            shader.SetBuffer(kernel, FinishArgsId, finishArgs);
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            while (statsRequests.Count > 0)
                statsRequests.Dequeue().request.WaitForCompletion();
            work?.Release();
            work = null;
            args?.Release();
            args = null;
            scratch?.Release();
            scratch = null;
            finishArgs?.Release();
            finishArgs = null;
        }
    }

    internal struct ColorSchedule
    {
        public int[] Starts;
        public int[] Counts;
        public uint[] GroupsX;
        public uint[] GroupsY;
        public uint[] GroupsZ;
    }
}
