using System;
using UnityEngine;

namespace McKrill.Avbd
{
    internal struct BroadphaseClassification
    {
        public float MaxSmallRadius;
        public int LargeCount;
        public bool TwoLevels;
        public float CoarseCell;
        public float FineCell;
        public int SmallBin;
        public int FineBin;
        public int LiveCount;
        public int SolvedCount;
        public bool HalfShell;
    }

    internal sealed class AvbdBroadphase : IDisposable
    {
        public const int MaxRadiusWord = 0;
        public const int LargeCountWord = 1;
        public const int DynamicPairsWord = 2;
        public const int StaticPairsWord = 3;
        public const int SmallBinWord = 4;
        public const int FineBinWord = 5;
        public const int TwoLevelsWord = 6;
        public const int CoarseCellWord = 7;
        public const int FineCellWord = 8;
        public const int LiveCountWord = 9;
        public const int SolvedCountWord = 10;
        public const int HalfShellWord = 11;
        public const int StatWords = 16;
        public const int BinsPerOctave = 16;
        public const int BinOctaves = 20;
        public const int RadiusBins = 2 * BinOctaves * BinsPerOctave;
        public const int HistAllWord = StatWords;
        public const int HistSolvedWord = StatWords + RadiusBins;
        public const int ControlWords = StatWords + 2 * RadiusBins;
        public const int LargeFactorBins = BinsPerOctave;
        public const int MaxLarge = 64;
        public const int ScanGroup = 1024;
        public const float CellMargin = 1.01f;

        public const float SeparationPad = 0.001f;

        public const uint StaticCellFlag = 0x80000000u;
        public const uint LargeCellFlag = 2u;
        public const uint CoarseCellFlag = 1u;
        public const uint SphereCellFlag = 4u;

        public const int CellRankShift = 3;
        public const uint CellRankMask = 0x0FFFFFFFu;

        public const uint PairSphereA = 1u;
        public const uint PairSphereB = 2u;

        public const int PairStride = 16;

        public const int GridRecordStride = 32;

        public const int SphereStride = 16;

        const int MinGridCells = ScanGroup;
        const int MaxGridCells = ScanGroup * ScanGroup;

        [Flags]
        enum Uses
        {
            Control = 1 << 0,
            GridStart = 1 << 1,
            GridRecords = 1 << 2,
            GridBlocks = 1 << 3,
            Sphere = 1 << 4,
            Cell = 1 << 5,
            Large = 1 << 6,
            Pairs = 1 << 7,
            Other = 1 << 8,
            Pose = 1 << 9,
            Mass = 1 << 10,
            Shape = 1 << 11,
            Flags = 1 << 12,
            Range = 1 << 13,
        }

        const Uses PairKernelUses = Uses.Control | Uses.GridStart | Uses.GridRecords | Uses.Sphere | Uses.Cell | Uses.Large | Uses.Pairs | Uses.Other | Uses.Pose | Uses.Shape | Uses.Flags | Uses.Range;

        readonly Cs shader;
        readonly int clearGridKernel, histogramKernel, classifyKernel, countKernel, scanBlockKernel, scanTopKernel, scanApplyKernel, scatterKernel, pairsKernel, pairsFixedKernel;

        readonly int[] kernels;
        readonly Uses[] kernelUses;

        readonly int bodyCapacity;
        readonly int gridCells;
        GraphicsBuffer control;
        GraphicsBuffer gridStart;
        GraphicsBuffer gridRecords;
        GraphicsBuffer gridBlocks;
        GraphicsBuffer bodySphere;
        GraphicsBuffer bodyCell;
        GraphicsBuffer largeList;
        GraphicsBuffer pairs;
        bool disposed;

        GraphicsBuffer emptyOther;
        uint dynamicPairs, staticPairs;

        static readonly int BodyPoseId = Shader.PropertyToID("_BodyPose");
        static readonly int BodyMassId = Shader.PropertyToID("_BodyMass");
        static readonly int BodyShapeId = Shader.PropertyToID("_BodyShape");
        static readonly int BodyFlagsId = Shader.PropertyToID("_BodyFlags");
        static readonly int BodyRangeId = Shader.PropertyToID("_BodyRange");
        static readonly int OtherId = Shader.PropertyToID("_ConstraintOther");
        static readonly int ControlId = Shader.PropertyToID("_BpControl");
        static readonly int GridStartId = Shader.PropertyToID("_GridStart");
        static readonly int GridRecordsId = Shader.PropertyToID("_GridRecords");
        static readonly int GridBlocksId = Shader.PropertyToID("_GridBlocks");
        static readonly int BodySphereId = Shader.PropertyToID("_BodySphere");
        static readonly int BodyCellId = Shader.PropertyToID("_BodyCell");
        static readonly int LargeListId = Shader.PropertyToID("_LargeList");
        static readonly int PairsId = Shader.PropertyToID("_Pairs");
        static readonly int TableMaskId = Shader.PropertyToID("_TableMask");
        static readonly int DynamicCapacityId = Shader.PropertyToID("_DynamicPairCapacity");
        static readonly int StaticCapacityId = Shader.PropertyToID("_StaticPairCapacity");

        public AvbdBroadphase(ComputeShader shader, int bodyCapacity, int dynamicPairCapacity, int staticPairCapacity)
        {
            this.shader = shader != null ? shader : throw new InvalidOperationException("The AvbdShaderSet has no broadphase shader.");
            if (bodyCapacity < 1) throw new ArgumentOutOfRangeException(nameof(bodyCapacity));
            if (bodyCapacity > CellRankMask) throw new ArgumentOutOfRangeException(nameof(bodyCapacity), "A slot must fit the 28 bits that the grid word (and the record of the sorted list) has for it.");
            if (dynamicPairCapacity < 1) throw new ArgumentOutOfRangeException(nameof(dynamicPairCapacity));
            if (staticPairCapacity < 1) throw new ArgumentOutOfRangeException(nameof(staticPairCapacity));
            if ((long)dynamicPairCapacity + staticPairCapacity > 100_000_000)
                throw new ArgumentOutOfRangeException(nameof(dynamicPairCapacity), "The pair buffer would be larger than 1.6 GB.");

            clearGridKernel = shader.FindKernel("BpClearGrid");
            histogramKernel = shader.FindKernel("BpHistogram");
            classifyKernel = shader.FindKernel("BpClassify");
            countKernel = shader.FindKernel("BpCount");
            scanBlockKernel = shader.FindKernel("BpScanBlock");
            scanTopKernel = shader.FindKernel("BpScanTop");
            scanApplyKernel = shader.FindKernel("BpScanApply");
            scatterKernel = shader.FindKernel("BpScatter");
            pairsKernel = shader.FindKernel("BpPairs");
            pairsFixedKernel = shader.FindKernel("BpPairsFixed");

            kernels = new[] { clearGridKernel, histogramKernel, classifyKernel, countKernel, scanBlockKernel, scanTopKernel, scanApplyKernel, scatterKernel, pairsKernel, pairsFixedKernel };
            kernelUses = new[]
            {
                Uses.Control | Uses.GridStart,
                Uses.Control | Uses.Mass | Uses.Shape | Uses.Flags,
                Uses.Control,
                Uses.Control | Uses.GridStart | Uses.Sphere | Uses.Cell | Uses.Large | Uses.Pose | Uses.Mass | Uses.Shape | Uses.Flags,
                Uses.GridStart | Uses.GridBlocks,
                Uses.GridStart | Uses.GridBlocks,
                Uses.GridStart | Uses.GridBlocks,
                Uses.GridStart | Uses.GridRecords | Uses.Sphere | Uses.Cell,
                PairKernelUses,
                PairKernelUses,
            };

            this.bodyCapacity = bodyCapacity;
            DynamicPairCapacity = dynamicPairCapacity;
            StaticPairCapacity = staticPairCapacity;

            int cells = MinGridCells;
            while (cells < bodyCapacity * 2L && cells < MaxGridCells)
                cells <<= 1;
            gridCells = cells;

            control = new GraphicsBuffer(GraphicsBuffer.Target.Structured, ControlWords, sizeof(uint));
            gridStart = new GraphicsBuffer(GraphicsBuffer.Target.Structured, gridCells + 1, sizeof(uint));
            gridRecords = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity * 2, 4 * sizeof(uint));
            gridBlocks = new GraphicsBuffer(GraphicsBuffer.Target.Structured, gridCells / ScanGroup, sizeof(uint));
            bodySphere = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, SphereStride);
            bodyCell = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, 4 * sizeof(uint));
            largeList = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, sizeof(uint));
            pairs = new GraphicsBuffer(GraphicsBuffer.Target.Structured, dynamicPairCapacity + staticPairCapacity, PairStride);
        }

        internal int GridCells { get; private set; }

        public int DynamicPairCapacity { get; }
        public int StaticPairCapacity { get; }

        internal GraphicsBuffer Pairs => pairs;

        internal GraphicsBuffer Spheres => bodySphere;

        internal GraphicsBuffer Control => control;

        public int DynamicPairCount => (int)Math.Min(dynamicPairs, int.MaxValue);

        public int StaticPairCount => (int)Math.Min(staticPairs, int.MaxValue);

        public bool Overflowed => dynamicPairs > DynamicPairCapacity || staticPairs > StaticPairCapacity;

        public void Run(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints)
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdBroadphase));
            if (bodies == null) throw new ArgumentNullException(nameof(bodies));
            if (bodies.Capacity != bodyCapacity)
                throw new ArgumentException("The body buffers have capacity " + bodies.Capacity + ", the broadphase was made for " + bodyCapacity + ".", nameof(bodies));

            bodies.ApplyEdits();
            int count = bodies.HighWaterMark;

            int cells = MinGridCells;
            while (cells < count * 2L && cells < gridCells)
                cells <<= 1;
            GridCells = cells;

            if (constraints == null && emptyOther == null)
                emptyOther = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, sizeof(uint));
            GraphicsBuffer other = constraints != null ? constraints.ListOther : emptyOther;

            shader.SetInt(TableMaskId, cells - 1);
            shader.SetInt(DynamicCapacityId, DynamicPairCapacity);
            shader.SetInt(StaticCapacityId, StaticPairCapacity);

            Bind(0, bodies, other);
            AvbdDispatch.Linear(shader, clearGridKernel, Math.Max(cells + 1, ControlWords));
            if (count <= 0)
                return;

            for (int i = 1; i < kernels.Length; i++)
                Bind(i, bodies, other);

            AvbdDispatch.Linear(shader, histogramKernel, count);
            shader.Dispatch(classifyKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, countKernel, count);
            shader.Dispatch(scanBlockKernel, cells / ScanGroup, 1, 1);
            shader.Dispatch(scanTopKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, scanApplyKernel, cells);
            AvbdDispatch.Linear(shader, scatterKernel, count);
            AvbdDispatch.Linear(shader, pairsKernel, count);
            AvbdDispatch.Linear(shader, pairsFixedKernel, count);
        }

        void Bind(int index, AvbdBodyBuffers bodies, GraphicsBuffer other)
        {
            int kernel = kernels[index];
            Uses uses = kernelUses[index];
            if ((uses & Uses.Control) != 0) shader.SetBuffer(kernel, ControlId, control);
            if ((uses & Uses.GridStart) != 0) shader.SetBuffer(kernel, GridStartId, gridStart);
            if ((uses & Uses.GridRecords) != 0) shader.SetBuffer(kernel, GridRecordsId, gridRecords);
            if ((uses & Uses.GridBlocks) != 0) shader.SetBuffer(kernel, GridBlocksId, gridBlocks);
            if ((uses & Uses.Sphere) != 0) shader.SetBuffer(kernel, BodySphereId, bodySphere);
            if ((uses & Uses.Cell) != 0) shader.SetBuffer(kernel, BodyCellId, bodyCell);
            if ((uses & Uses.Large) != 0) shader.SetBuffer(kernel, LargeListId, largeList);
            if ((uses & Uses.Pairs) != 0) shader.SetBuffer(kernel, PairsId, pairs);
            if ((uses & Uses.Other) != 0) shader.SetBuffer(kernel, OtherId, other);
            if ((uses & Uses.Pose) != 0) shader.SetBuffer(kernel, BodyPoseId, bodies.Pose);
            if ((uses & Uses.Mass) != 0) shader.SetBuffer(kernel, BodyMassId, bodies.Mass);
            if ((uses & Uses.Shape) != 0) shader.SetBuffer(kernel, BodyShapeId, bodies.Shape);
            if ((uses & Uses.Flags) != 0) shader.SetBuffer(kernel, BodyFlagsId, bodies.Flags);
            if ((uses & Uses.Range) != 0) shader.SetBuffer(kernel, BodyRangeId, bodies.Range);
        }

        public void ReadCounts()
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdBroadphase));
            uint[] words = ReadStatistics();
            dynamicPairs = words[DynamicPairsWord];
            staticPairs = words[StaticPairsWord];
        }

        public float ReadMaxRadius() => ReadClassification().MaxSmallRadius;

        public BroadphaseClassification ReadClassification()
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdBroadphase));
            uint[] words = ReadStatistics();
            return new BroadphaseClassification
            {
                MaxSmallRadius = AsFloat(words[MaxRadiusWord]),
                LargeCount = (int)words[LargeCountWord],
                TwoLevels = words[TwoLevelsWord] != 0u,
                CoarseCell = AsFloat(words[CoarseCellWord]),
                FineCell = AsFloat(words[FineCellWord]),
                SmallBin = (int)words[SmallBinWord],
                FineBin = (int)words[FineBinWord],
                LiveCount = (int)words[LiveCountWord],
                SolvedCount = (int)words[SolvedCountWord],
                HalfShell = words[HalfShellWord] != 0u,
            };
        }

        uint[] ReadStatistics()
        {
            var words = new uint[StatWords];
            control.GetData(words, 0, 0, StatWords);
            return words;
        }

        static float AsFloat(uint bits) => BitConverter.ToSingle(BitConverter.GetBytes(bits), 0);

        public PairRecord[] ReadPairs()
        {
            ReadCounts();
            int dynamicStored = (int)Math.Min(dynamicPairs, (uint)DynamicPairCapacity);
            int staticStored = (int)Math.Min(staticPairs, (uint)StaticPairCapacity);

            var result = new PairRecord[dynamicStored + staticStored];
            if (dynamicStored > 0)
            {
                var part = new PairRecord[dynamicStored];
                pairs.GetData(part, 0, 0, dynamicStored);
                Array.Copy(part, 0, result, 0, dynamicStored);
            }
            if (staticStored > 0)
            {
                var part = new PairRecord[staticStored];
                pairs.GetData(part, 0, DynamicPairCapacity, staticStored);
                Array.Copy(part, 0, result, dynamicStored, staticStored);
            }
            return result;
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            Release(ref control);
            Release(ref gridStart);
            Release(ref gridRecords);
            Release(ref gridBlocks);
            Release(ref bodySphere);
            Release(ref bodyCell);
            Release(ref largeList);
            Release(ref pairs);
            Release(ref emptyOther);
        }

        static void Release(ref GraphicsBuffer buffer)
        {
            buffer?.Dispose();
            buffer = null;
        }
    }
}
