using System;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>What the last <see cref="AvbdBroadphase.Run"/> decided about the grid (see <see cref="AvbdBroadphase.ReadClassification"/>).</summary>
    internal struct BroadphaseClassification
    {
        /// <summary>Upper bound of the largest radius among the small bodies (the bodies of the grid); a bin edge, at most 4.4% above the radius.</summary>
        public float MaxSmallRadius;
        /// <summary>Bodies above every small body, tested against all (the large list).</summary>
        public int LargeCount;
        public bool TwoLevels;
        public float CoarseCell;
        public float FineCell;
        public int SmallBin;
        public int FineBin;
        /// <summary>Live bodies with a finite radius, and the solved ones among them.</summary>
        public int LiveCount;
        public int SolvedCount;
        /// <summary>True if the pair kernels searched the half shell of cells (fixed bodies look too); false if the solved bodies searched all 27 cells.</summary>
        public bool HalfShell;
    }

    /// <summary>
    /// Stage B: finds the pairs of bodies whose bounding spheres overlap (<c>AvbdBroadphase.compute</c>), the candidates of the
    /// narrowphase. See the shader header for what a pair is and which pairs are left out.
    ///
    /// The grid is three-avbd's: a counting-sort grid (count per cell, scan, scatter) with a fine and a coarse level when a few bodies are much
    /// larger than the ones that move, and a list of large bodies (ground slabs) that are tested against everybody. Which bodies are large and
    /// how big the cells are is decided on the GPU from histograms of the radii, so nothing is read back.
    ///
    /// The pair list has two bins in one buffer: dynamic-dynamic pairs first, then dynamic-static pairs. Each bin has a capacity; pairs
    /// beyond it are counted but not stored, see <see cref="DynamicPairCount"/> and <see cref="Overflowed"/>.
    ///
    /// Everything stays on the GPU. The host only reads the pair counts back when asked (<see cref="ReadCounts"/>); the narrowphase reads them
    /// from the control buffer by itself and is dispatched indirectly.
    /// Pairs are recomputed from scratch on every <see cref="Run"/>; there is no temporal coherence, and the order of the pairs inside a
    /// bin is not deterministic.
    /// </summary>
    internal sealed class AvbdBroadphase : IDisposable
    {
        // Mirror AVBD_BP_*.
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

        /// <summary>Mirrors AVBD_BP_SEPARATION_PAD: meters of gap (world bounding boxes, face axes) above which a candidate pair is dropped.</summary>
        public const float SeparationPad = 0.001f;

        /// <summary>Mirrors AVBD_BP_STATIC_FLAG, AVBD_BP_LARGE_FLAG, AVBD_BP_COARSE_FLAG and AVBD_BP_SPHERE_FLAG: the bits of the grid word of a body (<c>_BodyCell.w</c>).</summary>
        public const uint StaticCellFlag = 0x80000000u;
        public const uint LargeCellFlag = 2u;
        public const uint CoarseCellFlag = 1u;
        public const uint SphereCellFlag = 4u;

        /// <summary>Mirrors AVBD_BP_HEIGHTFIELD_FLAG: the heightfield body (always a large body, so its grid word has no rank in these bits).</summary>
        public const uint HeightfieldCellFlag = 8u;

        /// <summary>Mirrors AVBD_BP_RANK_SHIFT and AVBD_BP_RANK_MASK: the rank of a grid body in its cell is in bits 3 to 30 of its grid word.</summary>
        public const int CellRankShift = 3;
        public const uint CellRankMask = 0x0FFFFFFFu;

        /// <summary>Mirrors AVBD_PAIR_SPHERE_A and AVBD_PAIR_SPHERE_B: the bits of <c>PairRecord.pair.w</c>, set when body A (B) of the pair is a sphere.</summary>
        public const uint PairSphereA = 1u;
        public const uint PairSphereB = 2u;

        /// <summary>Mirrors AVBD_PAIR_HEIGHTFIELD_A and AVBD_PAIR_HEIGHTFIELD_B: set when body A (B) of the pair is the heightfield.</summary>
        public const uint PairHeightfieldA = 4u;
        public const uint PairHeightfieldB = 8u;

        /// <summary>Bytes of one <see cref="PairRecord"/>.</summary>
        public const int PairStride = 16;

        /// <summary>Bytes of the two records that <c>_GridRecords</c> holds per body of the grid, in the order of the cell lists: cell, flags and slot, then the bounding sphere.</summary>
        public const int GridRecordStride = 32;

        /// <summary>Bytes of one entry of the bounding sphere array (<c>_BodySphere</c>): the position and the radius, a float4.</summary>
        public const int SphereStride = 16;

        // The table is scanned in blocks of ScanGroup cells, and the sums of the blocks by one group: at most ScanGroup blocks.
        const int MinGridCells = ScanGroup;
        const int MaxGridCells = ScanGroup * ScanGroup;

        // The buffers a kernel reads or writes, so that a run binds those and not all of them to every kernel (about a third of the SetBuffer calls of a run; with a recorded
        // step each of them is a command). The sets are what each kernel of AvbdBroadphase.compute declares and uses; a kernel that reads a buffer that is not in its set makes
        // Unity log that the property has not been set, so keep them in step with the shader.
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
            Heightfield = 1 << 14,
        }

        const Uses PairKernelUses = Uses.Control | Uses.GridStart | Uses.GridRecords | Uses.Sphere | Uses.Cell | Uses.Large | Uses.Pairs | Uses.Other | Uses.Pose | Uses.Shape | Uses.Flags | Uses.Range | Uses.Heightfield;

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

        GraphicsBuffer emptyOther; // bound in place of the constraint lists when there are none; never read
        uint dynamicPairs, staticPairs;

        static readonly int BodyPoseId = Shader.PropertyToID("_BodyPose");
        static readonly int BodyMassId = Shader.PropertyToID("_BodyMass");
        static readonly int BodyShapeId = Shader.PropertyToID("_BodyShape");
        static readonly int BodyFlagsId = Shader.PropertyToID("_BodyFlags");
        static readonly int BodyRangeId = Shader.PropertyToID("_BodyRange");
        static readonly int HeightfieldId = Shader.PropertyToID("_Heightfield");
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

        /// <param name="bodyCapacity">Slot capacity of the body buffers this broadphase serves.</param>
        /// <param name="dynamicPairCapacity">Pairs the dynamic-dynamic bin holds.</param>
        /// <param name="staticPairCapacity">Pairs the dynamic-static bin holds.</param>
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

            // The kernels in the order the host runs them, with what each binds. The array is made once, not in every run.
            kernels = new[] { clearGridKernel, histogramKernel, classifyKernel, countKernel, scanBlockKernel, scanTopKernel, scanApplyKernel, scatterKernel, pairsKernel, pairsFixedKernel };
            kernelUses = new[]
            {
                Uses.Control | Uses.GridStart,                                                                                                                       // BpClearGrid
                Uses.Control | Uses.Mass | Uses.Shape | Uses.Flags,                                                                                                  // BpHistogram
                Uses.Control,                                                                                                                                        // BpClassify
                Uses.Control | Uses.GridStart | Uses.Sphere | Uses.Cell | Uses.Large | Uses.Pose | Uses.Mass | Uses.Shape | Uses.Flags,                            // BpCount
                Uses.GridStart | Uses.GridBlocks,                                                                                                                    // BpScanBlock
                Uses.GridStart | Uses.GridBlocks,                                                                                                                    // BpScanTop
                Uses.GridStart | Uses.GridBlocks,                                                                                                                    // BpScanApply
                Uses.GridStart | Uses.GridRecords | Uses.Sphere | Uses.Cell,                                                                                        // BpScatter
                PairKernelUses,                                                                                                                                      // BpPairs
                PairKernelUses,                                                                                                                                      // BpPairsFixed
            };

            this.bodyCapacity = bodyCapacity;
            DynamicPairCapacity = dynamicPairCapacity;
            StaticPairCapacity = staticPairCapacity;

            // The largest table a run can use: a power of two, at least twice the number of body slots, so that a cell holds few bodies on average
            // (more bodies than half the largest table share cells, which costs time and not correctness: a probe drops the bodies of other cells).
            // A run uses a table that fits the slots in use, see GridCells.
            int cells = MinGridCells;
            while (cells < bodyCapacity * 2L && cells < MaxGridCells)
                cells <<= 1;
            gridCells = cells;

            control = new GraphicsBuffer(GraphicsBuffer.Target.Structured, ControlWords, sizeof(uint));
            gridStart = new GraphicsBuffer(GraphicsBuffer.Target.Structured, gridCells + 1, sizeof(uint));
            gridRecords = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity * 2, 4 * sizeof(uint)); // two float4-sized records per body of the grid, see GridRecordStride
            gridBlocks = new GraphicsBuffer(GraphicsBuffer.Target.Structured, gridCells / ScanGroup, sizeof(uint));
            bodySphere = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, SphereStride);
            bodyCell = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, 4 * sizeof(uint));
            largeList = new GraphicsBuffer(GraphicsBuffer.Target.Structured, bodyCapacity, sizeof(uint));
            pairs = new GraphicsBuffer(GraphicsBuffer.Target.Structured, dynamicPairCapacity + staticPairCapacity, PairStride);
        }

        /// <summary>
        /// The number of cells of the hashed table that the last <see cref="Run"/> used: the smallest power of two, at least <c>MinGridCells</c>, that is at least twice the number of
        /// body slots in use (the high-water mark), and at most the table the capacity allows. The table is cleared and scanned in every run, so a scene that uses a fraction of the
        /// capacity pays for that fraction, not for the capacity.
        /// </summary>
        internal int GridCells { get; private set; }

        public int DynamicPairCapacity { get; }
        public int StaticPairCapacity { get; }

        /// <summary>The pair list: the dynamic-dynamic bin at [0, DynamicPairCapacity), then the dynamic-static bin.</summary>
        internal GraphicsBuffer Pairs => pairs;

        /// <summary>The bounding spheres written by the last <see cref="Run"/>: per slot a float4 (position xyz, radius w); valid for the bodies that are in the grid or the large list.</summary>
        internal GraphicsBuffer Spheres => bodySphere;

        /// <summary>The control words (AVBD_BP_*), for kernels that read the pair counts on the GPU.</summary>
        internal GraphicsBuffer Control => control;

        /// <summary>Pairs found in the dynamic-dynamic bin by the last <see cref="Run"/>, stored or not. Valid after <see cref="ReadCounts"/>.</summary>
        public int DynamicPairCount => (int)Math.Min(dynamicPairs, int.MaxValue);

        /// <summary>Pairs found in the dynamic-static bin by the last <see cref="Run"/>, stored or not. Valid after <see cref="ReadCounts"/>.</summary>
        public int StaticPairCount => (int)Math.Min(staticPairs, int.MaxValue);

        /// <summary>True if the last <see cref="Run"/> found more pairs than a bin holds; the pairs beyond the capacity were dropped. Valid after <see cref="ReadCounts"/>.</summary>
        public bool Overflowed => dynamicPairs > DynamicPairCapacity || staticPairs > StaticPairCapacity;

        /// <summary>
        /// Runs the broadphase over the slots [0, bodies.HighWaterMark). Pending body edits are applied first. The constraints are the
        /// ones whose pairs are excluded; their lists must be built (<see cref="AvbdConstraintBuffers.Rebuild"/>). Pass null for none.
        /// </summary>
        public void Run(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints)
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdBroadphase));
            if (bodies == null) throw new ArgumentNullException(nameof(bodies));
            if (bodies.Capacity != bodyCapacity)
                throw new ArgumentException("The body buffers have capacity " + bodies.Capacity + ", the broadphase was made for " + bodyCapacity + ".", nameof(bodies));

            bodies.ApplyEdits();
            int count = bodies.HighWaterMark;

            // The table follows the slots in use (the host knows the high-water mark without a readback); every kernel takes its size from _TableMask.
            int cells = MinGridCells;
            while (cells < count * 2L && cells < gridCells)
                cells <<= 1;
            GridCells = cells;

            // Without constraint buffers nothing is excluded. The body ranges are then all empty, so this is never read.
            if (constraints == null && emptyOther == null)
                emptyOther = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, sizeof(uint));
            GraphicsBuffer other = constraints != null ? constraints.ListOther : emptyOther;

            shader.SetInt(TableMaskId, cells - 1);
            shader.SetInt(DynamicCapacityId, DynamicPairCapacity);
            shader.SetInt(StaticCapacityId, StaticPairCapacity);

            // One kernel zeroes the control words and the cell counts. It runs for no bodies too, so that the pair counters read zero.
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

        // Binds the buffers that kernel number `index` (in the order of `kernels`) uses.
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
            if ((uses & Uses.Heightfield) != 0) shader.SetBuffer(kernel, HeightfieldId, bodies.Heightfield);
        }

        /// <summary>Reads the pair counts of the last <see cref="Run"/> back from the GPU (this waits for the GPU).</summary>
        public void ReadCounts()
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdBroadphase));
            uint[] words = ReadStatistics();
            dynamicPairs = words[DynamicPairsWord];
            staticPairs = words[StaticPairsWord];
        }

        /// <summary>
        /// Upper bound of the largest radius among the small bodies at the last <see cref="Run"/> (read back from the GPU): the radius that sizes the coarse cells.
        /// It is the upper edge of a radius bin, so between the radius and 1.05 times it.
        /// </summary>
        public float ReadMaxRadius() => ReadClassification().MaxSmallRadius;

        /// <summary>What the last <see cref="Run"/> decided about the grid (read back from the GPU).</summary>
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

        /// <summary>Reads the stored pairs of both bins back from the GPU: the dynamic-dynamic ones, then the dynamic-static ones. Calls <see cref="ReadCounts"/>.</summary>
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
