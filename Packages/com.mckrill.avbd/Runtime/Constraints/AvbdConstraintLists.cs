using System;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>What the last list build counted (see <see cref="AvbdConstraintLists.ReadControl"/>).</summary>
    internal readonly struct ConstraintListControl
    {
        /// <summary>Entries in the list.</summary>
        public readonly int Total;

        /// <summary>Joints and springs left out because they are fractured.</summary>
        public readonly int Broken;

        /// <summary>Records or manifolds left out because they name a body slot that is not in use, or report too many contacts. 0 in a healthy scene.</summary>
        public readonly int Invalid;

        /// <summary>Entries of the lists that are joints and springs, which is the number of directed geometry records written.</summary>
        public readonly int JointEntries;

        public ConstraintListControl(int total, int broken, int invalid, int jointEntries = 0)
        {
            Total = total;
            Broken = broken;
            Invalid = invalid;
            JointEntries = jointEntries;
        }
    }

    /// <summary>
    /// Stage G: builds the constraint list of every solved body on the GPU (<c>AvbdLists.compute</c>), with no readback: it counts the
    /// constraints of each body, scans the counts into offsets (written to the body Range array), fills the lists and sorts each one.
    /// The contact kernels visit only the manifold slots below the pool's high-water mark (an indirect dispatch with the narrow phase's arguments).
    /// A manifold is one entry (the slot with the <c>AVBD_LIST_CONTACT_FLAG</c> bit), whatever its number of contact points.
    /// The order matches <see cref="ConstraintTopology"/>, the CPU oracle: contacts first by pair, then joints and springs newest first.
    /// A fractured joint or spring is left out.
    /// </summary>
    internal sealed class AvbdConstraintLists : IDisposable
    {
        // Mirror AVBD_LIST_*.
        public const int ControlTotal = 0;
        public const int ControlBroken = 1;
        public const int ControlInvalid = 2;
        public const int ControlJointEntries = 3;
        public const int ControlWords = 4;
        public const int ScanGroup = 1024;

        /// <summary>Mirrors AVBD_LIST_CONTACT_FLAG: a list entry with this bit is a manifold slot, not a constraint id.</summary>
        public const uint ContactFlag = 0x80000000u;

        /// <summary>Mirrors AVBD_LIST_SORT_LANES: threads that sort the list of one body (and write its directed records).</summary>
        public const int SortLanes = 8;

        /// <summary>Mirrors AVBD_LIST_WORK_JOINT_SUMS: the sums of the scan blocks of the joint and spring entries start at this multiple of the body capacity in the work buffer.</summary>
        public const int WorkJointSums = 4;

        readonly ComputeShader shader;
        readonly int clearKernel, countRecordsKernel, countContactsKernel, scanBlockKernel, scanTopKernel, scanApplyKernel, fillRecordsKernel, fillContactsKernel, sortKernel, geometryKernel;
        readonly int[] allKernels;
        readonly int bodyCapacity;
        GraphicsBuffer work;
        GraphicsBuffer control;
        GraphicsBuffer keys;   // one per list entry, unsorted: the sort key
        GraphicsBuffer items;  // one per list entry, unsorted: the constraint id and the body on the other side
        GraphicsBuffer other;  // one per list entry, sorted: the body on the other side of the constraint
        GraphicsBuffer geometry; // the directed records (JointGeometryRecord): one per joint or spring entry of the lists, contiguous per body, in list order
        GraphicsBuffer dir;      // one uint2 per joint or spring: the place of its directed record for body A (x) and for body B (y), AVBD_INVALID for a side without one
        int builtBodyCount;      // bodies of the last Run, which RefreshGeometry runs over again
        bool disposed;

        static readonly int BodyFlagsId = Shader.PropertyToID("_BodyFlags");
        static readonly int BodyMassId = Shader.PropertyToID("_BodyMass");
        static readonly int BodyRangeId = Shader.PropertyToID("_BodyRange");
        static readonly int RecordsId = Shader.PropertyToID("_Constraints");
        static readonly int ListId = Shader.PropertyToID("_ConstraintList");
        static readonly int KeysId = Shader.PropertyToID("_ListKey");
        static readonly int ItemsId = Shader.PropertyToID("_ListItem");
        static readonly int NpControlId = Shader.PropertyToID("_NpControl");
        static readonly int SlotCapacityId = Shader.PropertyToID("_SlotCapacity");
        static readonly int OtherId = Shader.PropertyToID("_ConstraintOther");
        static readonly int GeometryId = Shader.PropertyToID("_JointGeometry");
        static readonly int DirId = Shader.PropertyToID("_JointDir");
        static readonly int WorkId = Shader.PropertyToID("_ListWork");
        static readonly int ControlId = Shader.PropertyToID("_ListControl");
        static readonly int ContactPairsId = Shader.PropertyToID("_ContactPairs");
        static readonly int BodyCountId = Shader.PropertyToID("_BodyCount");
        static readonly int WorkStrideId = Shader.PropertyToID("_WorkStride");

        /// <summary>Number of builds so far. Anything cached from <see cref="ReadControl"/> is out of date when this changes.</summary>
        public int Version { get; private set; }

        /// <summary>For each list entry, the body on the other side of the constraint (AVBD_INVALID for a world pin); the same layout as the list.</summary>
        public GraphicsBuffer Other => other;

        /// <summary>
        /// The directed geometry records (<see cref="JointGeometryRecord"/>) of the joints and springs, as seen from each of their solved bodies: the records of a body are contiguous
        /// and in the order of its list, from <c>BodyRangeRecord.range.w</c>. What the primal sweep streams; see <c>AvbdConstraintRecords.hlsl</c>.
        /// </summary>
        public GraphicsBuffer Geometry => geometry;

        /// <summary>For each joint or spring, the index in <see cref="Geometry"/> of its record for body A (x) and body B (y), or AVBD_INVALID for a side without one.</summary>
        public GraphicsBuffer Dir => dir;

        /// <param name="listCapacity">Entries of the list buffer that <see cref="Run"/> will fill.</param>
        /// <param name="recordCapacity">Joints and springs the constraint buffers can hold: <see cref="Geometry"/> holds two directed records for each.</param>
        public AvbdConstraintLists(ComputeShader shader, int bodyCapacity, int listCapacity, int recordCapacity = 1)
        {
            this.shader = shader != null ? shader : throw new InvalidOperationException("The AvbdShaderSet has no lists shader.");
            if (bodyCapacity > ScanGroup * ScanGroup)
                throw new ArgumentOutOfRangeException(nameof(bodyCapacity), "The list scan handles at most " + ScanGroup * ScanGroup + " bodies.");
            this.bodyCapacity = bodyCapacity;
            clearKernel = shader.FindKernel("ListClear");
            countRecordsKernel = shader.FindKernel("ListCountRecords");
            countContactsKernel = shader.FindKernel("ListCountContacts");
            scanBlockKernel = shader.FindKernel("ListScanBlock");
            scanTopKernel = shader.FindKernel("ListScanTop");
            scanApplyKernel = shader.FindKernel("ListScanApply");
            fillRecordsKernel = shader.FindKernel("ListFillRecords");
            fillContactsKernel = shader.FindKernel("ListFillContacts");
            sortKernel = shader.FindKernel("ListSort");
            geometryKernel = shader.FindKernel("ListGeometry");
            allKernels = new[]
            {
                clearKernel, countRecordsKernel, countContactsKernel, scanBlockKernel, scanTopKernel, scanApplyKernel,
                fillRecordsKernel, fillContactsKernel, sortKernel, geometryKernel,
            };

            // Counts, cursors, contacts per body and the sums of the scan blocks, and further on the sums of the blocks of the joint entries (see AvbdLists.compute).
            int blocks = (bodyCapacity + ScanGroup - 1) / ScanGroup;
            work = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, bodyCapacity * WorkJointSums + blocks), sizeof(uint));
            control = new GraphicsBuffer(GraphicsBuffer.Target.Structured, ControlWords, sizeof(uint));
            keys = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, listCapacity), 2 * sizeof(uint));
            items = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, listCapacity), 2 * sizeof(uint));
            other = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, listCapacity), sizeof(uint));
            geometry = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, 2 * recordCapacity), ConstraintRecordStrides.JointGeometry);
            dir = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, recordCapacity), 2 * sizeof(uint));
            var noDir = new uint[Math.Max(1, recordCapacity) * 2];
            Array.Fill(noDir, AvbdConst.Invalid);
            dir.SetData(noDir);
            work.SetData(new uint[work.count]);
            control.SetData(new uint[ControlWords]);
        }

        /// <summary>
        /// Builds the lists of the solved bodies among slots [0, bodyCount) and writes their offsets and counts into the body Range array.
        /// </summary>
        /// <param name="records">Joint and spring records, [0, recordCount).</param>
        /// <param name="list">Receives the entries: constraint ids, and manifold slots with <see cref="ContactFlag"/>. It must hold as many entries as the listCapacity of the constructor.</param>
        /// <param name="contactPairs">The pair records of the manifold slots (the bodies, AVBD_INVALID = free, and the contact count), or null without contacts.</param>
        /// <param name="slotCount">Number of manifold slots.</param>
        /// <param name="poolControl">The pool's control words (the high-water mark), or null without contacts.</param>
        /// <param name="poolArgs">The narrow phase's indirect arguments; its retire entry is one thread per slot below the high-water mark.</param>
        public void Run(AvbdBodyBuffers bodies, int bodyCount, GraphicsBuffer records, int recordCount, GraphicsBuffer list,
            GraphicsBuffer contactPairs, int slotCount, GraphicsBuffer poolControl, GraphicsBuffer poolArgs)
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdConstraintLists));
            if (bodyCount > bodyCapacity) throw new ArgumentOutOfRangeException(nameof(bodyCount));
            Version++;
            builtBodyCount = bodyCount;
            if (bodyCount <= 0)
                return;

            bool contacts = slotCount > 0 && contactPairs != null && poolControl != null && poolArgs != null;
            foreach (int kernel in allKernels)
            {
                shader.SetBuffer(kernel, BodyFlagsId, bodies.Flags);
                shader.SetBuffer(kernel, BodyMassId, bodies.Mass);
                shader.SetBuffer(kernel, BodyRangeId, bodies.Range);
                shader.SetBuffer(kernel, RecordsId, records);
                shader.SetBuffer(kernel, ListId, list);
                shader.SetBuffer(kernel, KeysId, keys);
                shader.SetBuffer(kernel, ItemsId, items);
                shader.SetBuffer(kernel, OtherId, other);
                shader.SetBuffer(kernel, GeometryId, geometry);
                shader.SetBuffer(kernel, DirId, dir);
                shader.SetBuffer(kernel, WorkId, work);
                shader.SetBuffer(kernel, ControlId, control);
                if (contacts)
                {
                    shader.SetBuffer(kernel, ContactPairsId, contactPairs);
                    shader.SetBuffer(kernel, NpControlId, poolControl);
                }
            }
            shader.SetInt(BodyCountId, bodyCount);
            shader.SetInt(WorkStrideId, bodyCapacity);
            shader.SetInt(SlotCapacityId, contacts ? slotCount : 0);

            uint retireArgs = (uint)(ContactLayout.PoolArgsRetire * AvbdIndirect.ArgsStride);

            AvbdDispatch.Linear(shader, clearKernel, bodyCount);
            AvbdDispatch.Linear(shader, countRecordsKernel, recordCount);
            if (contacts)
                shader.DispatchIndirect(countContactsKernel, poolArgs, retireArgs);

            // Scan of the counts: inside blocks of ScanGroup bodies, then over the blocks, then the offsets.
            shader.Dispatch(scanBlockKernel, (bodyCount + ScanGroup - 1) / ScanGroup, 1, 1);
            shader.Dispatch(scanTopKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, scanApplyKernel, bodyCount);

            AvbdDispatch.Linear(shader, fillRecordsKernel, recordCount);
            if (contacts)
                shader.DispatchIndirect(fillContactsKernel, poolArgs, retireArgs);
            AvbdDispatch.Linear(shader, sortKernel, bodyCount * SortLanes);
            AvbdDispatch.Linear(shader, geometryKernel, bodyCount * SortLanes);
        }

        /// <summary>
        /// Writes the directed records again from the master records (and the lists, which stay as they are): after something other than the solver wrote the master
        /// records (<see cref="AvbdConstraintBuffers.WriteRecords(ConstraintRecord[], int, int)"/>). Does nothing before the first <see cref="Run"/>.
        /// </summary>
        public void RefreshGeometry(AvbdBodyBuffers bodies, GraphicsBuffer records, GraphicsBuffer list)
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdConstraintLists));
            if (builtBodyCount <= 0)
                return;
            shader.SetBuffer(geometryKernel, RecordsId, records);
            shader.SetBuffer(geometryKernel, ListId, list);
            shader.SetBuffer(geometryKernel, GeometryId, geometry);
            shader.SetBuffer(geometryKernel, DirId, dir);
            shader.SetBuffer(geometryKernel, BodyRangeId, bodies.Range);
            shader.SetInt(BodyCountId, builtBodyCount);
            AvbdDispatch.Linear(shader, geometryKernel, builtBodyCount * SortLanes);
        }

        /// <summary>Reads the counters of the last build back (this waits for the GPU).</summary>
        public ConstraintListControl ReadControl()
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdConstraintLists));
            var words = new uint[ControlWords];
            control.GetData(words);
            return new ConstraintListControl((int)words[ControlTotal], (int)words[ControlBroken], (int)words[ControlInvalid], (int)words[ControlJointEntries]);
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            work?.Release();
            work = null;
            control?.Release();
            control = null;
            keys?.Release();
            keys = null;
            items?.Release();
            items = null;
            other?.Release();
            other = null;
            geometry?.Release();
            geometry = null;
            dir?.Release();
            dir = null;
        }
    }
}
