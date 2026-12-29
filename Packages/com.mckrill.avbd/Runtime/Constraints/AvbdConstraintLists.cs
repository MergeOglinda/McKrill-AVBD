using System;
using UnityEngine;

namespace McKrill.Avbd
{
    internal readonly struct ConstraintListControl
    {
        public readonly int Total;

        public readonly int Broken;

        public ConstraintListControl(int total, int broken)
        {
            Total = total;
            Broken = broken;
        }
    }

    internal sealed class AvbdConstraintLists : IDisposable
    {
        public const int ControlTotal = 0;
        public const int ControlBroken = 1;
        public const int ControlWords = 4;
        public const int ScanGroup = 1024;

        public const uint ContactFlag = 0x80000000u;

        public const int SortLanes = 8;

        readonly Cs shader;
        readonly int clearKernel, countRecordsKernel, countContactsKernel, scanBlockKernel, scanTopKernel, scanApplyKernel, fillRecordsKernel, fillContactsKernel, sortKernel;
        readonly int[] allKernels;
        readonly int bodyCapacity;
        GraphicsBuffer work;
        GraphicsBuffer control;
        GraphicsBuffer keys;
        GraphicsBuffer items;
        GraphicsBuffer other;
        bool disposed;

        static readonly int BodyFlagsId = Shader.PropertyToID("_BodyFlags");
        static readonly int BodyMassId = Shader.PropertyToID("_BodyMass");
        static readonly int BodyRangeId = Shader.PropertyToID("_BodyRange");
        static readonly int RecordsId = Shader.PropertyToID("_Constraints");
        static readonly int ListId = Shader.PropertyToID("_ConstraintList");
        static readonly int KeysId = Shader.PropertyToID("_ListKey");
        static readonly int ItemsId = Shader.PropertyToID("_ListItem");
        static readonly int NpControlId = Shader.PropertyToID("_NpControl");
        static readonly int OtherId = Shader.PropertyToID("_ConstraintOther");
        static readonly int WorkId = Shader.PropertyToID("_ListWork");
        static readonly int ControlId = Shader.PropertyToID("_ListControl");
        static readonly int ContactPairsId = Shader.PropertyToID("_ContactPairs");
        static readonly int BodyCountId = Shader.PropertyToID("_BodyCount");
        static readonly int WorkStrideId = Shader.PropertyToID("_WorkStride");
        static readonly int GroundSlotStartId = Shader.PropertyToID("_GroundSlotStart");

        public int Version { get; private set; }

        public GraphicsBuffer Other => other;

        public AvbdConstraintLists(ComputeShader shader, int bodyCapacity, int listCapacity)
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
            allKernels = new[]
            {
                clearKernel, countRecordsKernel, countContactsKernel, scanBlockKernel, scanTopKernel, scanApplyKernel,
                fillRecordsKernel, fillContactsKernel, sortKernel,
            };

            int blocks = (bodyCapacity + ScanGroup - 1) / ScanGroup;
            work = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, bodyCapacity * 3 + blocks), sizeof(uint));
            control = new GraphicsBuffer(GraphicsBuffer.Target.Structured, ControlWords, sizeof(uint));
            keys = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, listCapacity), 2 * sizeof(uint));
            items = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, listCapacity), 2 * sizeof(uint));
            other = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, listCapacity), sizeof(uint));
            work.SetData(new uint[work.count]);
            control.SetData(new uint[ControlWords]);
        }

        public void Run(AvbdBodyBuffers bodies, int bodyCount, GraphicsBuffer records, int recordCount, GraphicsBuffer list,
            GraphicsBuffer contactPairs, int slotCount, int groundSlotStart, GraphicsBuffer poolControl, GraphicsBuffer poolArgs)
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdConstraintLists));
            if (bodyCount > bodyCapacity) throw new ArgumentOutOfRangeException(nameof(bodyCount));
            Version++;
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
            shader.SetInt(GroundSlotStartId, groundSlotStart);

            uint retireArgs = (uint)(ContactLayout.PoolArgsRetire * AvbdIndirect.ArgsStride);

            AvbdDispatch.Linear(shader, clearKernel, bodyCount);
            AvbdDispatch.Linear(shader, countRecordsKernel, recordCount);
            if (contacts)
                shader.DispatchIndirect(countContactsKernel, poolArgs, retireArgs);

            shader.Dispatch(scanBlockKernel, (bodyCount + ScanGroup - 1) / ScanGroup, 1, 1);
            shader.Dispatch(scanTopKernel, 1, 1, 1);
            AvbdDispatch.Linear(shader, scanApplyKernel, bodyCount);

            AvbdDispatch.Linear(shader, fillRecordsKernel, recordCount);
            if (contacts)
                shader.DispatchIndirect(fillContactsKernel, poolArgs, retireArgs);
            AvbdDispatch.Linear(shader, sortKernel, bodyCount * SortLanes);
        }

        public ConstraintListControl ReadControl()
        {
            if (disposed) throw new ObjectDisposedException(nameof(AvbdConstraintLists));
            var words = new uint[ControlWords];
            control.GetData(words);
            return new ConstraintListControl((int)words[ControlTotal], (int)words[ControlBroken]);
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
        }
    }
}
