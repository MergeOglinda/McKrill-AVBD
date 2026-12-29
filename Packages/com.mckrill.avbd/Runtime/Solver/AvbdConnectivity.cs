using System;
using UnityEngine;

namespace McKrill.Avbd
{
    public sealed class AvbdConnectivity : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        GraphicsBuffer marks;
        GraphicsBuffer state;
        BodyHandle master;
        bool hasObject;
        bool disposed;

        const int StateWords = 2;

        public AvbdConnectivity(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, AvbdShaderSet shaderSet = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            this.constraints = constraints ?? throw new ArgumentNullException(nameof(constraints));
            this.constraints.Islands.AddUser();
        }

        public BodyHandle Master => master;

        public bool HasObject => hasObject && !disposed;

        internal AvbdBodyBuffers Bodies => bodies;
        internal GraphicsBuffer Marks => marks;

        public void SetObject(BodyHandle master)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (!master.IsValid || !bodies.IsAlive(master))
                throw new ArgumentException("The master body is invalid or stale.", nameof(master));

            constraints.Islands.Prepare();
            EnsureBuffers();
            state.SetData(new uint[StateWords]);
            marks.SetData(new uint[marks.count]);
            this.master = master;
            hasObject = true;
        }

        internal int RefreshCount { get; private set; }

        public void Refresh()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (!hasObject)
                throw new InvalidOperationException("Call SetObject first.");

            RefreshCount++;
            if (AvbdRecording.Current == null)
                bodies.ApplyEdits();
            int capacity = bodies.Capacity;
            int masterSlot = master.IsValid && bodies.IsAlive(master) ? master.Slot : capacity;
            constraints.Islands.RecordMarks(masterSlot, marks, state);
        }

        public void Refresh(bool computeIslands)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (computeIslands)
            {
                constraints.Islands.Prepare();
                constraints.Islands.Compute(constraints);
            }
            Refresh();
        }

        public BodySelection ReadMarks()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            var selection = new BodySelection(bodies.Capacity);
            if (marks != null)
                marks.GetData(selection.Words);
            return selection;
        }

        public (bool valid, bool limitHit) ReadStatus()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (state == null)
                return (false, false);
            var words = new uint[StateWords];
            state.GetData(words);
            return (words[0] != 0u, words[1] != 0u);
        }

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
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            constraints.Islands.RemoveUser();
            marks?.Release();
            marks = null;
            state?.Release();
            state = null;
        }
    }
}
