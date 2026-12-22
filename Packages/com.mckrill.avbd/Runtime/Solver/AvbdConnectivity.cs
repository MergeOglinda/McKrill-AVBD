using System;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// Which bodies of an object are still joined to its <b>master</b> body. An object (the F-18 of the demo) has one master body, a voxel in its core (the cockpit). <see cref="Refresh"/>
    /// marks the bodies that are in the same <b>island</b> as the master (<see cref="AvbdIslands"/>: the connected component of the joint graph that the master is in); the rest of the object, such
    /// as a plate that has broken off, is not marked. <see cref="AvbdGroupRotator.RotateConnectedAboutLocalAxis"/> then rotates only the marked bodies of the plate it is given, and does no walk of its own.
    ///
    /// The components are not computed here: <see cref="AvbdSolver.Step"/> finds the islands of the whole scene once per step, with no check for a change of the topology, for sleeping and for
    /// every <see cref="AvbdConnectivity"/> of the constraint buffers (creating one tells the solver to do that), and <see cref="Refresh"/> is one small dispatch that turns the label of the master
    /// into marks. Any number of objects share the one computation. The marks are those of the islands of the last step that was done (after its last dual update, where a joint breaks), and the
    /// step's <see cref="AvbdSolver.BeforeVelocityUpdate"/> handler, where a rotation driver calls <see cref="Refresh"/>, sees the joints as that step left them. Without a step, call
    /// <see cref="AvbdIslands.Compute"/> (<see cref="AvbdConstraintBuffers.Islands"/>) before <see cref="Refresh"/>. A joint to a body that is not dynamic (the world, a kinematic or static body)
    /// holds nothing together, and so a master that is kinematic is alone in its island.
    ///
    /// One instance per object. Several objects in one scene have their own instance, each with its own master. Two objects that a joint joins are one island.
    /// </summary>
    public sealed class AvbdConnectivity : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        GraphicsBuffer marks;   // one bit per body slot, same layout as BodySelection.Words
        GraphicsBuffer state;   // two words: [0] the marks were made from published labels, [1] the last pass of the islands ran out of iterations
        BodyHandle master;
        bool hasObject;
        bool disposed;

        const int StateWords = 2;

        /// <param name="bodies">The bodies of the object (and the scene).</param>
        /// <param name="constraints">The constraint buffers of the scene: their <see cref="AvbdConstraintBuffers.Islands"/> are what the marks are made from.</param>
        public AvbdConnectivity(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, AvbdShaderSet shaderSet = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            this.constraints = constraints ?? throw new ArgumentNullException(nameof(constraints));
            this.constraints.Islands.AddUser(); // the step finds the islands every step from now on
        }

        /// <summary>The master body that the last <see cref="SetObject"/> was given.</summary>
        public BodyHandle Master => master;

        /// <summary>Whether <see cref="SetObject"/> has been called.</summary>
        public bool HasObject => hasObject && !disposed;

        internal AvbdBodyBuffers Bodies => bodies;
        internal GraphicsBuffer Marks => marks;

        /// <summary>
        /// Sets the object: its master body. Nothing is marked until <see cref="Refresh"/>; the marks that were there are cleared. Call it again to change the master.
        /// </summary>
        /// <param name="master">A body in the core of the object. It must be alive. If it is removed later nothing is marked any more.</param>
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

        /// <summary>How many times <see cref="Refresh"/> has recorded its dispatch (for tests of the callers that share one Refresh).</summary>
        internal int RefreshCount { get; private set; }

        /// <summary>
        /// Marks the bodies that are in the island of the master, from the labels of the last islands pass (see the class remarks): one dispatch over the words of the marks, in order with the work
        /// submitted before it. Applies the pending body edits first, so a master that was removed is seen. Nothing is marked while there are no labels yet (no step has found the islands).
        /// </summary>
        public void Refresh()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            if (!hasObject)
                throw new InvalidOperationException("Call SetObject first.");

            RefreshCount++;
            if (AvbdRecording.Current == null)
                bodies.ApplyEdits(); // not while a step is recorded: ApplyEdits waits for the step, which is being recorded
            int capacity = bodies.Capacity;
            int masterSlot = master.IsValid && bodies.IsAlive(master) ? master.Slot : capacity; // the capacity: no master, nothing is marked
            constraints.Islands.RecordMarks(masterSlot, marks, state);
        }

        /// <summary>
        /// <see cref="Refresh()"/>, and with <paramref name="computeIslands"/> the islands are found first (<see cref="AvbdIslands.Compute"/>): for use outside <see cref="AvbdSolver.Step"/>, in tests and tools,
        /// where nothing else finds them. Inside a step leave it false: the step has found them already, and a second pass would be the duplicated work this class exists to avoid.
        /// </summary>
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

        /// <summary>The bodies that the last <see cref="Refresh()"/> marked as connected to the master. Reads the GPU, so it waits: for tests and diagnostics, not for every frame.</summary>
        public BodySelection ReadMarks()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdConnectivity));
            var selection = new BodySelection(bodies.Capacity);
            if (marks != null)
                marks.GetData(selection.Words);
            return selection;
        }

        /// <summary>
        /// Whether the marks are valid (a <see cref="Refresh"/> has run and the islands had labels) and whether the last islands pass ran out of <see cref="AvbdIslands.MaxIterations"/> before
        /// it could verify its result, in which case the marks may be a subset of the joined bodies (often they are all of them). Reads the GPU, so it waits.
        /// </summary>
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
