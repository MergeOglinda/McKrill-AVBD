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
    /// <b>Refresh</b> is one GPU dispatch of one thread group, with no readback. It first counts the links that are no longer intact (broken, to a free slot) and looks at whether the master is
    /// alive: if that is what the marks were made for, nothing has broken since and the dispatch ends at once, after one pass over the list. Otherwise it clears the marks and walks again. Call it
    /// before the rotations of a frame, after the steps that may have broken joints (the GPU runs it in order with them). A body that was removed since, or a joint that broke after the last
    /// <see cref="Refresh"/>, is not seen until the next one: the marks are a snapshot.
    ///
    /// One instance per object. Several objects in one scene have their own instance, each with its own master and its own list.
    /// </summary>
    public sealed class AvbdConnectivity : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        readonly ComputeShader shader;
        readonly int markKernel;
        GraphicsBuffer marks;   // one bit per body slot, same layout as BodySelection.Words
        GraphicsBuffer links;   // the joints of the object
        GraphicsBuffer state;   // [0] the marks are valid, [1] the signature of what they were made for, [2] the walk hit its limit of rounds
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
            markKernel = shader.FindKernel("MarkConnected");
        }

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
            state.SetData(new uint[4]);
            marks.SetData(new uint[marks.count]);
            this.master = master;
            hasObject = true;
        }

        /// <summary>
        /// Walks from the master over the intact joints and marks the bodies it reaches (see the class remarks). One dispatch, in order with the work submitted before it; cheap if nothing broke
        /// since the last call. Applies the pending body edits first, so a master that was removed is seen.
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

            // Every round that goes on adds a body, so a walk over linkCount joints needs at most linkCount + 1 rounds.
            shader.SetInts(FloodControlId, linkCount, linkCount + 2, masterSlot, capacity);
            shader.SetInts(JointControlId, 0, 0, constraints.RecordCount, 0);
            bodies.BindTo(shader, markKernel);
            shader.SetBuffer(markKernel, ConstraintsId, constraints.Records);
            shader.SetBuffer(markKernel, LinksId, links);
            shader.SetBuffer(markKernel, MarksId, marks);
            shader.SetBuffer(markKernel, FloodId, state);
            shader.Dispatch(markKernel, 1, 1, 1);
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
            var words = new uint[4];
            state.GetData(words);
            return (words[0] != 0u, words[2] != 0u);
        }

        void EnsureBuffers(int count)
        {
            int words = Math.Max(1, (bodies.Capacity + 31) / 32);
            if (marks == null || marks.count != words)
            {
                marks?.Release();
                marks = new GraphicsBuffer(GraphicsBuffer.Target.Structured, words, sizeof(uint));
            }
            if (state == null)
                state = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 4, sizeof(uint));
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
        }
    }
}
