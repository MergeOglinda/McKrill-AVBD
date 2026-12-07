using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>What <see cref="AvbdGroupRotator.Rotate(BodySelection, BodyHandle, float3, quaternion, IReadOnlyList{int}, GroupRotateOptions)"/> does besides turning the poses. Mirrors AVBD_ROTATE_* in AvbdGroupRotate.compute.</summary>
    [Flags]
    public enum GroupRotateOptions : uint
    {
        None = 0,

        /// <summary>Rotate the linear velocity, the previous linear velocity and the angular velocity of each body by the rotation too, so that a group that moves keeps moving the way it moved, relative to itself. Not the default: without it the velocity vectors (in world space) are exactly what they were before the rotation.</summary>
        RotateVelocities = 1u << 0,

        /// <summary>Set by <see cref="AvbdGroupRotator.RotateAboutLocalAxis"/>, not to be passed by callers: the rotation is an axis in the frame of the pivot body and an angle. Mirrors AVBD_ROTATE_AXIS_LOCAL.</summary>
        AxisInPivotFrame = 1u << 1,

        /// <summary>Set by <see cref="AvbdGroupRotator.RotateConnectedAboutLocalAxis"/>, not to be passed by callers: the group is found on the GPU. Mirrors AVBD_ROTATE_CONNECTED.</summary>
        ConnectedToPivot = 1u << 2,
    }

    // The lists of a call that finds its group on the GPU (AvbdGroupRotator.RotateConnectedAboutLocalAxis).
    internal sealed class FloodRequest
    {
        public IReadOnlyList<int> links;
        public IReadOnlyList<int> pivotJoints;
        public int maxPasses;
    }

    /// <summary>One rotation of a group, for <see cref="AvbdGroupRotator.RotateAll"/>. See <see cref="AvbdGroupRotator.Rotate(BodySelection, BodyHandle, float3, quaternion, IReadOnlyList{int}, GroupRotateOptions)"/> for the fields.</summary>
    public struct GroupRotation
    {
        public BodySelection group;
        public BodyHandle pivotBody;
        public float3 pivotLocal;
        public quaternion rotation;
        public IReadOnlyList<int> joints;
        public GroupRotateOptions options;

        public GroupRotation(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, quaternion rotation, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            this.group = group;
            this.pivotBody = pivotBody;
            this.pivotLocal = pivotLocal;
            this.rotation = rotation;
            this.joints = joints;
            this.options = options;
        }
    }

    /// <summary>
    /// Rotates a group of bodies about a point, on the GPU, and rotates the joints that join the group to the rest with it: a lower arm turns relative to an upper arm, and the
    /// joints at the elbow turn with it, so that the arm is still one piece and nothing pulls it back.
    ///
    /// <b>The group</b> is a <see cref="BodySelection"/>, a bitmap with a bit per body slot, uploaded and turned into a group mask bit on the GPU in one dispatch whatever its size. The bit
    /// is a scratch bit that the call takes from a <see cref="GroupBitAllocator"/> when it starts and gives back when it has submitted the work that clears it: the GPU runs the work in
    /// the order it was submitted, so the next call can use the same bit at once, and a frame can rotate any number of groups, one after another (<see cref="RotateAll"/>), with a few bits.
    ///
    /// <b>The center of rotation</b> is given as one body (the pivot voxel) and a point in that body's frame. The GPU turns it into a world position from the pose the body has when the call
    /// runs, before any body of the group moves (the pivot body may be in the group): after the steps, and after the rotations earlier in the frame, so a joint of a skeleton can pivot on
    /// a voxel that the shoulder's rotation has just moved.
    ///
    /// <b>The bodies</b> are turned as a teleport, like <see cref="AvbdGroupMover"/> moves them: position' = pivot + R (position - pivot), rotation' = R * rotation, the step-start pose follows,
    /// nothing else changes (mass, moments, shape, friction, flags, group mask). Free slots and static bodies (mass 0) are never moved; kinematic bodies are. The velocities are not
    /// touched, so every velocity vector is the same after the rotation as before it; with <see cref="GroupRotateOptions.RotateVelocities"/> they are rotated too.
    ///
    /// <b>The joints</b> are the ones you list (the indices <see cref="AvbdConstraintBuffers.AddJoint"/> returned): normally the ones that cross the border of the group. A listed joint with both
    /// bodies in the group, or none, is left alone. One with exactly one body in the group is kept where it is in the world and keeps its deformation, so that it exerts no force from the rotation
    /// alone: the anchor on the body that moved is re-expressed in that body's new frame, and the rest rotation of a plastic joint (and the rotation it started from, which the bend limit is measured
    /// from) is rotated to match. A joint that is not plastic has no rest rotation to change; if it has an angular row it keeps pulling the bodies back to the relative rotation they had, and a warning
    /// says so once. Make such joints plastic (a large yield) to rotate them. Multipliers and penalties are warm start values and are kept.
    ///
    /// No readback: nothing of the bodies or the joints is read by the CPU. Calls are submitted in order with the steps and edits before and after them.
    /// </summary>
    public sealed class AvbdGroupRotator : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        readonly GroupBitAllocator bits;
        readonly ComputeShader shader;
        readonly int selectKernel;
        readonly int resolveKernel;
        readonly int patchKernel;
        readonly int rotateKernel;
        readonly int clearKernel;
        readonly int gateKernel;
        readonly int floodInitKernel;
        readonly int floodPassKernel;
        readonly int floodNextKernel;
        readonly HashSet<int> listed = new HashSet<int>();
        GraphicsBuffer bitmap;     // the selection, one bit per body slot
        GraphicsBuffer pivot;      // two float4: the center of rotation in world space (w = 1 if it was found), then the rotation in world space
        GraphicsBuffer jointList;  // the joints to patch, grown when a call needs more
        GraphicsBuffer linkList;   // the joints the flood walks (connected mode)
        GraphicsBuffer pivotJointList; // the joints of the pivot body (connected mode)
        GraphicsBuffer floodState; // four words: [0] bodies reached by the current pass, [1] a joint of the pivot body is broken, [2] the last pass reached a body
        GraphicsBuffer floodArgs;  // the arguments of the next flood pass (an indirect dispatch)
        BodySelection pivotOnly;   // the start of the flood: the pivot body alone
        uint[] linkStaging = new uint[0];
        uint[] pivotJointStaging = new uint[0];
        GraphicsBuffer noHot;      // placeholders for the plastic arrays of buffers made without a plastic capacity
        GraphicsBuffer noCold;
        uint[] jointStaging = new uint[0];
        bool warnedAngular;
        bool disposed;

        static readonly int BitmapId = Shader.PropertyToID("_RotateBitmap");
        static readonly int JointsId = Shader.PropertyToID("_RotateJoints");
        static readonly int PivotId = Shader.PropertyToID("_RotatePivot");
        static readonly int ReachedId = Shader.PropertyToID("_RotateReached");
        static readonly int LinksId = Shader.PropertyToID("_RotateLinks");
        static readonly int PivotJointsId = Shader.PropertyToID("_RotatePivotJoints");
        static readonly int FloodId = Shader.PropertyToID("_RotateFlood");
        static readonly int FloodArgsId = Shader.PropertyToID("_RotateFloodArgs");
        static readonly int FloodControlId = Shader.PropertyToID("_RotateFloodControl");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");
        static readonly int PlasticHotId = Shader.PropertyToID("_PlasticHot");
        static readonly int PlasticColdId = Shader.PropertyToID("_PlasticCold");
        static readonly int QuatId = Shader.PropertyToID("_RotateQuat");
        static readonly int LocalId = Shader.PropertyToID("_RotateLocal");
        static readonly int ControlId = Shader.PropertyToID("_RotateControl");
        static readonly int JointControlId = Shader.PropertyToID("_RotateJointControl");

        /// <param name="bodies">The bodies to rotate.</param>
        /// <param name="constraints">The joints that can be listed in a call, or null if no joint is ever listed.</param>
        /// <param name="bits">Where the scratch bit of a call comes from; null makes an allocator with <see cref="GroupBitAllocator.DefaultReservedMask"/>. Share one allocator between everything that uses scratch bits.</param>
        public AvbdGroupRotator(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints = null, GroupBitAllocator bits = null, AvbdShaderSet shaderSet = null)
        {
            this.bodies = bodies ?? throw new ArgumentNullException(nameof(bodies));
            this.constraints = constraints;
            this.bits = bits ?? new GroupBitAllocator();
            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            shader = shaders.GroupRotate != null ? shaders.GroupRotate : throw new InvalidOperationException("The AvbdShaderSet has no group rotate shader.");
            selectKernel = shader.FindKernel("Select");
            resolveKernel = shader.FindKernel("ResolvePivot");
            patchKernel = shader.FindKernel("PatchJoints");
            rotateKernel = shader.FindKernel("RotateBodies");
            clearKernel = shader.FindKernel("ClearBit");
            gateKernel = shader.FindKernel("PivotGate");
            floodInitKernel = shader.FindKernel("FloodInit");
            floodPassKernel = shader.FindKernel("FloodPass");
            floodNextKernel = shader.FindKernel("FloodNext");
        }

        /// <summary>
        /// Whether the lists of joints are checked on every call: each index in range, the kind, no joint listed twice, and the one-time warning about angular rows. Off by default, because the checks
        /// walk every listed joint on the CPU each call. The kernels ignore an index that is out of range and a constraint of the wrong kind or a broken one, so the checks change nothing for good
        /// input; what they alone catch is a joint listed twice in <c>joints</c>, which is patched twice. Turn it on in tests and while building the lists. The checks that cost nothing (the
        /// constraint buffers exist, none is waiting for a rebuild) always run.
        /// </summary>
        public bool ValidateInput { get; set; }

        /// <summary>The number of flood passes <see cref="RotateConnectedAboutLocalAxis"/> allows unless it is given another number.</summary>
        public const int DefaultFloodPasses = 64;

        /// <summary>Where the scratch bits come from.</summary>
        public GroupBitAllocator Bits => bits;

        /// <summary>
        /// Rotates the bodies of <paramref name="group"/> by <paramref name="rotation"/> about a point, and patches the joints in <paramref name="joints"/> that cross the border of the group.
        /// </summary>
        /// <param name="group">The bodies to rotate: a bitmap over the slots of the body buffers (same capacity). Empty does nothing.</param>
        /// <param name="pivotBody">The body whose frame the center of rotation is given in. It must be alive; it need not be in the group.</param>
        /// <param name="pivotLocal">The center of rotation in the frame of <paramref name="pivotBody"/>, in m: the GPU turns it into a world position with the pose that body has when the call runs.</param>
        /// <param name="rotation">The rotation in world space, a quaternion that is not zero (it is normalized).</param>
        /// <param name="joints">Constraint indices of the joints (or springs) to patch, without repeats, or null. They need a <see cref="AvbdConstraintBuffers.Rebuild"/> since they were added.</param>
        public void Rotate(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, quaternion rotation, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            if (group == null)
                throw new ArgumentNullException(nameof(group));
            if (group.Capacity != bodies.Capacity)
                throw new ArgumentException("The selection is for " + group.Capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(group));
            float4 q = rotation.value;
            if (!math.all(math.isfinite(q)) || !(math.lengthsq(q) > 0f))
                throw new ArgumentException("The rotation must be finite and not zero.", nameof(rotation));
            RotateCore(group, pivotBody, pivotLocal, math.normalize(q), joints, options & ~(GroupRotateOptions.AxisInPivotFrame | GroupRotateOptions.ConnectedToPivot), null);
        }

        /// <summary>
        /// Like <see cref="Rotate(BodySelection, BodyHandle, float3, float3, float, IReadOnlyList{int}, GroupRotateOptions)"/>, but the axis is given in the frame of the pivot body: the GPU turns it into
        /// a world axis with the pose that body has when the call runs, so the axis stays fixed to the pivot body (the hinge of a plate that is attached to a body that has turned or tilted).
        /// </summary>
        public void RotateAboutLocalAxis(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float angle, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (!math.all(math.isfinite(axisLocal)) || !(math.lengthsq(axisLocal) > 0f))
                throw new ArgumentException("The axis must be finite and not zero.", nameof(axisLocal));
            if (!math.isfinite(angle))
                throw new ArgumentException("The angle must be finite.", nameof(angle));
            float3 axis = math.normalize(axisLocal);
            RotateCore(group, pivotBody, pivotLocal, new float4(axis, angle), joints, (options & ~GroupRotateOptions.ConnectedToPivot) | GroupRotateOptions.AxisInPivotFrame, null);
        }

        /// <summary>
        /// Like <see cref="RotateAboutLocalAxis"/>, but the group is found on the GPU instead of being given: it is the pivot body and every body that is joined to it through intact joints of
        /// <paramref name="connectingJoints"/>. A piece that has broken off the pivot body stays where it is, and if one of the joints in <paramref name="pivotJoints"/> is broken nothing rotates.
        /// There is no readback and no wait: the walk runs on the GPU, in order with the steps before it, and the rotation of the same call follows it.
        /// </summary>
        /// <remarks>
        /// The walk is a flood fill: a pass looks at every connecting joint once and adds the body at the far end of an intact joint that has one body in the set and one outside; the next pass is an
        /// indirect dispatch that is as big as the list if the pass added a body and empty if not. The call submits <paramref name="maxPasses"/> passes, so a set whose farthest body is more than
        /// that many joints from the pivot body (the longest shortest path) is not finished; the call then does nothing, which is better than rotating a part of the group, and
        /// <see cref="ReadFloodStatus"/> says so. Each pass is two small dispatches, so a larger number only costs submission time.
        /// </remarks>
        /// <param name="pivotBody">The body whose frame the center and the axis are given in. It is where the walk starts, so it is in the group.</param>
        /// <param name="connectingJoints">Constraint indices of the joints the walk may follow: the joints inside the object to rotate, such as the joints between the voxels of a plate (not the ones to the rest). Springs and joints to the world are ignored.</param>
        /// <param name="pivotJoints">Constraint indices of every joint the pivot body was built with, to the plate and to the rest: if any is broken the call is blocked. May be empty.</param>
        /// <param name="joints">The joints to patch, as for <see cref="Rotate(BodySelection, BodyHandle, float3, quaternion, IReadOnlyList{int}, GroupRotateOptions)"/>: the ones between the group and the rest.</param>
        /// <param name="maxPasses">Passes to submit, at least 1.</param>
        public void RotateConnectedAboutLocalAxis(BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float angle, IReadOnlyList<int> connectingJoints, IReadOnlyList<int> pivotJoints,
            IReadOnlyList<int> joints = null, int maxPasses = DefaultFloodPasses, GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (!math.all(math.isfinite(axisLocal)) || !(math.lengthsq(axisLocal) > 0f))
                throw new ArgumentException("The axis must be finite and not zero.", nameof(axisLocal));
            if (!math.isfinite(angle))
                throw new ArgumentException("The angle must be finite.", nameof(angle));
            if (connectingJoints == null)
                throw new ArgumentNullException(nameof(connectingJoints));
            if (pivotJoints == null)
                throw new ArgumentNullException(nameof(pivotJoints));
            if (maxPasses < 1)
                throw new ArgumentOutOfRangeException(nameof(maxPasses), "At least one pass.");
            float3 axis = math.normalize(axisLocal);
            var flood = new FloodRequest { links = connectingJoints, pivotJoints = pivotJoints, maxPasses = maxPasses };
            RotateCore(null, pivotBody, pivotLocal, new float4(axis, angle), joints, options | GroupRotateOptions.AxisInPivotFrame | GroupRotateOptions.ConnectedToPivot, flood);
        }

        /// <summary>
        /// What the last <see cref="RotateConnectedAboutLocalAxis"/> found: whether a joint of the pivot body was broken, and whether the walk was not finished within its passes. Either one means that
        /// nothing was rotated. Reads the GPU, so it waits: for tests and diagnostics, not for every frame.
        /// </summary>
        public (bool blocked, bool unfinished) ReadFloodStatus()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            if (floodState == null)
                return (false, false);
            var words = new uint[4];
            floodState.GetData(words);
            return (words[1] != 0u, words[2] != 0u);
        }

        // quatOrAxisAngle: a unit quaternion in world space, or with AxisInPivotFrame the unit axis in the pivot body's frame (xyz) and the angle (w).
        void RotateCore(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, float4 quatOrAxisAngle, IReadOnlyList<int> joints, GroupRotateOptions options, FloodRequest flood)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            if (flood == null && group == null)
                throw new ArgumentNullException(nameof(group));
            if (flood == null && group.Capacity != bodies.Capacity)
                throw new ArgumentException("The selection is for " + group.Capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(group));
            if (!math.all(math.isfinite(pivotLocal)))
                throw new ArgumentException("The pivot point must be finite.", nameof(pivotLocal));
            if (!pivotBody.IsValid || !bodies.IsAlive(pivotBody))
                throw new ArgumentException("The pivot body is invalid or stale.", nameof(pivotBody));
            if (flood != null)
            {
                ValidateFlood(flood);
                // The walk starts from the pivot body alone: the bitmap that Select reads is the set the walk adds to.
                if (pivotOnly == null || pivotOnly.Capacity != bodies.Capacity)
                    pivotOnly = new BodySelection(bodies.Capacity);
                pivotOnly.Clear();
                pivotOnly.Set(pivotBody.Slot);
                group = pivotOnly;
            }
            int jointCount = joints != null ? joints.Count : 0;
            if (jointCount > 0)
                ValidateJoints(flood != null ? null : group, joints);

            if (group.IsEmpty)
                return;

            bodies.ApplyEdits();
            int count = bodies.HighWaterMark;
            if (count <= 0)
                return;

            float4 q = quatOrAxisAngle;
            uint bit = bits.Acquire();
            try
            {
                Submit(group, pivotBody, pivotLocal, q, joints, jointCount, options, bit, count, flood);
            }
            finally
            {
                // The work that clears the bit is submitted and the GPU runs it in order: the bit is free for the next call.
                bits.Release(bit);
            }
        }

        /// <summary>Rotates the group about an axis through the pivot point (a world-space axis, not zero) by an angle in radians: <see cref="Rotate(BodySelection, BodyHandle, float3, quaternion, IReadOnlyList{int}, GroupRotateOptions)"/>.</summary>
        public void Rotate(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, float3 axis, float angle, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (!math.all(math.isfinite(axis)) || !(math.lengthsq(axis) > 0f))
                throw new ArgumentException("The axis must be finite and not zero.", nameof(axis));
            if (!math.isfinite(angle))
                throw new ArgumentException("The angle must be finite.", nameof(angle));
            Rotate(group, pivotBody, pivotLocal, quaternion.AxisAngle(math.normalize(axis), angle), joints, options);
        }

        /// <summary>
        /// Applies the rotations one after another, in the order of the list: each starts from what the ones before it left (the pivot of the second is found in the poses after the first), as
        /// if they were separate calls. A frame can rotate more groups than the group mask has bits, because every one of them gives its bit back for the next.
        /// </summary>
        public void RotateAll(IReadOnlyList<GroupRotation> rotations)
        {
            if (rotations == null)
                throw new ArgumentNullException(nameof(rotations));
            for (int i = 0; i < rotations.Count; i++)
            {
                GroupRotation r = rotations[i];
                Rotate(r.group, r.pivotBody, r.pivotLocal, r.rotation, r.joints, r.options);
            }
        }

        void Submit(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, float4 q, IReadOnlyList<int> joints, int jointCount, GroupRotateOptions options, uint bit, int count, FloodRequest flood)
        {
            EnsureBuffers(jointCount, flood);
            bitmap.SetData(group.Words);
            if (jointCount > 0)
            {
                if (jointStaging.Length < jointCount)
                    jointStaging = new uint[jointCount];
                for (int i = 0; i < jointCount; i++)
                    jointStaging[i] = (uint)joints[i];
                jointList.SetData(jointStaging, 0, 0, jointCount);
            }

            shader.SetVector(QuatId, new Vector4(q.x, q.y, q.z, q.w));
            shader.SetVector(LocalId, new Vector4(pivotLocal.x, pivotLocal.y, pivotLocal.z, 0f));
            shader.SetInts(ControlId, (int)bit, (int)options, pivotBody.Slot, bodies.Capacity);
            bool plastic = constraints != null && constraints.PlasticHotBuffer != null;
            shader.SetInts(JointControlId, jointCount, plastic ? 1 : 0, constraints != null ? constraints.RecordCount : 0, 0);

            if (flood != null)
                SubmitFlood(flood);

            bodies.BindTo(shader, selectKernel);
            shader.SetBuffer(selectKernel, BitmapId, bitmap);
            bodies.BindTo(shader, resolveKernel);
            shader.SetBuffer(resolveKernel, PivotId, pivot);
            shader.SetBuffer(resolveKernel, FloodId, floodState); // read when the group was found by the walk
            bodies.BindTo(shader, rotateKernel);
            shader.SetBuffer(rotateKernel, PivotId, pivot);
            bodies.BindTo(shader, clearKernel);

            AvbdDispatch.Linear(shader, selectKernel, count);
            shader.Dispatch(resolveKernel, 1, 1, 1);
            if (jointCount > 0)
            {
                bodies.BindTo(shader, patchKernel);
                shader.SetBuffer(patchKernel, PivotId, pivot);
                shader.SetBuffer(patchKernel, JointsId, jointList);
                shader.SetBuffer(patchKernel, ConstraintsId, constraints.Records);
                shader.SetBuffer(patchKernel, PlasticHotId, plastic ? constraints.PlasticHotBuffer : noHot);
                shader.SetBuffer(patchKernel, PlasticColdId, plastic ? constraints.PlasticColdBuffer : noCold);
                AvbdDispatch.Linear(shader, patchKernel, jointCount);
            }
            AvbdDispatch.Linear(shader, rotateKernel, count);
            AvbdDispatch.Linear(shader, clearKernel, count);
        }

        // The walk that finds the group: the pivot body is the only body of the bitmap (uploaded by Submit), the passes add to it. The state starts at zero.
        void SubmitFlood(FloodRequest flood)
        {
            int linkCount = flood.links.Count;
            int pivotCount = flood.pivotJoints.Count;
            if (linkStaging.Length < linkCount)
                linkStaging = new uint[linkCount];
            for (int i = 0; i < linkCount; i++)
                linkStaging[i] = (uint)flood.links[i];
            if (linkCount > 0)
                linkList.SetData(linkStaging, 0, 0, linkCount);
            if (pivotJointStaging.Length < pivotCount)
                pivotJointStaging = new uint[pivotCount];
            for (int i = 0; i < pivotCount; i++)
                pivotJointStaging[i] = (uint)flood.pivotJoints[i];
            if (pivotCount > 0)
                pivotJointList.SetData(pivotJointStaging, 0, 0, pivotCount);
            floodState.SetData(new uint[4]);

            shader.SetInts(FloodControlId, linkCount, 0, 0, 0);
            shader.SetBuffer(gateKernel, ConstraintsId, constraints.Records);
            shader.SetBuffer(gateKernel, PivotJointsId, pivotJointList);
            shader.SetBuffer(gateKernel, FloodId, floodState);
            shader.SetBuffer(floodInitKernel, FloodId, floodState);
            shader.SetBuffer(floodInitKernel, FloodArgsId, floodArgs);
            shader.SetBuffer(floodPassKernel, ConstraintsId, constraints.Records);
            shader.SetBuffer(floodPassKernel, LinksId, linkList);
            shader.SetBuffer(floodPassKernel, ReachedId, bitmap);
            shader.SetBuffer(floodPassKernel, FloodId, floodState);
            shader.SetBuffer(floodNextKernel, FloodId, floodState);
            shader.SetBuffer(floodNextKernel, FloodArgsId, floodArgs);

            AvbdDispatch.Linear(shader, gateKernel, pivotCount);
            shader.Dispatch(floodInitKernel, 1, 1, 1);
            for (int pass = 0; pass < flood.maxPasses; pass++)
            {
                shader.DispatchIndirect(floodPassKernel, floodArgs, 0);
                shader.Dispatch(floodNextKernel, 1, 1, 1);
            }
        }

        // The joints of a walk must exist on the GPU; the connecting ones must be joints.
        void ValidateFlood(FloodRequest flood)
        {
            if (constraints == null)
                throw new InvalidOperationException("The rotator was made without constraint buffers, so no joint can be listed.");
            if (constraints.HasPendingChanges)
                throw new InvalidOperationException("Rebuild the constraint buffers first: the joints that were added since are not on the GPU yet.");
            if (!ValidateInput)
                return;
            for (int i = 0; i < flood.links.Count; i++)
            {
                int joint = flood.links[i];
                if ((uint)joint >= (uint)constraints.RecordCount)
                    throw new ArgumentOutOfRangeException("connectingJoints", "Joint " + joint + " is not a constraint of the buffers (" + constraints.RecordCount + " are built).");
                if (ConstraintFlagLayout.KindOf(constraints.CpuRecord(joint).ident.z) != ConstraintKind.Joint)
                    throw new ArgumentException("Constraint " + joint + " is not a joint.", "connectingJoints");
            }
            for (int i = 0; i < flood.pivotJoints.Count; i++)
            {
                int joint = flood.pivotJoints[i];
                if ((uint)joint >= (uint)constraints.RecordCount)
                    throw new ArgumentOutOfRangeException("pivotJoints", "Joint " + joint + " is not a constraint of the buffers (" + constraints.RecordCount + " are built).");
            }
        }

        // The joints must exist on the GPU, be joints or springs, and not repeat (a joint patched twice would be moved twice). A joint that crosses the border and has an angular row without a rest
        // rotation to change is reported once.
        void ValidateJoints(BodySelection group, IReadOnlyList<int> joints)
        {
            if (constraints == null)
                throw new InvalidOperationException("The rotator was made without constraint buffers, so no joint can be listed.");
            if (constraints.HasPendingChanges)
                throw new InvalidOperationException("Rebuild the constraint buffers first: the joints that were added since are not on the GPU yet.");
            if (!ValidateInput)
                return;

            listed.Clear();
            for (int i = 0; i < joints.Count; i++)
            {
                int joint = joints[i];
                if ((uint)joint >= (uint)constraints.RecordCount)
                    throw new ArgumentOutOfRangeException(nameof(joints), "Joint " + joint + " is not a constraint of the buffers (" + constraints.RecordCount + " are built).");
                if (!listed.Add(joint))
                    throw new ArgumentException("Joint " + joint + " is listed twice: it would be patched twice.", nameof(joints));

                ConstraintRecord r = constraints.CpuRecord(joint);
                ConstraintKind kind = ConstraintFlagLayout.KindOf(r.ident.z);
                if (kind != ConstraintKind.Joint && kind != ConstraintKind.Spring)
                    throw new ArgumentException("Constraint " + joint + " is not a joint or a spring.", nameof(joints));

                if (warnedAngular || kind != ConstraintKind.Joint)
                    continue;
                ConstraintFlags flags = ConstraintFlagLayout.FlagsOf(r.ident.z);
                bool angularRow = (flags & ConstraintFlags.HardAngular) != 0 || r.anchorB.w > 0f;
                // Without a group (the group is found on the GPU) a listed joint is taken to cross its border: that is what it is listed for.
                bool crosses = group == null || (r.ident.x != AvbdConst.Invalid && group.Contains((int)r.ident.x)) != group.Contains((int)r.ident.y);
                if (angularRow && crosses && (flags & ConstraintFlags.Plastic) == 0)
                {
                    warnedAngular = true;
                    Debug.LogWarning("AvbdGroupRotator: joint " + joint + " crosses the border of the group and has an angular row, but it is not plastic, so it has no rest rotation that can be rotated: it will pull the bodies back to the relative rotation they had. Give such joints a large yield to rotate them. (Shown once.)");
                }
            }
        }

        // Makes a buffer of uint words that holds at least `count` of them (more than 64, doubled when it grows).
        static void Grow(ref GraphicsBuffer buffer, int count)
        {
            if (count <= 0 || (buffer != null && buffer.count >= count))
                return;
            int size = Math.Max(Math.Max(64, buffer != null ? buffer.count * 2 : 0), count);
            buffer?.Release();
            buffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, size, sizeof(uint));
        }

        void EnsureBuffers(int jointCount, FloodRequest flood)
        {
            if (floodState == null)
            {
                floodState = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 4, sizeof(uint));
                floodState.SetData(new uint[4]);
                // Written by a compute shader (a raw byte-address buffer) and read by DispatchIndirect.
                floodArgs = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw, 3, sizeof(uint));
                floodArgs.SetData(new uint[] { 0u, 1u, 1u });
            }
            if (flood != null)
            {
                Grow(ref linkList, flood.links.Count);
                Grow(ref pivotJointList, flood.pivotJoints.Count);
                // A kernel needs its buffers bound even if the list is empty.
                if (linkList == null)
                    linkList = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 64, sizeof(uint));
                if (pivotJointList == null)
                    pivotJointList = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 64, sizeof(uint));
            }

            int words = (bodies.Capacity + 31) / 32;
            if (bitmap == null || bitmap.count != words)
            {
                bitmap?.Release();
                bitmap = new GraphicsBuffer(GraphicsBuffer.Target.Structured, words, sizeof(uint));
            }
            if (pivot == null)
                pivot = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 2, 4 * sizeof(float)); // [0] the center, [1] the rotation
            if (noHot == null)
            {
                noHot = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, 2 * 4 * sizeof(float));
                noCold = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, 2 * 4 * sizeof(float));
            }
            if (jointCount > 0 && (jointList == null || jointList.count < jointCount))
            {
                int size = Math.Max(64, jointList != null ? jointList.count * 2 : 0);
                size = Math.Max(size, jointCount);
                jointList?.Release();
                jointList = new GraphicsBuffer(GraphicsBuffer.Target.Structured, size, sizeof(uint));
            }
        }

        public void Dispose()
        {
            disposed = true;
            bitmap?.Release();
            bitmap = null;
            pivot?.Release();
            pivot = null;
            jointList?.Release();
            jointList = null;
            noHot?.Release();
            noHot = null;
            noCold?.Release();
            noCold = null;
            linkList?.Release();
            linkList = null;
            pivotJointList?.Release();
            pivotJointList = null;
            floodState?.Release();
            floodState = null;
            floodArgs?.Release();
            floodArgs = null;
        }
    }
}
