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

        /// <summary>Set by <see cref="AvbdGroupRotator.RotateAboutLocalAxis"/>, not to be passed by callers: the rotation is an axis in the frame of the pivot body and an angle. Mirrors AVBD_ROTATE_AXIS_LOCAL.</summary>
        AxisInPivotFrame = 1u << 1,

        /// <summary>Set by <see cref="AvbdGroupRotator.RotateConnectedAboutLocalAxis"/>, not to be passed by callers: only the bodies that an <see cref="AvbdConnectivity"/> marked as connected to its master are in the group. Mirrors AVBD_ROTATE_MARKED.</summary>
        OnlyConnected = 1u << 2,

        /// <summary>
        /// The start pose (<c>startPosition</c>, <c>startRotation</c>) of the bodies is not set to the new pose. For a rotation made between the solve and the velocity update of a step
        /// (<see cref="AvbdGroupRotationDriver"/>): the update then derives the velocity of each body from the whole move of the step, the turn included, so the group leaves the step moving the way it turned.
        /// Without it the start pose follows the rotation, so the rotation is a jump that no velocity records. Selects the kernel <c>RotateBodiesWithVelocity</c> in place of <c>RotateBodies</c>.
        /// </summary>
        KeepStart = 1u << 3,

        /// <summary>
        /// The start pose of the bodies moves with them, by the same amount (the position, and the rotation in such a way that the difference between the pose and the start pose is what it was): the move gives the bodies
        /// no velocity and takes none away, and a body that was moving when the step was solved leaves the step moving the same way. For a move between the solve and the velocity update that is not to change the
        /// velocity: a part that is turned about a hinge of a body that flies, say. Without it the start pose is set to the new pose, which discards the motion of the whole step (the bodies leave it at rest);
        /// with <see cref="KeepStart"/> the move is added to the motion. Selects the kernel <c>RotateBodiesShiftStart</c> (<c>TranslateBodiesShiftStart</c>). Not together with <see cref="KeepStart"/>.
        /// </summary>
        ShiftStart = 1u << 4,
    }

    /// <summary>
    /// The candidates and the joints to patch of one group, kept on the GPU between calls (<see cref="AvbdGroupRotator.CreateSet"/>). Dispose it when the group is not rotated any more.
    /// </summary>
    public sealed class GroupRotateSet : IDisposable
    {
        internal readonly AvbdGroupRotator owner;
        internal readonly bool isEmpty;
        internal readonly int capacity;
        internal readonly int jointCount;
        internal GraphicsBuffer bitmap;
        internal GraphicsBuffer joints;

        internal GroupRotateSet(AvbdGroupRotator owner, bool isEmpty, int capacity, int jointCount)
        {
            this.owner = owner;
            this.isEmpty = isEmpty;
            this.capacity = capacity;
            this.jointCount = jointCount;
        }

        /// <summary>Whether the candidates were empty when the set was made: a rotation of it does nothing.</summary>
        public bool IsEmpty => isEmpty;

        /// <summary>How many joints the set patches.</summary>
        public int JointCount => jointCount;

        public void Dispose()
        {
            bitmap?.Release();
            bitmap = null;
            joints?.Release();
            joints = null;
        }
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
    /// touched, so every velocity vector is the same after the rotation as before it.
    ///
    /// <b>The joints</b> are the ones you list (the indices <see cref="AvbdConstraintBuffers.AddJoint"/> returned): normally the ones that cross the border of the group. A listed joint with both
    /// bodies in the group, or none, is left alone. One with exactly one body in the group is kept where it is in the world and keeps its deformation, so that it exerts no force from the rotation
    /// alone: the anchor on the body that moved is re-expressed in that body's new frame, and the rest rotation of a plastic joint (and the rotation it started from, which the bend limit is measured
    /// from) is rotated to match. A joint that is not plastic has no rest rotation to change; if it has an angular row it keeps pulling the bodies back to the relative rotation they had, and a warning
    /// says so once. Make such joints plastic (a large yield) to rotate them. Multipliers and penalties are warm start values and are kept.
    ///
    /// <b>Connected to a master</b> (<see cref="RotateConnectedAboutLocalAxis"/>): the group can be limited to the bodies that are still joined to the master body of their object, as an
    /// <see cref="AvbdConnectivity"/> last marked them, so that a plate that has broken off the aircraft stays where it is.
    ///
    /// No readback: nothing of the bodies or the joints is read by the CPU. Calls are submitted in order with the steps and edits before and after them.
    /// </summary>
    public sealed class AvbdGroupRotator : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        readonly GroupBitAllocator bits;
        readonly Cs shader; // the calls are recorded into the step while the solver records one (AvbdRecording)
        const GroupRotateOptions StartPoseOptions = GroupRotateOptions.KeepStart | GroupRotateOptions.ShiftStart;

        // The kernel that moves the bodies, by how the start pose is handled: reset to the new pose (the default), left alone (KeepStart), or moved with the body (ShiftStart).
        static int MoveKernel(GroupRotateOptions options, int reset, int keep, int shift)
        {
            return (options & GroupRotateOptions.KeepStart) != 0 ? keep : (options & GroupRotateOptions.ShiftStart) != 0 ? shift : reset;
        }

        // The shader gets a very large number for an infinite limit (an infinity in a constant buffer is not safe in every compiler).
        static float Finite(float limit) => float.IsPositiveInfinity(limit) || limit > 1e30f ? 1e30f : limit;

        // Before anything is submitted: the two ways of leaving the start pose alone or moving it exclude each other.
        static void CheckStartPose(GroupRotateOptions options)
        {
            if ((options & StartPoseOptions) == StartPoseOptions)
                throw new ArgumentException("KeepStart and ShiftStart cannot be used together.", nameof(options));
        }

        readonly int selectKernel;
        readonly int resolveKernel;
        readonly int resolveToKernel;       // ResolvePivotTo: the rotation that takes a reference body to a target orientation
        readonly int patchKernel;
        readonly int rotateKernel;
        readonly int rotateKeepStartKernel; // RotateBodiesWithVelocity: the same move, the start pose left alone
        readonly int rotateShiftStartKernel; // RotateBodiesShiftStart: the same move, the start pose moved by the same amount
        readonly int resolveOffsetKernel;
        readonly int resolveOffsetToKernel; // ResolveOffsetTo: the offset that takes a point of a reference body to a target position
        readonly int patchTranslateKernel;
        readonly int translateKernel;
        readonly int translateKeepStartKernel; // TranslateBodiesWithVelocity: the same move, the start pose left alone
        readonly int translateShiftStartKernel; // TranslateBodiesShiftStart: the same move, the start pose moved by the same amount
        readonly int clearKernel;
        readonly HashSet<int> listed = new HashSet<int>();
        GraphicsBuffer bitmap;     // the selection, one bit per body slot
        GraphicsBuffer pivot;      // two float4: the center of rotation in world space (w = 1 if it was found), then the rotation in world space
        GraphicsBuffer jointList;  // the joints to patch, grown when a call needs more
        GraphicsBuffer noMarks;    // placeholder for the marks of calls that use none
        GraphicsBuffer noHot;      // placeholders for the plastic arrays of buffers made without a plastic capacity
        GraphicsBuffer noCold;
        uint[] jointStaging = new uint[0];
        bool warnedAngular;
        bool disposed;

        static readonly int BitmapId = Shader.PropertyToID("_RotateBitmap");
        static readonly int JointsId = Shader.PropertyToID("_RotateJoints");
        static readonly int PivotId = Shader.PropertyToID("_RotatePivot");
        static readonly int MarksId = Shader.PropertyToID("_RotateMarks");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");
        static readonly int JointExtraId = Shader.PropertyToID("_JointExtra");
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
            resolveToKernel = shader.FindKernel("ResolvePivotTo");
            patchKernel = shader.FindKernel("PatchJoints");
            rotateKernel = shader.FindKernel("RotateBodies");
            rotateKeepStartKernel = shader.FindKernel("RotateBodiesWithVelocity");
            rotateShiftStartKernel = shader.FindKernel("RotateBodiesShiftStart");
            resolveOffsetKernel = shader.FindKernel("ResolveOffset");
            resolveOffsetToKernel = shader.FindKernel("ResolveOffsetTo");
            patchTranslateKernel = shader.FindKernel("PatchJointsTranslate");
            translateKernel = shader.FindKernel("TranslateBodies");
            translateKeepStartKernel = shader.FindKernel("TranslateBodiesWithVelocity");
            translateShiftStartKernel = shader.FindKernel("TranslateBodiesShiftStart");
            clearKernel = shader.FindKernel("ClearBit");
        }

        /// <summary>
        /// Whether the lists of joints are checked on every call: each index in range, the kind, no joint listed twice, and the one-time warning about angular rows. Off by default, because the checks
        /// walk every listed joint on the CPU each call. The kernels ignore an index that is out of range and a constraint of the wrong kind or a broken one, so the checks change nothing for good
        /// input; what they alone catch is a joint listed twice in <c>joints</c>, which is patched twice. Turn it on in tests and while building the lists. The checks that cost nothing (the
        /// constraint buffers exist, none is waiting for a rebuild) always run.
        /// </summary>
        public bool ValidateInput { get; set; }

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
            RotateCore(group, pivotBody, pivotLocal, math.normalize(q), joints, options & ~(GroupRotateOptions.AxisInPivotFrame | GroupRotateOptions.OnlyConnected), null);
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
            RotateCore(group, pivotBody, pivotLocal, new float4(axis, angle), joints, (options & ~GroupRotateOptions.OnlyConnected) | GroupRotateOptions.AxisInPivotFrame, null);
        }

        /// <summary>
        /// Like <see cref="RotateAboutLocalAxis"/>, but only the bodies of <paramref name="group"/> that are <b>connected to the master</b> of an object turn: the group is the candidates (the voxels
        /// of a plate), and the connectivity says which bodies are still joined to the object's master body through intact joints (<see cref="AvbdConnectivity.Refresh"/>). A candidate that is not
        /// marked, such as a plate voxel that has broken off, stays where it is, and if the pivot body is not marked nothing rotates. The call does no walk of its own: it reads the marks that the
        /// last <see cref="AvbdConnectivity.Refresh"/> left, so call that first (once per frame is enough for any number of rotations).
        /// </summary>
        /// <param name="connectivity">The object's connectivity, made with the same body buffers, with its object set.</param>
        /// <param name="group">The candidates: a bitmap over the slots of the body buffers. The group that turns is the candidates that are marked.</param>
        /// <param name="pivotBody">The body whose frame the center and the axis are given in. It need not be in the group, but it must be marked, or nothing turns.</param>
        /// <param name="joints">The joints to patch, as for <see cref="Rotate(BodySelection, BodyHandle, float3, quaternion, IReadOnlyList{int}, GroupRotateOptions)"/>: the ones between the plate and the rest. Joints that have broken are skipped, and a joint whose bodies are both turning, or both staying, is left alone.</param>
        public void RotateConnectedAboutLocalAxis(AvbdConnectivity connectivity, BodySelection group, BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float angle,
            IReadOnlyList<int> joints = null, GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (!math.all(math.isfinite(axisLocal)) || !(math.lengthsq(axisLocal) > 0f))
                throw new ArgumentException("The axis must be finite and not zero.", nameof(axisLocal));
            if (!math.isfinite(angle))
                throw new ArgumentException("The angle must be finite.", nameof(angle));
            if (connectivity == null)
                throw new ArgumentNullException(nameof(connectivity));
            if (!connectivity.HasObject)
                throw new InvalidOperationException("The connectivity has no object: call SetObject (and Refresh) first.");
            if (!ReferenceEquals(connectivity.Bodies, bodies))
                throw new ArgumentException("The connectivity is for other body buffers.", nameof(connectivity));
            float3 axis = math.normalize(axisLocal);
            RotateCore(group, pivotBody, pivotLocal, new float4(axis, angle), joints, options | GroupRotateOptions.AxisInPivotFrame | GroupRotateOptions.OnlyConnected, connectivity);
        }

        // quatOrAxisAngle: a unit quaternion in world space, or with AxisInPivotFrame the unit axis in the pivot body's frame (xyz) and the angle (w).
        void RotateCore(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, float4 quatOrAxisAngle, IReadOnlyList<int> joints, GroupRotateOptions options, AvbdConnectivity connectivity, bool absolute = false, float limit = 0f)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            CheckStartPose(options);
            if (group == null)
                throw new ArgumentNullException(nameof(group));
            if (group.Capacity != bodies.Capacity)
                throw new ArgumentException("The selection is for " + group.Capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(group));
            if (!math.all(math.isfinite(pivotLocal)))
                throw new ArgumentException("The pivot point must be finite.", nameof(pivotLocal));
            if (!pivotBody.IsValid || !bodies.IsAlive(pivotBody))
                throw new ArgumentException("The pivot body is invalid or stale.", nameof(pivotBody));
            int jointCount = joints != null ? joints.Count : 0;
            if (jointCount > 0)
                ValidateJoints(connectivity != null ? null : group, joints);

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
                Submit(group, pivotBody, pivotLocal, q, joints, jointCount, options, bit, count, connectivity, absolute, limit);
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

        // ------------------------------------------------------------------------------------------------------------------------------------------------------------------
        // Translating groups: the same calls as the rotations, with an offset in place of the rotation and no center. The kernels are in the same shader file (AvbdGroupRotate.compute).
        // ------------------------------------------------------------------------------------------------------------------------------------------------------------------

        /// <summary>
        /// Moves the bodies of <paramref name="group"/> by <paramref name="offset"/> (a vector in world space, in m) as a teleport (the step-start pose follows; with <see cref="GroupRotateOptions.KeepStart"/> it does not),
        /// and patches the joints in <paramref name="joints"/> that cross the border of the group: the anchor on the body that moves is re-expressed so that the joint stays where it is in the world and keeps its
        /// deformation (no force appears from the move). The bodies are the ones that <see cref="Rotate(BodySelection, BodyHandle, float3, quaternion, IReadOnlyList{int}, GroupRotateOptions)"/> would turn: not free,
        /// with mass (kinematic ones move). The velocities are not touched. Calls are submitted in order with the steps, the edits and the rotations before and after them; no readback.
        /// </summary>
        /// <param name="joints">As for the rotation: constraint indices of joints or springs, without repeats, or null. Plastic joints need nothing else (a translation changes no rotation).</param>
        public void Translate(BodySelection group, float3 offset, IReadOnlyList<int> joints = null, GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            CheckTranslateInput(group, offset, BodyHandle.Invalid, nameof(offset));
            TranslateCore(group, null, BodyHandle.Invalid, offset, joints, options & StartPoseOptions, null);
        }

        /// <summary>
        /// Like <see cref="Translate"/>, but only the bodies of <paramref name="group"/> that are <b>connected to the master</b> of an object move, as for <see cref="RotateConnectedAboutLocalAxis"/>: the group is the
        /// candidates AND the marks that the last <see cref="AvbdConnectivity.Refresh"/> left (the call does no walk of its own, and a translation and a rotation of the same step share one Refresh). The offset is
        /// given in the frame of <paramref name="frameBody"/>, turned by the rotation that body has when the call runs, so a slide fixed to the aircraft moves with it; if the frame body is not marked, nothing moves.
        /// With no frame body (<see cref="BodyHandle.Invalid"/>) the offset is in world space and no body has to be marked.
        /// </summary>
        public void TranslateConnected(AvbdConnectivity connectivity, BodySelection group, BodyHandle frameBody, float3 offsetLocal, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            CheckConnectivity(connectivity);
            CheckTranslateInput(group, offsetLocal, frameBody, nameof(offsetLocal));
            TranslateCore(group, null, frameBody, offsetLocal, joints, options & StartPoseOptions, connectivity);
        }

        /// <summary>
        /// <see cref="TranslateConnected"/> for a set that is on the GPU already (<see cref="CreateSet"/>): the same move, with no upload and no validation of the lists in the call.
        /// </summary>
        public void TranslateConnectedSet(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle frameBody, float3 offsetLocal, GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            if (set == null)
                throw new ArgumentNullException(nameof(set));
            CheckConnectivity(connectivity);
            if (!ReferenceEquals(set.owner, this) || set.bitmap == null)
                throw new ArgumentException("The set is for another rotator, or was disposed.", nameof(set));
            if (set.capacity != bodies.Capacity)
                throw new ArgumentException("The set is for " + set.capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(set));
            CheckOffset(offsetLocal, frameBody, nameof(offsetLocal));
            if (set.isEmpty)
                return;
            TranslateCore(null, set, frameBody, offsetLocal, null, options & StartPoseOptions, connectivity);
        }

        // ------------------------------------------------------------------------------------------------------------------------------------------------------------------
        // Absolute targets: move or turn a group so that one of its bodies (the reference body) gets a target position or orientation in the world, from the pose that body has when the call runs.
        // The same dispatches as the relative calls, with another resolve kernel (ResolveOffsetTo, ResolvePivotTo): nothing is kept on the CPU and nothing is read back, so a body that was pushed
        // away is brought back to the target (at most `maxDistance` or `maxAngle` per call), and the CPU needs no idea of where the group is.
        // ------------------------------------------------------------------------------------------------------------------------------------------------------------------

        /// <summary>
        /// Moves the group by the offset that takes a point of <paramref name="referenceBody"/> (<paramref name="referenceLocal"/> in its frame) to <paramref name="target"/> in world space. The whole group moves by that
        /// offset, as a translation (<see cref="Translate"/>: the joints that cross its border are patched, the start pose is handled as <paramref name="options"/> says), so the group keeps its shape; the reference
        /// body need not be in the group. The offset is clamped to <paramref name="maxDistance"/> meters (the direction kept; infinity: the whole move). A reference body that is free moves nothing. With a
        /// <paramref name="connectivity"/> (<see cref="AvbdConnectivity"/>, marks made by <see cref="AvbdConnectivity.Refresh"/>) only the marked bodies of the group move, and nothing moves when the reference body is not marked.
        /// </summary>
        public void MoveTo(BodySelection group, BodyHandle referenceBody, float3 referenceLocal, float3 target, float maxDistance = float.PositiveInfinity, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None, AvbdConnectivity connectivity = null)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            if (group == null)
                throw new ArgumentNullException(nameof(group));
            if (group.Capacity != bodies.Capacity)
                throw new ArgumentException("The selection is for " + group.Capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(group));
            CheckMoveTo(referenceBody, referenceLocal, target, maxDistance);
            if (connectivity != null)
                CheckConnectivity(connectivity);
            TranslateCore(group, null, referenceBody, referenceLocal, joints, options & StartPoseOptions, connectivity, true, target, maxDistance);
        }

        /// <summary><see cref="MoveTo"/> for a set that is on the GPU already (<see cref="CreateSet"/>), limited to the bodies that the connectivity marks: no upload and no validation of the lists in the call.</summary>
        public void MoveToConnectedSet(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle referenceBody, float3 referenceLocal, float3 target, float maxDistance = float.PositiveInfinity,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            if (set == null)
                throw new ArgumentNullException(nameof(set));
            CheckConnectivity(connectivity);
            if (!ReferenceEquals(set.owner, this) || set.bitmap == null)
                throw new ArgumentException("The set is for another rotator, or was disposed.", nameof(set));
            if (set.capacity != bodies.Capacity)
                throw new ArgumentException("The set is for " + set.capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(set));
            CheckMoveTo(referenceBody, referenceLocal, target, maxDistance);
            if (set.isEmpty)
                return;
            TranslateCore(null, set, referenceBody, referenceLocal, null, options & StartPoseOptions, connectivity, true, target, maxDistance);
        }

        /// <summary>
        /// Turns the group about <paramref name="pivotLocal"/> (a point in the frame of <paramref name="referenceBody"/>, which stays where it is) by the rotation that takes the orientation the reference body
        /// has now to <paramref name="target"/> in world space, the short way round, and the joints that cross the border of the group with it, as <see cref="Rotate(BodySelection, BodyHandle, float3, quaternion, IReadOnlyList{int}, GroupRotateOptions)"/>.
        /// The angle is clamped to <paramref name="maxAngle"/> radians (infinity: the whole turn). The other rules are those of <see cref="MoveTo"/>.
        /// </summary>
        public void RotateTo(BodySelection group, BodyHandle referenceBody, float3 pivotLocal, quaternion target, float maxAngle = float.PositiveInfinity, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None, AvbdConnectivity connectivity = null)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            CheckRotateTo(referenceBody, pivotLocal, target, maxAngle);
            if (connectivity != null)
                CheckConnectivity(connectivity);
            GroupRotateOptions o = options & StartPoseOptions;
            if (connectivity != null)
                o |= GroupRotateOptions.OnlyConnected;
            RotateCore(group, referenceBody, pivotLocal, math.normalize(target).value, joints, o, connectivity, true, maxAngle);
        }

        /// <summary><see cref="RotateTo"/> for a set that is on the GPU already (<see cref="CreateSet"/>), limited to the bodies that the connectivity marks.</summary>
        public void RotateToConnectedSet(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle referenceBody, float3 pivotLocal, quaternion target, float maxAngle = float.PositiveInfinity,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            CheckStartPose(options);
            CheckRotateTo(referenceBody, pivotLocal, target, maxAngle);
            RotateSetCore(connectivity, set, referenceBody, pivotLocal, math.normalize(target).value, (options & StartPoseOptions) | GroupRotateOptions.OnlyConnected, true, maxAngle);
        }

        void CheckMoveTo(BodyHandle referenceBody, float3 referenceLocal, float3 target, float maxDistance)
        {
            if (!math.all(math.isfinite(referenceLocal)))
                throw new ArgumentException("The reference point must be finite.", nameof(referenceLocal));
            if (!math.all(math.isfinite(target)))
                throw new ArgumentException("The target must be finite.", nameof(target));
            if (!(maxDistance >= 0f))
                throw new ArgumentException("The longest move must not be negative.", nameof(maxDistance));
            if (!referenceBody.IsValid || !bodies.IsAlive(referenceBody))
                throw new ArgumentException("The reference body is invalid or stale.", nameof(referenceBody));
        }

        void CheckRotateTo(BodyHandle referenceBody, float3 pivotLocal, quaternion target, float maxAngle)
        {
            if (!math.all(math.isfinite(pivotLocal)))
                throw new ArgumentException("The pivot point must be finite.", nameof(pivotLocal));
            if (!math.all(math.isfinite(target.value)) || !(math.lengthsq(target.value) > 0f))
                throw new ArgumentException("The target orientation must be finite and not zero.", nameof(target));
            if (!(maxAngle >= 0f))
                throw new ArgumentException("The largest angle must not be negative.", nameof(maxAngle));
            if (!referenceBody.IsValid || !bodies.IsAlive(referenceBody))
                throw new ArgumentException("The reference body is invalid or stale.", nameof(referenceBody));
        }

        void CheckConnectivity(AvbdConnectivity connectivity)
        {
            if (connectivity == null)
                throw new ArgumentNullException(nameof(connectivity));
            if (!connectivity.HasObject)
                throw new InvalidOperationException("The connectivity has no object: call SetObject (and Refresh) first.");
            if (!ReferenceEquals(connectivity.Bodies, bodies))
                throw new ArgumentException("The connectivity is for other body buffers.", nameof(connectivity));
        }

        void CheckOffset(float3 offset, BodyHandle frameBody, string name)
        {
            if (!math.all(math.isfinite(offset)))
                throw new ArgumentException("The offset must be finite.", name);
            if (frameBody.IsValid && !bodies.IsAlive(frameBody))
                throw new ArgumentException("The frame body is stale.", nameof(frameBody));
        }

        void CheckTranslateInput(BodySelection group, float3 offset, BodyHandle frameBody, string name)
        {
            if (group == null)
                throw new ArgumentNullException(nameof(group));
            if (group.Capacity != bodies.Capacity)
                throw new ArgumentException("The selection is for " + group.Capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(group));
            CheckOffset(offset, frameBody, name);
        }

        // Either `group` (uploaded with the joints) or `set` (on the GPU already) is given. An invalid frame body: the offset is in world space.
        void TranslateCore(BodySelection group, GroupRotateSet set, BodyHandle frameBody, float3 offset, IReadOnlyList<int> joints, GroupRotateOptions options, AvbdConnectivity connectivity, bool absolute = false, float3 target = default, float limit = 0f)
        {
            CheckStartPose(options);
            int jointCount = set != null ? set.jointCount : (joints != null ? joints.Count : 0);
            if (set == null)
            {
                if (jointCount > 0)
                    ValidateJoints(connectivity != null ? null : group, joints, false);
                if (group.IsEmpty)
                    return;
            }
            if (AvbdRecording.Current == null)
                bodies.ApplyEdits(); // not while a step is recorded: ApplyEdits waits for the step, which is being recorded
            int count = bodies.HighWaterMark;
            if (count <= 0)
                return;

            if (set != null)
                EnsureBuffers(0);
            else
                UploadCall(group, joints, jointCount);

            if (frameBody.IsValid && !absolute)
                options |= GroupRotateOptions.AxisInPivotFrame; // the offset is in the frame of the frame body
            if (connectivity != null)
                options |= GroupRotateOptions.OnlyConnected;
            uint bit = bits.Acquire();
            try
            {
                SubmitTranslate(set != null ? set.bitmap : bitmap, set != null ? set.joints : jointList, frameBody, offset, jointCount, options, bit, count, connectivity, absolute, target, limit);
            }
            finally
            {
                bits.Release(bit);
            }
        }

        // The dispatches of one translation, from a candidate bitmap and a list of joints on the GPU already.
        void SubmitTranslate(GraphicsBuffer bitmap, GraphicsBuffer jointList, BodyHandle frameBody, float3 offset, int jointCount, GroupRotateOptions options, uint bit, int count, AvbdConnectivity connectivity, bool absolute = false, float3 target = default, float limit = 0f)
        {
            // An absolute target: the target position in _RotateQuat.xyz, the reference point (in `offset`) and the longest move in _RotateLocal.
            shader.SetVector(QuatId, absolute ? new Vector4(target.x, target.y, target.z, 0f) : new Vector4(0f, 0f, 0f, 1f));
            shader.SetVector(LocalId, new Vector4(offset.x, offset.y, offset.z, absolute ? Finite(limit) : 0f));
            shader.SetInts(ControlId, (int)bit, (int)options, frameBody.IsValid ? frameBody.Slot : bodies.Capacity, bodies.Capacity);
            bool plastic = constraints != null && constraints.PlasticHotBuffer != null;
            shader.SetInts(JointControlId, jointCount, plastic ? 1 : 0, constraints != null ? constraints.RecordCount : 0, 0);

            GraphicsBuffer marks = connectivity != null ? connectivity.Marks : noMarks;
            bodies.BindTo(shader, selectKernel);
            shader.SetBuffer(selectKernel, BitmapId, bitmap);
            shader.SetBuffer(selectKernel, MarksId, marks);
            int resolveOffset = absolute ? resolveOffsetToKernel : resolveOffsetKernel;
            bodies.BindTo(shader, resolveOffset);
            shader.SetBuffer(resolveOffset, PivotId, pivot);
            shader.SetBuffer(resolveOffset, MarksId, marks);
            int moveKernel = MoveKernel(options, translateKernel, translateKeepStartKernel, translateShiftStartKernel);
            bodies.BindTo(shader, moveKernel);
            shader.SetBuffer(moveKernel, PivotId, pivot);
            bodies.BindTo(shader, clearKernel);

            AvbdDispatch.Linear(shader, selectKernel, count);
            shader.Dispatch(resolveOffset, 1, 1, 1);
            if (jointCount > 0)
            {
                bodies.BindTo(shader, patchTranslateKernel);
                shader.SetBuffer(patchTranslateKernel, PivotId, pivot);
                shader.SetBuffer(patchTranslateKernel, JointsId, jointList);
                shader.SetBuffer(patchTranslateKernel, ConstraintsId, constraints.Records);
                shader.SetBuffer(patchTranslateKernel, JointExtraId, constraints.JointExtra);
                shader.SetBuffer(patchTranslateKernel, PlasticHotId, plastic ? constraints.PlasticHotBuffer : noHot);
                shader.SetBuffer(patchTranslateKernel, PlasticColdId, plastic ? constraints.PlasticColdBuffer : noCold);
                AvbdDispatch.Linear(shader, patchTranslateKernel, jointCount);
            }
            AvbdDispatch.Linear(shader, moveKernel, count);
            AvbdDispatch.Linear(shader, clearKernel, count);
        }

        internal bool IsAlive(BodyHandle handle) => bodies.IsAlive(handle);

        /// <summary>
        /// Puts the candidates and the joints to patch of a plate on the GPU once, for <see cref="RotateConnectedSetAboutLocalAxis"/>.
        /// The other calls upload both on every call, which is two uploads of data that never changes for a plate that is rotated every frame the slider moves. The set is a snapshot: it does not follow
        /// later changes of <paramref name="candidates"/> or <paramref name="joints"/>. The joints are validated here (the constraint buffers must have been rebuilt), not on every call. Dispose it
        /// with the rotator at the latest.
        /// </summary>
        /// <param name="candidates">The candidates, a bitmap over the slots of the body buffers.</param>
        /// <param name="joints">The joints to patch, as for <see cref="RotateConnectedAboutLocalAxis(AvbdConnectivity, BodySelection, BodyHandle, float3, float3, float, IReadOnlyList{int}, GroupRotateOptions)"/>.</param>
        public GroupRotateSet CreateSet(BodySelection candidates, IReadOnlyList<int> joints = null)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            if (candidates == null)
                throw new ArgumentNullException(nameof(candidates));
            if (candidates.Capacity != bodies.Capacity)
                throw new ArgumentException("The selection is for " + candidates.Capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(candidates));
            int jointCount = joints != null ? joints.Count : 0;
            if (jointCount > 0)
                ValidateJoints(null, joints);

            var set = new GroupRotateSet(this, candidates.IsEmpty, bodies.Capacity, jointCount);
            set.bitmap = new GraphicsBuffer(GraphicsBuffer.Target.Structured, (bodies.Capacity + 31) / 32, sizeof(uint));
            set.bitmap.SetData(candidates.Words);
            set.joints = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Math.Max(1, jointCount), sizeof(uint));
            if (jointCount > 0)
            {
                var staging = new uint[jointCount];
                for (int i = 0; i < jointCount; i++)
                    staging[i] = (uint)joints[i];
                set.joints.SetData(staging);
            }
            return set;
        }

        /// <summary>
        /// <see cref="RotateConnectedAboutLocalAxis(AvbdConnectivity, BodySelection, BodyHandle, float3, float3, float, IReadOnlyList{int}, GroupRotateOptions)"/> for a set that is on the GPU already
        /// (<see cref="CreateSet"/>): the same rotation, with no upload and no validation of the lists in the call.
        /// </summary>
        public void RotateConnectedSetAboutLocalAxis(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float angle,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            CheckStartPose(options);
            if (!math.all(math.isfinite(axisLocal)) || !(math.lengthsq(axisLocal) > 0f))
                throw new ArgumentException("The axis must be finite and not zero.", nameof(axisLocal));
            if (!math.isfinite(angle))
                throw new ArgumentException("The angle must be finite.", nameof(angle));
            float3 axis = math.normalize(axisLocal);
            RotateSetCore(connectivity, set, pivotBody, pivotLocal, new float4(axis, angle), options | GroupRotateOptions.AxisInPivotFrame | GroupRotateOptions.OnlyConnected, false, 0f);
        }

        // A rotation of a set, connected mode: relative (q = axis in the frame of the pivot body and angle) or absolute (q = the target orientation, limit = the largest angle).
        void RotateSetCore(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle pivotBody, float3 pivotLocal, float4 q, GroupRotateOptions options, bool absolute, float limit)
        {
            if (connectivity == null)
                throw new ArgumentNullException(nameof(connectivity));
            if (set == null)
                throw new ArgumentNullException(nameof(set));
            if (!connectivity.HasObject)
                throw new InvalidOperationException("The connectivity has no object: call SetObject (and Refresh) first.");
            if (!ReferenceEquals(connectivity.Bodies, bodies))
                throw new ArgumentException("The connectivity is for other body buffers.", nameof(connectivity));
            if (!ReferenceEquals(set.owner, this) || set.bitmap == null)
                throw new ArgumentException("The set is for another rotator, or was disposed.", nameof(set));
            if (set.capacity != bodies.Capacity)
                throw new ArgumentException("The set is for " + set.capacity + " slots, the body buffers have " + bodies.Capacity + ".", nameof(set));
            if (!math.all(math.isfinite(pivotLocal)))
                throw new ArgumentException("The pivot point must be finite.", nameof(pivotLocal));
            if (!pivotBody.IsValid || !bodies.IsAlive(pivotBody))
                throw new ArgumentException("The pivot body is invalid or stale.", nameof(pivotBody));

            if (set.isEmpty)
                return;
            if (AvbdRecording.Current == null)
                bodies.ApplyEdits(); // not while a step is recorded: ApplyEdits waits for the step, which is being recorded
            int count = bodies.HighWaterMark;
            if (count <= 0)
                return;

            EnsureBuffers(0);
            uint bit = bits.Acquire();
            try
            {
                SubmitBuffers(set.bitmap, set.joints, pivotBody, pivotLocal, q, set.jointCount,
                    options, bit, count, connectivity, absolute, limit);
            }
            finally
            {
                bits.Release(bit);
            }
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

        void Submit(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, float4 q, IReadOnlyList<int> joints, int jointCount, GroupRotateOptions options, uint bit, int count, AvbdConnectivity connectivity, bool absolute, float limit)
        {
            UploadCall(group, joints, jointCount);
            SubmitBuffers(bitmap, jointList, pivotBody, pivotLocal, q, jointCount, options, bit, count, connectivity, absolute, limit);
        }

        // The candidates and the joints to patch of a call that does not use a set: into the rotator's own buffers.
        void UploadCall(BodySelection group, IReadOnlyList<int> joints, int jointCount)
        {
            EnsureBuffers(jointCount);
            bitmap.SetData(group.Words);
            if (jointCount > 0)
            {
                if (jointStaging.Length < jointCount)
                    jointStaging = new uint[jointCount];
                for (int i = 0; i < jointCount; i++)
                    jointStaging[i] = (uint)joints[i];
                jointList.SetData(jointStaging, 0, 0, jointCount);
            }
        }

        // The dispatches of one call, from a candidate bitmap and a list of the joints to patch that are on the GPU already (the call's own buffers, or the ones of a GroupRotateSet).
        void SubmitBuffers(GraphicsBuffer bitmap, GraphicsBuffer jointList, BodyHandle pivotBody, float3 pivotLocal, float4 q, int jointCount, GroupRotateOptions options, uint bit, int count, AvbdConnectivity connectivity, bool absolute = false, float limit = 0f)
        {
            shader.SetVector(QuatId, new Vector4(q.x, q.y, q.z, q.w));
            shader.SetVector(LocalId, new Vector4(pivotLocal.x, pivotLocal.y, pivotLocal.z, absolute ? Finite(limit) : 0f)); // an absolute target: q is the target orientation, w of the local vector the largest angle
            shader.SetInts(ControlId, (int)bit, (int)options, pivotBody.Slot, bodies.Capacity);
            bool plastic = constraints != null && constraints.PlasticHotBuffer != null;
            shader.SetInts(JointControlId, jointCount, plastic ? 1 : 0, constraints != null ? constraints.RecordCount : 0, 0);
            int resolve = absolute ? resolveToKernel : resolveKernel;

            // The marks are read by Select and ResolvePivot in marked mode only, but a kernel needs the buffer bound either way.
            GraphicsBuffer marks = connectivity != null ? connectivity.Marks : noMarks;
            bodies.BindTo(shader, selectKernel);
            shader.SetBuffer(selectKernel, BitmapId, bitmap);
            shader.SetBuffer(selectKernel, MarksId, marks);
            bodies.BindTo(shader, resolve);
            shader.SetBuffer(resolve, PivotId, pivot);
            shader.SetBuffer(resolve, MarksId, marks);
            // KeepStart and ShiftStart pick the kernel: copies of RotateBodies that leave the start pose alone, or move it with the body, so no kernel tests a flag for it.
            int moveKernel = MoveKernel(options, rotateKernel, rotateKeepStartKernel, rotateShiftStartKernel);
            bodies.BindTo(shader, moveKernel);
            shader.SetBuffer(moveKernel, PivotId, pivot);
            bodies.BindTo(shader, clearKernel);

            AvbdDispatch.Linear(shader, selectKernel, count);
            shader.Dispatch(resolve, 1, 1, 1);
            if (jointCount > 0)
            {
                bodies.BindTo(shader, patchKernel);
                shader.SetBuffer(patchKernel, PivotId, pivot);
                shader.SetBuffer(patchKernel, JointsId, jointList);
                shader.SetBuffer(patchKernel, ConstraintsId, constraints.Records);
                shader.SetBuffer(patchKernel, JointExtraId, constraints.JointExtra);
                shader.SetBuffer(patchKernel, PlasticHotId, plastic ? constraints.PlasticHotBuffer : noHot);
                shader.SetBuffer(patchKernel, PlasticColdId, plastic ? constraints.PlasticColdBuffer : noCold);
                AvbdDispatch.Linear(shader, patchKernel, jointCount);
            }
            AvbdDispatch.Linear(shader, moveKernel, count);
            AvbdDispatch.Linear(shader, clearKernel, count);
        }

        // The joints must exist on the GPU, be joints or springs, and not repeat (a joint patched twice would be moved twice). A joint that crosses the border and has an angular row without a rest
        // rotation to change is reported once.
        void ValidateJoints(BodySelection group, IReadOnlyList<int> joints, bool warnAboutAngularRows = true)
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

                if (warnedAngular || kind != ConstraintKind.Joint || !warnAboutAngularRows)
                    continue; // (a translation changes no rotation, so an angular row is nothing to warn about)
                ConstraintFlags flags = ConstraintFlagLayout.FlagsOf(r.ident.z);
                bool angularRow = (flags & ConstraintFlags.HardAngular) != 0 || r.anchorB.w > 0f;
                // Without a group (marked mode: the bodies that turn are only known on the GPU) a listed joint is taken to cross its border: that is what it is listed for.
                bool crosses = group == null || (r.ident.x != AvbdConst.Invalid && group.Contains((int)r.ident.x)) != group.Contains((int)r.ident.y);
                if (angularRow && crosses && (flags & ConstraintFlags.Plastic) == 0)
                {
                    warnedAngular = true;
                    Debug.LogWarning("AvbdGroupRotator: joint " + joint + " crosses the border of the group and has an angular row, but it is not plastic, so it has no rest rotation that can be rotated: it will pull the bodies back to the relative rotation they had. Give such joints a large yield to rotate them. (Shown once.)");
                }
            }
        }

        void EnsureBuffers(int jointCount)
        {
            if (noMarks == null)
                noMarks = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, sizeof(uint));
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
            noMarks?.Release();
            noMarks = null;
        }
    }
}
