using System;
using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    /// <summary>What a drive does with the step-start pose of the bodies it moves, which the velocity update turns into their velocity (velocity = (pose - start pose) / dt).</summary>
    public enum GroupStartPose
    {
        /// <summary>
        /// The start pose is set to the new pose (<see cref="GroupRotateOptions.None"/>): the move is a jump that no velocity records, and the bodies leave the step at rest: the motion that the solve gave them
        /// in this step is thrown away too, not only the move's. For a group that is moved like a kinematic body, with every step's pose given.
        /// </summary>
        Reset,

        /// <summary>The start pose is left alone (<see cref="GroupRotateOptions.KeepStart"/>): the velocity update gives the bodies the velocity of the whole step, the move included. For a group that is to leave moving the way it was moved.</summary>
        Keep,

        /// <summary>
        /// The start pose moves with the bodies (<see cref="GroupRotateOptions.ShiftStart"/>): the move gives them no velocity and takes none away. For a group that is moved by the drive but is to keep the velocity that the
        /// solve gave it, because it moves with something else (a plate that turns on a hinge of an airplane that flies: the turn is not to pull the airplane along, and the flight is not to be lost).
        /// </summary>
        Shift,
    }

    /// <summary>
    /// What <see cref="AvbdGroupRotationDriver"/> carries out a little in every step: a rotation (<see cref="GroupRotationDrive"/>) or a translation (<see cref="GroupTranslationDrive"/>) of a group of bodies
    /// (a <see cref="GroupRotateSet"/>, the plate of a wing or a landing gear, say) of an object whose <see cref="AvbdConnectivity"/> says which of them are still joined to its master.
    /// </summary>
    public abstract class GroupDrive
    {
        internal readonly AvbdConnectivity connectivity;
        internal readonly GroupRotateSet set;
        readonly GroupStartPose startPose;
        internal bool removed;
        internal AvbdGroupRotationDriver owner;

        internal GroupDrive(AvbdConnectivity connectivity, GroupRotateSet set, GroupStartPose startPose)
        {
            this.connectivity = connectivity;
            this.set = set;
            this.startPose = startPose;
        }

        /// <summary>What the steps do with the start pose of the moved bodies (see <see cref="GroupStartPose"/>). Fixed when the drive is made; drives of every kind can be driven by one driver, and the ones that
        /// <see cref="GroupStartPose.Reset"/> must come before the ones that keep the start pose for the same bodies (the order they were added in).</summary>
        public GroupStartPose StartPose => startPose;

        // True while the drive has something to do in the steps: a drive towards a relative target until it has asked for all of it, a drive towards an absolute target while it is enabled.
        internal abstract bool HasWork { get; }

        // Decides what this step moves (and counts it as asked for): true if the drive has something to apply in this step.
        internal abstract bool Plan(float dt, AvbdGroupRotator rotator);

        // Issues the move that Plan decided. The marks of the connectivity are fresh.
        internal abstract void Apply(AvbdGroupRotator rotator);

        internal void Changed()
        {
            if (owner != null)
                owner.UpdateSubscription();
        }

        internal GroupRotateOptions Options => startPose == GroupStartPose.Keep ? GroupRotateOptions.KeepStart : startPose == GroupStartPose.Shift ? GroupRotateOptions.ShiftStart : GroupRotateOptions.None;
    }

    /// <summary>
    /// A rotation that <see cref="AvbdGroupRotationDriver"/> carries out a little in every step: a group of bodies (a <see cref="GroupRotateSet"/>, the plate of a wing, say) that is turned
    /// about an axis fixed to a pivot body until it has turned <see cref="TargetAngle"/>, at most <see cref="MaxAngularSpeed"/> radians per second. Made by <see cref="AvbdGroupRotationDriver.AddDrive"/>.
    /// </summary>
    public sealed class GroupRotationDrive : GroupDrive
    {
        internal readonly BodyHandle pivotBody;
        internal readonly float3 pivotLocal;
        internal readonly float3 axisLocal;
        float targetAngle;
        float maxAngularSpeed;
        float stepAngle;

        internal GroupRotationDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float maxAngularSpeed, GroupStartPose startPose)
            : base(connectivity, set, startPose)
        {
            this.pivotBody = pivotBody;
            this.pivotLocal = pivotLocal;
            this.axisLocal = axisLocal;
            this.maxAngularSpeed = maxAngularSpeed;
        }

        /// <summary>A target within this many radians of the angle is taken as reached (and the angle is set to it), without a turn: it spares the step its dispatches.</summary>
        const float Tolerance = 1e-6f;

        internal override bool Plan(float dt, AvbdGroupRotator rotator)
        {
            stepAngle = 0f;
            float remaining = targetAngle - Angle;
            if (remaining == 0f || !connectivity.HasObject || !rotator.IsAlive(pivotBody))
                return false;
            if (math.abs(remaining) <= Tolerance)
            {
                Angle = targetAngle; // nothing visible left: no dispatch for it
                return false;
            }

            float limit = maxAngularSpeed * dt; // infinity stays infinity
            if (math.abs(remaining) <= limit)
            {
                stepAngle = remaining;
                Angle = targetAngle; // reached exactly: no rounding left to chase in the next step
            }
            else
            {
                stepAngle = remaining > 0f ? limit : -limit;
                Angle += stepAngle;
            }
            return true;
        }

        internal override void Apply(AvbdGroupRotator rotator)
        {
            rotator.RotateConnectedSetAboutLocalAxis(connectivity, set, pivotBody, pivotLocal, axisLocal, stepAngle, Options);
        }

        /// <summary>The angle, in radians, that the group should have turned in all, from where it was when the drive was made. The steps turn it towards this at <see cref="MaxAngularSpeed"/>. Positive is a right-handed turn about the axis.</summary>
        public float TargetAngle
        {
            get => targetAngle;
            set
            {
                if (!float.IsFinite(value))
                    throw new ArgumentException("The target angle must be finite.", nameof(value));
                targetAngle = value;
                Changed();
            }
        }

        /// <summary>
        /// The angle, in radians, that the steps have asked for so far. It is kept on the CPU (no readback): a step in which the group did not turn on the GPU, because the pivot body is not connected to
        /// the master any more, still counts. It reaches <see cref="TargetAngle"/> exactly.
        /// </summary>
        public float Angle { get; internal set; }

        /// <summary>The most the group is turned per second, in radians; above zero, infinity allowed (the whole angle in the next step). A step turns it by at most <c>MaxAngularSpeed * dt</c>.</summary>
        public float MaxAngularSpeed
        {
            get => maxAngularSpeed;
            set
            {
                if (!(value > 0f))
                    throw new ArgumentException("The speed must be above zero (infinity is allowed).", nameof(value));
                maxAngularSpeed = value;
            }
        }

        /// <summary>True when <see cref="Angle"/> is <see cref="TargetAngle"/>: the steps have nothing left to turn.</summary>
        public bool IsDone => Angle == targetAngle;

        internal override bool HasWork => !IsDone;

        /// <summary>Counts from here: <see cref="Angle"/> and <see cref="TargetAngle"/> become 0, so the next target is relative to where the group is now (the group is not moved).</summary>
        public void Restart()
        {
            Angle = 0f;
            targetAngle = 0f;
            Changed();
        }

        /// <summary>The pivot body of the rotation.</summary>
        public BodyHandle PivotBody => pivotBody;
    }

    /// <summary>
    /// A translation that <see cref="AvbdGroupRotationDriver"/> carries out a little in every step: a group of bodies moves along a vector given in the frame of a frame body (a slide fixed to the aircraft)
    /// or in world space, until it has moved <see cref="TargetOffset"/>, at most <see cref="MaxSpeed"/> meters per second. Made by <see cref="AvbdGroupRotationDriver.AddTranslationDrive"/>.
    /// </summary>
    public sealed class GroupTranslationDrive : GroupDrive
    {
        internal readonly BodyHandle frameBody;
        float3 targetOffset;
        float maxSpeed;
        float3 stepOffset;

        internal GroupTranslationDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle frameBody, float maxSpeed, GroupStartPose startPose)
            : base(connectivity, set, startPose)
        {
            this.frameBody = frameBody;
            this.maxSpeed = maxSpeed;
        }

        /// <summary>A target within this many meters of the offset is taken as reached (and the offset is set to it), without a move.</summary>
        const float Tolerance = 1e-7f;

        /// <summary>The offset, in meters, that the group should have moved in all, from where it was when the drive was made, in the frame of <see cref="FrameBody"/> (world space if there is none). The steps move it towards this at <see cref="MaxSpeed"/>.</summary>
        public float3 TargetOffset
        {
            get => targetOffset;
            set
            {
                if (!math.all(math.isfinite(value)))
                    throw new ArgumentException("The target offset must be finite.", nameof(value));
                targetOffset = value;
                Changed();
            }
        }

        /// <summary>
        /// The offset, in the same frame, that the steps have asked for so far. It is kept on the CPU (no readback): a step in which the group did not move on the GPU, because the frame body is not connected to
        /// the master any more, still counts. It reaches <see cref="TargetOffset"/> exactly.
        /// </summary>
        public float3 Offset { get; internal set; }

        /// <summary>The most the group is moved per second, in meters; above zero, infinity allowed (the whole offset in the next step). A step moves it by at most <c>MaxSpeed * dt</c>.</summary>
        public float MaxSpeed
        {
            get => maxSpeed;
            set
            {
                if (!(value > 0f))
                    throw new ArgumentException("The speed must be above zero (infinity is allowed).", nameof(value));
                maxSpeed = value;
            }
        }

        /// <summary>True when <see cref="Offset"/> is <see cref="TargetOffset"/>.</summary>
        public bool IsDone => math.all(Offset == targetOffset);

        internal override bool HasWork => !IsDone;

        /// <summary>Counts from here: <see cref="Offset"/> and <see cref="TargetOffset"/> become 0, so the next target is relative to where the group is now (the group is not moved).</summary>
        public void Restart()
        {
            Offset = float3.zero;
            targetOffset = float3.zero;
            Changed();
        }

        /// <summary>The body whose frame the offset is given in; <see cref="BodyHandle.Invalid"/>: world space.</summary>
        public BodyHandle FrameBody => frameBody;

        internal override bool Plan(float dt, AvbdGroupRotator rotator)
        {
            stepOffset = float3.zero;
            float3 remaining = targetOffset - Offset;
            if (math.all(remaining == float3.zero) || !connectivity.HasObject || (frameBody.IsValid && !rotator.IsAlive(frameBody)))
                return false;
            float length = math.length(remaining);
            if (length <= Tolerance)
            {
                Offset = targetOffset;
                return false;
            }

            float limit = maxSpeed * dt; // infinity stays infinity
            if (length <= limit)
            {
                stepOffset = remaining;
                Offset = targetOffset;
            }
            else
            {
                stepOffset = remaining * (limit / length);
                Offset += stepOffset;
            }
            return true;
        }

        internal override void Apply(AvbdGroupRotator rotator)
        {
            rotator.TranslateConnectedSet(connectivity, set, frameBody, stepOffset, Options);
        }
    }

    /// <summary>
    /// A move of a group to an absolute position that <see cref="AvbdGroupRotationDriver"/> carries out in every step while it is <see cref="Enabled"/>: the group is moved by the offset that takes a point of a
    /// reference body (a master voxel) to <see cref="TargetPosition"/> in world space, from the pose the body has then (<see cref="AvbdGroupRotator.MoveToConnectedSet"/>), at most <see cref="MaxSpeed"/> meters per second.
    /// There is no "done": the target is a position, not an amount, and the GPU knows where the body is, not the CPU, so the drive does the same every step (nothing to do when the body is there) until it is
    /// disabled. A body that something pushed away is brought back. Made by <see cref="AvbdGroupRotationDriver.AddMoveToDrive"/>; it starts disabled.
    /// </summary>
    public sealed class GroupMoveToDrive : GroupDrive
    {
        internal readonly BodyHandle referenceBody;
        internal readonly float3 referenceLocal;
        float3 targetPosition;
        float maxSpeed;
        bool enabled;
        float stepLimit;

        internal GroupMoveToDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle referenceBody, float3 referenceLocal, float maxSpeed, GroupStartPose startPose)
            : base(connectivity, set, startPose)
        {
            this.referenceBody = referenceBody;
            this.referenceLocal = referenceLocal;
            this.maxSpeed = maxSpeed;
        }

        internal override bool HasWork => enabled;

        internal override bool Plan(float dt, AvbdGroupRotator rotator)
        {
            stepLimit = maxSpeed * dt; // infinity stays infinity
            return enabled && connectivity.HasObject && rotator.IsAlive(referenceBody);
        }

        internal override void Apply(AvbdGroupRotator rotator)
        {
            rotator.MoveToConnectedSet(connectivity, set, referenceBody, referenceLocal, targetPosition, stepLimit, Options);
        }

        /// <summary>Where the reference point of the reference body should be, in world space. Set it before the step: it is read when the step moves the group.</summary>
        public float3 TargetPosition
        {
            get => targetPosition;
            set
            {
                if (!math.all(math.isfinite(value)))
                    throw new ArgumentException("The target must be finite.", nameof(value));
                targetPosition = value;
            }
        }

        /// <summary>The most the group is moved per second, in meters; above zero, infinity allowed (the whole way in one step). A step moves it by at most <c>MaxSpeed * dt</c>.</summary>
        public float MaxSpeed
        {
            get => maxSpeed;
            set
            {
                if (!(value > 0f))
                    throw new ArgumentException("The speed must be above zero (infinity is allowed).", nameof(value));
                maxSpeed = value;
            }
        }

        /// <summary>Whether the steps move the group to the target. False (the default): they do nothing, and the driver does not listen to the solver for this drive.</summary>
        public bool Enabled
        {
            get => enabled;
            set
            {
                enabled = value;
                Changed();
            }
        }

        /// <summary>The body whose point is brought to the target.</summary>
        public BodyHandle ReferenceBody => referenceBody;
    }

    /// <summary>
    /// A turn of a group to an absolute orientation, as <see cref="GroupMoveToDrive"/> is a move: while <see cref="Enabled"/> every step turns the group about a point of a reference body (a master voxel, which stays where it is)
    /// by the rotation that takes the orientation the body has then to <see cref="TargetRotation"/> in world space, the short way round, at most <see cref="MaxAngularSpeed"/> radians per second
    /// (<see cref="AvbdGroupRotator.RotateToConnectedSet"/>). No "done". Made by <see cref="AvbdGroupRotationDriver.AddRotateToDrive"/>; it starts disabled.
    /// </summary>
    public sealed class GroupRotateToDrive : GroupDrive
    {
        internal readonly BodyHandle referenceBody;
        internal readonly float3 pivotLocal;
        quaternion targetRotation = quaternion.identity;
        float maxAngularSpeed;
        bool enabled;
        float stepLimit;

        internal GroupRotateToDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle referenceBody, float3 pivotLocal, float maxAngularSpeed, GroupStartPose startPose)
            : base(connectivity, set, startPose)
        {
            this.referenceBody = referenceBody;
            this.pivotLocal = pivotLocal;
            this.maxAngularSpeed = maxAngularSpeed;
        }

        internal override bool HasWork => enabled;

        internal override bool Plan(float dt, AvbdGroupRotator rotator)
        {
            stepLimit = maxAngularSpeed * dt;
            return enabled && connectivity.HasObject && rotator.IsAlive(referenceBody);
        }

        internal override void Apply(AvbdGroupRotator rotator)
        {
            rotator.RotateToConnectedSet(connectivity, set, referenceBody, pivotLocal, targetRotation, stepLimit, Options);
        }

        /// <summary>The orientation the reference body should have, in world space (normalized when it is used).</summary>
        public quaternion TargetRotation
        {
            get => targetRotation;
            set
            {
                if (!math.all(math.isfinite(value.value)) || !(math.lengthsq(value.value) > 0f))
                    throw new ArgumentException("The target orientation must be finite and not zero.", nameof(value));
                targetRotation = value;
            }
        }

        /// <summary>The most the group is turned per second, in radians; above zero, infinity allowed.</summary>
        public float MaxAngularSpeed
        {
            get => maxAngularSpeed;
            set
            {
                if (!(value > 0f))
                    throw new ArgumentException("The speed must be above zero (infinity is allowed).", nameof(value));
                maxAngularSpeed = value;
            }
        }

        /// <summary>Whether the steps turn the group to the target. False (the default): they do nothing.</summary>
        public bool Enabled
        {
            get => enabled;
            set
            {
                enabled = value;
                Changed();
            }
        }

        /// <summary>The body whose orientation is brought to the target, and whose point is the center of the turn.</summary>
        public BodyHandle ReferenceBody => referenceBody;
    }

    /// <summary>
    /// Turns and moves groups of bodies a little in every step of an <see cref="AvbdSolver"/>, inside the step: between the last solve and the velocity update (<see cref="AvbdSolver.BeforeVelocityUpdate"/>),
    /// with the start pose of the bodies handled as each drive says (<see cref="GroupStartPose"/>, <see cref="GroupStartPose.Keep"/> by default). With it left alone the velocity update derives the linear and angular velocity of every turned body from the
    /// whole move of the step, the turn included, so the voxels of a plate leave the step moving the way they turned, and the next step carries that motion on (inertia), pushes on what the plate
    /// touches and loads the joints that hold it.
    /// <para>
    /// Many groups can be driven at once (several airplanes, each with an <see cref="AvbdConnectivity"/> of its own and a drive for each of its plates): every drive has its own target, its own
    /// speed limit and its own set, and they are applied one after the other with the same scratch bit allocator as <see cref="AvbdGroupRotator.RotateAll"/>, so groups that do not share bodies do not
    /// affect each other, and groups that do are turned in the order in which the drives were added.
    /// </para>
    /// <para>
    /// In every step that has something to move for an <see cref="AvbdConnectivity"/>, its <see cref="AvbdConnectivity.Refresh"/> runs first, after the solve of that step (so the joints that
    /// the step broke are already counted), and the marks it makes are used by that step's rotations and translations only: they are never older than the step. The <b>Refresh runs once per connectivity
    /// per step, however many drives of either kind use it</b>: a group that is turned and moved in the same step, or two plates of one airplane, share it. A step with nothing to move (every drive of an
    /// object has reached its target) runs no dispatch of the driver. A <c>Refresh</c> is one small dispatch (the islands are found once per step by the solver, for all the connectivities and for sleeping, so that nothing is computed twice) and each moved plate adds 5 (a rotation) or
    /// 4 to 5 (a translation: select, offset, joints if the set has any, move, clear), per step. The drives are applied in the order in which they were added, so a group that has both is turned and moved in that order.
    /// </para>
    /// <para>
    /// Not compiled, run or measured (no Unity or GPU where this was written).
    /// </para>
    /// </summary>
    public sealed class AvbdGroupRotationDriver : IDisposable
    {
        readonly AvbdSolver solver;
        readonly AvbdGroupRotator rotator;
        readonly List<GroupDrive> drives = new List<GroupDrive>();
        readonly List<AvbdConnectivity> refreshed = new List<AvbdConnectivity>();
        bool[] active = new bool[8];
        bool subscribed;
        bool disposed;

        /// <param name="solver">The solver whose steps turn the groups.</param>
        /// <param name="rotator">The rotator for the same bodies and constraints that does the turning; it must outlive the driver (or the driver must be disposed first).</param>
        public AvbdGroupRotationDriver(AvbdSolver solver, AvbdGroupRotator rotator)
        {
            this.solver = solver ?? throw new ArgumentNullException(nameof(solver));
            this.rotator = rotator ?? throw new ArgumentNullException(nameof(rotator));
        }

        /// <summary>The drives that were added and not removed.</summary>
        public int DriveCount => drives.Count;

        /// <summary>
        /// Adds a rotation of the bodies of a set about an axis fixed to a pivot body: the pivot point is <paramref name="pivotLocal"/> and the axis <paramref name="axisLocal"/>, both in the frame of the pivot
        /// body, as for <see cref="AvbdGroupRotator.RotateConnectedSetAboutLocalAxis"/>. Only the bodies of the set that the connectivity marks as joined to its master turn (a plate that has broken off the
        /// airplane stays where it is), and nothing turns while the pivot body is not marked. The drive starts at angle 0 with target 0: set <see cref="GroupRotationDrive.TargetAngle"/>.
        /// </summary>
        /// <param name="maxAngularSpeed">Radians per second at most; above zero, <see cref="float.PositiveInfinity"/> for no limit.</param>
        /// <param name="startPose">What the turn does with the start pose of the bodies: <see cref="GroupStartPose.Keep"/> (the default): the turn gives them velocity; <see cref="GroupStartPose.Reset"/>: a jump, and they leave the step at rest; <see cref="GroupStartPose.Shift"/>: no velocity from the turn, none taken away.</param>
        public GroupRotationDrive AddDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float maxAngularSpeed, GroupStartPose startPose = GroupStartPose.Keep)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotationDriver));
            if (connectivity == null)
                throw new ArgumentNullException(nameof(connectivity));
            if (set == null)
                throw new ArgumentNullException(nameof(set));
            if (!ReferenceEquals(set.owner, rotator))
                throw new ArgumentException("The set is for another rotator.", nameof(set));
            if (!math.all(math.isfinite(axisLocal)) || !(math.lengthsq(axisLocal) > 0f))
                throw new ArgumentException("The axis must be finite and not zero.", nameof(axisLocal));
            if (!math.all(math.isfinite(pivotLocal)))
                throw new ArgumentException("The pivot point must be finite.", nameof(pivotLocal));
            if (!pivotBody.IsValid || !rotator.IsAlive(pivotBody))
                throw new ArgumentException("The pivot body is invalid or stale.", nameof(pivotBody));
            if (!(maxAngularSpeed > 0f))
                throw new ArgumentException("The speed must be above zero (infinity is allowed).", nameof(maxAngularSpeed));

            var drive = new GroupRotationDrive(connectivity, set, pivotBody, pivotLocal, math.normalize(axisLocal), maxAngularSpeed, startPose) { owner = this };
            drives.Add(drive);
            return drive;
        }

        /// <summary>
        /// Adds a translation of the bodies of a set: along a vector given in the frame of <paramref name="frameBody"/> (turned by the rotation that body has when the step moves the group, so a slide fixed to the
        /// aircraft moves with it), as for <see cref="AvbdGroupRotator.TranslateConnectedSet"/>; with no frame body (<see cref="BodyHandle.Invalid"/>) in world space. Only the bodies of the set that the connectivity
        /// marks as joined to its master move, and nothing moves while the frame body is not marked. The drive starts at offset 0 with target 0: set <see cref="GroupTranslationDrive.TargetOffset"/>.
        /// </summary>
        /// <param name="maxSpeed">Meters per second at most; above zero, <see cref="float.PositiveInfinity"/> for no limit.</param>
        /// <param name="startPose">What the move does with the start pose of the bodies (see <see cref="GroupStartPose"/>); <see cref="GroupStartPose.Keep"/> by default: the move gives them velocity.</param>
        public GroupTranslationDrive AddTranslationDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle frameBody, float maxSpeed, GroupStartPose startPose = GroupStartPose.Keep)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotationDriver));
            if (connectivity == null)
                throw new ArgumentNullException(nameof(connectivity));
            if (set == null)
                throw new ArgumentNullException(nameof(set));
            if (!ReferenceEquals(set.owner, rotator))
                throw new ArgumentException("The set is for another rotator.", nameof(set));
            if (frameBody.IsValid && !rotator.IsAlive(frameBody))
                throw new ArgumentException("The frame body is stale.", nameof(frameBody));
            if (!(maxSpeed > 0f))
                throw new ArgumentException("The speed must be above zero (infinity is allowed).", nameof(maxSpeed));

            var drive = new GroupTranslationDrive(connectivity, set, frameBody, maxSpeed, startPose) { owner = this };
            drives.Add(drive);
            return drive;
        }

        /// <summary>
        /// Adds a move of the bodies of a set to an absolute position: while the drive is <see cref="GroupMoveToDrive.Enabled"/>, every step moves the set by the offset that takes the point
        /// <paramref name="referenceLocal"/> of <paramref name="referenceBody"/> to <see cref="GroupMoveToDrive.TargetPosition"/> (see <see cref="AvbdGroupRotator.MoveToConnectedSet"/>). Only the bodies of the set that the connectivity
        /// marks move, and nothing moves while the reference body is not marked. Starts disabled, with the target at the origin: set the target, then enable it.
        /// </summary>
        /// <param name="maxSpeed">Meters per second at most; above zero, <see cref="float.PositiveInfinity"/> for no limit.</param>
        public GroupMoveToDrive AddMoveToDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle referenceBody, float3 referenceLocal, float maxSpeed, GroupStartPose startPose = GroupStartPose.Keep)
        {
            CheckAbsolute(connectivity, set, referenceBody, referenceLocal, maxSpeed, nameof(maxSpeed));
            var drive = new GroupMoveToDrive(connectivity, set, referenceBody, referenceLocal, maxSpeed, startPose) { owner = this };
            drives.Add(drive);
            return drive;
        }

        /// <summary>
        /// Adds a turn of the bodies of a set to an absolute orientation of the reference body, about the point <paramref name="pivotLocal"/> of its frame (see <see cref="AvbdGroupRotator.RotateToConnectedSet"/>);
        /// otherwise as <see cref="AddMoveToDrive"/>. Starts disabled, with the target at the identity.
        /// </summary>
        /// <param name="maxAngularSpeed">Radians per second at most; above zero, <see cref="float.PositiveInfinity"/> for no limit.</param>
        public GroupRotateToDrive AddRotateToDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle referenceBody, float3 pivotLocal, float maxAngularSpeed, GroupStartPose startPose = GroupStartPose.Keep)
        {
            CheckAbsolute(connectivity, set, referenceBody, pivotLocal, maxAngularSpeed, nameof(maxAngularSpeed));
            var drive = new GroupRotateToDrive(connectivity, set, referenceBody, pivotLocal, maxAngularSpeed, startPose) { owner = this };
            drives.Add(drive);
            return drive;
        }

        void CheckAbsolute(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle referenceBody, float3 local, float speed, string speedName)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotationDriver));
            if (connectivity == null)
                throw new ArgumentNullException(nameof(connectivity));
            if (set == null)
                throw new ArgumentNullException(nameof(set));
            if (!ReferenceEquals(set.owner, rotator))
                throw new ArgumentException("The set is for another rotator.", nameof(set));
            if (!math.all(math.isfinite(local)))
                throw new ArgumentException("The reference point must be finite.");
            if (!referenceBody.IsValid || !rotator.IsAlive(referenceBody))
                throw new ArgumentException("The reference body is invalid or stale.", nameof(referenceBody));
            if (!(speed > 0f))
                throw new ArgumentException("The speed must be above zero (infinity is allowed).", speedName);
        }

        /// <summary>Stops a drive: the group stays where it is. Safe to call more than once, and for a drive of another driver (nothing happens).</summary>
        public void RemoveDrive(GroupDrive drive)
        {
            if (drive == null || drive.removed)
                return;
            if (drives.Remove(drive))
            {
                drive.removed = true;
                drive.owner = null;
                UpdateSubscription();
            }
        }

        // The driver listens to the solver only while a drive has something left to turn: with a handler on the event the solver does not run its tail on the async queue
        // (AvbdSolver.BeforeVelocityUpdate), so an idle driver must not cost that.
        internal void UpdateSubscription()
        {
            if (disposed)
                return;
            bool needed = false;
            for (int i = 0; i < drives.Count && !needed; i++)
                needed = drives[i].HasWork;
            if (needed == subscribed)
                return;
            subscribed = needed;
            if (needed)
                solver.BeforeVelocityUpdate += OnBeforeVelocityUpdate;
            else
                solver.BeforeVelocityUpdate -= OnBeforeVelocityUpdate;
        }

        void OnBeforeVelocityUpdate()
        {
            int count = drives.Count;
            if (count == 0)
            {
                UpdateSubscription();
                return;
            }

            float dt = solver.Settings.dt;
            if (active.Length < count)
                active = new bool[Math.Max(count, active.Length * 2)];

            // What every drive moves in this step.
            bool any = false;
            for (int i = 0; i < count; i++)
            {
                active[i] = drives[i].Plan(dt, rotator);
                any |= active[i];
            }
            if (!any)
            {
                UpdateSubscription();
                return;
            }

            // The marks of the state the step ended in: the solve is over, so the joints that broke in it count. Each connectivity is refreshed once, for the rotations and the translations alike.
            refreshed.Clear();
            for (int i = 0; i < count; i++)
            {
                if (active[i] && !refreshed.Contains(drives[i].connectivity))
                {
                    drives[i].connectivity.Refresh();
                    refreshed.Add(drives[i].connectivity);
                }
            }
            for (int i = 0; i < count; i++)
            {
                if (active[i])
                    drives[i].Apply(rotator);
            }
            UpdateSubscription(); // the drives that reached their target need no more steps
        }

        /// <summary>Stops listening to the solver. The drives are dropped; the sets, the connectivities and the rotator belong to the caller. Safe to call more than once.</summary>
        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            if (subscribed)
                solver.BeforeVelocityUpdate -= OnBeforeVelocityUpdate;
            subscribed = false;
            for (int i = 0; i < drives.Count; i++)
            {
                drives[i].removed = true;
                drives[i].owner = null;
            }
            drives.Clear();
        }
    }
}
