using System;
using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    /// <summary>
    /// A rotation that <see cref="AvbdGroupRotationDriver"/> carries out a little in every step: a group of bodies (a <see cref="GroupRotateSet"/>, the plate of a wing, say) that is turned
    /// about an axis fixed to a pivot body until it has turned <see cref="TargetAngle"/>, at most <see cref="MaxAngularSpeed"/> radians per second. Made by <see cref="AvbdGroupRotationDriver.AddDrive"/>.
    /// </summary>
    public sealed class GroupRotationDrive
    {
        internal readonly AvbdConnectivity connectivity;
        internal readonly GroupRotateSet set;
        internal readonly BodyHandle pivotBody;
        internal readonly float3 pivotLocal;
        internal readonly float3 axisLocal;
        readonly bool keepStart;
        internal bool removed;
        internal AvbdGroupRotationDriver owner;
        float targetAngle;
        float maxAngularSpeed;

        internal GroupRotationDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float maxAngularSpeed, bool keepStart)
        {
            this.keepStart = keepStart;
            this.connectivity = connectivity;
            this.set = set;
            this.pivotBody = pivotBody;
            this.pivotLocal = pivotLocal;
            this.axisLocal = axisLocal;
            this.maxAngularSpeed = maxAngularSpeed;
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
                if (owner != null)
                    owner.UpdateSubscription();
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

        /// <summary>The pivot body of the rotation.</summary>
        public BodyHandle PivotBody => pivotBody;

        /// <summary>
        /// True (the default): the steps leave the start pose of the turned bodies alone (<see cref="GroupRotateOptions.KeepStart"/>, kernel <c>RotateBodiesWithVelocity</c>), so the velocity update gives them the
        /// velocity of the turn. False: the start pose follows the turn (kernel <c>RotateBodies</c>), the turn is a jump that no velocity records, and the bodies leave the step with the velocity the solve gave them.
        /// Fixed when the drive is made; drives of both kinds can be driven by one driver.
        /// </summary>
        public bool KeepStart => keepStart;
    }

    /// <summary>
    /// Turns groups of bodies a little in every step of an <see cref="AvbdSolver"/>, inside the step: between the last solve and the velocity update (<see cref="AvbdSolver.BeforeVelocityUpdate"/>),
    /// with the start pose of the bodies left alone (<see cref="GroupRotateOptions.KeepStart"/>). The velocity update then derives the linear and angular velocity of every turned body from the
    /// whole move of the step, the turn included, so the voxels of a plate leave the step moving the way they turned, and the next step carries that motion on (inertia), pushes on what the plate
    /// touches and loads the joints that hold it.
    /// <para>
    /// Many groups can be driven at once (several airplanes, each with an <see cref="AvbdConnectivity"/> of its own and a drive for each of its plates): every drive has its own target, its own
    /// speed limit and its own set, and they are applied one after the other with the same scratch bit allocator as <see cref="AvbdGroupRotator.RotateAll"/>, so groups that do not share bodies do not
    /// affect each other, and groups that do are turned in the order in which the drives were added.
    /// </para>
    /// <para>
    /// In every step that has something to turn for an <see cref="AvbdConnectivity"/>, its <see cref="AvbdConnectivity.Refresh"/> runs first, after the solve of that step (so the joints that
    /// the step broke are already counted), and the marks it makes are used by that step's rotations only: they are never older than the step. A step with nothing to turn (every drive of an
    /// object has reached its target) runs no dispatch of the driver. A <c>Refresh</c> is about 4 + 6 x <see cref="AvbdConnectivity.MaxIterations"/> small dispatches and each turned plate adds 5, per step.
    /// </para>
    /// <para>
    /// Not compiled, run or measured (no Unity or GPU where this was written).
    /// </para>
    /// </summary>
    public sealed class AvbdGroupRotationDriver : IDisposable
    {
        /// <summary>A target within this many radians of the angle is taken as reached (and the angle is set to it), without a turn: it spares the step its dispatches.</summary>
        const float Tolerance = 1e-6f;

        readonly AvbdSolver solver;
        readonly AvbdGroupRotator rotator;
        readonly List<GroupRotationDrive> drives = new List<GroupRotationDrive>();
        readonly List<AvbdConnectivity> refreshed = new List<AvbdConnectivity>();
        float[] stepAngles = new float[8];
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
        /// <param name="keepStart">True: the turn gives the bodies velocity (the start pose is left alone, see <see cref="GroupRotationDrive.KeepStart"/>). False: the turn is a jump without velocity.</param>
        public GroupRotationDrive AddDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float maxAngularSpeed, bool keepStart = true)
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

            var drive = new GroupRotationDrive(connectivity, set, pivotBody, pivotLocal, math.normalize(axisLocal), maxAngularSpeed, keepStart) { owner = this };
            drives.Add(drive);
            return drive;
        }

        /// <summary>Stops a drive: the group stays where it is. Safe to call more than once, and for a drive of another driver (nothing happens).</summary>
        public void RemoveDrive(GroupRotationDrive drive)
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
                needed = drives[i].Angle != drives[i].TargetAngle;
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
            if (stepAngles.Length < count)
                stepAngles = new float[Math.Max(count, stepAngles.Length * 2)];

            // What every drive turns in this step, and which connectivities need their marks for it (each is refreshed once).
            refreshed.Clear();
            bool any = false;
            for (int i = 0; i < count; i++)
            {
                GroupRotationDrive d = drives[i];
                stepAngles[i] = 0f;
                float remaining = d.TargetAngle - d.Angle;
                if (remaining == 0f || !d.connectivity.HasObject || !rotator.IsAlive(d.pivotBody))
                    continue;

                if (math.abs(remaining) <= Tolerance)
                {
                    d.Angle = d.TargetAngle; // nothing visible left: no dispatch for it
                    continue;
                }

                float limit = d.MaxAngularSpeed * dt; // infinity stays infinity
                if (math.abs(remaining) <= limit)
                {
                    stepAngles[i] = remaining;
                    d.Angle = d.TargetAngle; // reached exactly: no rounding left to chase in the next step
                }
                else
                {
                    stepAngles[i] = remaining > 0f ? limit : -limit;
                    d.Angle += stepAngles[i];
                }
                any = true;
            }
            if (!any)
            {
                UpdateSubscription();
                return;
            }

            // The marks of the state the step ended in: the solve is over, so the joints that broke in it count.
            for (int i = 0; i < count; i++)
            {
                if (stepAngles[i] != 0f && !refreshed.Contains(drives[i].connectivity))
                {
                    drives[i].connectivity.Refresh();
                    refreshed.Add(drives[i].connectivity);
                }
            }
            for (int i = 0; i < count; i++)
            {
                if (stepAngles[i] == 0f)
                    continue;
                GroupRotationDrive d = drives[i];
                rotator.RotateConnectedSetAboutLocalAxis(d.connectivity, d.set, d.pivotBody, d.pivotLocal, d.axisLocal, stepAngles[i], d.KeepStart ? GroupRotateOptions.KeepStart : GroupRotateOptions.None);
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
