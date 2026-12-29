using System;
using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    public enum GroupStartPose
    {
        Reset,

        Keep,

        Shift,
    }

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

        public GroupStartPose StartPose => startPose;

        internal abstract bool HasWork { get; }

        internal abstract bool Plan(float dt, AvbdGroupRotator rotator);

        internal abstract void Apply(AvbdGroupRotator rotator);

        internal void Changed()
        {
            if (owner != null)
                owner.UpdateSubscription();
        }

        internal GroupRotateOptions Options => startPose == GroupStartPose.Keep ? GroupRotateOptions.KeepStart : startPose == GroupStartPose.Shift ? GroupRotateOptions.ShiftStart : GroupRotateOptions.None;
    }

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

        const float Tolerance = 1e-6f;

        internal override bool Plan(float dt, AvbdGroupRotator rotator)
        {
            stepAngle = 0f;
            float remaining = targetAngle - Angle;
            if (remaining == 0f || !connectivity.HasObject || !rotator.IsAlive(pivotBody))
                return false;
            if (math.abs(remaining) <= Tolerance)
            {
                Angle = targetAngle;
                return false;
            }

            float limit = maxAngularSpeed * dt;
            if (math.abs(remaining) <= limit)
            {
                stepAngle = remaining;
                Angle = targetAngle;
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

        public float Angle { get; internal set; }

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

        public bool IsDone => Angle == targetAngle;

        internal override bool HasWork => !IsDone;

        public void Restart()
        {
            Angle = 0f;
            targetAngle = 0f;
            Changed();
        }

        public BodyHandle PivotBody => pivotBody;
    }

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

        const float Tolerance = 1e-7f;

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

        public float3 Offset { get; internal set; }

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

        public bool IsDone => math.all(Offset == targetOffset);

        internal override bool HasWork => !IsDone;

        public void Restart()
        {
            Offset = float3.zero;
            targetOffset = float3.zero;
            Changed();
        }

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

            float limit = maxSpeed * dt;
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
            stepLimit = maxSpeed * dt;
            return enabled && connectivity.HasObject && rotator.IsAlive(referenceBody);
        }

        internal override void Apply(AvbdGroupRotator rotator)
        {
            rotator.MoveToConnectedSet(connectivity, set, referenceBody, referenceLocal, targetPosition, stepLimit, Options);
        }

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

        public bool Enabled
        {
            get => enabled;
            set
            {
                enabled = value;
                Changed();
            }
        }

        public BodyHandle ReferenceBody => referenceBody;
    }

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

        public bool Enabled
        {
            get => enabled;
            set
            {
                enabled = value;
                Changed();
            }
        }

        public BodyHandle ReferenceBody => referenceBody;
    }

    public sealed class AvbdGroupRotationDriver : IDisposable
    {
        readonly AvbdSolver solver;
        readonly AvbdGroupRotator rotator;
        readonly List<GroupDrive> drives = new List<GroupDrive>();
        readonly List<AvbdConnectivity> refreshed = new List<AvbdConnectivity>();
        bool[] active = new bool[8];
        bool subscribed;
        bool disposed;

        public AvbdGroupRotationDriver(AvbdSolver solver, AvbdGroupRotator rotator)
        {
            this.solver = solver ?? throw new ArgumentNullException(nameof(solver));
            this.rotator = rotator ?? throw new ArgumentNullException(nameof(rotator));
        }

        public int DriveCount => drives.Count;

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

        public GroupMoveToDrive AddMoveToDrive(AvbdConnectivity connectivity, GroupRotateSet set, BodyHandle referenceBody, float3 referenceLocal, float maxSpeed, GroupStartPose startPose = GroupStartPose.Keep)
        {
            CheckAbsolute(connectivity, set, referenceBody, referenceLocal, maxSpeed, nameof(maxSpeed));
            var drive = new GroupMoveToDrive(connectivity, set, referenceBody, referenceLocal, maxSpeed, startPose) { owner = this };
            drives.Add(drive);
            return drive;
        }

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
            UpdateSubscription();
        }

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
