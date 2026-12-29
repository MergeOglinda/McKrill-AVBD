using System;
using System.Collections.Generic;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    [Flags]
    public enum GroupRotateOptions : uint
    {
        None = 0,

        AxisInPivotFrame = 1u << 1,

        OnlyConnected = 1u << 2,

        KeepStart = 1u << 3,

        ShiftStart = 1u << 4,
    }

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

        public bool IsEmpty => isEmpty;

        public int JointCount => jointCount;

        public void Dispose()
        {
            bitmap?.Release();
            bitmap = null;
            joints?.Release();
            joints = null;
        }
    }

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

    public sealed class AvbdGroupRotator : IDisposable
    {
        readonly AvbdBodyBuffers bodies;
        readonly AvbdConstraintBuffers constraints;
        readonly GroupBitAllocator bits;
        readonly Cs shader;
        const GroupRotateOptions StartPoseOptions = GroupRotateOptions.KeepStart | GroupRotateOptions.ShiftStart;

        static int MoveKernel(GroupRotateOptions options, int reset, int keep, int shift)
        {
            return (options & GroupRotateOptions.KeepStart) != 0 ? keep : (options & GroupRotateOptions.ShiftStart) != 0 ? shift : reset;
        }

        static float Finite(float limit) => float.IsPositiveInfinity(limit) || limit > 1e30f ? 1e30f : limit;

        static void CheckStartPose(GroupRotateOptions options)
        {
            if ((options & StartPoseOptions) == StartPoseOptions)
                throw new ArgumentException("KeepStart and ShiftStart cannot be used together.", nameof(options));
        }

        readonly int selectKernel;
        readonly int resolveKernel;
        readonly int resolveToKernel;
        readonly int patchKernel;
        readonly int rotateKernel;
        readonly int rotateKeepStartKernel;
        readonly int rotateShiftStartKernel;
        readonly int resolveOffsetKernel;
        readonly int resolveOffsetToKernel;
        readonly int patchTranslateKernel;
        readonly int translateKernel;
        readonly int translateKeepStartKernel;
        readonly int translateShiftStartKernel;
        readonly int clearKernel;
        readonly HashSet<int> listed = new HashSet<int>();
        GraphicsBuffer bitmap;
        GraphicsBuffer pivot;
        GraphicsBuffer jointList;
        GraphicsBuffer noMarks;
        GraphicsBuffer noHot;
        GraphicsBuffer noCold;
        uint[] jointStaging = new uint[0];
        bool warnedAngular;
        bool disposed;

        static readonly int BitmapId = Shader.PropertyToID("_RotateBitmap");
        static readonly int JointsId = Shader.PropertyToID("_RotateJoints");
        static readonly int PivotId = Shader.PropertyToID("_RotatePivot");
        static readonly int MarksId = Shader.PropertyToID("_RotateMarks");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");
        static readonly int PlasticHotId = Shader.PropertyToID("_PlasticHot");
        static readonly int PlasticColdId = Shader.PropertyToID("_PlasticCold");
        static readonly int QuatId = Shader.PropertyToID("_RotateQuat");
        static readonly int LocalId = Shader.PropertyToID("_RotateLocal");
        static readonly int ControlId = Shader.PropertyToID("_RotateControl");
        static readonly int JointControlId = Shader.PropertyToID("_RotateJointControl");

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

        public bool ValidateInput { get; set; }

        public GroupBitAllocator Bits => bits;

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
                bits.Release(bit);
            }
        }

        public void Rotate(BodySelection group, BodyHandle pivotBody, float3 pivotLocal, float3 axis, float angle, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (!math.all(math.isfinite(axis)) || !(math.lengthsq(axis) > 0f))
                throw new ArgumentException("The axis must be finite and not zero.", nameof(axis));
            if (!math.isfinite(angle))
                throw new ArgumentException("The angle must be finite.", nameof(angle));
            Rotate(group, pivotBody, pivotLocal, quaternion.AxisAngle(math.normalize(axis), angle), joints, options);
        }

        public void Translate(BodySelection group, float3 offset, IReadOnlyList<int> joints = null, GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            CheckTranslateInput(group, offset, BodyHandle.Invalid, nameof(offset));
            TranslateCore(group, null, BodyHandle.Invalid, offset, joints, options & StartPoseOptions, null);
        }

        public void TranslateConnected(AvbdConnectivity connectivity, BodySelection group, BodyHandle frameBody, float3 offsetLocal, IReadOnlyList<int> joints = null,
            GroupRotateOptions options = GroupRotateOptions.None)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdGroupRotator));
            CheckConnectivity(connectivity);
            CheckTranslateInput(group, offsetLocal, frameBody, nameof(offsetLocal));
            TranslateCore(group, null, frameBody, offsetLocal, joints, options & StartPoseOptions, connectivity);
        }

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
                bodies.ApplyEdits();
            int count = bodies.HighWaterMark;
            if (count <= 0)
                return;

            if (set != null)
                EnsureBuffers(0);
            else
                UploadCall(group, joints, jointCount);

            if (frameBody.IsValid && !absolute)
                options |= GroupRotateOptions.AxisInPivotFrame;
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

        void SubmitTranslate(GraphicsBuffer bitmap, GraphicsBuffer jointList, BodyHandle frameBody, float3 offset, int jointCount, GroupRotateOptions options, uint bit, int count, AvbdConnectivity connectivity, bool absolute = false, float3 target = default, float limit = 0f)
        {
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
                shader.SetBuffer(patchTranslateKernel, PlasticHotId, plastic ? constraints.PlasticHotBuffer : noHot);
                shader.SetBuffer(patchTranslateKernel, PlasticColdId, plastic ? constraints.PlasticColdBuffer : noCold);
                AvbdDispatch.Linear(shader, patchTranslateKernel, jointCount);
            }
            AvbdDispatch.Linear(shader, moveKernel, count);
            AvbdDispatch.Linear(shader, clearKernel, count);
        }

        internal bool IsAlive(BodyHandle handle) => bodies.IsAlive(handle);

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
                bodies.ApplyEdits();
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

        void SubmitBuffers(GraphicsBuffer bitmap, GraphicsBuffer jointList, BodyHandle pivotBody, float3 pivotLocal, float4 q, int jointCount, GroupRotateOptions options, uint bit, int count, AvbdConnectivity connectivity, bool absolute = false, float limit = 0f)
        {
            shader.SetVector(QuatId, new Vector4(q.x, q.y, q.z, q.w));
            shader.SetVector(LocalId, new Vector4(pivotLocal.x, pivotLocal.y, pivotLocal.z, absolute ? Finite(limit) : 0f));
            shader.SetInts(ControlId, (int)bit, (int)options, pivotBody.Slot, bodies.Capacity);
            bool plastic = constraints != null && constraints.PlasticHotBuffer != null;
            shader.SetInts(JointControlId, jointCount, plastic ? 1 : 0, constraints != null ? constraints.RecordCount : 0, 0);
            int resolve = absolute ? resolveToKernel : resolveKernel;

            GraphicsBuffer marks = connectivity != null ? connectivity.Marks : noMarks;
            bodies.BindTo(shader, selectKernel);
            shader.SetBuffer(selectKernel, BitmapId, bitmap);
            shader.SetBuffer(selectKernel, MarksId, marks);
            bodies.BindTo(shader, resolve);
            shader.SetBuffer(resolve, PivotId, pivot);
            shader.SetBuffer(resolve, MarksId, marks);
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
                shader.SetBuffer(patchKernel, PlasticHotId, plastic ? constraints.PlasticHotBuffer : noHot);
                shader.SetBuffer(patchKernel, PlasticColdId, plastic ? constraints.PlasticColdBuffer : noCold);
                AvbdDispatch.Linear(shader, patchKernel, jointCount);
            }
            AvbdDispatch.Linear(shader, moveKernel, count);
            AvbdDispatch.Linear(shader, clearKernel, count);
        }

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
                    continue;
                ConstraintFlags flags = ConstraintFlagLayout.FlagsOf(r.ident.z);
                bool angularRow = (flags & ConstraintFlags.HardAngular) != 0 || r.anchorB.w > 0f;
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
                pivot = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 2, 4 * sizeof(float));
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
