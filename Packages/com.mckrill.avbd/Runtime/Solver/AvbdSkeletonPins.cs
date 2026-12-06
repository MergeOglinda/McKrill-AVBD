using System;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd
{
    /// <summary>
    /// How hard the pins of a skeleton's voxels pull each voxel to its target pose. Each pin is a plain implicit force, like a spring (see <see cref="ConstraintKind.Pin"/>): it grows with
    /// the distance, up to a limit, and acts on the voxel's center of mass. The values depend on the mass of a voxel: with a stiffness k a voxel of mass m that is held by its pin alone
    /// swings at a period of 2 pi sqrt(m / k), and sags by m g / k under gravity.
    /// </summary>
    [Serializable]
    public struct SkinPinSettings
    {
        /// <summary>Stiffness of the position row in N/m. 0 switches the row off. Finite.</summary>
        public float linearStiffness;

        /// <summary>The largest force the position row exerts, in N. A voxel that something else pushes harder than this (an explosion, a hit) leaves its target. +infinity or 0: no limit.</summary>
        public float maxForce;

        /// <summary>Stiffness of the rotation row in N m/rad. 0 switches the row off (the voxel is then free to turn). Finite.</summary>
        public float angularStiffness;

        /// <summary>The largest torque the rotation row exerts, in N m. +infinity or 0: no limit.</summary>
        public float maxTorque;
    }

    /// <summary>
    /// The voxels of a skinned body (a robot made of voxels, say) that follow a skeleton and still react to the world. Every voxel is an ordinary dynamic body: contacts, explosions,
    /// force fields and joints act on it as on any other, which is what sets it apart from a kinematic body, whose pose is simply set. What ties it to the skeleton is a pin
    /// (<see cref="AvbdConstraintBuffers.AddPin"/>): a force toward a target pose, with a finite stiffness and a limit, so that something strong enough (the blast of an explosion next to
    /// a leg) moves the voxel away from its target, and the voxel comes back when it stops.
    ///
    /// Every step, <see cref="Apply"/> runs the skinning kernel (AvbdSkin.compute), which computes the target pose of every voxel from the bone matrices (the matrix of a bone times the
    /// voxel's rest offset, blended over up to four bones with their weights) and writes it into the voxel's pin. Then the solver's step solves the voxels with the pins as constraints
    /// that connect no other body.
    ///
    /// Order of calls: add the voxels, <see cref="AvbdConstraintBuffers.Rebuild"/> (the pins must be on the GPU), <see cref="SetBoneMatrices(float4x4[])"/> and <see cref="Apply"/>, then
    /// <see cref="AvbdSolver.Step"/>; from then on <c>SetBoneMatrices</c> and <c>Apply</c> before every step that the skeleton moved in. A pin that was not applied keeps the last target (or
    /// the rest pose before the first apply), so the voxels hold the pose of the last application.
    /// </summary>
    public sealed class AvbdSkeletonPins : IDisposable
    {
        readonly AvbdConstraintBuffers constraints;
        readonly ComputeShader shader;
        readonly int skinKernel;
        readonly int boneCount;
        readonly SkinVoxelRecord[] voxels;
        readonly float4x4[] identityBones;
        GraphicsBuffer voxelBuffer;
        GraphicsBuffer boneBuffer;
        int voxelCount;
        int uploadedVoxels;
        int highestPin = -1;
        bool disposed;

        static readonly int VoxelsId = Shader.PropertyToID("_SkinVoxels");
        static readonly int BonesId = Shader.PropertyToID("_SkinBones");
        static readonly int ConstraintsId = Shader.PropertyToID("_Constraints");

        /// <param name="constraints">Where the pins are added. Its solver must step the bodies of the voxels.</param>
        /// <param name="boneCount">Number of bones of the skeleton: the length of the array of matrices that <see cref="SetBoneMatrices(float4x4[])"/> takes.</param>
        /// <param name="voxelCapacity">Most voxels that will be added.</param>
        /// <param name="settings">The pins of all voxels. A voxel can have its own (<see cref="AddVoxel(BodyHandle, float3, quaternion, int, in SkinPinSettings)"/>).</param>
        public AvbdSkeletonPins(AvbdConstraintBuffers constraints, int boneCount, int voxelCapacity, SkinPinSettings settings, AvbdShaderSet shaderSet = null)
        {
            this.constraints = constraints ?? throw new ArgumentNullException(nameof(constraints));
            if (boneCount < 1 || boneCount > SkinRecordStrides.MaxBones)
                throw new ArgumentOutOfRangeException(nameof(boneCount), "A skeleton has 1 to " + SkinRecordStrides.MaxBones + " bones.");
            if (voxelCapacity < 1)
                throw new ArgumentOutOfRangeException(nameof(voxelCapacity), "The capacity must be at least 1.");
            Settings = settings;
            this.boneCount = boneCount;

            AvbdShaderSet shaders = shaderSet != null ? shaderSet : AvbdShaderSet.Load();
            if (shaders == null)
                throw new InvalidOperationException("The AvbdShaderSet asset was not found.");
            shader = shaders.Skin != null ? shaders.Skin : throw new InvalidOperationException("The AvbdShaderSet has no skinning shader.");
            skinKernel = shader.FindKernel("Skin");

            voxels = new SkinVoxelRecord[voxelCapacity];
            voxelBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, voxelCapacity, SkinRecordStrides.Voxel);
            boneBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, boneCount, SkinRecordStrides.Bone);
            identityBones = new float4x4[boneCount];
            for (int i = 0; i < boneCount; i++)
                identityBones[i] = float4x4.identity;
            boneBuffer.SetData(identityBones); // until the first SetBoneMatrices the skeleton is in its rest pose
        }

        /// <summary>The settings of the pins of the voxels added without their own.</summary>
        public SkinPinSettings Settings { get; set; }

        /// <summary>Voxels added so far.</summary>
        public int VoxelCount => voxelCount;

        /// <summary>Number of bones of the skeleton.</summary>
        public int BoneCount => boneCount;

        /// <summary>The record of voxel <paramref name="index"/> as the kernel reads it. For the tests, which run the oracle on it.</summary>
        internal SkinVoxelRecord VoxelRecord(int index) => voxels[index];

        /// <summary>Adds a voxel that one bone moves, with the pin settings of <see cref="Settings"/>. See <see cref="AddVoxel(BodyHandle, float3, quaternion, ReadOnlySpan{int}, ReadOnlySpan{float}, in SkinPinSettings)"/>.</summary>
        public int AddVoxel(BodyHandle body, float3 restPosition, quaternion restRotation, int bone)
        {
            return AddVoxel(body, restPosition, restRotation, bone, Settings);
        }

        /// <summary>Adds a voxel that one bone moves, with its own pin settings.</summary>
        public int AddVoxel(BodyHandle body, float3 restPosition, quaternion restRotation, int bone, in SkinPinSettings settings)
        {
            ReadOnlySpan<int> bones = stackalloc int[1] { bone };
            ReadOnlySpan<float> weights = stackalloc float[1] { 1f };
            return AddVoxel(body, restPosition, restRotation, bones, weights, settings);
        }

        /// <summary>Adds a voxel that several bones move, with the pin settings of <see cref="Settings"/>.</summary>
        public int AddVoxel(BodyHandle body, float3 restPosition, quaternion restRotation, ReadOnlySpan<int> bones, ReadOnlySpan<float> weights)
        {
            return AddVoxel(body, restPosition, restRotation, bones, weights, Settings);
        }

        /// <summary>
        /// Adds a voxel: pins <paramref name="body"/> (an ordinary dynamic body, spawned at the pose it has when the skeleton is posed as the first <see cref="Apply"/> will pose it) to the
        /// target pose that the skeleton gives it. The target is <paramref name="restPosition"/> (the center of the voxel in the rest pose, in the space the bone matrices take points
        /// from) moved by the bones with linear blend skinning, and <paramref name="restRotation"/> (the voxel's orientation in the rest pose) turned by the rotation of the blend.
        /// 1 to 4 <paramref name="bones"/> with <paramref name="weights"/> (not negative, adding up to a positive value: they are normalized). Returns the index of the voxel, or -1 if
        /// the capacity or the constraint buffers are full.
        /// </summary>
        public int AddVoxel(BodyHandle body, float3 restPosition, quaternion restRotation, ReadOnlySpan<int> bones, ReadOnlySpan<float> weights, in SkinPinSettings settings)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdSkeletonPins));
            if (bones.Length < 1 || bones.Length > SkinRecordStrides.MaxInfluences)
                throw new ArgumentException("A voxel is moved by 1 to " + SkinRecordStrides.MaxInfluences + " bones.", nameof(bones));
            if (weights.Length != bones.Length)
                throw new ArgumentException("There must be a weight for every bone.", nameof(weights));
            if (!math.all(math.isfinite(restPosition)))
                throw new ArgumentException("The rest position must be finite.", nameof(restPosition));

            float sum = 0f;
            for (int i = 0; i < bones.Length; i++)
            {
                if (bones[i] < 0 || bones[i] >= boneCount)
                    throw new ArgumentOutOfRangeException(nameof(bones), "Bone " + bones[i] + " is not one of the " + boneCount + " bones.");
                if (!(weights[i] >= 0f) || !math.isfinite(weights[i]))
                    throw new ArgumentException("A weight is finite and not negative.", nameof(weights));
                sum += weights[i];
            }
            if (!(sum > 0f))
                throw new ArgumentException("The weights add up to zero.", nameof(weights));
            if (voxelCount >= voxels.Length)
                return -1;

            int pin = constraints.AddPin(body, settings.linearStiffness, settings.maxForce, settings.angularStiffness, settings.maxTorque, restPosition, restRotation);
            if (pin < 0)
                return -1;

            int b0 = bones[0], b1 = bones.Length > 1 ? bones[1] : 0, b2 = bones.Length > 2 ? bones[2] : 0, b3 = bones.Length > 3 ? bones[3] : 0;
            float4 w = float4.zero;
            for (int i = 0; i < bones.Length; i++)
                w[i] = weights[i] / sum;
            uint2 packed = SkinVoxelRecord.PackBones(b0, b1, b2, b3);
            voxels[voxelCount] = new SkinVoxelRecord
            {
                ident = new uint4((uint)pin, packed.x, packed.y, (uint)bones.Length),
                weights = w,
                restPosition = new float4(restPosition, 0f),
                restRotation = math.normalize(restRotation).value,
            };
            highestPin = math.max(highestPin, pin);
            return voxelCount++;
        }

        /// <summary>
        /// Sets the skinning matrix of every bone: the matrix that takes a point of the rest pose to where it is now, for a Unity skeleton <c>bone.localToWorldMatrix * bindPose</c>
        /// (<see cref="SetBoneMatrices(Transform[], Matrix4x4[])"/> makes it). The upper 3x3 part of a matrix may have a uniform scale and no mirroring (a rotation is taken from it). The
        /// array is copied to the GPU at once.
        /// </summary>
        public void SetBoneMatrices(float4x4[] matrices)
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdSkeletonPins));
            if (matrices == null)
                throw new ArgumentNullException(nameof(matrices));
            if (matrices.Length != boneCount)
                throw new ArgumentException("There must be a matrix for each of the " + boneCount + " bones, not " + matrices.Length + ".", nameof(matrices));
            boneBuffer.SetData(matrices);
        }

        /// <summary>Sets the skinning matrices of a Unity skeleton from its transforms and the bind poses of its mesh (<c>SkinnedMeshRenderer.sharedMesh.bindposes</c>): <c>bones[i].localToWorldMatrix * bindPoses[i]</c>.</summary>
        public void SetBoneMatrices(Transform[] bones, Matrix4x4[] bindPoses)
        {
            if (bones == null) throw new ArgumentNullException(nameof(bones));
            if (bindPoses == null) throw new ArgumentNullException(nameof(bindPoses));
            if (bones.Length != boneCount || bindPoses.Length != boneCount)
                throw new ArgumentException("There must be a transform and a bind pose for each of the " + boneCount + " bones.");
            var matrices = new float4x4[boneCount];
            for (int i = 0; i < boneCount; i++)
                matrices[i] = bones[i].localToWorldMatrix * bindPoses[i];
            SetBoneMatrices(matrices);
        }

        /// <summary>
        /// Runs the skinning kernel: writes the target pose that the bone matrices of the last <see cref="SetBoneMatrices(float4x4[])"/> give every voxel into its pin. It runs on the GPU
        /// in order with the steps submitted before and after it, so call it before the <see cref="AvbdSolver.Step"/> that the pose is for. The constraint buffers must have been
        /// rebuilt since the voxels were added.
        /// </summary>
        public void Apply()
        {
            if (disposed)
                throw new ObjectDisposedException(nameof(AvbdSkeletonPins));
            if (voxelCount == 0)
                return;
            if (highestPin >= constraints.RecordCount)
                throw new InvalidOperationException("The pins are not on the GPU yet: call AvbdConstraintBuffers.Rebuild after adding voxels and before Apply.");

            if (uploadedVoxels < voxelCount)
            {
                voxelBuffer.SetData(voxels, uploadedVoxels, uploadedVoxels, voxelCount - uploadedVoxels);
                uploadedVoxels = voxelCount;
            }

            shader.SetBuffer(skinKernel, VoxelsId, voxelBuffer);
            shader.SetBuffer(skinKernel, BonesId, boneBuffer);
            shader.SetBuffer(skinKernel, ConstraintsId, constraints.Records);
            AvbdDispatch.Linear(shader, skinKernel, voxelCount);
        }

        public void Dispose()
        {
            if (disposed)
                return;
            disposed = true;
            voxelBuffer?.Dispose();
            boneBuffer?.Dispose();
            voxelBuffer = null;
            boneBuffer = null;
        }
    }
}
