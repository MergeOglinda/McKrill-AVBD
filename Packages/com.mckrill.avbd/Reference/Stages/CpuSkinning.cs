using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    /// <summary>
    /// CPU oracle of the skinning kernel (AvbdSkin.compute): the target pose of every skinned voxel, written into the state words of the voxel's pin (in the CPU form of the record,
    /// <c>penaltyLin.xyz</c> = position and <c>penaltyAng</c> = rotation).
    ///
    /// A voxel is moved by up to four bones with linear blend skinning. The target position is the weighted sum over its bones of (the bone's skinning matrix times the rest position). The
    /// target rotation is the rotation of the weighted sum of the matrices' 3x3 parts (their first two columns made orthonormal by Gram-Schmidt, the third the cross product, so a bone
    /// with a uniform scale, or a blend of bones that turn differently, still gives a rotation) times the voxel's rest rotation, with w not negative.
    /// </summary>
    internal static class CpuSkinning
    {
        /// <summary>The target pose of one voxel for the bone matrices <paramref name="bones"/>.</summary>
        public static void Target(in SkinVoxelRecord voxel, float4x4[] bones, out float3 position, out quaternion rotation)
        {
            float3 rest = voxel.restPosition.xyz;
            position = float3.zero;
            float3 axisX = float3.zero;
            float3 axisY = float3.zero;
            float3 axisZ = float3.zero;
            int count = math.min((int)voxel.ident.w, SkinRecordStrides.MaxInfluences);
            for (int i = 0; i < count; i++)
            {
                float4x4 m = bones[(int)SkinVoxelRecord.BoneOf(voxel, i)];
                float w = voxel.weights[i];
                position += w * (m.c0.xyz * rest.x + m.c1.xyz * rest.y + m.c2.xyz * rest.z + m.c3.xyz);
                axisX += w * m.c0.xyz;
                axisY += w * m.c1.xyz;
                axisZ += w * m.c2.xyz;
            }

            float3 x = math.normalize(axisX);
            float3 y = math.normalize(axisY - math.dot(axisY, x) * x);
            float3 z = math.cross(x, y);
            quaternion q = math.normalize(AvbdQuat.Mul(QuaternionOfBasis(x, y, z), new quaternion(voxel.restRotation)));
            rotation = q.value.w < 0f ? new quaternion(-q.value) : q;
        }

        /// <summary>Writes the target of every voxel into its pin, a record of <paramref name="constraints"/> of kind <see cref="ConstraintKind.Pin"/>.</summary>
        public static void Run(SkinVoxelRecord[] voxels, int voxelCount, float4x4[] bones, ConstraintRecord[] constraints)
        {
            for (int i = 0; i < voxelCount; i++)
            {
                Target(voxels[i], bones, out float3 position, out quaternion rotation);
                ref ConstraintRecord pin = ref constraints[(int)voxels[i].ident.x];
                pin.penaltyLin = new float4(position, 0f);
                pin.penaltyAng = rotation.value;
            }
        }

        /// <summary>The unit quaternion of the rotation whose columns are the orthonormal x, y, z. Mirrors AvbdSkinQuatOfBasis in AvbdSkinRecords.hlsl.</summary>
        public static quaternion QuaternionOfBasis(float3 x, float3 y, float3 z)
        {
            float m00 = x.x, m10 = x.y, m20 = x.z;
            float m01 = y.x, m11 = y.y, m21 = y.z;
            float m02 = z.x, m12 = z.y, m22 = z.z;
            float trace = m00 + m11 + m22;
            float4 q;
            if (trace > 0f)
            {
                float s = math.sqrt(trace + 1f) * 2f;
                q = new float4((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25f * s);
            }
            else if (m00 > m11 && m00 > m22)
            {
                float s = math.sqrt(1f + m00 - m11 - m22) * 2f;
                q = new float4(0.25f * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
            }
            else if (m11 > m22)
            {
                float s = math.sqrt(1f + m11 - m00 - m22) * 2f;
                q = new float4((m01 + m10) / s, 0.25f * s, (m12 + m21) / s, (m02 - m20) / s);
            }
            else
            {
                float s = math.sqrt(1f + m22 - m00 - m11) * 2f;
                q = new float4((m02 + m20) / s, (m12 + m21) / s, 0.25f * s, (m10 - m01) / s);
            }
            return new quaternion(q);
        }
    }
}
