#ifndef MCKRILL_AVBD_SKIN_RECORDS_INCLUDED
#define MCKRILL_AVBD_SKIN_RECORDS_INCLUDED

#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdCommon.hlsl"
#include "Packages/com.mckrill.avbd/Shaders/Include/AvbdQuaternion.hlsl"

// Records of the skinning kernel (AvbdSkin.compute). Field-by-field mirror of Runtime/Layout/SkinRecords.cs. Built from float4 and uint4 words only (packing rules P1 and P2).

#define AVBD_SKIN_MAX_INFLUENCES 4 // bones that move one voxel
#define AVBD_SKIN_MAX_BONES      65536 // a bone index is 16 bits

// One bone: the skinning matrix, which takes a point of the rest pose to where it is now (the matrix of the bone now times the inverse of its matrix in the rest pose). The
// four columns of a 4x4 matrix with the last row (0, 0, 0, 1) (Unity.Mathematics.float4x4 and UnityEngine.Matrix4x4 keep a matrix column by column too). 64 B.
struct SkinBoneRecord
{
    float4 column0;
    float4 column1;
    float4 column2;
    float4 column3; // xyz = translation
};

// One skinned voxel: which pin it feeds and where the voxel is in the rest pose. 64 B, a multiple of 32 B (rule P3).
struct SkinVoxelRecord
{
    uint4  ident;        // x = index of the pin's constraint record (the kernel writes its target pose), y = bones 0 and 1 (16 bits each, bone 0 in the low half),
                         // z = bones 2 and 3 (the same), w = number of bones that move the voxel (1 to AVBD_SKIN_MAX_INFLUENCES)
    float4 weights;      // the weight of each of the four bones; the weights of the bones in use add up to 1, the others are 0
    float4 restPosition; // xyz = the center of the voxel in the rest pose (w unused)
    float4 restRotation; // the orientation of the voxel in the rest pose, a unit quaternion (x, y, z, w)
};

// The unit quaternion of a rotation whose columns are the orthonormal vectors x, y and z (right-handed: z = x cross y). The largest of the four components is found from the diagonal, so
// there is no division by a small number. The result is not signed: its w can be either sign. Mirrored by CpuSkinning.QuaternionOfBasis.
float4 AvbdSkinQuatOfBasis(float3 x, float3 y, float3 z)
{
    // Element (row r, column c) of the matrix is component r of column c.
    float m00 = x.x, m10 = x.y, m20 = x.z;
    float m01 = y.x, m11 = y.y, m21 = y.z;
    float m02 = z.x, m12 = z.y, m22 = z.z;
    float trace = m00 + m11 + m22;
    float4 q;
    if (trace > 0.0)
    {
        float s = sqrt(trace + 1.0) * 2.0;
        q = float4((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s);
    }
    else if (m00 > m11 && m00 > m22)
    {
        float s = sqrt(1.0 + m00 - m11 - m22) * 2.0;
        q = float4(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s);
    }
    else if (m11 > m22)
    {
        float s = sqrt(1.0 + m11 - m00 - m22) * 2.0;
        q = float4((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s);
    }
    else
    {
        float s = sqrt(1.0 + m22 - m00 - m11) * 2.0;
        q = float4((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s);
    }
    return q;
}

#endif // MCKRILL_AVBD_SKIN_RECORDS_INCLUDED
