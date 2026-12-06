using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    /// <summary>Strides and limits of the skinning records, in bytes. Tests assert that the structs have these sizes and that the HLSL defines agree.</summary>
    internal static class SkinRecordStrides
    {
        /// <summary><see cref="SkinVoxelRecord"/>: four 16 B words, a multiple of 32 B (rule P3).</summary>
        public const int Voxel = 64;

        /// <summary>One bone: the 4x4 skinning matrix, <see cref="Unity.Mathematics.float4x4"/>, four 16 B columns. Mirrors SkinBoneRecord in AvbdSkinRecords.hlsl.</summary>
        public const int Bone = 64;

        /// <summary>Bones that move one voxel. Mirrors AVBD_SKIN_MAX_INFLUENCES.</summary>
        public const int MaxInfluences = 4;

        /// <summary>A bone index is 16 bits. Mirrors AVBD_SKIN_MAX_BONES.</summary>
        public const int MaxBones = 65536;
    }

    /// <summary>One bone as the skinning kernel reads it: the four columns of the skinning matrix. Bit for bone the same as a <see cref="float4x4"/>, which is what the host uploads. Mirrors SkinBoneRecord in AvbdSkinRecords.hlsl.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct SkinBoneRecord
    {
        public float4 column0;
        public float4 column1;
        public float4 column2;

        /// <summary>xyz = translation.</summary>
        public float4 column3;
    }

    /// <summary>
    /// One skinned voxel as the skinning kernel (AvbdSkin.compute) reads it: the pin it feeds, the bones that move it with their weights, and where it is in the rest pose. Mirrors
    /// SkinVoxelRecord in AvbdSkinRecords.hlsl. The target pose it makes is the weighted sum, over the bones, of the bone's skinning matrix times the rest position, and the rotation of
    /// the weighted sum of the matrices' 3x3 parts times the rest rotation. See <see cref="CpuSkinning"/>.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct SkinVoxelRecord
    {
        /// <summary>x = index of the pin's constraint record, y = bones 0 and 1 (16 bits each, bone 0 in the low half), z = bones 2 and 3 (the same), w = number of bones (1 to 4).</summary>
        public uint4 ident;

        /// <summary>The weight of each of the four bones; those of the bones in use add up to 1, the others are 0.</summary>
        public float4 weights;

        /// <summary>xyz = the center of the voxel in the rest pose. w unused.</summary>
        public float4 restPosition;

        /// <summary>The orientation of the voxel in the rest pose, a unit quaternion (x, y, z, w).</summary>
        public float4 restRotation;

        /// <summary>The bone index of influence <paramref name="i"/> (0 to 3).</summary>
        public static uint BoneOf(in SkinVoxelRecord r, int i)
        {
            uint word = i < 2 ? r.ident.y : r.ident.z;
            return (i & 1) == 0 ? word & 0xFFFFu : word >> 16;
        }

        /// <summary>Packs the bones of a voxel into the two words (<see cref="ident"/> y and z).</summary>
        public static uint2 PackBones(int bone0, int bone1, int bone2, int bone3)
        {
            return new uint2((uint)bone0 | ((uint)bone1 << 16), (uint)bone2 | ((uint)bone3 << 16));
        }
    }
}
