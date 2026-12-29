using System;
using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal enum EditKind : uint
    {
        None = 0,

        Spawn = 1,

        Remove = 2,

        Set = 3,
    }

    [Flags]
    internal enum EditFields : uint
    {
        None = 0,

        Pose = 1u << 0,

        Velocity = 1u << 1,

        Shape = 1u << 2,

        Friction = 1u << 3,
        GroupMask = 1u << 4,
        Appearance = 1u << 5,

        Kinematic = 1u << 6,

        Wake = 1u << 7,

        All = 0xFFu,
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct EditCommand
    {
        public uint4 header;

        public float4 position;

        public float4 rotation;

        public float4 linearVel;

        public float4 angularVel;

        public float4 momentMass;

        public float4 sizeFriction;

        public uint4 meta;

        public EditKind Kind => (EditKind)header.x;

        public int Slot => (int)header.y;

        public EditFields Fields => (EditFields)header.z;
    }

    internal static class EditCommandStride
    {
        public const int Size = 128;
    }
}
