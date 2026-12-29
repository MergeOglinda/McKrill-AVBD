using System;
using System.Runtime.InteropServices;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal static class AvbdConst
    {
        public const uint Invalid = 0xFFFFFFFFu;

        public const int GroupSize = 64;
    }

    [Flags]
    internal enum BodyFlags : uint
    {
        None = 0,

        Free = 1u << 0,

        Kinematic = 1u << 1,

        Asleep = 1u << 2,

        Driven = 1u << 3,

        Wake = 1u << 4,

        NoBroadphase = 1u << 5,
    }

    internal enum ShapeKind : uint
    {
        Box = 0,

        Sphere = 1,

        Heightfield = 2,
    }

    internal static class BodyFlagLayout
    {
        public const int KindShift = 24;
        public const uint FlagsMask = 0x00FFFFFFu;

        public const uint UserSettable = (uint)BodyFlags.Kinematic;

        public static uint Pack(BodyFlags flags, ShapeKind kind)
        {
            return ((uint)kind << KindShift) | ((uint)flags & FlagsMask);
        }

        public static BodyFlags FlagsOf(uint packed) => (BodyFlags)(packed & FlagsMask);

        public static ShapeKind KindOf(uint packed) => (ShapeKind)(packed >> KindShift);
    }

    internal static class BodyRecordStrides
    {
        public const int State = 64;
        public const int Pose = 32;
        public const int Inertial = 32;
        public const int Mass = 16;
        public const int Motion = 48;
        public const int Shape = 16;
        public const int Meta = 32;
        public const int Range = 16;

        public const int Flags = 4;

        public const int Color = 4;

        public const int Solve = 32;

        public const int Total = State + Pose + Inertial + Mass + Motion + Shape + Meta + Range + Flags + Color + Solve;
        public const int Largest = 64;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodyStateRecord
    {
        public float4 position;

        public float4 rotation;

        public float4 startPosition;

        public float4 startRotation;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodyPoseRecord
    {
        public float4 position;

        public float4 rotation;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodyInertialRecord
    {
        public float4 position;
        public float4 rotation;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodyMassRecord
    {
        public float4 momentMass;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodyMotionRecord
    {
        public float4 linearVel;
        public float4 angularVel;
        public float4 prevLinearVel;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodyShapeRecord
    {
        public float4 sizeFriction;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodyMetaRecord
    {
        public uint4 ident;

        public uint4 state;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodySolveRecord
    {
        public float4 momentMass;

        public uint4 info;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct BodyRangeRecord
    {
        public uint4 range;
    }
}
