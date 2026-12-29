using System;

namespace McKrill.Avbd
{
    public readonly struct ForceFieldHandle : IEquatable<ForceFieldHandle>
    {
        readonly uint id;
        readonly uint generation;

        internal ForceFieldHandle(int slot, uint generation)
        {
            id = (uint)slot + 1u;
            this.generation = generation;
        }

        public static ForceFieldHandle Invalid => default;

        public bool IsValid => id != 0u;

        internal int Slot => (int)id - 1;

        internal uint Generation => generation;

        public bool Equals(ForceFieldHandle other) => id == other.id && generation == other.generation;

        public override bool Equals(object obj) => obj is ForceFieldHandle other && Equals(other);

        public override int GetHashCode() => unchecked((int)(id * 397u) ^ (int)generation);

        public static bool operator ==(ForceFieldHandle a, ForceFieldHandle b) => a.Equals(b);

        public static bool operator !=(ForceFieldHandle a, ForceFieldHandle b) => !a.Equals(b);
    }
}
