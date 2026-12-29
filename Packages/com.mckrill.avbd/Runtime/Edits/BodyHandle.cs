using System;

namespace McKrill.Avbd
{
    public readonly struct BodyHandle : IEquatable<BodyHandle>
    {
        readonly uint id;
        readonly uint generation;

        internal BodyHandle(int slot, uint generation)
        {
            id = (uint)slot + 1u;
            this.generation = generation;
        }

        public static BodyHandle Invalid => default;

        public bool IsValid => id != 0u;

        public int Slot => (int)id - 1;

        internal uint Generation => generation;

        public bool Equals(BodyHandle other) => id == other.id && generation == other.generation;

        public override bool Equals(object obj) => obj is BodyHandle other && Equals(other);

        public override int GetHashCode() => unchecked((int)(id * 397u) ^ (int)generation);

        public static bool operator ==(BodyHandle a, BodyHandle b) => a.Equals(b);

        public static bool operator !=(BodyHandle a, BodyHandle b) => !a.Equals(b);

        public override string ToString() => IsValid ? "Body(slot " + Slot + ", gen " + generation + ")" : "Body(invalid)";
    }
}
