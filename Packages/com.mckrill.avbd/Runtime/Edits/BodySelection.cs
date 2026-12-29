using System;

namespace McKrill.Avbd
{
    public sealed class BodySelection
    {
        readonly uint[] words;
        readonly int capacity;

        public BodySelection(int capacity)
        {
            if (capacity <= 0)
                throw new ArgumentOutOfRangeException(nameof(capacity), "The capacity must be above zero.");
            this.capacity = capacity;
            words = new uint[(capacity + 31) / 32];
        }

        public int Capacity => capacity;

        internal uint[] Words => words;

        public int Count
        {
            get
            {
                int n = 0;
                for (int i = 0; i < words.Length; i++)
                {
                    uint w = words[i];
                    while (w != 0u)
                    {
                        w &= w - 1u;
                        n++;
                    }
                }
                return n;
            }
        }

        public bool IsEmpty
        {
            get
            {
                for (int i = 0; i < words.Length; i++)
                    if (words[i] != 0u)
                        return false;
                return true;
            }
        }

        public bool Contains(int slot) => (uint)slot < (uint)capacity && (words[slot >> 5] & (1u << (slot & 31))) != 0u;

        public bool Contains(BodyHandle handle) => handle.IsValid && Contains(handle.Slot);

        public void Set(int slot)
        {
            if ((uint)slot >= (uint)capacity)
                throw new ArgumentOutOfRangeException(nameof(slot));
            words[slot >> 5] |= 1u << (slot & 31);
        }

        public void Set(BodyHandle handle)
        {
            if (!handle.IsValid)
                throw new ArgumentException("The handle is invalid.", nameof(handle));
            Set(handle.Slot);
        }

        public void SetRange(int first, int count)
        {
            if (first < 0 || count < 0 || first > capacity - count)
                throw new ArgumentOutOfRangeException(nameof(count));
            for (int slot = first; slot < first + count; slot++)
                words[slot >> 5] |= 1u << (slot & 31);
        }

        public void Clear(int slot)
        {
            if ((uint)slot >= (uint)capacity)
                throw new ArgumentOutOfRangeException(nameof(slot));
            words[slot >> 5] &= ~(1u << (slot & 31));
        }

        public void Clear(BodyHandle handle)
        {
            if (!handle.IsValid)
                throw new ArgumentException("The handle is invalid.", nameof(handle));
            Clear(handle.Slot);
        }

        public void Clear() => Array.Clear(words, 0, words.Length);
    }
}
