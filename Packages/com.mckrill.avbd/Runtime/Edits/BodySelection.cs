using System;

namespace McKrill.Avbd
{
    /// <summary>
    /// A set of body slots as a bitmap: one bit per slot of the body arrays, so a million slots take 128 KB. Build it on the CPU (from a list of bodies you keep in RAM, say), hand it to
    /// <see cref="AvbdGroupRotator"/>, and the group it names is selected on the GPU in one dispatch, whatever the number of bodies in it. That is the reason for a bitmap: naming a
    /// group of 100000 bodies one edit command at a time sends a command per body.
    ///
    /// The bits are slots, not handles: a slot that is freed and used again by a newer body is the newer body to the selection. Build a selection when you use it, or drop the
    /// bits of removed bodies (<see cref="Clear(int)"/>).
    /// </summary>
    public sealed class BodySelection
    {
        readonly uint[] words;
        readonly int capacity;

        /// <param name="capacity">Number of slots: the <see cref="AvbdBodyBuffers.Capacity"/> of the buffers the selection is for.</param>
        public BodySelection(int capacity)
        {
            if (capacity <= 0)
                throw new ArgumentOutOfRangeException(nameof(capacity), "The capacity must be above zero.");
            this.capacity = capacity;
            words = new uint[(capacity + 31) / 32];
        }

        /// <summary>Number of slots the selection can hold.</summary>
        public int Capacity => capacity;

        /// <summary>The words of the bitmap, 32 slots to a word (bit <c>slot &amp; 31</c> of word <c>slot &gt;&gt; 5</c>): what is uploaded.</summary>
        internal uint[] Words => words;

        /// <summary>Number of slots in the selection.</summary>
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

        /// <summary>Adds a slot.</summary>
        public void Set(int slot)
        {
            if ((uint)slot >= (uint)capacity)
                throw new ArgumentOutOfRangeException(nameof(slot));
            words[slot >> 5] |= 1u << (slot & 31);
        }

        /// <summary>Adds the slot of a body.</summary>
        public void Set(BodyHandle handle)
        {
            if (!handle.IsValid)
                throw new ArgumentException("The handle is invalid.", nameof(handle));
            Set(handle.Slot);
        }

        /// <summary>Adds the slots [first, first + count): a run of bodies that were spawned together (in Morton order, a block of space).</summary>
        public void SetRange(int first, int count)
        {
            if (first < 0 || count < 0 || first > capacity - count)
                throw new ArgumentOutOfRangeException(nameof(count));
            for (int slot = first; slot < first + count; slot++)
                words[slot >> 5] |= 1u << (slot & 31);
        }

        /// <summary>Removes a slot.</summary>
        public void Clear(int slot)
        {
            if ((uint)slot >= (uint)capacity)
                throw new ArgumentOutOfRangeException(nameof(slot));
            words[slot >> 5] &= ~(1u << (slot & 31));
        }

        /// <summary>Removes the slot of a body.</summary>
        public void Clear(BodyHandle handle)
        {
            if (!handle.IsValid)
                throw new ArgumentException("The handle is invalid.", nameof(handle));
            Clear(handle.Slot);
        }

        /// <summary>Empties the selection.</summary>
        public void Clear() => Array.Clear(words, 0, words.Length);
    }
}
