using System;

namespace McKrill.Avbd
{
    /// <summary>
    /// Hands out single bits of the group mask (<see cref="BodyDescriptor.groupMask"/>) for temporary groups, and takes them back. A group mask has 32 bits, so 32
    /// groups can be named at once, but a group that exists for the length of one call (<see cref="AvbdGroupRotator"/>)
    /// only needs its bit until the GPU has done its work, and the GPU does its work in the order it was submitted: as soon as the call has submitted the work that clears the bit again,
    /// the bit is free for the next call. Taking a bit at the start of a call and giving it back at the end is what lets a frame rotate any number of groups, one after the other, with a handful of bits.
    ///
    /// The allocator only hands out bits of its <see cref="ReservedMask"/>. Those bits belong to it: a call that uses one sets it on exactly the bodies of its group and clears it on all bodies when it is done,
    /// so a body's own use of such a bit (a force field of that group, say) would be lost. The default is the top eight bits; the default group mask of a body (all bits) has them set, which does no harm,
    /// because every call that uses a bit first sets it on the bodies of its group and clears it on all the others. Groups of your own should use the bits that are not reserved.
    ///
    /// The allocation is on the CPU (it is bookkeeping: the bits are never read back), and thread safe.
    /// </summary>
    public sealed class GroupBitAllocator
    {
        /// <summary>The bits an allocator hands out unless it is given others: bits 24 to 31.</summary>
        public const uint DefaultReservedMask = 0xFF000000u;

        readonly object gate = new object();
        readonly uint reservedMask;
        uint inUse;

        /// <param name="reservedMask">The bits the allocator may hand out, not empty. They must not be used for groups of your own.</param>
        public GroupBitAllocator(uint reservedMask = DefaultReservedMask)
        {
            if (reservedMask == 0u)
                throw new ArgumentException("The reserved mask must have at least one bit.", nameof(reservedMask));
            this.reservedMask = reservedMask;
        }

        /// <summary>The bits this allocator hands out.</summary>
        public uint ReservedMask => reservedMask;

        /// <summary>Number of bits this allocator hands out.</summary>
        public int Capacity => PopCount(reservedMask);

        /// <summary>Number of bits that are taken now.</summary>
        public int InUse
        {
            get
            {
                lock (gate)
                    return PopCount(inUse);
            }
        }

        /// <summary>The bits that are taken now, as a mask.</summary>
        public uint InUseMask
        {
            get
            {
                lock (gate)
                    return inUse;
            }
        }

        /// <summary>Takes the lowest free bit. Returns false (and a zero mask) if all of them are taken.</summary>
        /// <param name="bit">A mask with exactly one bit set.</param>
        public bool TryAcquire(out uint bit)
        {
            lock (gate)
            {
                uint free = reservedMask & ~inUse;
                if (free == 0u)
                {
                    bit = 0u;
                    return false;
                }
                bit = free & (~free + 1u); // the lowest set bit
                inUse |= bit;
                return true;
            }
        }

        /// <summary>Takes the lowest free bit, as a mask with one bit set. Throws if all of them are taken.</summary>
        public uint Acquire()
        {
            if (!TryAcquire(out uint bit))
                throw new InvalidOperationException("All " + Capacity + " group bits of this allocator are taken.");
            return bit;
        }

        /// <summary>Gives a bit back. Throws if it is not one that is taken from this allocator.</summary>
        /// <param name="bit">The mask that <see cref="Acquire"/> returned.</param>
        public void Release(uint bit)
        {
            lock (gate)
            {
                if (bit == 0u || (bit & (bit - 1u)) != 0u || (bit & inUse) == 0u)
                    throw new InvalidOperationException("The bit 0x" + bit.ToString("X8") + " is not taken from this allocator.");
                inUse &= ~bit;
            }
        }

        /// <summary>Takes a bit that is given back when the lease is disposed (<c>using</c>).</summary>
        public Lease Rent() => new Lease(this, Acquire());

        /// <summary>A bit that is taken from a <see cref="GroupBitAllocator"/> until it is disposed.</summary>
        public readonly struct Lease : IDisposable
        {
            readonly GroupBitAllocator owner;

            internal Lease(GroupBitAllocator owner, uint bit)
            {
                this.owner = owner;
                Bit = bit;
            }

            /// <summary>The group mask, with exactly one bit set.</summary>
            public uint Bit { get; }

            public void Dispose()
            {
                if (owner != null)
                    owner.Release(Bit);
            }
        }

        static int PopCount(uint value)
        {
            int n = 0;
            while (value != 0u)
            {
                value &= value - 1u;
                n++;
            }
            return n;
        }
    }
}
