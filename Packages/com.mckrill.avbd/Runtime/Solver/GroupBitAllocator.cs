using System;

namespace McKrill.Avbd
{
    public sealed class GroupBitAllocator
    {
        public const uint DefaultReservedMask = 0xFF000000u;

        readonly object gate = new object();
        readonly uint reservedMask;
        uint inUse;

        public GroupBitAllocator(uint reservedMask = DefaultReservedMask)
        {
            if (reservedMask == 0u)
                throw new ArgumentException("The reserved mask must have at least one bit.", nameof(reservedMask));
            this.reservedMask = reservedMask;
        }

        public uint ReservedMask => reservedMask;

        public int Capacity => PopCount(reservedMask);

        public int InUse
        {
            get
            {
                lock (gate)
                    return PopCount(inUse);
            }
        }

        public uint InUseMask
        {
            get
            {
                lock (gate)
                    return inUse;
            }
        }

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
                bit = free & (~free + 1u);
                inUse |= bit;
                return true;
            }
        }

        public uint Acquire()
        {
            if (!TryAcquire(out uint bit))
                throw new InvalidOperationException("All " + Capacity + " group bits of this allocator are taken.");
            return bit;
        }

        public void Release(uint bit)
        {
            lock (gate)
            {
                if (bit == 0u || (bit & (bit - 1u)) != 0u || (bit & inUse) == 0u)
                    throw new InvalidOperationException("The bit 0x" + bit.ToString("X8") + " is not taken from this allocator.");
                inUse &= ~bit;
            }
        }

        public Lease Rent() => new Lease(this, Acquire());

        public readonly struct Lease : IDisposable
        {
            readonly GroupBitAllocator owner;

            internal Lease(GroupBitAllocator owner, uint bit)
            {
                this.owner = owner;
                Bit = bit;
            }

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
