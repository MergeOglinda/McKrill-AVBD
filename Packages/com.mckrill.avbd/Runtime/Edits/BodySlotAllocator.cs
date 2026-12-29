namespace McKrill.Avbd
{
    internal sealed class BodySlotAllocator
    {
        readonly uint[] generations;
        readonly uint[] freedAt;
        readonly bool[] alive;
        readonly int[] freeSlots;
        int freeCount;
        int nextFresh;
        int aliveCount;
        uint freeSerial;

        public BodySlotAllocator(int capacity)
        {
            BodyBufferCapacity.Validate(capacity);
            generations = new uint[capacity];
            freedAt = new uint[capacity];
            alive = new bool[capacity];
            freeSlots = new int[capacity];
        }

        public int Capacity => generations.Length;

        public int AliveCount => aliveCount;

        public int HighWaterMark => nextFresh;

        public bool TryAllocate(out BodyHandle handle)
        {
            int slot;
            if (freeCount > 0)
                slot = freeSlots[--freeCount];
            else if (nextFresh < generations.Length)
                slot = nextFresh++;
            else
            {
                handle = default;
                return false;
            }

            alive[slot] = true;
            aliveCount++;
            handle = new BodyHandle(slot, generations[slot]);
            return true;
        }

        public bool Free(BodyHandle handle)
        {
            if (!IsAlive(handle))
                return false;

            int slot = handle.Slot;
            alive[slot] = false;
            unchecked { generations[slot]++; freeSerial++; }
            freedAt[slot] = freeSerial;
            freeSlots[freeCount++] = slot;
            aliveCount--;
            return true;
        }

        public bool IsAlive(BodyHandle handle)
        {
            if (!handle.IsValid)
                return false;
            int slot = handle.Slot;
            return slot < generations.Length && alive[slot] && generations[slot] == handle.Generation;
        }

        public uint FreeSerial => freeSerial;

        public bool TryGetHandleSince(int slot, uint since, out BodyHandle handle)
        {
            handle = default;
            if ((uint)slot >= (uint)generations.Length || !alive[slot] || freedAt[slot] > since)
                return false;
            handle = new BodyHandle(slot, generations[slot]);
            return true;
        }

        public bool IsSlotAlive(int slot) => (uint)slot < (uint)generations.Length && alive[slot];
    }
}
