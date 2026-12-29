using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal sealed class ContactSnapshot
    {
        public readonly uint[] Counts;

        public readonly uint4[] Bodies;

        public readonly int FreeSlots;

        public readonly int GroundFreeSlots;

        public readonly int Overflow;

        public readonly int HighWater;

        public readonly int GroundHighWater;

        readonly Dictionary<ulong, int> slotOfPair = new Dictionary<ulong, int>();

        public ContactSnapshot(uint[] counts, uint4[] bodies, int freeSlots, int overflow, int highWater, int groundFreeSlots, int groundHighWater)
        {
            GroundFreeSlots = groundFreeSlots;
            GroundHighWater = groundHighWater;
            Counts = counts;
            Bodies = bodies;
            FreeSlots = freeSlots;
            Overflow = overflow;
            HighWater = highWater;
            for (int s = 0; s < bodies.Length; s++)
                if (bodies[s].x != AvbdConst.Invalid)
                {
                    ulong key = ((ulong)bodies[s].x << 32) | bodies[s].y;
                    if (slotOfPair.ContainsKey(key))
                        DuplicatePairs++;
                    slotOfPair[key] = s;
                }
        }

        public int UsedSlots => slotOfPair.Count + DuplicatePairs;

        public int DuplicatePairs { get; private set; }

        public int SlotsWithContacts
        {
            get
            {
                int n = 0;
                for (int s = 0; s < Counts.Length; s++)
                    if (Counts[s] != 0u)
                        n++;
                return n;
            }
        }

        public int SlotOf(int bodyA, int bodyB)
        {
            int hi = bodyA > bodyB ? bodyA : bodyB;
            int lo = bodyA > bodyB ? bodyB : bodyA;
            return slotOfPair.TryGetValue(((ulong)(uint)hi << 32) | (uint)lo, out int slot) ? slot : -1;
        }

        public uint CountOf(int bodyA, int bodyB)
        {
            int slot = SlotOf(bodyA, bodyB);
            return slot < 0 ? 0u : Counts[slot];
        }
    }
}
