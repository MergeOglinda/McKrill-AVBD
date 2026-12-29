using System;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal sealed class ConstraintTopology
    {
        public BodyRangeRecord[] Ranges = new BodyRangeRecord[0];

        public uint[] List = new uint[0];

        public uint[] ListOther = new uint[0];

        public int ListCount;

        public uint[] ColorBodies = new uint[0];

        public int ColorBodyCount;

        public int[] ColorOffsets = new int[1];

        public int ColorCount;

        public int[] ColorOfBody = new int[0];

        public int ColorSize(int color) => ColorOffsets[color + 1] - ColorOffsets[color];

        uint[] contactA = new uint[0];
        uint[] contactB = new uint[0];
        uint[] contactId = new uint[0];
        int contactCount;

        public void Build(ConstraintRecord[] records, int recordCount, bool[] solved, int bodyCount, bool buildColoring = true,
            uint[] pairCounts = null, int contactBodies = 0, int contactBase = 0)
        {
            if (records == null) throw new ArgumentNullException(nameof(records));
            if (solved == null) throw new ArgumentNullException(nameof(solved));
            if (recordCount < 0 || recordCount > records.Length) throw new ArgumentOutOfRangeException(nameof(recordCount));
            if (bodyCount < 0 || bodyCount > solved.Length) throw new ArgumentOutOfRangeException(nameof(bodyCount));
            if (contactBodies < 0 || contactBodies > bodyCount) throw new ArgumentOutOfRangeException(nameof(contactBodies));
            if (pairCounts != null && pairCounts.Length < ContactLayout.PairCount(contactBodies))
                throw new ArgumentException("pairCounts has fewer entries than there are pairs of contactBodies bodies.", nameof(pairCounts));

            CollectContacts(pairCounts, contactBodies, contactBase, solved);

            BuildFromCollected(records, recordCount, solved, bodyCount, buildColoring);
        }

        public void BuildWithManifolds(ConstraintRecord[] records, int recordCount, bool[] solved, int bodyCount, bool buildColoring,
            uint[] slotCounts, uint4[] slotBodies, int slotCount)
        {
            if (records == null) throw new ArgumentNullException(nameof(records));
            if (solved == null) throw new ArgumentNullException(nameof(solved));
            if (slotCounts == null) throw new ArgumentNullException(nameof(slotCounts));
            if (slotBodies == null) throw new ArgumentNullException(nameof(slotBodies));
            if (recordCount < 0 || recordCount > records.Length) throw new ArgumentOutOfRangeException(nameof(recordCount));
            if (bodyCount < 0 || bodyCount > solved.Length) throw new ArgumentOutOfRangeException(nameof(bodyCount));
            if (slotCount < 0 || slotCount > slotCounts.Length || slotCount > slotBodies.Length) throw new ArgumentOutOfRangeException(nameof(slotCount));

            CollectManifoldContacts(slotCounts, slotBodies, slotCount, solved, bodyCount);
            BuildFromCollected(records, recordCount, solved, bodyCount, buildColoring);
        }

        void BuildFromCollected(ConstraintRecord[] records, int recordCount, bool[] solved, int bodyCount, bool buildColoring)
        {
            var counts = new int[bodyCount];
            var contacts = new int[bodyCount];
            for (int i = 0; i < contactCount; i++)
            {
                if (solved[contactA[i]]) { counts[contactA[i]]++; contacts[contactA[i]]++; }
                if (solved[contactB[i]]) { counts[contactB[i]]++; contacts[contactB[i]]++; }
            }
            for (int i = 0; i < recordCount; i++)
            {
                if (IsBroken(records[i]))
                    continue;
                uint a = records[i].ident.x;
                uint b = records[i].ident.y;
                if (a != AvbdConst.Invalid)
                {
                    if (a >= (uint)bodyCount) throw new InvalidOperationException("Constraint " + i + " refers to body slot " + a + ", which is not a used slot.");
                    if (solved[a]) counts[a]++;
                }
                if (b >= (uint)bodyCount) throw new InvalidOperationException("Constraint " + i + " refers to body slot " + b + ", which is not a used slot.");
                if (solved[b]) counts[b]++;
            }

            if (Ranges.Length != bodyCount)
                Ranges = new BodyRangeRecord[bodyCount];
            int total = 0;
            var cursor = new int[bodyCount];
            for (int s = 0; s < bodyCount; s++)
            {
                Ranges[s] = new BodyRangeRecord { range = new uint4((uint)total, (uint)counts[s], (uint)contacts[s], 0u) };
                cursor[s] = total;
                total += counts[s];
            }

            List = new uint[total];
            ListOther = new uint[total];
            ListCount = total;
            for (int i = 0; i < contactCount; i++)
            {
                uint a = contactA[i];
                uint b = contactB[i];
                if (solved[a]) { ListOther[cursor[a]] = b; List[cursor[a]++] = contactId[i]; }
                if (solved[b]) { ListOther[cursor[b]] = a; List[cursor[b]++] = contactId[i]; }
            }
            for (int i = recordCount - 1; i >= 0; i--)
            {
                if (IsBroken(records[i]))
                    continue;
                uint a = records[i].ident.x;
                uint b = records[i].ident.y;
                if (a != AvbdConst.Invalid && solved[a]) { ListOther[cursor[a]] = b; List[cursor[a]++] = (uint)i; }
                if (solved[b]) { ListOther[cursor[b]] = a; List[cursor[b]++] = (uint)i; }
            }

            ColorOfBody = new int[bodyCount];
            for (int s = 0; s < bodyCount; s++)
                ColorOfBody[s] = -1;
            ColorCount = 0;
            ColorBodyCount = 0;
            ColorOffsets = new int[1];
            ColorBodies = new uint[0];
            if (!buildColoring)
                return;

            var stamp = new int[bodyCount + 2];
            int token = 0;
            int colors = 0;
            for (int s = bodyCount - 1; s >= 0; s--)
            {
                if (!solved[s])
                    continue;

                token++;
                int offset = (int)Ranges[s].range.x;
                int count = (int)Ranges[s].range.y;
                for (int e = 0; e < count; e++)
                {
                    uint other = ListOther[offset + e];
                    if (other == AvbdConst.Invalid || !solved[other] || ColorOfBody[other] < 0)
                        continue;
                    stamp[ColorOfBody[other]] = token;
                }

                int color = 0;
                while (stamp[color] == token)
                    color++;
                ColorOfBody[s] = color;
                if (color + 1 > colors)
                    colors = color + 1;
            }

            ColorCount = colors;
            ColorOffsets = new int[colors + 1];
            for (int s = 0; s < bodyCount; s++)
                if (ColorOfBody[s] >= 0)
                    ColorOffsets[ColorOfBody[s] + 1]++;
            for (int c = 0; c < colors; c++)
                ColorOffsets[c + 1] += ColorOffsets[c];

            ColorBodyCount = ColorOffsets[colors];
            ColorBodies = new uint[ColorBodyCount];
            var next = new int[colors];
            for (int c = 0; c < colors; c++)
                next[c] = ColorOffsets[c];
            for (int s = bodyCount - 1; s >= 0; s--)
                if (ColorOfBody[s] >= 0)
                    ColorBodies[next[ColorOfBody[s]]++] = (uint)s;
        }

        void CollectManifoldContacts(uint[] slotCounts, uint4[] slotBodies, int slotCount, bool[] solved, int bodyCount)
        {
            contactCount = 0;

            int used = 0;
            for (int s = 0; s < slotCount; s++)
                if (slotCounts[s] != 0u && slotBodies[s].x != AvbdConst.Invalid)
                    used++;

            var keys = new ulong[used];
            var slots = new int[used];
            int n = 0;
            for (int s = 0; s < slotCount; s++)
            {
                if (slotCounts[s] == 0u || slotBodies[s].x == AvbdConst.Invalid)
                    continue;
                uint a = slotBodies[s].x;
                uint b = slotBodies[s].y;
                if (a >= (uint)bodyCount || b >= (uint)bodyCount)
                    throw new InvalidOperationException("Manifold slot " + s + " refers to body slots " + a + " and " + b + ", and only " + bodyCount + " are in use.");
                if (slotCounts[s] > ContactLayout.MaxContactsPerPair)
                    throw new InvalidOperationException("Manifold slot " + s + " reports " + slotCounts[s] + " contacts; the most a manifold can have is " + ContactLayout.MaxContactsPerPair + ".");
                keys[n] = ((ulong)a << 32) | b;
                slots[n] = s;
                n++;
            }
            Array.Sort(keys, slots);

            for (int i = 0; i < n; i++)
            {
                int slot = slots[i];
                uint a = slotBodies[slot].x;
                uint b = slotBodies[slot].y;
                if (!solved[a] && !solved[b])
                    continue;

                if (contactCount + 1 > contactA.Length)
                {
                    int size = Math.Max(64, contactA.Length * 2);
                    Array.Resize(ref contactA, size);
                    Array.Resize(ref contactB, size);
                    Array.Resize(ref contactId, size);
                }
                contactA[contactCount] = a;
                contactB[contactCount] = b;
                contactId[contactCount] = AvbdConstraintLists.ContactFlag | (uint)slot;
                contactCount++;
            }
        }
        internal static bool IsBroken(in ConstraintRecord r) => (r.ident.z & (uint)ConstraintFlags.Broken) != 0u;

        void CollectContacts(uint[] pairCounts, int contactBodies, int contactBase, bool[] solved)
        {
            contactCount = 0;
            if (pairCounts == null)
                return;

            long pair = 0;
            for (int hi = 1; hi < contactBodies; hi++)
            {
                for (int lo = 0; lo < hi; lo++, pair++)
                {
                    uint n = pairCounts[pair];
                    if (n == 0u || (!solved[hi] && !solved[lo]))
                        continue;
                    if (n > ContactLayout.MaxContactsPerPair)
                        throw new InvalidOperationException("Pair " + pair + " reports " + n + " contacts; the most a pair can have is " + ContactLayout.MaxContactsPerPair + ".");

                    if (contactCount + (int)n > contactA.Length)
                    {
                        int size = Math.Max(64, Math.Max(contactA.Length * 2, contactCount + (int)n));
                        Array.Resize(ref contactA, size);
                        Array.Resize(ref contactB, size);
                        Array.Resize(ref contactId, size);
                    }
                    for (int k = 0; k < (int)n; k++)
                    {
                        contactA[contactCount] = (uint)hi;
                        contactB[contactCount] = (uint)lo;
                        contactId[contactCount] = (uint)(contactBase + pair * ContactLayout.MaxContactsPerPair + k);
                        contactCount++;
                    }
                }
            }
        }
    }
}
