using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using McKrill.Avbd.Reference;

namespace McKrill.Avbd.Tests
{
    /// <summary>
    /// The group rotation: the scratch bit allocator and the bitmap by hand, the joint patch on the CPU (the oracle keeps what it promises), and the GPU kernels
    /// (<see cref="AvbdGroupRotator"/>) by hand and against the oracle.
    /// </summary>
    public class GroupRotateTests
    {
        const uint Reserved = GroupBitAllocator.DefaultReservedMask;
        const uint ScratchBit = 0x01000000u; // the lowest bit of the default reserved mask: the one a call takes when none is held

        // ---- the allocator ---------------------------------------------------------------------------------

        [Test]
        public void Allocator_HandsOutTheLowestFreeBit_AndRecyclesIt()
        {
            var bits = new GroupBitAllocator(0xF0u);
            Assert.AreEqual(4, bits.Capacity);
            Assert.AreEqual(0x10u, bits.Acquire());
            Assert.AreEqual(0x20u, bits.Acquire());
            Assert.AreEqual(2, bits.InUse);
            Assert.AreEqual(0x30u, bits.InUseMask);

            bits.Release(0x10u);
            Assert.AreEqual(0x10u, bits.Acquire(), "the lowest free bit is the one that was given back");
            Assert.AreEqual(0x40u, bits.Acquire());
            Assert.AreEqual(0x80u, bits.Acquire());
            Assert.IsFalse(bits.TryAcquire(out uint none));
            Assert.AreEqual(0u, none);
            Assert.Throws<InvalidOperationException>(() => bits.Acquire(), "all four are taken");

            // The same bit, taken and given back many times: more groups than bits.
            var one = new GroupBitAllocator(1u << 31);
            for (int i = 0; i < 100; i++)
            {
                uint bit = one.Acquire();
                Assert.AreEqual(1u << 31, bit);
                one.Release(bit);
            }
            Assert.AreEqual(0, one.InUse);
        }

        [Test]
        public void Allocator_RejectsMisuse_AndALeaseGivesTheBitBack()
        {
            Assert.Throws<ArgumentException>(() => new GroupBitAllocator(0u));
            var bits = new GroupBitAllocator();
            Assert.AreEqual(Reserved, bits.ReservedMask);
            Assert.AreEqual(8, bits.Capacity);

            Assert.Throws<InvalidOperationException>(() => bits.Release(0x01000000u), "not taken");
            uint bit = bits.Acquire();
            Assert.Throws<InvalidOperationException>(() => bits.Release(0u), "no bit");
            Assert.Throws<InvalidOperationException>(() => bits.Release(bit << 1), "another bit");
            Assert.Throws<InvalidOperationException>(() => bits.Release(bit | (bit << 1)), "two bits");
            bits.Release(bit);
            Assert.Throws<InvalidOperationException>(() => bits.Release(bit), "twice");

            using (GroupBitAllocator.Lease lease = bits.Rent())
            {
                Assert.AreEqual(0x01000000u, lease.Bit);
                Assert.AreEqual(1, bits.InUse);
            }
            Assert.AreEqual(0, bits.InUse, "the lease gave it back");
        }

        // ---- the bitmap ------------------------------------------------------------------------------------

        [Test]
        public void Selection_SetsClearsAndCounts()
        {
            var s = new BodySelection(70);
            Assert.IsTrue(s.IsEmpty);
            Assert.AreEqual(3, s.Words.Length, "70 slots take three words");

            s.Set(0);
            s.Set(31);
            s.Set(32);
            s.Set(69);
            Assert.AreEqual(4, s.Count);
            Assert.AreEqual(1u | (1u << 31), s.Words[0]);
            Assert.AreEqual(1u, s.Words[1]);
            Assert.AreEqual(1u << 5, s.Words[2]);
            Assert.IsTrue(s.Contains(31));
            Assert.IsFalse(s.Contains(30));
            Assert.IsFalse(s.Contains(70), "out of range is not in the selection");
            Assert.IsFalse(s.Contains(-1));

            s.SetRange(10, 5);
            Assert.AreEqual(9, s.Count);
            s.Clear(12);
            Assert.IsFalse(s.Contains(12));
            Assert.AreEqual(8, s.Count);
            s.Clear();
            Assert.IsTrue(s.IsEmpty);

            Assert.Throws<ArgumentOutOfRangeException>(() => s.Set(70));
            Assert.Throws<ArgumentOutOfRangeException>(() => s.SetRange(60, 11));
            Assert.Throws<ArgumentOutOfRangeException>(() => new BodySelection(0));
            Assert.Throws<ArgumentException>(() => s.Set(BodyHandle.Invalid));
            Assert.IsFalse(s.Contains(BodyHandle.Invalid));
        }

        // ---- the joint patch keeps what it promises (CPU) --------------------------------------------------

        // Which body turns: B (A stays), A (B stays), or B of a joint to the world.
        [Test]
        public void Oracle_JointPatch_KeepsTheDeformationOfTheJoint_AndTheBendAndStretch()
        {
            var rng = new System.Random(11);
            float worst = 0f;
            for (int trial = 0; trial < 600; trial++)
            {
                int which = trial % 3;
                var bodies = new CpuBodyArrays(3);
                for (int i = 0; i < 3; i++)
                    PutBody(bodies, i, RandomPoint(rng, 4f), RandomRotation(rng), 1f);
                if (which == 2)
                    bodies.State[0].rotation = new float4(0f, 0f, 0f, 1f);

                uint a = which == 2 ? AvbdConst.Invalid : 0u;
                var group = new BodySelection(3);
                group.Set(which == 1 ? 0 : 1);

                float3 rA = RandomPoint(rng, 1f);
                float3 rB = RandomPoint(rng, 1f);
                var record = new ConstraintRecord
                {
                    ident = new uint4(a, 1u, ConstraintFlagLayout.Pack(ConstraintFlags.HardLinear | ConstraintFlags.HardAngular | ConstraintFlags.Plastic | ConstraintFlags.PlasticLinear, ConstraintKind.Joint), 0u),
                    anchorA = new float4(rA, 0f),
                    anchorB = new float4(rB, 0f),
                };
                var plastic = new PlasticRecord
                {
                    rest = RandomRotation(rng).value,
                    restStart = RandomRotation(rng).value,
                    reserved = new float4(rA + RandomPoint(rng, 0.25f), 0f),
                    limits = new float4(1f, 1f, 1f, 1f),
                };
                var records = new[] { record };
                var plasticRecords = new[] { plastic };

                Probe before = Measure(bodies, records[0], plasticRecords[0]);
                quaternion r = quaternion.AxisAngle(math.normalize(RandomPoint(rng, 1f) + new float3(0.01f)), (float)rng.NextDouble() * 6f);
                CpuGroupRotate.Run(bodies, 3, group, 2, RandomPoint(rng, 1f), r, GroupRotateOptions.None, records, plasticRecords, new[] { 0 });
                Probe after = Measure(bodies, records[0], plasticRecords[0]);

                worst = math.max(worst, math.cmax(math.abs(after.linear - before.linear)));
                worst = math.max(worst, math.cmax(math.abs(after.angular - before.angular)));
                worst = math.max(worst, math.abs(after.bend - before.bend));
                worst = math.max(worst, math.abs(after.stretch - before.stretch));
            }
            Assert.Less(worst, 2e-4f, "the constraint values, the bend and the stretch of the joint are what they were");
        }

        [Test]
        public void Oracle_JointWithBothBodiesInTheGroupOrNone_IsLeftAlone()
        {
            var bodies = new CpuBodyArrays(4);
            for (int i = 0; i < 4; i++)
                PutBody(bodies, i, new float3(i, 0f, 0f), quaternion.identity, 1f);
            var record = new ConstraintRecord
            {
                ident = new uint4(0u, 1u, ConstraintFlagLayout.Pack(ConstraintFlags.HardLinear, ConstraintKind.Joint), 0u),
                anchorA = new float4(0.5f, 0f, 0f, 0f),
                anchorB = new float4(-0.5f, 0f, 0f, 0f),
            };

            var both = new BodySelection(4);
            both.Set(0);
            both.Set(1);
            var none = new BodySelection(4);
            none.Set(3);
            foreach (BodySelection group in new[] { both, none })
            {
                ConstraintRecord[] records = { record };
                CpuGroupRotate.Run(bodies, 4, group, 2, float3.zero, quaternion.RotateZ(1f), GroupRotateOptions.None, records, null, new[] { 0 });
                Assert.AreEqual(record.anchorA, records[0].anchorA);
                Assert.AreEqual(record.anchorB, records[0].anchorB);
                for (int i = 0; i < 4; i++) // put the bodies back for the next case
                    PutBody(bodies, i, new float3(i, 0f, 0f), quaternion.identity, 1f);
            }
        }

        // ---- the GPU ---------------------------------------------------------------------------------------

        [Test]
        public void Rotate_TurnsTheGroupAboutThePivot_AndNothingElse()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(32))
            using (var rotator = new AvbdGroupRotator(buffers))
            {
                BodyHandle pivot = Spawn(buffers, new float3(1f, 0f, 0f), 1f, 1u, float3.zero);
                BodyHandle a = Spawn(buffers, new float3(2f, 0f, 0f), 1f, 1u, new float3(1f, 0f, 0f));
                BodyHandle b = Spawn(buffers, new float3(1f, 1f, 0f), 2f, 1u, float3.zero);
                BodyHandle other = Spawn(buffers, new float3(5f, 5f, 5f), 1f, 0xFFFFFFFFu, float3.zero);
                BodyHandle wall = Spawn(buffers, new float3(1f, 2f, 0f), 0f, 1u, float3.zero); // static, in the selection
                buffers.ApplyEdits();
                Snapshot before = Read(buffers);

                var group = new BodySelection(buffers.Capacity);
                group.Set(a);
                group.Set(b);
                group.Set(wall);
                rotator.Rotate(group, pivot, float3.zero, quaternion.RotateZ(math.PI * 0.5f));
                Snapshot after = Read(buffers);

                AssertNear(new float3(1f, 1f, 0f), after.State[a.Slot].position.xyz, "a: the offset (1, 0, 0) turned to (0, 1, 0)", 1e-5f);
                AssertNear(new float3(0f, 0f, 0f), after.State[b.Slot].position.xyz, "b: the offset (0, 1, 0) turned to (-1, 0, 0)", 1e-5f);
                AssertQuaternionNear(quaternion.RotateZ(math.PI * 0.5f).value, after.State[a.Slot].rotation, "the rotation turned too");
                Assert.AreEqual(before.State[pivot.Slot], after.State[pivot.Slot], "the pivot body is not in the group");
                Assert.AreEqual(before.State[other.Slot], after.State[other.Slot], "another body");
                Assert.AreEqual(before.State[wall.Slot], after.State[wall.Slot], "a static body is not moved even if it is in the selection");

                foreach (BodyHandle h in new[] { a, b })
                {
                    Assert.AreEqual(after.State[h.Slot].position, after.State[h.Slot].startPosition, "a teleport: the step-start pose follows");
                    Assert.AreEqual(after.State[h.Slot].rotation, after.State[h.Slot].startRotation);
                    Assert.AreEqual(before.Mass[h.Slot].momentMass, after.Mass[h.Slot].momentMass, "mass and moments");
                    Assert.AreEqual(before.Shape[h.Slot].sizeFriction, after.Shape[h.Slot].sizeFriction, "shape");
                    Assert.AreEqual(before.Flags[h.Slot], after.Flags[h.Slot], "flags");
                }
                foreach (BodyHandle h in new[] { pivot, a, b, other, wall })
                    Assert.AreEqual(before.Motion[h.Slot], after.Motion[h.Slot], "the velocity vectors are what they were before the rotation");

                // The group mask: the scratch bit is gone from every body (the default mask of `other` had it), everything else is as it was.
                for (int slot = 0; slot < buffers.HighWaterMark; slot++)
                    Assert.AreEqual(before.Meta[slot].ident.y & ~ScratchBit, after.Meta[slot].ident.y, "mask of slot " + slot);
                Assert.AreEqual(0, rotator.Bits.InUse, "the bit was given back");
            }
        }

        [Test]
        public void Rotate_PivotGivenInTheFrameOfAVoxel_FollowsItsPoseNow()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var rotator = new AvbdGroupRotator(buffers))
            {
                // The pivot voxel is turned a quarter about y, so its local x axis points to -z: the point (1, 0, 0) in its frame is at (3, 0, -1).
                BodyDescriptor d = BodyDescriptor.Box(new float3(1f), 1f, new float3(3f, 0f, 0f));
                d.rotation = quaternion.RotateY(math.PI * 0.5f);
                BodyHandle pivot = buffers.Spawn(d);
                BodyHandle a = Spawn(buffers, new float3(3f, 0f, -3f), 1f, 1u, float3.zero);
                buffers.ApplyEdits();

                var group = new BodySelection(buffers.Capacity);
                group.Set(a);
                rotator.Rotate(group, pivot, new float3(1f, 0f, 0f), new float3(0f, 1f, 0f), math.PI * 0.5f);
                // a's offset from the center (3, 0, -1) is (0, 0, -2); a quarter turn about y takes -z to -x: the new position is (3 - 2, 0, -1).
                AssertNear(new float3(1f, 0f, -1f), Read(buffers).State[a.Slot].position.xyz, "about the point of the pivot voxel's frame", 1e-5f);
            }
        }

        [Test]
        public void RotateAboutLocalAxis_UsesTheAxisOfThePivotBodyAsItIsNow_LikeTheOracle()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var rotator = new AvbdGroupRotator(buffers))
            {
                // The pivot body is turned a quarter about y: its local z axis is the world x axis.
                BodyDescriptor d = BodyDescriptor.Box(new float3(1f), 1f, float3.zero);
                d.rotation = quaternion.RotateY(math.PI * 0.5f);
                BodyHandle pivot = buffers.Spawn(d);
                BodyHandle a = Spawn(buffers, new float3(0f, 1f, 0f), 1f, 1u, float3.zero);
                var applied = new List<EditCommand>();
                buffers.ApplyEdits(applied);
                var oracle = new CpuBodyArrays(16);
                oracle.Apply(applied);

                var group = new BodySelection(buffers.Capacity);
                group.Set(a);
                rotator.RotateAboutLocalAxis(group, pivot, float3.zero, new float3(0f, 0f, 2f), math.PI * 0.5f);
                CpuGroupRotate.RunAboutLocalAxis(oracle, buffers.HighWaterMark, group, pivot.Slot, float3.zero, new float3(0f, 0f, 2f), math.PI * 0.5f, GroupRotateOptions.None, null, null, null);

                // A quarter about the world x axis takes (0, 1, 0) to (0, 0, 1).
                Snapshot after = Read(buffers);
                AssertNear(new float3(0f, 0f, 1f), after.State[a.Slot].position.xyz, "about the axis of the pivot body", 1e-5f);
                Assert.Less(MaxDiff(oracle.State[a.Slot], after.State[a.Slot]), 5e-4f, "like the oracle");
                Assert.AreEqual(0u, after.Meta[a.Slot].ident.y & ScratchBit);
                Assert.Throws<ArgumentException>(() => rotator.RotateAboutLocalAxis(group, pivot, float3.zero, float3.zero, 1f), "no axis");
            }
        }

        [Test]
        public void Rotate_PivotVoxelInsideTheGroup_IsFoundBeforeAnyBodyMoves()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var rotator = new AvbdGroupRotator(buffers))
            {
                BodyHandle p = Spawn(buffers, new float3(2f, 0f, 0f), 1f, 1u, float3.zero);
                BodyHandle q = Spawn(buffers, new float3(4f, 0f, 0f), 1f, 1u, float3.zero);
                buffers.ApplyEdits();

                // The center is the point (1, 0, 0) of p's frame: (3, 0, 0), found before p moves. Both bodies of the group turn about it by a quarter about z:
                // p is at the offset (-1, 0, 0), which goes to (0, -1, 0), and q at (1, 0, 0), which goes to (0, 1, 0).
                var group = new BodySelection(buffers.Capacity);
                group.Set(p);
                group.Set(q);
                rotator.Rotate(group, p, new float3(1f, 0f, 0f), new float3(0f, 0f, 1f), math.PI * 0.5f);
                Snapshot after = Read(buffers);
                AssertNear(new float3(3f, -1f, 0f), after.State[p.Slot].position.xyz, "p", 1e-5f);
                AssertNear(new float3(3f, 1f, 0f), after.State[q.Slot].position.xyz, "q");
            }
        }

        [Test]
        public void RotateAll_RotatesMoreGroupsThanTheMaskHasBits_AndKeepsTheOrder()
        {
            RequireCompute();
            const int Groups = 45; // more than the 32 bits of a mask, with one scratch bit
            using (var buffers = new AvbdBodyBuffers(64))
            {
                var handles = new BodyHandle[Groups];
                for (int i = 0; i < Groups; i++)
                    handles[i] = Spawn(buffers, new float3(i * 2f, 0f, 0f), 1f, 1u, float3.zero);
                buffers.ApplyEdits();

                var bits = new GroupBitAllocator(1u << 31);
                using (var rotator = new AvbdGroupRotator(buffers, null, bits))
                {
                    var requests = new List<GroupRotation>();
                    for (int i = 0; i < Groups; i++)
                    {
                        var group = new BodySelection(buffers.Capacity);
                        group.Set(handles[i]);
                        // Each group turns about its own voxel: the place stays, the rotation turns.
                        requests.Add(new GroupRotation(group, handles[i], float3.zero, quaternion.RotateZ(0.01f * (i + 1))));
                    }
                    rotator.RotateAll(requests);
                }
                Assert.AreEqual(0, bits.InUse, "every call gave its bit back");

                Snapshot after = Read(buffers);
                for (int i = 0; i < Groups; i++)
                {
                    AssertNear(new float3(i * 2f, 0f, 0f), after.State[handles[i].Slot].position.xyz, "position of " + i, 1e-5f);
                    AssertQuaternionNear(quaternion.RotateZ(0.01f * (i + 1)).value, after.State[handles[i].Slot].rotation, "rotation of " + i);
                    Assert.AreEqual(1u, after.Meta[handles[i].Slot].ident.y, "the scratch bit is not left on body " + i);
                }

                // Two calls on the same voxel add up: the second starts from the pose the first left.
                using (var rotator = new AvbdGroupRotator(buffers, null, new GroupBitAllocator()))
                {
                    var group = new BodySelection(buffers.Capacity);
                    group.Set(handles[0]);
                    rotator.Rotate(group, handles[0], float3.zero, quaternion.RotateZ(0.5f));
                    rotator.Rotate(group, handles[0], float3.zero, quaternion.RotateZ(0.25f));
                    AssertQuaternionNear(quaternion.RotateZ(0.01f + 0.75f).value, Read(buffers).State[handles[0].Slot].rotation, "the rotations add up");
                }
            }
        }

        [Test]
        public void Rotate_NeedsAFreeBit_AndLeavesNothingBehindWithout()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            {
                BodyHandle a = Spawn(buffers, float3.zero, 1f, 1u, float3.zero);
                buffers.ApplyEdits();
                var bits = new GroupBitAllocator(1u << 30);
                using (var rotator = new AvbdGroupRotator(buffers, null, bits))
                {
                    var group = new BodySelection(buffers.Capacity);
                    group.Set(a);
                    uint held = bits.Acquire();
                    Assert.Throws<InvalidOperationException>(() => rotator.Rotate(group, a, float3.zero, quaternion.RotateZ(1f)), "no bit is free");
                    AssertNear(float3.zero, Read(buffers).State[a.Slot].position.xyz, "nothing moved");
                    Assert.AreEqual(1, bits.InUse, "the bit of the owner is still its own");
                    bits.Release(held);
                    Assert.DoesNotThrow(() => rotator.Rotate(group, a, float3.zero, quaternion.RotateZ(1f)));
                    Assert.AreEqual(0, bits.InUse);
                }
            }
        }

        [Test]
        public void Rotate_Gpu_MatchesTheOracle_OnRandomBodiesAndSelections()
        {
            RequireCompute();
            var rng = new System.Random(21);
            const int Capacity = 192;
            var oracle = new CpuBodyArrays(Capacity);
            var applied = new List<EditCommand>();

            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var rotator = new AvbdGroupRotator(buffers))
            {
                var handles = new List<BodyHandle>();
                for (int i = 0; i < 150; i++)
                {
                    BodyDescriptor d = BodyDescriptor.Box(new float3(0.5f + (float)rng.NextDouble()), i % 7 == 0 ? 0f : 0.5f + (float)rng.NextDouble(),
                        RandomPoint(rng, 10f));
                    d.rotation = RandomRotation(rng);
                    d.linearVelocity = RandomPoint(rng, 3f);
                    d.angularVelocity = RandomPoint(rng, 3f);
                    d.kinematic = i % 11 == 0;
                    d.groupMask = (uint)rng.Next(0, 8);
                    handles.Add(buffers.Spawn(d));
                }
                buffers.Remove(buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, float3.zero))); // a free slot below the high-water mark
                buffers.ApplyEdits(applied);
                oracle.Apply(applied);

                for (int round = 0; round < 6; round++)
                {
                    var group = new BodySelection(Capacity);
                    for (int i = 0; i < 150; i++)
                        if (rng.Next(0, 2) == 0)
                            group.Set(handles[i]);
                    group.Set(150); // the free slot: nothing happens to it
                    BodyHandle pivot = handles[rng.Next(0, 150)];
                    float3 local = RandomPoint(rng, 2f);
                    quaternion r = RandomRotation(rng);
                    GroupRotateOptions options = GroupRotateOptions.None;

                    rotator.Rotate(group, pivot, local, r, null, options);
                    CpuGroupRotate.Run(oracle, buffers.HighWaterMark, group, pivot.Slot, local, r, options, null, null, null);
                }

                Snapshot gpu = Read(buffers);
                for (int slot = 0; slot < Capacity; slot++)
                {
                    Assert.Less(MaxDiff(oracle.State[slot], gpu.State[slot]), 5e-4f, "state of slot " + slot);
                    Assert.Less(MaxDiff(oracle.Motion[slot], gpu.Motion[slot]), 5e-4f, "motion of slot " + slot);
                    Assert.AreEqual(oracle.Mass[slot], gpu.Mass[slot], "mass of slot " + slot);
                    Assert.AreEqual(oracle.Meta[slot].ident.y & ~Reserved, gpu.Meta[slot].ident.y & ~Reserved, "the other mask bits of slot " + slot);
                    if (!oracle.IsFree(slot))
                        Assert.AreEqual(0u, gpu.Meta[slot].ident.y & ScratchBit, "the scratch bit is cleared on slot " + slot);
                }
            }
        }

        [Test]
        public void Rotate_PatchesTheJointsThatCrossTheBorder_LikeTheOracle()
        {
            RequireCompute();
            const int Capacity = 32;
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            {
                var h = new BodyHandle[8];
                for (int i = 0; i < 8; i++)
                {
                    BodyDescriptor d = BodyDescriptor.Box(new float3(1f), 1f, new float3(i, 0.1f * i, 0f));
                    d.rotation = quaternion.RotateZ(0.1f * i);
                    h[i] = buffers.Spawn(d);
                }
                var applied = new List<EditCommand>();
                buffers.ApplyEdits(applied);
                var oracle = new CpuBodyArrays(Capacity);
                oracle.Apply(applied);

                float inf = float.PositiveInfinity;
                var half = new float3(0.5f, 0f, 0f);
                int outside = constraints.AddJoint(h[2], h[3], half, -half);                                                         // neither in the group
                int cross = constraints.AddJoint(h[3], h[4], half, -half, inf, inf, inf, 1e9f, 1.0f, inf, 1e9f, 3f);                // B in the group: plastic in both rows
                int inside = constraints.AddJoint(h[4], h[5], half, -half, inf, inf, inf, 1e9f, 1.0f);                               // both in the group
                int world = constraints.AddJoint(BodyHandle.Invalid, h[5], new float3(5f, 0.5f, 0f), -half);                         // a joint to the world: B in the group
                int reversed = constraints.AddJoint(h[6], h[1], half, -half, inf, inf, inf, 1e9f, 1.0f, inf, 1e9f, 3f);             // A in the group
                int spring = constraints.AddSpring(h[3], h[4], half, -half, 100f);
                constraints.Rebuild();
                int count = constraints.Count;

                var recordsBefore = new ConstraintRecord[count];
                constraints.ReadRecords(recordsBefore);
                PlasticRecord[] plasticBefore = constraints.ReadPlastic();

                var group = new BodySelection(Capacity);
                for (int i = 4; i <= 7; i++)
                    group.Set(h[i]);
                var listed = new List<int> { outside, cross, inside, world, reversed, spring };
                quaternion r = quaternion.AxisAngle(math.normalize(new float3(0.3f, 1f, 0.5f)), 0.9f);
                float3 local = new float3(0.5f, 0f, 0.25f);
                rotator.Rotate(group, h[3], local, r, listed);

                // The oracle on the same records.
                var recordsOracle = (ConstraintRecord[])recordsBefore.Clone();
                var plasticOracle = (PlasticRecord[])plasticBefore.Clone();
                CpuGroupRotate.Run(oracle, buffers.HighWaterMark, group, h[3].Slot, local, r, GroupRotateOptions.None, recordsOracle, plasticOracle, listed);

                var recordsGpu = new ConstraintRecord[count];
                constraints.ReadRecords(recordsGpu);
                PlasticRecord[] plasticGpu = constraints.ReadPlastic();
                for (int j = 0; j < count; j++)
                {
                    Assert.Less(MaxDiff(recordsOracle[j].anchorA, recordsGpu[j].anchorA), 5e-4f, "anchor A of joint " + j);
                    Assert.Less(MaxDiff(recordsOracle[j].anchorB, recordsGpu[j].anchorB), 5e-4f, "anchor B of joint " + j);
                    Assert.AreEqual(recordsBefore[j].ident, recordsGpu[j].ident, "bodies and flags of joint " + j);
                    Assert.AreEqual(recordsBefore[j].lambdaLin, recordsGpu[j].lambdaLin, "the multipliers are kept, joint " + j);
                }
                for (int s = 0; s < plasticGpu.Length; s++)
                {
                    Assert.Less(MaxDiff(plasticOracle[s].rest, plasticGpu[s].rest), 5e-4f, "rest of plastic slot " + s);
                    Assert.Less(MaxDiff(plasticOracle[s].restStart, plasticGpu[s].restStart), 5e-4f, "rest at creation of plastic slot " + s);
                    Assert.Less(MaxDiff(plasticOracle[s].reserved, plasticGpu[s].reserved), 5e-4f, "stretch origin of plastic slot " + s);
                    Assert.AreEqual(plasticBefore[s].limits, plasticGpu[s].limits, "the limits are kept, plastic slot " + s);
                }

                // What the patch does, by joint: the ones that move as a whole or not at all are as they were, the ones that cross changed.
                Assert.AreEqual(recordsBefore[outside].anchorA, recordsGpu[outside].anchorA);
                Assert.AreEqual(recordsBefore[outside].anchorB, recordsGpu[outside].anchorB);
                Assert.AreEqual(recordsBefore[inside].anchorA, recordsGpu[inside].anchorA);
                Assert.AreEqual(recordsBefore[inside].anchorB, recordsGpu[inside].anchorB);
                Assert.AreEqual(recordsBefore[cross].anchorA, recordsGpu[cross].anchorA, "A did not move: its anchor stays");
                Assert.AreNotEqual(recordsBefore[cross].anchorB, recordsGpu[cross].anchorB, "B moved: its anchor is re-expressed");
                Assert.AreEqual(recordsBefore[world].anchorA, recordsGpu[world].anchorA, "the world point stays");
                Assert.AreNotEqual(recordsBefore[world].anchorB, recordsGpu[world].anchorB);
                Assert.AreNotEqual(recordsBefore[reversed].anchorA, recordsGpu[reversed].anchorA, "here A moved");
                Assert.AreEqual(recordsBefore[reversed].anchorB, recordsGpu[reversed].anchorB);
                PoseMirror.Assert(buffers, "after a rotation");
            }
        }

        // ---- the group limited to the bodies connected to a master -------------------------------------------

        [Test]
        public void RotateConnected_WholeChain_MovesEveryBodyOfIt_LikeTheOracle()
        {
            RequireCompute();
            var r = RunChain(6, 0, 0, 0, new int[0]);
            Assert.IsFalse(r.limitHit);
            Assert.AreEqual(7, r.marked, "the six bodies of the chain and the one that is joined to body 2");
            Assert.AreEqual(6, r.moved, "every candidate that is connected to the master moves, and the one outside the chain is not a candidate");
        }

        [Test]
        public void RotateConnected_MasterInTheMiddle_MarksBothSides()
        {
            RequireCompute();
            var r = RunChain(6, 3, 0, 0, new int[0]);
            Assert.IsFalse(r.limitHit);
            Assert.AreEqual(7, r.marked);
            Assert.AreEqual(6, r.moved);
        }

        [Test]
        public void RotateConnected_BrokenJoint_LeavesTheCandidatesBeyondItWhereTheyAre()
        {
            RequireCompute();
            // Joint 2 joins bodies 2 and 3. The master is body 0 and the pivot is body 0: bodies 3, 4 and 5 are candidates, but no intact path leads to them.
            var r = RunChain(6, 0, 0, 0, new[] { 2 });
            Assert.IsFalse(r.limitHit);
            Assert.AreEqual(4, r.marked, "bodies 0, 1, 2 and the one joined to 2");
            Assert.AreEqual(3, r.moved, "bodies 0, 1 and 2 turn, 3, 4 and 5 do not");
        }

        [Test]
        public void RotateConnected_PivotNotConnectedToTheMaster_RotatesNothing()
        {
            RequireCompute();
            // The pivot is body 4 (the hinge of a plate that has broken off): the plate is not connected to the master, so none of it turns.
            var r = RunChain(6, 0, 4, 3, new[] { 2 });
            Assert.AreEqual(0, r.moved, "the candidates 3, 4 and 5 are cut off, and the pivot body is one of them");

            // The pivot is connected but every candidate is cut off: nothing turns either, and nothing was needed to find that out.
            r = RunChain(6, 0, 0, 3, new[] { 2 });
            Assert.AreEqual(0, r.moved);
        }

        [Test]
        public void RotateConnected_OnlyCandidatesTurn_EvenIfMoreBodiesAreConnected()
        {
            RequireCompute();
            // The whole chain is connected, the candidates are bodies 2 .. 5, the pivot body (1) is connected and not a candidate.
            var r = RunChain(6, 0, 1, 2, new int[0]);
            Assert.AreEqual(4, r.moved);
        }

        [Test]
        public void RotateConnected_LongPath_NeedsNoPassCount()
        {
            RequireCompute();
            // A chain of 25 bodies: the farthest is 24 joints from the master. The number of iterations does not depend on the length of the path (the limit is not hit).
            var r = RunChain(25, 0, 0, 0, new int[0]);
            Assert.IsFalse(r.limitHit);
            Assert.AreEqual(25, r.moved);
        }

        [Test]
        public void Connectivity_Refresh_FollowsABreakAndARepair()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                var h = new BodyHandle[3];
                for (int i = 0; i < 3; i++)
                    h[i] = Spawn(buffers, new float3(i, 0f, 0f), 1f, 1u, float3.zero);
                var half = new float3(0.5f, 0f, 0f);
                int j0 = constraints.AddJoint(h[0], h[1], half, -half);
                int j1 = constraints.AddJoint(h[1], h[2], half, -half);
                buffers.ApplyEdits();
                constraints.Rebuild();
                var records = new ConstraintRecord[constraints.Count];
                constraints.ReadRecords(records);

                Assert.IsFalse(connectivity.HasObject);
                connectivity.SetObject(h[0]);
                Assert.IsFalse(connectivity.ReadStatus().valid, "nothing is marked before the first Refresh");
                Assert.AreEqual(0, connectivity.ReadMarks().Count);

                connectivity.Refresh(true);
                Assert.IsTrue(connectivity.ReadStatus().valid);
                Assert.AreEqual(3, connectivity.ReadMarks().Count);

                records[j1].ident.z |= (uint)ConstraintFlags.Broken;
                constraints.WriteRecords(records);
                Assert.AreEqual(3, connectivity.ReadMarks().Count, "the marks are a snapshot: they change at the next Refresh");
                connectivity.Refresh(true);
                var marks = connectivity.ReadMarks();
                Assert.IsTrue(marks.Contains(h[0]));
                Assert.IsTrue(marks.Contains(h[1]));
                Assert.IsFalse(marks.Contains(h[2]), "the joint to body 2 broke");

                connectivity.Refresh(true);
                Assert.AreEqual(2, connectivity.ReadMarks().Count, "a second Refresh of the same state gives the same marks");

                records[j1].ident.z &= ~(uint)ConstraintFlags.Broken;
                constraints.WriteRecords(records);
                connectivity.Refresh(true);
                Assert.AreEqual(3, connectivity.ReadMarks().Count, "the joint is whole again");
                Assert.IsFalse(connectivity.ReadStatus().limitHit);
            }
        }

        [Test]
        public void Islands_PathWithManyLocalMinima_NeedsMoreThanOneHook_AndIsFoundWithTheDefaults()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                var h = new BodyHandle[16];
                for (int i = 0; i < 16; i++)
                {
                    h[i] = Spawn(buffers, new float3(i, 0f, 0f), 1f, 1u, float3.zero);
                    Assert.AreEqual(i, h[i].Slot, "the test builds a path out of slot numbers");
                }

                // A path through the slots 0, 8, 1, 9, 2, 10, ...: every small slot is a local minimum (both its neighbors are larger), so one hook leaves eight roots.
                var path = new[] { 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15 };
                var half = new float3(0.5f, 0f, 0f);
                for (int i = 0; i < 15; i++)
                    constraints.AddJoint(h[path[i]], h[path[i + 1]], half, -half);
                buffers.ApplyEdits();
                constraints.Rebuild();
                AvbdIslands islands = constraints.Islands;

                // One iteration is a hook that finds work: the pass cannot know it is done. It publishes what it has, which can only be too fine, never too coarse.
                islands.MaxIterations = 1;
                connectivity.SetObject(h[15]);
                connectivity.Refresh(true);
                var status = islands.ReadStatus();
                Assert.IsFalse(status.lastDone, "one hook is not enough, and the pass says so");
                Assert.IsTrue(status.ranOut);
                Assert.IsTrue(status.published, "the joint labels are published by a pass that ran out too");
                Assert.IsTrue(connectivity.ReadStatus().limitHit);
                Assert.IsTrue(connectivity.ReadStatus().valid);
                Assert.IsTrue(connectivity.ReadMarks().Contains(h[15]), "the master is marked; how much of the path is depends on the order of the threads");
                uint[] partial = islands.ReadLabels();
                for (int i = 0; i < 16; i++)
                    Assert.LessOrEqual(partial[i], (uint)i, "a label only goes down from the body's own slot, to a slot of the path");

                islands.MaxIterations = 32;
                connectivity.Refresh(true);
                status = islands.ReadStatus();
                Assert.IsTrue(status.lastDone);
                Assert.IsFalse(status.ranOut);
                Assert.IsFalse(connectivity.ReadStatus().limitHit);
                Assert.AreEqual(16, connectivity.ReadMarks().Count, "every body of the path is in the island of the master");
                foreach (uint label in islands.ReadLabels())
                    Assert.AreEqual(0u, label, "the label is the smallest slot of the island");

                // The defaults find it too.
                islands.MaxIterations = AvbdSolverSettings.Default.islandIterations;
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                Assert.IsFalse(connectivity.ReadStatus().limitHit, "a path of 16 bodies is done within the default number of iterations");
                Assert.AreEqual(16, connectivity.ReadMarks().Count);
            }
        }

        [Test]
        public void Islands_LabelsAgreeWithTheCpuOracle_ForRandomGraphsWithKinematicBodiesSpringsAndBrokenJoints()
        {
            RequireCompute();
            const int Capacity = 64;
            for (int seed = 0; seed < 4; seed++)
            {
                var rng = new System.Random(seed);
                using (var buffers = new AvbdBodyBuffers(Capacity))
                using (var constraints = new AvbdConstraintBuffers(buffers, 128, null, 0, 128))
                {
                    var h = new BodyHandle[Capacity - 8]; // some slots stay unused
                    for (int i = 0; i < h.Length; i++)
                    {
                        var d = BodyDescriptor.Box(new float3(1f), i % 7 == 3 ? 0f : 1f, new float3(i, 0f, 0f)); // every seventh is static
                        d.kinematic = i % 9 == 5;
                        h[i] = buffers.Spawn(d);
                    }
                    var applied = new List<EditCommand>();
                    buffers.ApplyEdits(applied);
                    var oracle = new CpuBodyArrays(Capacity);
                    oracle.Apply(applied);

                    var half = new float3(0.5f, 0f, 0f);
                    for (int i = 0; i < 70; i++)
                    {
                        int a = rng.Next(h.Length), b = rng.Next(h.Length);
                        if (a == b)
                            continue;
                        if (rng.Next(5) == 0)
                            constraints.AddSpring(h[a], h[b], half, -half, 100f);
                        else
                            constraints.AddJoint(h[a], h[b], half, -half);
                    }
                    constraints.AddJoint(BodyHandle.Invalid, h[0], new float3(0f, 0.5f, 0f), -half); // a joint to the world is no edge
                    constraints.Rebuild();
                    var records = new ConstraintRecord[constraints.Count];
                    constraints.ReadRecords(records);
                    for (int i = 0; i < records.Length; i++)
                        if (rng.Next(6) == 0)
                            records[i].ident.z |= (uint)ConstraintFlags.Broken;
                    constraints.WriteRecords(records);

                    constraints.Islands.Prepare();
                    constraints.Islands.MaxIterations = 32; // the joints join slots in no order: this test is of the labels, not of how many iterations the default is enough for
                    constraints.Islands.Compute(constraints);
                    uint[] gpu = constraints.Islands.ReadLabels();
                    uint[] cpu = CpuIslands.Label(oracle, records);
                    Assert.IsTrue(constraints.Islands.ReadStatus().lastDone, "seed " + seed);
                    for (int slot = 0; slot < Capacity; slot++)
                        Assert.AreEqual(cpu[slot], gpu[slot], "label of slot " + slot + ", seed " + seed);
                }
            }
        }

        [Test]
        public void Islands_AreFoundAgainByEveryCompute_WithoutLookingForAChange()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            {
                var h = new BodyHandle[4];
                for (int i = 0; i < 4; i++)
                    h[i] = Spawn(buffers, new float3(i, 0f, 0f), 1f, 1u, float3.zero);
                var half = new float3(0.5f, 0f, 0f);
                constraints.AddJoint(h[0], h[1], half, -half);
                int bridge = constraints.AddJoint(h[1], h[2], half, -half);
                constraints.AddJoint(h[2], h[3], half, -half);
                buffers.ApplyEdits();
                constraints.Rebuild();
                var records = new ConstraintRecord[constraints.Count];
                constraints.ReadRecords(records);

                AvbdIslands islands = constraints.Islands;
                islands.Prepare();
                islands.Compute(constraints);
                uint[] labels = islands.ReadLabels();
                Assert.AreEqual(labels[h[0].Slot], labels[h[3].Slot], "one island");

                records[bridge].ident.z |= (uint)ConstraintFlags.Broken;
                constraints.WriteRecords(records);
                islands.Compute(constraints);
                labels = islands.ReadLabels();
                Assert.AreEqual(labels[h[0].Slot], labels[h[1].Slot]);
                Assert.AreEqual(labels[h[2].Slot], labels[h[3].Slot]);
                Assert.AreNotEqual(labels[h[1].Slot], labels[h[2].Slot], "the joint broke: two islands");

                records[bridge].ident.z &= ~(uint)ConstraintFlags.Broken;
                constraints.WriteRecords(records);
                islands.Compute(constraints);
                labels = islands.ReadLabels();
                Assert.AreEqual(labels[h[0].Slot], labels[h[3].Slot], "repaired: one island again");
                Assert.AreEqual(3, islands.ComputeCount);
            }
        }

        [Test]
        public void Islands_TheContactIslandsHoldAPileTogether_AndTheJointIslandsDoNot()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(8))
            using (var constraints = new AvbdConstraintBuffers(buffers, 4, null, 32))
            {
                BodyHandle ground = buffers.Spawn(BodyDescriptor.Box(new float3(20f, 1f, 20f), 0f, new float3(0f, -0.5f, 0f)));
                BodyHandle lower = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, 0.495f, 0f)));
                BodyHandle upper = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, 1.485f, 0f)));
                BodyHandle apart = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(5f, 0.495f, 0f)));
                AvbdSolverSettings settings = AvbdSolverSettings.Default;
                settings.enableSleeping = true;
                settings.sleepMinSteps = 1000; // nothing falls asleep in this test
                using (var solver = new AvbdSolver(buffers, settings, null, constraints))
                {
                    for (int i = 0; i < 3; i++)
                        solver.Step();

                    AvbdIslands islands = constraints.Islands;
                    Assert.IsTrue(islands.ReadContactStatus().lastDone);
                    uint[] contact = islands.ReadContactLabels();
                    uint[] joint = islands.ReadLabels();
                    Assert.AreEqual(contact[lower.Slot], contact[upper.Slot], "the box on the box: one contact island");
                    Assert.AreNotEqual(contact[lower.Slot], contact[apart.Slot], "the static ground joins nothing");
                    Assert.AreEqual((uint)ground.Slot, contact[ground.Slot]);
                    Assert.AreNotEqual(joint[lower.Slot], joint[upper.Slot], "a contact is no joint");
                }
            }
        }

        [Test]
        public void Sleeping_AddsUpTheVelocityOfTheWindow_MovingAndTurning()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(8))
            using (var constraints = new AvbdConstraintBuffers(buffers, 4, null, 8))
            {
                // Four boxes far apart, no gravity, so each keeps its velocity. A sum of up to 0.1 m/s is within the default threshold (0.5 * 0.1^2 = 0.005).
                BodyHandle still = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, float3.zero));
                BodyDescriptor d = BodyDescriptor.Box(new float3(1f), 1f, new float3(5f, 0f, 0f));
                d.angularVelocity = new float3(0f, 2f, 0f);
                BodyHandle spinning = buffers.Spawn(d);
                d = BodyDescriptor.Box(new float3(1f), 1f, new float3(10f, 0f, 0f));
                d.linearVelocity = new float3(0f, 0f, 0.01f); // the sum passes 0.1 m/s only after 10 steps, and it sleeps before that
                BodyHandle creeping = buffers.Spawn(d);
                d = BodyDescriptor.Box(new float3(1f), 1f, new float3(15f, 0f, 0f));
                d.linearVelocity = new float3(0f, 0f, 0.06f); // one step is within the threshold, two added up are not: never 5 quiet steps in a row
                BodyHandle drifting = buffers.Spawn(d);
                AvbdSolverSettings settings = AvbdSolverSettings.Default;
                settings.gravity = float3.zero;
                settings.enableSleeping = true;
                settings.sleepMinSteps = 5;
                using (var solver = new AvbdSolver(buffers, settings, null, constraints))
                {
                    for (int i = 0; i < 20; i++)
                        solver.Step();
                    var flags = new uint[buffers.Capacity];
                    buffers.Flags.GetData(flags);
                    Assert.AreNotEqual(0u, flags[still.Slot] & (uint)BodyFlags.Asleep, "still");
                    Assert.AreEqual(0u, flags[spinning.Slot] & (uint)BodyFlags.Asleep, "the rotation counts");
                    Assert.AreNotEqual(0u, flags[creeping.Slot] & (uint)BodyFlags.Asleep, "creeping slowly enough");
                    Assert.AreEqual(0u, flags[drifting.Slot] & (uint)BodyFlags.Asleep, "the velocities of the window are added up");
                }
            }
        }

        // Five bodies in a row joined one to the next: the master is the first, the candidates are the other four, and the joint to patch is the one between the first and the second.
        static void MakeRow(AvbdBodyBuffers buffers, AvbdConstraintBuffers constraints, out BodyHandle[] h, out List<int> joints)
        {
            h = new BodyHandle[5];
            for (int i = 0; i < 5; i++)
                h[i] = Spawn(buffers, new float3(i, 0.1f * i, 0f), 1f, 1u, new float3(0f, 1f, 0f));
            var half = new float3(0.5f, 0f, 0f);
            joints = new List<int>();
            for (int i = 0; i < 4; i++)
                joints.Add(constraints.AddJoint(h[i], h[i + 1], half, -half));
            buffers.ApplyEdits();
            constraints.Rebuild();
        }

        [Test]
        public void RotateConnected_WithAGroupRotateSet_MatchesTheCallWithTheBitmap()
        {
            RequireCompute();
            using (var buffersA = new AvbdBodyBuffers(16))
            using (var constraintsA = new AvbdConstraintBuffers(buffersA, 16, null, 0, 16))
            using (var rotatorA = new AvbdGroupRotator(buffersA, constraintsA))
            using (var connectivityA = new AvbdConnectivity(buffersA, constraintsA))
            using (var buffersB = new AvbdBodyBuffers(16))
            using (var constraintsB = new AvbdConstraintBuffers(buffersB, 16, null, 0, 16))
            using (var rotatorB = new AvbdGroupRotator(buffersB, constraintsB))
            using (var connectivityB = new AvbdConnectivity(buffersB, constraintsB))
            {
                MakeRow(buffersA, constraintsA, out BodyHandle[] a, out List<int> jointsA);
                MakeRow(buffersB, constraintsB, out BodyHandle[] b, out List<int> jointsB);
                var candidatesA = new BodySelection(buffersA.Capacity);
                var candidatesB = new BodySelection(buffersB.Capacity);
                for (int i = 1; i < 5; i++)
                {
                    candidatesA.Set(a[i]);
                    candidatesB.Set(b[i]);
                }
                var patched = new List<int> { jointsA[0] };
                connectivityA.SetObject(a[0]);
                connectivityB.SetObject(b[0]);
                connectivityA.Refresh(true);
                connectivityB.Refresh(true);
                Snapshot before = Read(buffersA);

                var up = new float3(0f, 0f, 1f);
                var local = new float3(0.25f, 0f, 0f);
                using (GroupRotateSet set = rotatorB.CreateSet(candidatesB, patched))
                {
                    Assert.IsFalse(set.IsEmpty);
                    Assert.AreEqual(1, set.JointCount);
                    // Twice, so that the second call starts from what the first left, and the set is used again as it is.
                    for (int call = 0; call < 2; call++)
                    {
                        rotatorA.RotateConnectedAboutLocalAxis(connectivityA, candidatesA, a[1], local, up, 0.4f, patched);
                        rotatorB.RotateConnectedSetAboutLocalAxis(connectivityB, set, b[1], local, up, 0.4f);
                    }
                }

                Snapshot afterA = Read(buffersA);
                Snapshot afterB = Read(buffersB);
                Assert.Greater(MaxDiff(before.State[a[3].Slot], afterA.State[a[3].Slot]), 1e-4f, "the call moved something");
                for (int i = 0; i < 5; i++)
                {
                    Assert.Less(MaxDiff(afterA.State[a[i].Slot], afterB.State[b[i].Slot]), 1e-6f, "pose of body " + i);
                    Assert.Less(MaxDiff(afterA.Motion[a[i].Slot], afterB.Motion[b[i].Slot]), 1e-6f, "velocity of body " + i);
                }
                var recordsA = new ConstraintRecord[constraintsA.Count];
                var recordsB = new ConstraintRecord[constraintsB.Count];
                constraintsA.ReadRecords(recordsA);
                constraintsB.ReadRecords(recordsB);
                for (int j = 0; j < recordsA.Length; j++)
                {
                    Assert.Less(MaxDiff(recordsA[j].anchorA, recordsB[j].anchorA), 1e-6f, "anchor A of joint " + j);
                    Assert.Less(MaxDiff(recordsA[j].anchorB, recordsB[j].anchorB), 1e-6f, "anchor B of joint " + j);
                }
            }
        }

        [Test]
        public void GroupRotateSet_RejectsBadInput()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints) { ValidateInput = true })
            using (var other = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeRow(buffers, constraints, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                var candidates = new BodySelection(buffers.Capacity);
                candidates.Set(h[1]);
                var up = new float3(0f, 0f, 1f);

                Assert.Throws<ArgumentNullException>(() => rotator.CreateSet(null));
                Assert.Throws<ArgumentException>(() => rotator.CreateSet(new BodySelection(8)), "wrong capacity");
                Assert.Throws<ArgumentOutOfRangeException>(() => rotator.CreateSet(candidates, new[] { 99 }), "no such joint");

                GroupRotateSet set = rotator.CreateSet(candidates, new[] { joints[0] });
                Assert.Throws<ArgumentNullException>(() => rotator.RotateConnectedAboutLocalAxis(connectivity, null, h[0], float3.zero, up, 1f));
                Assert.Throws<ArgumentException>(() => other.RotateConnectedSetAboutLocalAxis(connectivity, set, h[0], float3.zero, up, 1f), "the set is for another rotator");
                Assert.Throws<ArgumentException>(() => rotator.RotateConnectedSetAboutLocalAxis(connectivity, set, h[0], float3.zero, float3.zero, 1f), "no axis");
                Assert.DoesNotThrow(() => rotator.RotateConnectedSetAboutLocalAxis(connectivity, set, h[0], float3.zero, up, 1f));
                set.Dispose();
                Assert.Throws<ArgumentException>(() => rotator.RotateConnectedSetAboutLocalAxis(connectivity, set, h[0], float3.zero, up, 1f), "the set was disposed");

                using (GroupRotateSet empty = rotator.CreateSet(new BodySelection(buffers.Capacity)))
                {
                    Assert.IsTrue(empty.IsEmpty);
                    Assert.DoesNotThrow(() => rotator.RotateConnectedSetAboutLocalAxis(connectivity, empty, h[0], float3.zero, up, 1f), "nothing to turn");
                }
            }
        }

        // Five bodies at rest in a row (x = 0 to 4, at height y), joined one to the next. The first is the master of the object, the other four are the plate.
        static void MakeStillRow(AvbdBodyBuffers buffers, AvbdConstraintBuffers constraints, float y, out BodyHandle[] h, out List<int> joints)
        {
            h = new BodyHandle[5];
            for (int i = 0; i < 5; i++)
                h[i] = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(i, y, 0f)));
            buffers.ApplyEdits();
            var half = new float3(0.5f, 0f, 0f);
            joints = new List<int>();
            for (int i = 0; i < 4; i++)
                joints.Add(constraints.AddJoint(h[i], h[i + 1], half, -half));
            constraints.Rebuild();
        }

        static BodySelection Plate(AvbdBodyBuffers buffers, BodyHandle[] h)
        {
            var plate = new BodySelection(buffers.Capacity);
            for (int i = 1; i < 5; i++)
                plate.Set(h[i]);
            return plate;
        }

        [Test]
        public void RotateConnected_KeepStart_LeavesTheStartPoseAlone()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                var up = new float3(0f, 0f, 1f);
                var local = new float3(0.25f, 0f, 0f);
                int slot = h[3].Slot;

                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                {
                    Snapshot start = Read(buffers);
                    rotator.RotateConnectedSetAboutLocalAxis(connectivity, set, h[1], local, up, 0.2f);
                    Snapshot plain = Read(buffers);
                    Assert.Greater(MaxDiff(start.State[slot].position, plain.State[slot].position), 1e-3f, "the body turned");
                    Assert.AreEqual(0f, MaxDiff(plain.State[slot].position, plain.State[slot].startPosition), "without the option the start pose follows the rotation");
                    Assert.AreEqual(0f, MaxDiff(plain.State[slot].rotation, plain.State[slot].startRotation));

                    rotator.RotateConnectedSetAboutLocalAxis(connectivity, set, h[1], local, up, 0.2f, GroupRotateOptions.KeepStart);
                    Snapshot kept = Read(buffers);
                    Assert.Greater(MaxDiff(plain.State[slot].position, kept.State[slot].position), 1e-3f, "the body turned again");
                    Assert.AreEqual(0f, MaxDiff(plain.State[slot].startPosition, kept.State[slot].startPosition), "KeepStart: the start position is as it was");
                    Assert.AreEqual(0f, MaxDiff(plain.State[slot].startRotation, kept.State[slot].startRotation), "KeepStart: the start rotation is as it was");
                    Assert.AreEqual(0f, MaxDiff(plain.State[h[0].Slot], kept.State[h[0].Slot]), "the master is not a candidate");
                }
            }
        }

        // The default settings without gravity: the rows below float, so the only motion is the turn.
        static AvbdSolverSettings NoGravity()
        {
            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            settings.gravity = float3.zero;
            return settings;
        }

        // The plate of a row turns by the speed limit times dt in a step, and leaves the step moving the way it turned: the velocity update saw the turn (the start pose is kept).
        // 0.6 rad about z through the point 0.25 m from the center of body 1, at 3 rad/s and 60 steps per second: 0.05 rad per step, 12 steps.
        [Test]
        public void Driver_TurnsByTheSpeedLimitInEachStep_AndTheVelocityUpdateSeesTheTurn()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupRotationDrive drive = driver.AddDrive(connectivity, set, h[1], new float3(0.25f, 0f, 0f), new float3(0f, 0f, 1f), 3f);
                    Assert.AreEqual(1, driver.DriveCount);
                    drive.TargetAngle = 0.6f;

                    solver.Step();
                    float dt = solver.Settings.dt;
                    Assert.AreEqual(3f * dt, drive.Angle, 1e-6f, "one step turns by speed x dt");
                    Assert.IsFalse(drive.IsDone);
                    Snapshot first = Read(buffers);
                    float angularZ = first.Motion[h[3].Slot].angularVel.z;
                    Assert.That(angularZ, Is.InRange(2f, 4f), "the plate leaves the step turning at about 3 rad/s: " + angularZ);
                    float tangent = first.Motion[h[4].Slot].linearVel.y; // body 4 is about 2.75 m from the pivot: about 3 x 2.75 m/s
                    Assert.That(tangent, Is.InRange(6f, 10f), "and its voxels move along the arc: " + tangent);
                    Assert.Less(math.abs(first.Motion[h[0].Slot].angularVel.z), 0.5f, "the master does not turn");
                    Assert.Less(math.abs(first.Motion[h[0].Slot].linearVel.y), 0.5f);

                    for (int i = 0; i < 11; i++)
                        solver.Step();
                    Assert.AreEqual(0.6f, drive.Angle, 1e-6f, "twelve steps of 0.05 rad reach the target");
                    Assert.IsTrue(drive.IsDone);
                    solver.Step();
                    Assert.AreEqual(0.6f, drive.Angle, "nothing is left to turn");

                    drive.TargetAngle = 0.3f; // back, at the same speed
                    solver.Step();
                    Assert.AreEqual(0.6f - 3f * dt, drive.Angle, 1e-5f, "the target can go back");

                    driver.RemoveDrive(drive);
                    Assert.AreEqual(0, driver.DriveCount);
                    float stopped = drive.Angle;
                    solver.Step();
                    Assert.AreEqual(stopped, drive.Angle, "a removed drive turns nothing");
                }
            }
        }

        [Test]
        public void Driver_PlateThatIsCutOffFromTheMaster_DoesNotTurn()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                var records = new ConstraintRecord[constraints.Count];
                constraints.ReadRecords(records);
                records[joints[0]].ident.z |= (uint)ConstraintFlags.Broken; // the only joint between the master and the plate
                constraints.WriteRecords(records);
                connectivity.SetObject(h[0]);
                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupRotationDrive drive = driver.AddDrive(connectivity, set, h[1], new float3(0.25f, 0f, 0f), new float3(0f, 0f, 1f), 3f);
                    drive.TargetAngle = 0.6f;
                    solver.Step();
                    Assert.AreEqual(3f * solver.Settings.dt, drive.Angle, 1e-6f, "the angle is counted on the CPU either way");
                    Snapshot after = Read(buffers);
                    for (int i = 1; i < 5; i++)
                        Assert.Less(math.abs(after.Motion[h[i].Slot].angularVel.z), 0.5f, "the plate body " + i + " is not connected: it does not turn");
                }
            }
        }

        [Test]
        public void Driver_TurnsSeveralGroupsIndependently()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(32))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivityA = new AvbdConnectivity(buffers, constraints))
            using (var connectivityB = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] a, out List<int> jointsA);
                MakeStillRow(buffers, constraints, 20f, out BodyHandle[] b, out List<int> jointsB);
                connectivityA.SetObject(a[0]);
                connectivityB.SetObject(b[0]);
                var axis = new float3(0f, 0f, 1f);
                var local = new float3(0.25f, 0f, 0f);
                using (GroupRotateSet setA = rotator.CreateSet(Plate(buffers, a), new[] { jointsA[0] }))
                using (GroupRotateSet setB = rotator.CreateSet(Plate(buffers, b), new[] { jointsB[0] }))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupRotationDrive driveA = driver.AddDrive(connectivityA, setA, a[1], local, axis, 3f);
                    GroupRotationDrive driveB = driver.AddDrive(connectivityB, setB, b[1], local, axis, 6f);
                    driveA.TargetAngle = 0.6f;
                    driveB.TargetAngle = -0.6f;

                    solver.Step();
                    float dt = solver.Settings.dt;
                    Assert.AreEqual(3f * dt, driveA.Angle, 1e-6f);
                    Assert.AreEqual(-6f * dt, driveB.Angle, 1e-6f);
                    Snapshot after = Read(buffers);
                    Assert.That(after.Motion[a[3].Slot].angularVel.z, Is.InRange(2f, 4f), "airplane A turns up at 3 rad/s");
                    Assert.That(after.Motion[b[3].Slot].angularVel.z, Is.InRange(-7f, -5f), "airplane B turns the other way at 6 rad/s");
                    Assert.Less(math.abs(after.Motion[a[0].Slot].angularVel.z), 0.5f);
                    Assert.Less(math.abs(after.Motion[b[0].Slot].angularVel.z), 0.5f);

                    driveB.TargetAngle = 0f; // B goes back to where it was, A goes on
                    driveB.MaxAngularSpeed = 1000f;
                    solver.Step();
                    Assert.AreEqual(0f, driveB.Angle, "a limit above what is left turns the rest in one step");
                    Assert.AreEqual(6f * dt, driveA.Angle, 1e-6f);
                }
            }
        }

        [Test]
        public void Driver_KeepStartFalse_TurnsWithoutVelocity_NextToADriveThatGivesIt()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(32))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivityA = new AvbdConnectivity(buffers, constraints))
            using (var connectivityB = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] a, out List<int> jointsA);
                MakeStillRow(buffers, constraints, 20f, out BodyHandle[] b, out List<int> jointsB);
                connectivityA.SetObject(a[0]);
                connectivityB.SetObject(b[0]);
                var axis = new float3(0f, 0f, 1f);
                var local = new float3(0.25f, 0f, 0f);
                using (GroupRotateSet setA = rotator.CreateSet(Plate(buffers, a), new[] { jointsA[0] }))
                using (GroupRotateSet setB = rotator.CreateSet(Plate(buffers, b), new[] { jointsB[0] }))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupRotationDrive withVelocity = driver.AddDrive(connectivityA, setA, a[1], local, axis, 3f);
                    GroupRotationDrive jump = driver.AddDrive(connectivityB, setB, b[1], local, axis, 3f, startPose: GroupStartPose.Reset);
                    Assert.AreEqual(GroupStartPose.Keep, withVelocity.StartPose, "the default");
                    Assert.AreEqual(GroupStartPose.Reset, jump.StartPose);
                    withVelocity.TargetAngle = 0.6f;
                    jump.TargetAngle = 0.6f;

                    solver.Step();
                    Assert.AreEqual(withVelocity.Angle, jump.Angle, 1e-6f, "both turn by the same angle");
                    Snapshot after = Read(buffers);
                    Assert.That(after.Motion[a[3].Slot].angularVel.z, Is.InRange(2f, 4f), "the drive that keeps the start pose gives the plate its velocity");
                    Assert.Less(math.abs(after.Motion[b[3].Slot].angularVel.z), 0.5f, "the drive that resets it turns the plate as a jump");
                    Assert.Less(math.abs(after.Motion[b[4].Slot].linearVel.y), 0.5f);
                    Assert.AreEqual(0f, MaxDiff(after.State[b[3].Slot].position, after.State[b[3].Slot].startPosition), "the start pose of the jump follows the turn");
                    Assert.Greater(MaxDiff(after.State[a[3].Slot].position, after.State[a[3].Slot].startPosition), 1e-4f, "and the other keeps its start pose");
                }
            }
        }

        [Test]
        public void Driver_ListensToTheSolverOnlyWhileThereIsSomethingToTurn()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                {
                    var driver = new AvbdGroupRotationDriver(solver, rotator);
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "a new driver has no drive");
                    GroupRotationDrive drive = driver.AddDrive(connectivity, set, h[1], new float3(0.25f, 0f, 0f), new float3(0f, 0f, 1f), 6f);
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "a drive at its target has nothing to turn");
                    drive.TargetAngle = 0.15f; // 0.1 rad per step: two steps
                    Assert.IsTrue(solver.HasBeforeVelocityUpdateHandler, "the target is not reached");
                    solver.Step();
                    Assert.IsTrue(solver.HasBeforeVelocityUpdateHandler);
                    solver.Step();
                    Assert.IsTrue(drive.IsDone);
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "the target is reached: the solver is free to run its tail on the async queue again");
                    drive.TargetAngle = 0f;
                    Assert.IsTrue(solver.HasBeforeVelocityUpdateHandler);
                    driver.RemoveDrive(drive);
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "a removed drive needs no steps");
                    drive = driver.AddDrive(connectivity, set, h[1], float3.zero, new float3(0f, 0f, 1f), 1f);
                    drive.TargetAngle = 1f;
                    Assert.IsTrue(solver.HasBeforeVelocityUpdateHandler);
                    driver.Dispose();
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "a disposed driver is not listening");
                }
            }
        }

        [Test]
        public void Driver_RejectsBadInput()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var other = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                var axis = new float3(0f, 0f, 1f);
                Assert.Throws<ArgumentNullException>(() => new AvbdGroupRotationDriver(null, rotator));
                Assert.Throws<ArgumentNullException>(() => new AvbdGroupRotationDriver(solver, null));
                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h)))
                using (GroupRotateSet otherSet = other.CreateSet(Plate(buffers, h)))
                {
                    var driver = new AvbdGroupRotationDriver(solver, rotator);
                    Assert.Throws<ArgumentNullException>(() => driver.AddDrive(null, set, h[1], float3.zero, axis, 1f));
                    Assert.Throws<ArgumentNullException>(() => driver.AddDrive(connectivity, null, h[1], float3.zero, axis, 1f));
                    Assert.Throws<ArgumentException>(() => driver.AddDrive(connectivity, otherSet, h[1], float3.zero, axis, 1f), "the set is for another rotator");
                    Assert.Throws<ArgumentException>(() => driver.AddDrive(connectivity, set, h[1], float3.zero, float3.zero, 1f), "no axis");
                    Assert.Throws<ArgumentException>(() => driver.AddDrive(connectivity, set, BodyHandle.Invalid, float3.zero, axis, 1f));
                    Assert.Throws<ArgumentException>(() => driver.AddDrive(connectivity, set, h[1], float3.zero, axis, 0f), "speed");
                    Assert.Throws<ArgumentException>(() => driver.AddDrive(connectivity, set, h[1], float3.zero, axis, float.NaN), "speed");
                    GroupRotationDrive drive = driver.AddDrive(connectivity, set, h[1], float3.zero, axis, float.PositiveInfinity);
                    Assert.Throws<ArgumentException>(() => drive.TargetAngle = float.NaN);
                    Assert.Throws<ArgumentException>(() => drive.MaxAngularSpeed = -1f);
                    driver.Dispose();
                    driver.Dispose();
                    Assert.Throws<ObjectDisposedException>(() => driver.AddDrive(connectivity, set, h[1], float3.zero, axis, 1f));
                    drive.TargetAngle = 1f;
                    Assert.DoesNotThrow(() => solver.Step(), "a disposed driver is not called any more");
                    Assert.AreEqual(0f, drive.Angle);
                }
            }
        }

        [Test]
        public void Connectivity_MasterRemoved_MarksNothing_AndNothingTurns()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                var h = new BodyHandle[3];
                for (int i = 0; i < 3; i++)
                    h[i] = Spawn(buffers, new float3(i, 0f, 0f), 1f, 1u, float3.zero);
                var half = new float3(0.5f, 0f, 0f);
                int j0 = constraints.AddJoint(h[0], h[1], half, -half);
                int j1 = constraints.AddJoint(h[1], h[2], half, -half);
                buffers.ApplyEdits();
                constraints.Rebuild();
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                Assert.AreEqual(3, connectivity.ReadMarks().Count);

                var candidates = new BodySelection(buffers.Capacity);
                candidates.Set(h[1]);
                candidates.Set(h[2]);
                Snapshot before = Read(buffers);

                buffers.Remove(h[0]);
                connectivity.Refresh(true);
                Assert.AreEqual(0, connectivity.ReadMarks().Count, "without its master the object has no connected bodies");
                rotator.RotateConnectedAboutLocalAxis(connectivity, candidates, h[1], float3.zero, new float3(0f, 0f, 1f), 1f);
                Snapshot after = Read(buffers);
                Assert.AreEqual(0f, MaxDiff(before.State[h[1].Slot], after.State[h[1].Slot]));
                Assert.AreEqual(0f, MaxDiff(before.State[h[2].Slot], after.State[h[2].Slot]));
            }
        }

        [Test]
        public void RotateConnected_RejectsBadInput()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var other = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 8))
            using (var otherConstraints = new AvbdConstraintBuffers(other, 8))
            using (var rotator = new AvbdGroupRotator(buffers, constraints) { ValidateInput = true })
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var otherConnectivity = new AvbdConnectivity(other, otherConstraints))
            {
                BodyHandle a = Spawn(buffers, float3.zero, 1f, 1u, float3.zero);
                BodyHandle b = Spawn(buffers, new float3(1f, 0f, 0f), 1f, 1u, float3.zero);
                BodyHandle otherBody = Spawn(other, float3.zero, 1f, 1u, float3.zero);
                buffers.ApplyEdits();
                other.ApplyEdits();
                var half = new float3(0.5f, 0f, 0f);
                int joint = constraints.AddJoint(a, b, half, -half);
                constraints.AddSpring(a, b, half, -half, 100f); // a spring is no edge of the islands
                var up = new float3(0f, 0f, 1f);
                var group = new BodySelection(buffers.Capacity);
                group.Set(b);

                constraints.Rebuild();
                Assert.Throws<InvalidOperationException>(() => connectivity.Refresh(), "no object yet");
                Assert.Throws<ArgumentException>(() => connectivity.SetObject(BodyHandle.Invalid));
                Assert.Throws<ArgumentNullException>(() => new AvbdConnectivity(null, constraints));
                Assert.Throws<ArgumentNullException>(() => new AvbdConnectivity(buffers, null));

                Assert.Throws<InvalidOperationException>(() => rotator.RotateConnectedAboutLocalAxis(connectivity, group, a, float3.zero, up, 1f), "the connectivity has no object");
                connectivity.SetObject(a);
                connectivity.Refresh(true);
                Assert.Throws<ArgumentNullException>(() => rotator.RotateConnectedAboutLocalAxis(null, group, a, float3.zero, up, 1f));
                Assert.Throws<ArgumentNullException>(() => rotator.RotateConnectedAboutLocalAxis(connectivity, null, a, float3.zero, up, 1f));
                Assert.Throws<ArgumentException>(() => rotator.RotateConnectedAboutLocalAxis(connectivity, group, a, float3.zero, float3.zero, 1f), "no axis");
                Assert.Throws<ArgumentException>(() => rotator.RotateConnectedAboutLocalAxis(connectivity, group, a, float3.zero, up, float.NaN));
                Assert.Throws<ArgumentException>(() => rotator.RotateConnectedAboutLocalAxis(connectivity, group, BodyHandle.Invalid, float3.zero, up, 1f));
                Assert.Throws<ArgumentException>(() => rotator.RotateConnectedAboutLocalAxis(connectivity, new BodySelection(8), a, float3.zero, up, 1f), "wrong capacity");
                Assert.Throws<ArgumentOutOfRangeException>(() => rotator.RotateConnectedAboutLocalAxis(connectivity, group, a, float3.zero, up, 1f, new[] { 9 }), "no such joint to patch");
                Assert.DoesNotThrow(() => rotator.RotateConnectedAboutLocalAxis(connectivity, group, a, float3.zero, up, 1f, new[] { joint }));
                Assert.DoesNotThrow(() => rotator.RotateConnectedAboutLocalAxis(connectivity, group, a, float3.zero, up, 1f), "no joints to patch");

                otherConnectivity.SetObject(otherBody);
                Assert.Throws<ArgumentException>(() => rotator.RotateConnectedAboutLocalAxis(otherConnectivity, group, a, float3.zero, up, 1f), "the marks are for other bodies");
            }
        }

        // A chain of `length` bodies (0 .. length-1) joined in a row along x, and a body outside it that is joined to body 2 by a joint to patch. Some links are broken first. The master of the
        // object is body `masterIndex`, the candidates are the bodies of the chain from `firstCandidate` on, and the pivot is body `pivotIndex`. The call and the oracle rotate the marked candidates
        // about the z axis of the pivot body, through a point near its center, and the two must agree on every body and every joint, and on the marks.
        // Returns how many bodies of the chain moved, how many bodies were marked, and whether the walk hit its limit.
        static (int moved, int marked, bool limitHit) RunChain(int length, int masterIndex, int pivotIndex, int firstCandidate, int[] broken)
        {
            const int Capacity = 32;
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                var h = new BodyHandle[length + 1];
                for (int i = 0; i <= length; i++)
                    h[i] = Spawn(buffers, new float3(i, 0.1f * i, i == length ? 1.5f : 0f), 1f, 1u, new float3(0f, 1f, 0f));
                var applied = new List<EditCommand>();
                buffers.ApplyEdits(applied);
                var oracle = new CpuBodyArrays(Capacity);
                oracle.Apply(applied);

                var half = new float3(0.5f, 0f, 0f);
                var chain = new List<int>();
                for (int i = 0; i < length - 1; i++)
                    chain.Add(constraints.AddJoint(h[i], h[i + 1], half, -half));
                int cross = constraints.AddJoint(h[2], h[length], new float3(0f, 0f, 0.5f), new float3(0f, 0f, -0.5f));
                constraints.Rebuild();

                // All the joints of the object, the cross joint too.
                var links = new List<int>(chain) { cross };

                var records = new ConstraintRecord[constraints.Count];
                constraints.ReadRecords(records);
                for (int i = 0; i < broken.Length; i++)
                    records[chain[broken[i]]].ident.z |= (uint)ConstraintFlags.Broken;
                constraints.WriteRecords(records);
                PlasticRecord[] plastic = constraints.ReadPlastic();

                var candidates = new BodySelection(Capacity);
                for (int i = firstCandidate; i < length; i++)
                    candidates.Set(h[i]);

                Snapshot before = Read(buffers);
                var recordsOracle = (ConstraintRecord[])records.Clone();
                var plasticOracle = (PlasticRecord[])plastic.Clone();
                var listed = new List<int> { cross };
                float3 local = new float3(0.25f, 0f, 0f);
                float3 axis = new float3(0f, 0f, 1f);
                const float Angle = 0.7f;

                BodySelection marksOracle = CpuGroupRotate.MarkConnected(oracle, h[masterIndex].Slot, recordsOracle, links);
                bool oracleRotated = CpuGroupRotate.RunMarkedAboutLocalAxis(oracle, buffers.HighWaterMark, candidates, marksOracle, h[pivotIndex].Slot, local, axis, Angle, GroupRotateOptions.None,
                    recordsOracle, plasticOracle, listed);

                connectivity.SetObject(h[masterIndex]);
                connectivity.Refresh(true);
                rotator.RotateConnectedAboutLocalAxis(connectivity, candidates, h[pivotIndex], local, axis, Angle, listed);
                var marksGpu = connectivity.ReadMarks();
                var status = connectivity.ReadStatus();
                Snapshot after = Read(buffers);

                int marked = 0;
                for (int slot = 0; slot < Capacity; slot++)
                {
                    Assert.AreEqual(marksOracle.Contains(slot), marksGpu.Contains(slot), "mark of slot " + slot);
                    if (marksGpu.Contains(slot))
                        marked++;
                }

                int moved = 0;
                for (int i = 0; i < length; i++)
                {
                    int slot = h[i].Slot;
                    if (MaxDiff(before.State[slot], after.State[slot]) > 1e-6f)
                        moved++;
                }
                for (int i = 0; i <= length; i++)
                {
                    int slot = h[i].Slot;
                    Assert.Less(MaxDiff(oracle.State[slot], after.State[slot]), 5e-4f, "pose of body " + i);
                    Assert.Less(MaxDiff(oracle.Motion[slot], after.Motion[slot]), 5e-4f, "velocity of body " + i);
                }
                Assert.AreEqual(0f, MaxDiff(before.State[h[length].Slot], after.State[h[length].Slot]), "the body outside the chain is never moved");

                var recordsGpu = new ConstraintRecord[constraints.Count];
                constraints.ReadRecords(recordsGpu);
                for (int j = 0; j < recordsGpu.Length; j++)
                {
                    Assert.Less(MaxDiff(recordsOracle[j].anchorA, recordsGpu[j].anchorA), 5e-4f, "anchor A of joint " + j);
                    Assert.Less(MaxDiff(recordsOracle[j].anchorB, recordsGpu[j].anchorB), 5e-4f, "anchor B of joint " + j);
                }
                Assert.AreEqual(oracleRotated, moved > 0, "the oracle and the call agree on whether anything turned");
                PoseMirror.Assert(buffers, "after a connected rotation");
                return (moved, marked, status.limitHit);
            }
        }

        // ---- translation ---------------------------------------------------------------------------------------

        [Test]
        public void Translate_MovesTheGroupAndPatchesTheJointsThatCrossTheBorder_LikeTheOracle()
        {
            RequireCompute();
            const int Capacity = 32;
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            {
                var h = new BodyHandle[8];
                for (int i = 0; i < 8; i++)
                {
                    BodyDescriptor d = BodyDescriptor.Box(new float3(1f), 1f, new float3(i, 0.1f * i, 0f));
                    d.rotation = quaternion.RotateZ(0.1f * i);
                    h[i] = buffers.Spawn(d);
                }
                var applied = new List<EditCommand>();
                buffers.ApplyEdits(applied);
                var oracle = new CpuBodyArrays(Capacity);
                oracle.Apply(applied);

                float inf = float.PositiveInfinity;
                var half = new float3(0.5f, 0f, 0f);
                int outside = constraints.AddJoint(h[2], h[3], half, -half);
                int cross = constraints.AddJoint(h[3], h[4], half, -half, inf, inf, inf, 1e9f, 1.0f, inf, 1e9f, 3f);   // B in the group: plastic in both rows
                int inside = constraints.AddJoint(h[4], h[5], half, -half, inf, inf, inf, 1e9f, 1.0f);
                int world = constraints.AddJoint(BodyHandle.Invalid, h[5], new float3(5f, 0.5f, 0f), -half);           // a joint to the world: B in the group
                int reversed = constraints.AddJoint(h[6], h[1], half, -half, inf, inf, inf, 1e9f, 1.0f, inf, 1e9f, 3f); // A in the group
                int spring = constraints.AddSpring(h[3], h[4], half, -half, 100f);
                constraints.Rebuild();
                int count = constraints.Count;
                var recordsBefore = new ConstraintRecord[count];
                constraints.ReadRecords(recordsBefore);
                PlasticRecord[] plasticBefore = constraints.ReadPlastic();

                var group = new BodySelection(Capacity);
                for (int i = 4; i <= 7; i++)
                    group.Set(h[i]);
                var listed = new List<int> { outside, cross, inside, world, reversed, spring };
                var t = new float3(0.7f, -0.4f, 0.25f);
                rotator.Translate(group, t, listed);

                var recordsOracle = (ConstraintRecord[])recordsBefore.Clone();
                var plasticOracle = (PlasticRecord[])plasticBefore.Clone();
                CpuGroupTranslate.Run(oracle, buffers.HighWaterMark, group, -1, t, GroupRotateOptions.None, recordsOracle, plasticOracle, listed);

                Snapshot gpu = Read(buffers);
                for (int slot = 0; slot < buffers.HighWaterMark; slot++)
                    Assert.Less(MaxDiff(oracle.State[slot], gpu.State[slot]), 5e-4f, "pose of slot " + slot);
                for (int i = 0; i < 8; i++)
                {
                    float3 expected = oracle.State[h[i].Slot].position.xyz;
                    AssertNear(expected, gpu.State[h[i].Slot].position.xyz, "body " + i, 5e-4f);
                }
                var recordsGpu = new ConstraintRecord[count];
                constraints.ReadRecords(recordsGpu);
                PlasticRecord[] plasticGpu = constraints.ReadPlastic();
                for (int j = 0; j < count; j++)
                {
                    Assert.Less(MaxDiff(recordsOracle[j].anchorA, recordsGpu[j].anchorA), 5e-4f, "anchor A of joint " + j);
                    Assert.Less(MaxDiff(recordsOracle[j].anchorB, recordsGpu[j].anchorB), 5e-4f, "anchor B of joint " + j);
                    Assert.AreEqual(recordsBefore[j].ident, recordsGpu[j].ident, "bodies and flags of joint " + j);
                    Assert.AreEqual(recordsBefore[j].lambdaLin, recordsGpu[j].lambdaLin, "the multipliers are kept, joint " + j);
                }
                for (int s = 0; s < plasticGpu.Length; s++)
                {
                    Assert.Less(MaxDiff(plasticOracle[s].reserved, plasticGpu[s].reserved), 5e-4f, "stretch origin of plastic slot " + s);
                    Assert.Less(MaxDiff(plasticOracle[s].rest, plasticGpu[s].rest), 5e-4f, "rest of plastic slot " + s);
                    Assert.AreEqual(plasticBefore[s].limits, plasticGpu[s].limits, "the limits are kept, plastic slot " + s);
                }
                Assert.AreEqual(recordsBefore[outside].anchorB, recordsGpu[outside].anchorB, "a joint outside the group is left alone");
                Assert.AreEqual(recordsBefore[inside].anchorB, recordsGpu[inside].anchorB, "so is one inside it");
                Assert.AreEqual(recordsBefore[cross].anchorA, recordsGpu[cross].anchorA, "A did not move: its anchor stays");
                Assert.AreNotEqual(recordsBefore[cross].anchorB, recordsGpu[cross].anchorB, "B moved: its anchor is re-expressed");
                Assert.AreEqual(0f, MaxDiff(gpu.State[h[5].Slot].position, gpu.State[h[5].Slot].startPosition), "a teleport: the start pose follows");
                PoseMirror.Assert(buffers, "after a translation");
            }
        }

        [Test]
        public void TranslateConnected_MovesTheMarkedCandidatesOnly_AndKeepStartLeavesTheStartPose()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                var up = new float3(0f, 0.5f, 0f);
                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                {
                    Snapshot start = Read(buffers);
                    rotator.TranslateConnectedSet(connectivity, set, BodyHandle.Invalid, up);
                    Snapshot moved = Read(buffers);
                    for (int i = 1; i < 5; i++)
                    {
                        AssertNear(start.State[h[i].Slot].position.xyz + up, moved.State[h[i].Slot].position.xyz, "plate body " + i);
                        Assert.AreEqual(0f, MaxDiff(moved.State[h[i].Slot].position, moved.State[h[i].Slot].startPosition), "the start pose follows (a teleport)");
                    }
                    Assert.AreEqual(0f, MaxDiff(start.State[h[0].Slot], moved.State[h[0].Slot]), "the master is not a candidate");

                    rotator.TranslateConnectedSet(connectivity, set, BodyHandle.Invalid, up, GroupRotateOptions.KeepStart);
                    Snapshot kept = Read(buffers);
                    AssertNear(moved.State[h[3].Slot].position.xyz + up, kept.State[h[3].Slot].position.xyz, "moved again");
                    Assert.AreEqual(0f, MaxDiff(moved.State[h[3].Slot].startPosition, kept.State[h[3].Slot].startPosition), "KeepStart: the start position is as it was");
                    Assert.AreEqual(0f, MaxDiff(moved.State[h[3].Slot].startRotation, kept.State[h[3].Slot].startRotation));
                    Assert.AreEqual(0f, MaxDiff(moved.Motion[h[3].Slot], kept.Motion[h[3].Slot]), "the velocities are not touched");

                    // The joint between body 1 and body 2 breaks: what is beyond it is not connected to the master any more and stays.
                    var records = new ConstraintRecord[constraints.Count];
                    constraints.ReadRecords(records);
                    records[joints[1]].ident.z |= (uint)ConstraintFlags.Broken;
                    constraints.WriteRecords(records);
                    connectivity.Refresh(true);
                    rotator.TranslateConnectedSet(connectivity, set, BodyHandle.Invalid, up);
                    Snapshot cut = Read(buffers);
                    AssertNear(kept.State[h[1].Slot].position.xyz + up, cut.State[h[1].Slot].position.xyz, "body 1 is still joined to the master");
                    for (int i = 2; i < 5; i++)
                        Assert.AreEqual(0f, MaxDiff(kept.State[h[i].Slot], cut.State[h[i].Slot]), "body " + i + " is cut off: it stays");
                }
            }
        }

        [Test]
        public void TranslateConnected_OffsetInTheFrameOfABody_FollowsItsRotation_AndAFrameBodyThatIsNotConnectedMovesNothing()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                {
                    // The plate (body 1 included) turns a quarter about the z axis through its first body: the x axis of that body is the world y axis now.
                    rotator.Rotate(Plate(buffers, h), h[1], float3.zero, new float3(0f, 0f, 1f), math.PI * 0.5f);
                    Snapshot turned = Read(buffers);
                    rotator.TranslateConnectedSet(connectivity, set, h[1], new float3(2f, 0f, 0f));
                    Snapshot moved = Read(buffers);
                    for (int i = 1; i < 5; i++)
                        AssertNear(turned.State[h[i].Slot].position.xyz + new float3(0f, 2f, 0f), moved.State[h[i].Slot].position.xyz, "plate body " + i, 1e-3f);

                    // The frame body (body 3) is cut off from the master: nothing moves, not even the candidates that are still joined to it.
                    var records = new ConstraintRecord[constraints.Count];
                    constraints.ReadRecords(records);
                    records[joints[2]].ident.z |= (uint)ConstraintFlags.Broken; // between bodies 2 and 3
                    constraints.WriteRecords(records);
                    connectivity.Refresh(true);
                    rotator.TranslateConnectedSet(connectivity, set, h[3], new float3(2f, 0f, 0f));
                    Snapshot after = Read(buffers);
                    for (int i = 1; i < 5; i++)
                        Assert.AreEqual(0f, MaxDiff(moved.State[h[i].Slot], after.State[h[i].Slot]), "body " + i + ": the frame body is not marked");
                }
            }
        }

        [Test]
        public void Driver_TranslationDrive_MovesByTheSpeedLimitInEachStep_AndGivesVelocityOnlyWithKeepStart()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(32))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivityA = new AvbdConnectivity(buffers, constraints))
            using (var connectivityB = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] a, out List<int> jointsA);
                MakeStillRow(buffers, constraints, 20f, out BodyHandle[] b, out List<int> jointsB);
                connectivityA.SetObject(a[0]);
                connectivityB.SetObject(b[0]);
                using (GroupRotateSet setA = rotator.CreateSet(Plate(buffers, a), new[] { jointsA[0] }))
                using (GroupRotateSet setB = rotator.CreateSet(Plate(buffers, b), new[] { jointsB[0] }))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupTranslationDrive withVelocity = driver.AddTranslationDrive(connectivityA, setA, BodyHandle.Invalid, 3f);
                    GroupTranslationDrive jump = driver.AddTranslationDrive(connectivityB, setB, BodyHandle.Invalid, 3f, startPose: GroupStartPose.Reset);
                    Assert.AreEqual(GroupStartPose.Keep, withVelocity.StartPose, "the default");
                    Assert.AreEqual(GroupStartPose.Reset, jump.StartPose);
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "at its target (0) a drive has nothing to move");
                    withVelocity.TargetOffset = new float3(0f, 0.6f, 0f);
                    jump.TargetOffset = new float3(0f, 0.6f, 0f);
                    Assert.IsTrue(solver.HasBeforeVelocityUpdateHandler);

                    solver.Step();
                    float dt = solver.Settings.dt;
                    AssertNear(new float3(0f, 3f * dt, 0f), withVelocity.Offset, "one step moves by speed x dt", 1e-6f);
                    AssertNear(withVelocity.Offset, jump.Offset, "both move by the same");
                    Snapshot after = Read(buffers);
                    Assert.That(after.Motion[a[3].Slot].linearVel.y, Is.InRange(2f, 4f), "the plate leaves the step moving at about 3 m/s");
                    Assert.Less(math.abs(after.Motion[a[0].Slot].linearVel.y), 0.5f, "the master does not move");
                    Assert.Less(math.abs(after.Motion[b[3].Slot].linearVel.y), 0.5f, "the drive that resets the start pose moves the plate as a jump");
                    Assert.AreEqual(0f, MaxDiff(after.State[b[3].Slot].position, after.State[b[3].Slot].startPosition), "its start pose follows");
                    Assert.Greater(MaxDiff(after.State[a[3].Slot].position, after.State[a[3].Slot].startPosition), 1e-4f, "the other keeps its start pose");

                    for (int i = 0; i < 11; i++)
                        solver.Step();
                    Assert.AreEqual(0.6f, withVelocity.Offset.y, 1e-6f, "twelve steps of 0.05 m reach the target");
                    Assert.IsTrue(withVelocity.IsDone);
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "nothing is left to move");

                    withVelocity.MaxSpeed = float.PositiveInfinity; // the rest in one step
                    withVelocity.TargetOffset = new float3(1f, 0f, 0f);
                    solver.Step();
                    Assert.IsTrue(withVelocity.IsDone, "no limit: the target is reached in the next step");
                    AssertNear(new float3(1f, 0f, 0f), withVelocity.Offset, "the offset", 1e-6f);
                }
            }
        }

        [Test]
        public void Solver_FindsTheIslandsOncePerStep_ForEveryConnectivity_AndNothingWithoutUsers()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(32))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] a, out List<int> jointsA);
                MakeStillRow(buffers, constraints, 20f, out BodyHandle[] b, out List<int> jointsB);

                solver.Step();
                Assert.AreEqual(0, constraints.Islands.ComputeCount, "no sleeping and no connectivity: nobody needs the islands");

                using (var connectivityA = new AvbdConnectivity(buffers, constraints))
                using (var connectivityB = new AvbdConnectivity(buffers, constraints))
                {
                    connectivityA.SetObject(a[0]);
                    connectivityB.SetObject(b[0]);
                    solver.Step();
                    solver.Step();
                    Assert.AreEqual(2, constraints.Islands.ComputeCount, "once per step, for both objects");

                    // Refresh() uses the labels of the step: no computation of its own.
                    connectivityA.Refresh();
                    connectivityB.Refresh();
                    Assert.AreEqual(2, constraints.Islands.ComputeCount);
                    Assert.AreEqual(5, connectivityA.ReadMarks().Count);
                    Assert.AreEqual(5, connectivityB.ReadMarks().Count);
                    Assert.IsFalse(connectivityA.ReadMarks().Contains(b[0]), "the other row is another island");
                }

                solver.Step();
                Assert.AreEqual(2, constraints.Islands.ComputeCount, "the connectivities are gone: the islands are not found any more");
            }
        }

        // One object with a turn of its plate and two moves (the plate, and the whole row) and a second object with a move: each object is refreshed once per step, however many drives it has.
        [Test]
        public void Driver_RefreshesOncePerObjectAndStep_AndAppliesTheDrivesInTheOrderTheyWereAdded()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(32))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivityA = new AvbdConnectivity(buffers, constraints))
            using (var connectivityB = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] a, out List<int> jointsA);
                MakeStillRow(buffers, constraints, 20f, out BodyHandle[] b, out List<int> jointsB);
                connectivityA.SetObject(a[0]);
                connectivityB.SetObject(b[0]);
                var all = new BodySelection(buffers.Capacity);
                for (int i = 0; i < 5; i++)
                    all.Set(a[i]);
                var axis = new float3(0f, 0f, 1f);
                using (GroupRotateSet plateA = rotator.CreateSet(Plate(buffers, a), new[] { jointsA[0] }))
                using (GroupRotateSet wholeA = rotator.CreateSet(all))
                using (GroupRotateSet plateB = rotator.CreateSet(Plate(buffers, b), new[] { jointsB[0] }))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupTranslationDrive liftA = driver.AddTranslationDrive(connectivityA, wholeA, BodyHandle.Invalid, float.PositiveInfinity, startPose: GroupStartPose.Reset);
                    GroupRotationDrive turnA = driver.AddDrive(connectivityA, plateA, a[1], new float3(0.25f, 0f, 0f), axis, 3f);
                    GroupTranslationDrive slideA = driver.AddTranslationDrive(connectivityA, plateA, BodyHandle.Invalid, 3f);
                    GroupTranslationDrive slideB = driver.AddTranslationDrive(connectivityB, plateB, BodyHandle.Invalid, 3f);
                    Assert.AreEqual(4, driver.DriveCount);
                    liftA.TargetOffset = new float3(0f, 5f, 0f);
                    turnA.TargetAngle = 0.6f;
                    slideA.TargetOffset = new float3(0f, 0.6f, 0f);
                    slideB.TargetOffset = new float3(0f, 0.6f, 0f);

                    int refreshA = connectivityA.RefreshCount, refreshB = connectivityB.RefreshCount;
                    solver.Step();
                    Assert.AreEqual(refreshA + 1, connectivityA.RefreshCount, "three drives on one object: one Refresh");
                    Assert.AreEqual(refreshB + 1, connectivityB.RefreshCount, "the other object has its own");
                    Snapshot after = Read(buffers);
                    Assert.AreEqual(5f, after.State[a[0].Slot].position.y, 1e-3f, "the whole row was lifted first (a jump, no velocity)");
                    Assert.Less(math.abs(after.Motion[a[0].Slot].linearVel.y), 0.5f);
                    Assert.That(after.Motion[a[3].Slot].angularVel.z, Is.InRange(2f, 4f), "the plate also turned in the same step");
                    Assert.AreEqual(20f + 0.05f, after.State[b[3].Slot].position.y, 1e-3f, "and the other object moved by its own drive");

                    liftA.TargetOffset = new float3(0f, 5f, 0f); // no change: nothing to do for it
                    for (int i = 0; i < 12; i++)
                        solver.Step();
                    Assert.IsTrue(turnA.IsDone && slideA.IsDone && slideB.IsDone && liftA.IsDone);
                    refreshA = connectivityA.RefreshCount;
                    refreshB = connectivityB.RefreshCount;
                    solver.Step();
                    Assert.AreEqual(refreshA, connectivityA.RefreshCount, "every drive is at its target: no Refresh");
                    Assert.AreEqual(refreshB, connectivityB.RefreshCount);
                }
            }
        }

        [Test]
        public void Driver_Restart_CountsFromHere_AndAStoppedDriveStopsListening()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupTranslationDrive slide = driver.AddTranslationDrive(connectivity, set, BodyHandle.Invalid, float.PositiveInfinity, startPose: GroupStartPose.Reset);
                    GroupRotationDrive turn = driver.AddDrive(connectivity, set, h[1], new float3(0.25f, 0f, 0f), new float3(0f, 0f, 1f), float.PositiveInfinity, startPose: GroupStartPose.Reset);
                    slide.TargetOffset = new float3(0f, 1f, 0f);
                    turn.TargetAngle = 0.5f;
                    solver.Step();
                    Assert.IsTrue(slide.IsDone && turn.IsDone);
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler);

                    // Told to stay where they are (what a flight that is switched off does): no work, and the solver is free of the handler.
                    slide.TargetOffset = new float3(0f, 2f, 0f);
                    turn.TargetAngle = 1f;
                    Assert.IsTrue(solver.HasBeforeVelocityUpdateHandler);
                    slide.TargetOffset = slide.Offset;
                    turn.TargetAngle = turn.Angle;
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "nothing left to move: not listening");
                    Snapshot before = Read(buffers);
                    int refreshes = connectivity.RefreshCount;
                    solver.Step();
                    Assert.AreEqual(refreshes, connectivity.RefreshCount, "no Refresh while every drive is at its target");
                    Assert.AreEqual(0f, MaxDiff(before.State[h[3].Slot].position, Read(buffers).State[h[3].Slot].position), 1e-5f, "nothing moved the plate");

                    // Restart: both count from here.
                    slide.Restart();
                    turn.Restart();
                    Assert.AreEqual(float3.zero, slide.Offset);
                    Assert.AreEqual(float3.zero, slide.TargetOffset);
                    Assert.AreEqual(0f, turn.Angle);
                    Assert.AreEqual(0f, turn.TargetAngle);
                    Assert.IsTrue(slide.IsDone && turn.IsDone);
                    slide.TargetOffset = new float3(0f, 0.5f, 0f);
                    solver.Step();
                    Assert.AreEqual(0.5f, slide.Offset.y, 1e-6f, "the new target is relative to where the group is");
                    Snapshot moved = Read(buffers);
                    Assert.AreEqual(before.State[h[3].Slot].position.y + 0.5f, moved.State[h[3].Slot].position.y, 2e-3f);
                }
            }
        }

        [Test]
        public void Translate_RejectsBadInput()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var other = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var idle = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                BodySelection plate = Plate(buffers, h);
                var t = new float3(0f, 1f, 0f);
                Assert.Throws<ArgumentNullException>(() => rotator.Translate(null, t));
                Assert.Throws<ArgumentException>(() => rotator.Translate(new BodySelection(4), t), "the selection is for other buffers");
                Assert.Throws<ArgumentException>(() => rotator.Translate(plate, new float3(float.NaN, 0f, 0f)), "not finite");
                Assert.Throws<ArgumentException>(() => rotator.Translate(plate, new float3(float.PositiveInfinity, 0f, 0f)));
                Assert.DoesNotThrow(() => rotator.Translate(new BodySelection(buffers.Capacity), t), "an empty selection moves nothing");
                Assert.Throws<ArgumentNullException>(() => rotator.TranslateConnected(null, plate, BodyHandle.Invalid, t));
                Assert.Throws<InvalidOperationException>(() => rotator.TranslateConnected(idle, plate, BodyHandle.Invalid, t), "the connectivity has no object");
                var stale = h[4];
                buffers.Remove(stale);
                buffers.ApplyEdits();
                Assert.Throws<ArgumentException>(() => rotator.TranslateConnected(connectivity, plate, stale, t), "the frame body is stale");

                using (GroupRotateSet set = rotator.CreateSet(Plate(buffers, h)))
                using (GroupRotateSet otherSet = other.CreateSet(Plate(buffers, h)))
                {
                    Assert.Throws<ArgumentNullException>(() => rotator.TranslateConnectedSet(connectivity, null, BodyHandle.Invalid, t));
                    Assert.Throws<ArgumentException>(() => rotator.TranslateConnectedSet(connectivity, otherSet, BodyHandle.Invalid, t), "the set is for another rotator");
                    Assert.Throws<ArgumentException>(() => rotator.TranslateConnectedSet(connectivity, set, BodyHandle.Invalid, new float3(0f, float.NaN, 0f)));
                    using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                    {
                        Assert.Throws<ArgumentNullException>(() => driver.AddTranslationDrive(null, set, BodyHandle.Invalid, 1f));
                        Assert.Throws<ArgumentNullException>(() => driver.AddTranslationDrive(connectivity, null, BodyHandle.Invalid, 1f));
                        Assert.Throws<ArgumentException>(() => driver.AddTranslationDrive(connectivity, otherSet, BodyHandle.Invalid, 1f), "the set is for another rotator");
                        Assert.Throws<ArgumentException>(() => driver.AddTranslationDrive(connectivity, set, BodyHandle.Invalid, 0f), "speed");
                        Assert.Throws<ArgumentException>(() => driver.AddTranslationDrive(connectivity, set, BodyHandle.Invalid, float.NaN), "speed");
                        Assert.Throws<ArgumentException>(() => driver.AddTranslationDrive(connectivity, set, stale, 1f), "the frame body is stale");
                        GroupTranslationDrive drive = driver.AddTranslationDrive(connectivity, set, BodyHandle.Invalid, float.PositiveInfinity);
                        Assert.Throws<ArgumentException>(() => drive.TargetOffset = new float3(0f, float.NaN, 0f));
                        Assert.Throws<ArgumentException>(() => drive.MaxSpeed = -1f);
                        driver.Dispose();
                        drive.TargetOffset = t;
                        Assert.DoesNotThrow(() => solver.Step(), "a disposed driver is not called any more");
                        Assert.AreEqual(float3.zero, drive.Offset);
                    }
                }
            }
        }

        [Test]
        public void Oracle_TranslatePatch_KeepsTheDeformationOfTheJoint_AndTheBendAndStretch()
        {
            var rng = new System.Random(12);
            float worst = 0f;
            for (int trial = 0; trial < 600; trial++)
            {
                int which = trial % 3;
                var bodies = new CpuBodyArrays(3);
                for (int i = 0; i < 3; i++)
                    PutBody(bodies, i, RandomPoint(rng, 4f), RandomRotation(rng), 1f);

                uint a = which == 2 ? AvbdConst.Invalid : 0u;
                var group = new BodySelection(3);
                group.Set(which == 1 ? 0 : 1);

                var record = new ConstraintRecord
                {
                    ident = new uint4(a, 1u, ConstraintFlagLayout.Pack(ConstraintFlags.HardLinear | ConstraintFlags.HardAngular | ConstraintFlags.Plastic | ConstraintFlags.PlasticLinear, ConstraintKind.Joint), 0u),
                    anchorA = new float4(RandomPoint(rng, 1f), 0f),
                    anchorB = new float4(RandomPoint(rng, 1f), 0f),
                };
                var plastic = new PlasticRecord
                {
                    rest = RandomRotation(rng).value,
                    restStart = RandomRotation(rng).value,
                    reserved = new float4(record.anchorA.xyz + RandomPoint(rng, 0.25f), 0f),
                    limits = new float4(1f, 1f, 1f, 1f),
                };
                var records = new[] { record };
                var plasticRecords = new[] { plastic };

                Probe before = Measure(bodies, records[0], plasticRecords[0]);
                CpuGroupTranslate.Run(bodies, 3, group, -1, RandomPoint(rng, 3f), GroupRotateOptions.None, records, plasticRecords, new[] { 0 });
                Probe after = Measure(bodies, records[0], plasticRecords[0]);

                worst = math.max(worst, math.cmax(math.abs(after.linear - before.linear)));
                worst = math.max(worst, math.cmax(math.abs(after.angular - before.angular)));
                worst = math.max(worst, math.abs(after.bend - before.bend));
                worst = math.max(worst, math.abs(after.stretch - before.stretch));
            }
            Assert.Less(worst, 2e-4f, "the constraint values, the bend and the stretch of the joint are what they were");
        }

        [Test]
        public void Oracle_Translate_LeavesTheStartPoseWithKeepStart_AndOnlyMovesTheGroup()
        {
            var bodies = new CpuBodyArrays(3);
            for (int i = 0; i < 3; i++)
                PutBody(bodies, i, new float3(i, 0f, 0f), quaternion.identity, 1f);
            var group = new BodySelection(3);
            group.Set(1);
            group.Set(2);
            var t = new float3(1f, 2f, 3f);

            CpuGroupTranslate.TranslateBodies(bodies, 3, group, t, GroupRotateOptions.KeepStart);
            Assert.AreEqual(new float3(2f, 2f, 3f), bodies.State[1].position.xyz);
            Assert.AreEqual(new float3(1f, 0f, 0f), bodies.State[1].startPosition.xyz, "KeepStart: the start pose is as it was");
            Assert.AreEqual(new float3(0f, 0f, 0f), bodies.State[0].position.xyz, "not in the group");
            CpuGroupTranslate.TranslateBodies(bodies, 3, group, t, GroupRotateOptions.None);
            Assert.AreEqual(bodies.State[2].position, bodies.State[2].startPosition, "otherwise the start pose follows");
            Assert.IsTrue(CpuGroupTranslate.ResolveOffset(bodies, -1, t, out float3 world));
            Assert.AreEqual(t, world, "no frame body: world space");
            Assert.IsTrue(CpuGroupTranslate.ResolveOffset(bodies, 0, t, out world));
            Assert.AreEqual(t, world, "a frame body with the identity rotation");
        }

        // A rotation and a translation with ShiftStart move the start pose with the bodies: the difference that the velocity update turns into the velocity (position - start position, and
        // rotation * inverse(start rotation)) is what it was. Reset would make it zero, KeepStart would add the move to it.
        [Test]
        public void ShiftStart_KeepsTheVelocityOfTheStep_ForARotationAndATranslation()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                BodySelection plate = Plate(buffers, h);
                var up = new float3(0f, 0.5f, 0f);
                var z = new float3(0f, 0f, 1f);
                using (GroupRotateSet set = rotator.CreateSet(plate, new[] { joints[0] }))
                {
                    // The plate has moved and turned in this step (KeepStart leaves the start pose behind): the difference is not zero.
                    rotator.TranslateConnectedSet(connectivity, set, BodyHandle.Invalid, up, GroupRotateOptions.KeepStart);
                    rotator.RotateConnectedSetAboutLocalAxis(connectivity, set, h[1], new float3(0.25f, 0f, 0f), z, 0.2f, GroupRotateOptions.KeepStart);
                    Snapshot before = Read(buffers);

                    rotator.TranslateConnectedSet(connectivity, set, BodyHandle.Invalid, new float3(1f, 0f, 0f), GroupRotateOptions.ShiftStart);
                    rotator.RotateConnectedSetAboutLocalAxis(connectivity, set, h[1], new float3(0.25f, 0f, 0f), z, 0.3f, GroupRotateOptions.ShiftStart);
                    Snapshot after = Read(buffers);

                    for (int i = 1; i < 5; i++)
                    {
                        int slot = h[i].Slot;
                        Assert.Greater(MaxDiff(before.State[slot].position, after.State[slot].position), 1e-3f, "body " + i + " has moved");
                        AssertNear(before.State[slot].position.xyz - before.State[slot].startPosition.xyz, after.State[slot].position.xyz - after.State[slot].startPosition.xyz, "position - start position of body " + i, 1e-4f);
                        quaternion diffBefore = math.mul(new quaternion(before.State[slot].rotation), math.inverse(new quaternion(before.State[slot].startRotation)));
                        quaternion diffAfter = math.mul(new quaternion(after.State[slot].rotation), math.inverse(new quaternion(after.State[slot].startRotation)));
                        Assert.Less(MaxDiff(diffBefore.value, diffAfter.value), 1e-4f, "rotation * inverse(start rotation) of body " + i);
                    }
                    Assert.AreEqual(0f, MaxDiff(before.State[h[0].Slot], after.State[h[0].Slot]), "the master is not a candidate");
                    Assert.AreEqual(0f, MaxDiff(before.Motion[h[3].Slot], after.Motion[h[3].Slot]), "the velocities are not touched");

                    // The same two moves with Reset leave nothing of it.
                    rotator.TranslateConnectedSet(connectivity, set, BodyHandle.Invalid, up);
                    Snapshot reset = Read(buffers);
                    Assert.AreEqual(0f, MaxDiff(reset.State[h[3].Slot].position, reset.State[h[3].Slot].startPosition), "Reset: the start position follows");
                }
            }
        }

        [Test]
        public void Oracle_ShiftStart_KeepsPositionAndRotationDifferences()
        {
            var rng = new System.Random(5);
            for (int trial = 0; trial < 100; trial++)
            {
                var bodies = new CpuBodyArrays(2);
                PutBody(bodies, 0, RandomPoint(rng, 4f), RandomRotation(rng), 1f);
                BodyStateRecord s = bodies.State[0];
                s.startPosition = new float4(RandomPoint(rng, 4f), 0f);
                s.startRotation = RandomRotation(rng).value;
                bodies.State[0] = s;
                var group = new BodySelection(2);
                group.Set(0);

                float3 dPos = s.position.xyz - s.startPosition.xyz;
                float4 dRot = math.mul(new quaternion(s.rotation), math.inverse(new quaternion(s.startRotation))).value;
                CpuGroupRotate.RotateBodies(bodies, 2, group, RandomPoint(rng, 3f), RandomRotation(rng), GroupRotateOptions.ShiftStart);
                CpuGroupTranslate.TranslateBodies(bodies, 2, group, RandomPoint(rng, 3f), GroupRotateOptions.ShiftStart);
                BodyStateRecord t = bodies.State[0];
                AssertNear(dPos, t.position.xyz - t.startPosition.xyz, "position difference", 1e-4f);
                float4 dRotAfter = math.mul(new quaternion(t.rotation), math.inverse(new quaternion(t.startRotation))).value;
                Assert.Less(MaxDiff(dRot, dRotAfter), 1e-4f, "rotation difference");
            }
        }

        [Test]
        public void KeepStartAndShiftStartTogether_AreRejected_BeforeAnythingIsSubmitted()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                BodySelection plate = Plate(buffers, h);
                GroupRotateOptions both = GroupRotateOptions.KeepStart | GroupRotateOptions.ShiftStart;
                Assert.Throws<ArgumentException>(() => rotator.Translate(plate, new float3(0f, 1f, 0f), null, both));
                Assert.Throws<ArgumentException>(() => rotator.Rotate(plate, h[1], float3.zero, quaternion.RotateZ(0.1f), null, both));
            }
        }

        // ---- absolute targets (MoveTo, RotateTo): no oracle on the CPU, the results are checked against what the target says -----------------------------------------

        static BodySelection WholeRow(AvbdBodyBuffers buffers, BodyHandle[] h)
        {
            var all = new BodySelection(buffers.Capacity);
            for (int i = 0; i < h.Length; i++)
                all.Set(h[i]);
            return all;
        }

        // The reference point of body 0 (at the origin, its local point 0.25 m along x) goes to the target; the whole row follows rigidly, so every body moves by the same offset, and nothing turns.
        [Test]
        public void MoveTo_BringsTheReferencePointToTheTarget_AndTheGroupMovesRigidly()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                var local = new float3(0.25f, 0f, 0f);
                var target = new float3(3f, 2f, -1f);
                using (GroupRotateSet whole = rotator.CreateSet(WholeRow(buffers, h)))
                using (GroupRotateSet plate = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                {
                    Snapshot start = Read(buffers);
                    rotator.MoveToConnectedSet(connectivity, whole, h[0], local, target);
                    Snapshot moved = Read(buffers);
                    float3 offset = target - (start.State[h[0].Slot].position.xyz + local); // the rotation of body 0 is the identity
                    for (int i = 0; i < 5; i++)
                    {
                        AssertNear(start.State[h[i].Slot].position.xyz + offset, moved.State[h[i].Slot].position.xyz, "body " + i);
                        Assert.AreEqual(0f, MaxDiff(start.State[h[i].Slot].rotation, moved.State[h[i].Slot].rotation), "nothing turns");
                        Assert.AreEqual(0f, MaxDiff(moved.State[h[i].Slot].position, moved.State[h[i].Slot].startPosition), "the start pose follows (a teleport)");
                    }
                    AssertNear(target, moved.State[h[0].Slot].position.xyz + local, "the reference point is at the target");

                    // Asked again with the target where the point is, nothing moves; and the reference may be outside the set: the plate moves by the offset that the master's point needs.
                    rotator.MoveToConnectedSet(connectivity, whole, h[0], local, target);
                    Snapshot same = Read(buffers);
                    for (int i = 0; i < 5; i++)
                        AssertNear(moved.State[h[i].Slot].position.xyz, same.State[h[i].Slot].position.xyz, "body " + i + " already there");

                    rotator.MoveToConnectedSet(connectivity, plate, h[0], local, target + new float3(0f, 1f, 0f), options: GroupRotateOptions.KeepStart);
                    Snapshot lifted = Read(buffers);
                    AssertNear(same.State[h[0].Slot].position.xyz, lifted.State[h[0].Slot].position.xyz, "the master is not in the set: it stays");
                    for (int i = 1; i < 5; i++)
                    {
                        AssertNear(same.State[h[i].Slot].position.xyz + new float3(0f, 1f, 0f), lifted.State[h[i].Slot].position.xyz, "plate body " + i);
                        Assert.AreEqual(0f, MaxDiff(same.State[h[i].Slot].startPosition, lifted.State[h[i].Slot].startPosition), "KeepStart: the start pose is as it was");
                    }
                }
            }
        }

        // The reference point is a point in the frame of the reference body: with the body turned, it is somewhere else than position + local. (A move that took the point from the wrong place landed
        // the airplane of the demo twice the offset of its middle from the master voxel away from the target, and by a different offset at every heading.)
        [Test]
        public void MoveTo_ReferencePointFollowsTheRotationOfTheReferenceBody()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                var local = new float3(3f, 1f, 0f);
                using (GroupRotateSet whole = rotator.CreateSet(WholeRow(buffers, h)))
                {
                    foreach (float angle in new[] { 0f, 0.7f, 2.5f })
                    {
                        rotator.RotateToConnectedSet(connectivity, whole, h[0], float3.zero, quaternion.AxisAngle(new float3(0f, 1f, 0f), angle));
                        var target = new float3(-2f, 5f, 4f + angle);
                        rotator.MoveToConnectedSet(connectivity, whole, h[0], local, target);
                        Snapshot s = Read(buffers);
                        float3 point = s.State[h[0].Slot].position.xyz + math.mul(new quaternion(s.State[h[0].Slot].rotation), local);
                        AssertNear(target, point, "the point (3, 1, 0) of body 0 is at the target, heading " + angle, 1e-3f);
                    }
                }
            }
        }

        [Test]
        public void MoveTo_LimitsTheDistance_AndAReferenceThatIsNotConnectedMovesNothing()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                using (GroupRotateSet whole = rotator.CreateSet(WholeRow(buffers, h)))
                using (GroupRotateSet plate = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                {
                    Snapshot start = Read(buffers);
                    rotator.MoveToConnectedSet(connectivity, whole, h[0], float3.zero, new float3(3f, 4f, 0f), 1f); // 5 m away: 1 m of it
                    Snapshot limited = Read(buffers);
                    AssertNear(new float3(0.6f, 0.8f, 0f), limited.State[h[0].Slot].position.xyz - start.State[h[0].Slot].position.xyz, "one meter towards the target");
                    rotator.MoveToConnectedSet(connectivity, whole, h[0], float3.zero, new float3(0.9f, 0.8f, 0f), 1f); // 0.3 m away: it arrives
                    AssertNear(new float3(0.9f, 0.8f, 0f), Read(buffers).State[h[0].Slot].position.xyz, "within the limit the target is reached");

                    // The joint between body 0 and body 1 breaks: the plate is cut off from the master, and a reference body that is not connected to it blocks the move.
                    var records = new ConstraintRecord[constraints.Count];
                    constraints.ReadRecords(records);
                    records[joints[0]].ident.z |= (uint)ConstraintFlags.Broken;
                    constraints.WriteRecords(records);
                    connectivity.Refresh(true);
                    Snapshot before = Read(buffers);
                    rotator.MoveToConnectedSet(connectivity, plate, h[2], float3.zero, new float3(5f, 5f, 5f));
                    Snapshot after = Read(buffers);
                    for (int i = 0; i < 5; i++)
                        Assert.AreEqual(0f, MaxDiff(before.State[h[i].Slot], after.State[h[i].Slot]), "nothing moved: body " + i);
                }
            }
        }

        // The orientation of body 0 is the target after the call, the pivot (a point of body 0) stays where it was, and the rest of the row turns with it. The limit is on the short way round.
        [Test]
        public void RotateTo_TurnsTheReferenceToTheTarget_AboutAPivotThatStays_AndLimitsTheAngle()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                var local = new float3(0.25f, 0f, 0f);
                var z = new float3(0f, 0f, 1f);
                using (GroupRotateSet whole = rotator.CreateSet(WholeRow(buffers, h)))
                {
                    Snapshot start = Read(buffers);
                    float3 pivot = start.State[h[0].Slot].position.xyz + local;
                    quaternion target = quaternion.AxisAngle(z, 0.5f);
                    rotator.RotateToConnectedSet(connectivity, whole, h[0], local, target);
                    Snapshot turned = Read(buffers);
                    AssertQuaternionNear(target.value, turned.State[h[0].Slot].rotation, "the reference has the target orientation");
                    for (int i = 0; i < 5; i++)
                    {
                        AssertQuaternionNear(target.value, turned.State[h[i].Slot].rotation, "body " + i + " turned with it");
                        AssertNear(pivot + math.mul(target, start.State[h[i].Slot].position.xyz - pivot), turned.State[h[i].Slot].position.xyz, "body " + i + " about the pivot");
                    }
                    AssertNear(pivot, turned.State[h[0].Slot].position.xyz + math.mul(new quaternion(turned.State[h[0].Slot].rotation), local), "the pivot stays");

                    // 1.0 rad is wanted, 0.5 are left: at most 0.3 of them (to 0.8 rad).
                    rotator.RotateToConnectedSet(connectivity, whole, h[0], local, quaternion.AxisAngle(z, 1f), 0.3f);
                    Snapshot limited = Read(buffers);
                    AssertQuaternionNear(quaternion.AxisAngle(z, 0.8f).value, limited.State[h[0].Slot].rotation, "the angle is limited");
                    AssertNear(pivot, limited.State[h[0].Slot].position.xyz + math.mul(new quaternion(limited.State[h[0].Slot].rotation), local), "the pivot stays", 1e-3f);

                    // The same target as the negated quaternion (the same rotation): the short way is taken, the same 0.1 rad up.
                    rotator.RotateToConnectedSet(connectivity, whole, h[0], local, new quaternion(-quaternion.AxisAngle(z, 1f).value), 0.1f);
                    AssertQuaternionNear(quaternion.AxisAngle(z, 0.9f).value, Read(buffers).State[h[0].Slot].rotation, "short way, whichever sign");

                    // A target 2 pi - 0.2 about z is -0.2 rad: 1.1 rad back, the short way, and no limit: it arrives.
                    quaternion back = quaternion.AxisAngle(z, 2f * Mathf.PI - 0.2f);
                    rotator.RotateToConnectedSet(connectivity, whole, h[0], local, back);
                    Snapshot arrived = Read(buffers);
                    AssertQuaternionNear(back.value, arrived.State[h[0].Slot].rotation, "the target is reached", 1e-3f);
                    AssertNear(pivot, arrived.State[h[0].Slot].position.xyz + math.mul(new quaternion(arrived.State[h[0].Slot].rotation), local), "the pivot stays", 1e-3f);
                }
            }
        }

        [Test]
        public void MoveToAndRotateTo_RejectBadInput()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                connectivity.Refresh(true);
                using (GroupRotateSet whole = rotator.CreateSet(WholeRow(buffers, h)))
                {
                    float3 ok = new float3(1f, 0f, 0f);
                    float nan = float.NaN;
                    Snapshot before = Read(buffers);
                    Assert.Throws<ArgumentException>(() => rotator.MoveToConnectedSet(connectivity, whole, BodyHandle.Invalid, float3.zero, ok), "invalid reference");
                    Assert.Throws<ArgumentException>(() => rotator.MoveToConnectedSet(connectivity, whole, h[0], float3.zero, new float3(nan, 0f, 0f)), "target not finite");
                    Assert.Throws<ArgumentException>(() => rotator.MoveToConnectedSet(connectivity, whole, h[0], new float3(0f, nan, 0f), ok), "reference point not finite");
                    Assert.Throws<ArgumentException>(() => rotator.MoveToConnectedSet(connectivity, whole, h[0], float3.zero, ok, -1f), "negative limit");
                    Assert.Throws<ArgumentException>(() => rotator.MoveToConnectedSet(connectivity, whole, h[0], float3.zero, ok, nan), "limit not a number");
                    Assert.Throws<ArgumentException>(() => rotator.MoveToConnectedSet(connectivity, whole, h[0], float3.zero, ok, 1f, GroupRotateOptions.KeepStart | GroupRotateOptions.ShiftStart), "Keep and Shift");
                    Assert.Throws<ArgumentNullException>(() => rotator.MoveToConnectedSet(connectivity, null, h[0], float3.zero, ok));
                    Assert.Throws<ArgumentException>(() => rotator.RotateToConnectedSet(connectivity, whole, BodyHandle.Invalid, float3.zero, quaternion.identity), "invalid reference");
                    Assert.Throws<ArgumentException>(() => rotator.RotateToConnectedSet(connectivity, whole, h[0], new float3(nan, 0f, 0f), quaternion.identity), "pivot not finite");
                    Assert.Throws<ArgumentException>(() => rotator.RotateToConnectedSet(connectivity, whole, h[0], float3.zero, new quaternion(0f, 0f, 0f, 0f)), "zero orientation");
                    Assert.Throws<ArgumentException>(() => rotator.RotateToConnectedSet(connectivity, whole, h[0], float3.zero, new quaternion(nan, 0f, 0f, 1f)), "orientation not finite");
                    Assert.Throws<ArgumentException>(() => rotator.RotateToConnectedSet(connectivity, whole, h[0], float3.zero, quaternion.identity, -0.1f), "negative angle");
                    Assert.Throws<ArgumentException>(() => rotator.RotateToConnectedSet(connectivity, whole, h[0], float3.zero, quaternion.identity, 1f, GroupRotateOptions.KeepStart | GroupRotateOptions.ShiftStart), "Keep and Shift");
                    Snapshot after = Read(buffers);
                    for (int i = 0; i < 5; i++)
                        Assert.AreEqual(0f, MaxDiff(before.State[h[i].Slot], after.State[h[i].Slot]), "nothing was submitted: body " + i);
                }
            }
        }

        // The absolute drives start disabled and the driver does not listen for them. Enabled, each step brings the group a little nearer to the target (by the speed limit) and, with the start pose
        // kept, leaves the step moving the way it went; at the target the velocity is nothing. There is no IsDone: an enabled drive goes on listening, and disabling it stops it.
        [Test]
        public void Driver_AbsoluteDrives_StartDisabled_MoveByTheSpeedLimit_AndHaveNoEnd()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(32))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                using (GroupRotateSet whole = rotator.CreateSet(WholeRow(buffers, h)))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupMoveToDrive move = driver.AddMoveToDrive(connectivity, whole, h[0], float3.zero, 3f);
                    GroupRotateToDrive turn = driver.AddRotateToDrive(connectivity, whole, h[0], float3.zero, 3f);
                    Assert.IsFalse(move.Enabled);
                    Assert.IsFalse(turn.Enabled);
                    Assert.AreEqual(GroupStartPose.Keep, move.StartPose, "the default");
                    move.TargetPosition = new float3(0f, 0.6f, 0f);
                    turn.TargetRotation = quaternion.AxisAngle(new float3(0f, 0f, 1f), 0.6f);
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "disabled: nothing to do, whatever the targets");

                    move.Enabled = true;
                    Assert.IsTrue(solver.HasBeforeVelocityUpdateHandler);
                    solver.Step();
                    float dt = solver.Settings.dt;
                    Snapshot first = Read(buffers);
                    Assert.AreEqual(3f * dt, first.State[h[0].Slot].position.y, 1e-5f, "one step moves by speed x dt (the turn is not enabled)");
                    Assert.That(first.Motion[h[0].Slot].linearVel.y, Is.InRange(2f, 4f), "with the start pose kept the step leaves it moving at about 3 m/s");
                    Assert.AreEqual(0f, MaxDiff(first.State[h[0].Slot].rotation, new float4(0f, 0f, 0f, 1f)), 1e-6f, "no turn");

                    turn.Enabled = true;
                    for (int i = 0; i < 20; i++)
                        solver.Step();
                    Snapshot there = Read(buffers);
                    AssertNear(new float3(0f, 0.6f, 0f), there.State[h[0].Slot].position.xyz, "the target is reached", 1e-4f);
                    AssertQuaternionNear(turn.TargetRotation.value, there.State[h[0].Slot].rotation, "the orientation is reached");
                    Assert.Less(math.length(there.Motion[h[0].Slot].linearVel.xyz), 0.1f, "at the target the velocity is nothing");
                    Assert.IsTrue(solver.HasBeforeVelocityUpdateHandler, "no IsDone: an enabled drive goes on");

                    // Where the target moves, the group follows.
                    move.TargetPosition = new float3(0f, 0.6f, 1f);
                    solver.Step();
                    Assert.AreEqual(3f * dt, Read(buffers).State[h[0].Slot].position.z, 1e-4f, "it follows a target that moves");

                    move.Enabled = false;
                    turn.Enabled = false;
                    Assert.IsFalse(solver.HasBeforeVelocityUpdateHandler, "both disabled: the driver stops listening");
                    Snapshot stopped = Read(buffers);
                    solver.Step();
                    float movedZ = Read(buffers).State[h[0].Slot].position.z - stopped.State[h[0].Slot].position.z;
                    Assert.That(movedZ, Is.InRange(0.03f, 0.07f), "free: it goes on with the velocity the last step gave it (3 m/s in z, 0.05 m in a step)");
                }
            }
        }

        // Absolute and relative drives together: one Refresh of the object per step.
        [Test]
        public void Driver_AbsoluteDrives_ShareTheRefreshOfTheStep_WithTheRelativeOnes()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(32))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32, null, 0, 32))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                using (GroupRotateSet whole = rotator.CreateSet(WholeRow(buffers, h)))
                using (GroupRotateSet plate = rotator.CreateSet(Plate(buffers, h), new[] { joints[0] }))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    GroupMoveToDrive move = driver.AddMoveToDrive(connectivity, whole, h[0], float3.zero, float.PositiveInfinity, GroupStartPose.Reset);
                    GroupRotateToDrive turn = driver.AddRotateToDrive(connectivity, whole, h[0], float3.zero, float.PositiveInfinity, GroupStartPose.Reset);
                    GroupRotationDrive flap = driver.AddDrive(connectivity, plate, h[1], new float3(0.25f, 0f, 0f), new float3(0f, 0f, 1f), 3f, startPose: GroupStartPose.Shift);
                    move.TargetPosition = new float3(0f, 5f, 0f);
                    turn.TargetRotation = quaternion.AxisAngle(new float3(0f, 0f, 1f), 0.4f);
                    flap.TargetAngle = 0.3f;
                    move.Enabled = true;
                    turn.Enabled = true;
                    int refreshes = connectivity.RefreshCount;
                    solver.Step();
                    Assert.AreEqual(refreshes + 1, connectivity.RefreshCount, "three drives on one object: one Refresh");
                    Snapshot after = Read(buffers);
                    AssertNear(new float3(0f, 5f, 0f), after.State[h[0].Slot].position.xyz, "no limit: the target is reached in the step", 1e-3f);
                    AssertQuaternionNear(turn.TargetRotation.value, after.State[h[0].Slot].rotation, "and the orientation");
                    Assert.IsFalse(flap.IsDone, "the relative drive still has its end ahead");
                    for (int i = 0; i < 6; i++)
                        solver.Step();
                    Assert.IsTrue(flap.IsDone);
                    refreshes = connectivity.RefreshCount;
                    solver.Step();
                    Assert.AreEqual(refreshes + 1, connectivity.RefreshCount, "the absolute drives are still enabled: a Refresh in every step");
                }
            }
        }

        [Test]
        public void Driver_AbsoluteDrives_RejectBadInput()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            using (var rotator = new AvbdGroupRotator(buffers, constraints))
            using (var connectivity = new AvbdConnectivity(buffers, constraints))
            using (var solver = new AvbdSolver(buffers, NoGravity(), null, constraints))
            {
                MakeStillRow(buffers, constraints, 0f, out BodyHandle[] h, out List<int> joints);
                connectivity.SetObject(h[0]);
                using (GroupRotateSet whole = rotator.CreateSet(WholeRow(buffers, h)))
                using (var driver = new AvbdGroupRotationDriver(solver, rotator))
                {
                    Assert.Throws<ArgumentNullException>(() => driver.AddMoveToDrive(null, whole, h[0], float3.zero, 1f));
                    Assert.Throws<ArgumentNullException>(() => driver.AddRotateToDrive(connectivity, null, h[0], float3.zero, 1f));
                    Assert.Throws<ArgumentException>(() => driver.AddMoveToDrive(connectivity, whole, BodyHandle.Invalid, float3.zero, 1f), "invalid reference");
                    Assert.Throws<ArgumentException>(() => driver.AddMoveToDrive(connectivity, whole, h[0], float3.zero, 0f), "speed zero");
                    Assert.Throws<ArgumentException>(() => driver.AddRotateToDrive(connectivity, whole, h[0], float3.zero, -1f), "speed negative");
                    Assert.AreEqual(0, driver.DriveCount, "nothing was added");
                    GroupMoveToDrive move = driver.AddMoveToDrive(connectivity, whole, h[0], float3.zero, 1f);
                    GroupRotateToDrive turn = driver.AddRotateToDrive(connectivity, whole, h[0], float3.zero, 1f);
                    Assert.Throws<ArgumentException>(() => move.TargetPosition = new float3(float.NaN, 0f, 0f));
                    Assert.Throws<ArgumentException>(() => move.MaxSpeed = 0f);
                    Assert.Throws<ArgumentException>(() => turn.TargetRotation = new quaternion(0f, 0f, 0f, 0f));
                    Assert.Throws<ArgumentException>(() => turn.MaxAngularSpeed = float.NaN);
                }
            }
        }

        [Test]
        public void Rotate_RejectsBadInput()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 8))
            using (var rotator = new AvbdGroupRotator(buffers, constraints) { ValidateInput = true })
            using (var withoutJoints = new AvbdGroupRotator(buffers) { ValidateInput = true })
            {
                BodyHandle a = Spawn(buffers, float3.zero, 1f, 1u, float3.zero);
                BodyHandle b = Spawn(buffers, new float3(1f, 0f, 0f), 1f, 1u, float3.zero);
                buffers.ApplyEdits();
                var group = new BodySelection(buffers.Capacity);
                group.Set(a);
                quaternion q = quaternion.RotateZ(1f);

                Assert.Throws<ArgumentNullException>(() => rotator.Rotate(null, a, float3.zero, q));
                Assert.Throws<ArgumentException>(() => rotator.Rotate(new BodySelection(8), a, float3.zero, q), "a selection for another capacity");
                Assert.Throws<ArgumentException>(() => rotator.Rotate(group, BodyHandle.Invalid, float3.zero, q));
                Assert.Throws<ArgumentException>(() => rotator.Rotate(group, a, new float3(float.NaN, 0f, 0f), q));
                Assert.Throws<ArgumentException>(() => rotator.Rotate(group, a, float3.zero, new quaternion(0f, 0f, 0f, 0f)));
                Assert.Throws<ArgumentException>(() => rotator.Rotate(group, a, float3.zero, float3.zero, 1f), "no axis");
                Assert.Throws<ArgumentException>(() => rotator.Rotate(group, a, float3.zero, new float3(0f, 0f, 1f), float.NaN));

                buffers.Remove(b);
                buffers.ApplyEdits();
                Assert.Throws<ArgumentException>(() => rotator.Rotate(group, b, float3.zero, q), "a stale pivot body");

                BodyHandle c = Spawn(buffers, new float3(2f, 0f, 0f), 1f, 1u, float3.zero);
                buffers.ApplyEdits();
                int joint = constraints.AddJoint(a, c, new float3(0.5f, 0f, 0f), new float3(-0.5f, 0f, 0f));
                Assert.Throws<InvalidOperationException>(() => rotator.Rotate(group, a, float3.zero, q, new[] { joint }), "not rebuilt yet");
                constraints.Rebuild();
                Assert.Throws<ArgumentOutOfRangeException>(() => rotator.Rotate(group, a, float3.zero, q, new[] { 5 }), "no such joint");
                Assert.Throws<ArgumentOutOfRangeException>(() => rotator.Rotate(group, a, float3.zero, q, new[] { -1 }));
                Assert.Throws<ArgumentException>(() => rotator.Rotate(group, a, float3.zero, q, new[] { joint, joint }), "a joint listed twice");
                Assert.Throws<InvalidOperationException>(() => withoutJoints.Rotate(group, a, float3.zero, q, new[] { joint }), "no constraint buffers");
                Assert.DoesNotThrow(() => rotator.Rotate(group, a, float3.zero, q, new[] { joint }));
                Assert.DoesNotThrow(() => rotator.Rotate(new BodySelection(buffers.Capacity), a, float3.zero, q), "an empty group does nothing");

                rotator.Dispose();
                Assert.Throws<ObjectDisposedException>(() => rotator.Rotate(group, a, float3.zero, q));
            }
        }

        // ---- helpers --------------------------------------------------------------------------------------

        // What a joint holds, measured at the current poses: the linear and angular constraint values (before the torque arm and the stabilization), the bend of the rest
        // rotation from its start, and the distance of the anchor on A from the stretch origin.
        struct Probe
        {
            public float3 linear;
            public float3 angular;
            public float bend;
            public float stretch;
        }

        static Probe Measure(CpuBodyArrays bodies, ConstraintRecord c, PlasticRecord p)
        {
            bool world = c.ident.x == AvbdConst.Invalid;
            BodyStateRecord sa = world ? default : bodies.State[c.ident.x];
            BodyStateRecord sb = bodies.State[c.ident.y];
            quaternion rotA = world ? quaternion.identity : new quaternion(sa.rotation);
            quaternion rotB = new quaternion(sb.rotation);
            float3 worldA = world ? c.anchorA.xyz : sa.position.xyz + AvbdQuat.Rotate(rotA, c.anchorA.xyz);
            float3 worldB = sb.position.xyz + AvbdQuat.Rotate(rotB, c.anchorB.xyz);
            float4 d = AvbdQuat.Mul(AvbdQuat.Conjugate(new quaternion(p.restStart)), new quaternion(p.rest)).value;
            return new Probe
            {
                linear = worldA - worldB,
                angular = AvbdQuat.JointAngularError(rotA, rotB, new quaternion(p.rest)),
                bend = 2f * math.atan2(math.length(d.xyz), math.abs(d.w)),
                stretch = math.length(c.anchorA.xyz - p.reserved.xyz),
            };
        }

        static void PutBody(CpuBodyArrays bodies, int slot, float3 position, quaternion rotation, float mass)
        {
            bodies.Flags[slot] = 0u;
            bodies.State[slot] = new BodyStateRecord
            {
                position = new float4(position, 0f),
                rotation = rotation.value,
                startPosition = new float4(position, 0f),
                startRotation = rotation.value,
            };
            bodies.Mass[slot] = new BodyMassRecord { momentMass = new float4(1f, 1f, 1f, mass) };
        }

        static float3 RandomPoint(System.Random rng, float scale)
        {
            return new float3((float)rng.NextDouble() * 2f - 1f, (float)rng.NextDouble() * 2f - 1f, (float)rng.NextDouble() * 2f - 1f) * scale;
        }

        static quaternion RandomRotation(System.Random rng)
        {
            return quaternion.EulerXYZ((float)rng.NextDouble() * 6f, (float)rng.NextDouble() * 6f, (float)rng.NextDouble() * 6f);
        }

        static float MaxDiff(float4 a, float4 b) => math.cmax(math.abs(a - b));

        static float MaxDiff(BodyStateRecord a, BodyStateRecord b)
        {
            return math.max(math.max(MaxDiff(a.position, b.position), MaxDiff(a.rotation, b.rotation)), math.max(MaxDiff(a.startPosition, b.startPosition), MaxDiff(a.startRotation, b.startRotation)));
        }

        static float MaxDiff(BodyMotionRecord a, BodyMotionRecord b)
        {
            return math.max(MaxDiff(a.linearVel, b.linearVel), math.max(MaxDiff(a.angularVel, b.angularVel), MaxDiff(a.prevLinearVel, b.prevLinearVel)));
        }

        struct Snapshot
        {
            public BodyStateRecord[] State;
            public BodyMotionRecord[] Motion;
            public BodyMassRecord[] Mass;
            public BodyShapeRecord[] Shape;
            public BodyMetaRecord[] Meta;
            public uint[] Flags;
        }

        static Snapshot Read(AvbdBodyBuffers buffers)
        {
            var s = new Snapshot
            {
                State = new BodyStateRecord[buffers.Capacity],
                Motion = new BodyMotionRecord[buffers.Capacity],
                Mass = new BodyMassRecord[buffers.Capacity],
                Shape = new BodyShapeRecord[buffers.Capacity],
                Meta = new BodyMetaRecord[buffers.Capacity],
                Flags = new uint[buffers.Capacity],
            };
            buffers.State.GetData(s.State);
            PoseMirror.Assert(buffers, "after a rotation");
            buffers.Motion.GetData(s.Motion);
            buffers.Mass.GetData(s.Mass);
            buffers.Shape.GetData(s.Shape);
            buffers.Meta.GetData(s.Meta);
            buffers.Flags.GetData(s.Flags);
            return s;
        }

        // A box of 1 m with the given density (0: static); a small angular velocity so that rotating it shows.
        static BodyHandle Spawn(AvbdBodyBuffers buffers, float3 position, float density, uint groupMask, float3 linearVelocity)
        {
            BodyDescriptor d = BodyDescriptor.Box(new float3(1f), density, position);
            d.groupMask = groupMask;
            d.linearVelocity = linearVelocity;
            d.angularVelocity = new float3(0.1f, 0.2f, 0.3f);
            return buffers.Spawn(d);
        }

        static void AssertNear(float3 expected, float3 actual, string what, float tolerance = 1e-4f)
        {
            Assert.IsTrue(math.all(math.abs(expected - actual) < tolerance), what + ": expected " + expected + " but was " + actual);
        }

        // Equal as rotations: q and -q are the same.
        static void AssertQuaternionNear(float4 expected, float4 actual, string what, float tolerance = 1e-4f)
        {
            float4 sign = math.dot(expected, actual) < 0f ? -actual : actual;
            Assert.IsTrue(math.all(math.abs(expected - sign) < tolerance), what + ": expected " + expected + " but was " + actual);
        }

        static void RequireCompute()
        {
            if (!SystemInfo.supportsComputeShaders)
                Assert.Ignore("Compute shaders are not supported on this device.");
        }
    }
}
