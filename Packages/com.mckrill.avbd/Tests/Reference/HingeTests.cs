using System;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd.Tests
{
    /// <summary>
    /// <see cref="AvbdConstraintBuffers.AddHinge"/>: two ball joints on a line. The bodies turn about the line and do nothing else (GPU), the anchors are the axis points in each body's own frame
    /// (also for bodies that are moved and turned), and the call rejects bad input and a buffer without room.
    /// </summary>
    public class HingeTests
    {
        static AvbdSolverSettings Settings(float3 gravity)
        {
            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            settings.gravity = gravity;
            return settings;
        }

        static BodyState Pose(AvbdBodyBuffers buffers, BodyHandle h)
        {
            var all = new BodyStateRecord[buffers.Capacity];
            buffers.State.GetData(all);
            return new BodyState { position = all[h.Slot].position.xyz, rotation = all[h.Slot].rotation };
        }

        struct BodyState
        {
            public float3 position;
            public float4 rotation;
        }

        // A box that hangs from a static one by a hinge about the z axis through the origin falls like a pendulum: it stays at its distance from the axis and does not leave the plane z = 0,
        // and it turns only about z.
        [Test]
        public void Hinge_LetsABodySwingAboutTheAxis_AndNothingElse()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            {
                BodyHandle wall = buffers.Spawn(BodyDescriptor.Box(new float3(0.5f), 0f, float3.zero));
                BodyHandle arm = buffers.Spawn(BodyDescriptor.Box(new float3(0.5f), 1f, new float3(1f, 0f, 0f)));
                buffers.ApplyEdits();
                HingeJoints hinge = constraints.AddHinge(wall, float3.zero, quaternion.identity, arm, new float3(1f, 0f, 0f), quaternion.identity,
                    new float3(0f, 0f, -1f), new float3(0f, 0f, 1f));
                Assert.IsTrue(hinge.IsValid);
                Assert.AreEqual(2, constraints.Count);
                Assert.AreNotEqual(hinge.First, hinge.Second);
                constraints.Rebuild();

                using (var solver = new AvbdSolver(buffers, Settings(new float3(0f, -10f, 0f)), null, constraints))
                {
                    for (int i = 0; i < 30; i++)
                        solver.Step();
                }
                BodyState s = Pose(buffers, arm);
                Assert.Less(s.position.y, -0.2f, "it swung down: " + s.position);
                Assert.AreEqual(1f, math.length(s.position.xy), 0.05f, "it stays at its distance from the axis: " + s.position);
                Assert.AreEqual(0f, s.position.z, 0.02f, "it stays in the plane: " + s.position);
                Assert.Less(math.abs(s.rotation.x), 0.02f, "it turns about z only: " + s.rotation);
                Assert.Less(math.abs(s.rotation.y), 0.02f, "it turns about z only: " + s.rotation);
                Assert.Greater(math.abs(s.rotation.z), 0.05f, "it turned: " + s.rotation);
            }
        }

        // Bodies that are moved and turned: the joints are satisfied at the start (the anchors are the axis points in each frame), so a step without gravity moves nothing.
        [Test]
        public void Hinge_AnchorsAreTheAxisPointsInEachFrame_SoItStartsSatisfied()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            {
                var positionA = new float3(2f, 1f, 0f);
                quaternion rotationA = quaternion.RotateY(0.4f);
                var positionB = new float3(3f, 1f, 0.5f);
                quaternion rotationB = math.mul(quaternion.RotateX(0.9f), quaternion.RotateZ(-0.3f));
                BodyDescriptor da = BodyDescriptor.Box(new float3(0.5f), 1f, positionA);
                da.rotation = rotationA;
                BodyDescriptor db = BodyDescriptor.Box(new float3(0.5f), 1f, positionB);
                db.rotation = rotationB;
                BodyHandle a = buffers.Spawn(da);
                BodyHandle b = buffers.Spawn(db);
                buffers.ApplyEdits();
                Assert.IsTrue(constraints.AddHinge(a, positionA, rotationA, b, positionB, rotationB, new float3(2.5f, 1f, 0f), new float3(2.5f, 2f, 0.3f)).IsValid);
                constraints.Rebuild();

                using (var solver = new AvbdSolver(buffers, Settings(float3.zero), null, constraints))
                {
                    for (int i = 0; i < 5; i++)
                        solver.Step();
                }
                BodyState sa = Pose(buffers, a), sb = Pose(buffers, b);
                Assert.IsTrue(math.all(math.abs(sa.position - positionA) < 1e-3f), "A stays: " + sa.position);
                Assert.IsTrue(math.all(math.abs(sb.position - positionB) < 1e-3f), "B stays: " + sb.position);
            }
        }

        // The world is a body too: a hinge with no body A is a hinge to the ground.
        [Test]
        public void Hinge_WithNoBodyA_IsAHingeToTheWorld()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 16, null, 0, 16))
            {
                BodyHandle arm = buffers.Spawn(BodyDescriptor.Box(new float3(0.5f), 1f, new float3(1f, 0f, 0f)));
                buffers.ApplyEdits();
                Assert.IsTrue(constraints.AddHinge(default, float3.zero, quaternion.identity, arm, new float3(1f, 0f, 0f), quaternion.identity,
                    new float3(0f, 0f, -1f), new float3(0f, 0f, 1f)).IsValid);
                constraints.Rebuild();
                using (var solver = new AvbdSolver(buffers, Settings(new float3(0f, -10f, 0f)), null, constraints))
                {
                    for (int i = 0; i < 30; i++)
                        solver.Step();
                }
                BodyState s = Pose(buffers, arm);
                Assert.Less(s.position.y, -0.2f, "it swung down: " + s.position);
                Assert.AreEqual(1f, math.length(s.position.xy), 0.05f, "it stays at its distance from the axis: " + s.position);
            }
        }

        // A box hangs from a static one on a hinge about the z axis through the point between them (the weight is 10, mass 1 and gravity 10, shared by the two joints). With no fracture value the
        // joints hold it; with a linear fracture value far below the load both joints break (each is tested on its own), which is how a hinged plate is torn off.
        static bool[] HangingOnHinge(float fractureLinear)
        {
            using (var buffers = new AvbdBodyBuffers(8))
            using (var constraints = new AvbdConstraintBuffers(buffers, 4, null, 0, 0))
            {
                BodyHandle a = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 0f, new float3(0f, 5f, 0f)));
                BodyHandle b = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, 3f, 0f)));
                buffers.ApplyEdits();
                HingeJoints hinge = constraints.AddHinge(a, new float3(0f, 5f, 0f), quaternion.identity, b, new float3(0f, 3f, 0f), quaternion.identity,
                    new float3(0f, 4f, -1f), new float3(0f, 4f, 1f), float.PositiveInfinity, fractureLinear);
                Assert.IsTrue(hinge.IsValid);
                constraints.Rebuild();
                using (var solver = new AvbdSolver(buffers, AvbdSolverSettings.Default, null, constraints)) // y is up
                {
                    for (int i = 0; i < 60; i++)
                        solver.Step();
                }
                var records = new ConstraintRecord[4];
                constraints.ReadRecords(records);
                return new[]
                {
                    (ConstraintFlagLayout.FlagsOf(records[hinge.First].ident.z) & ConstraintFlags.Broken) != 0,
                    (ConstraintFlagLayout.FlagsOf(records[hinge.Second].ident.z) & ConstraintFlags.Broken) != 0,
                };
            }
        }

        [Test]
        public void Hinge_FractureLinearBreaksBothJoints_AndNoValueMeansNeverBreaks()
        {
            RequireCompute();
            bool[] holds = HangingOnHinge(float.PositiveInfinity);
            Assert.IsFalse(holds[0] || holds[1], "no fracture value: nothing breaks");
            bool[] breaks = HangingOnHinge(0.01f);
            Assert.IsTrue(breaks[0], "the first joint breaks under a load far above its fracture value");
            Assert.IsTrue(breaks[1], "and so does the second");
        }

        [Test]
        public void Hinge_RejectsBadInput_AndReturnsInvalidWhenThereIsNoRoom()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(16))
            using (var constraints = new AvbdConstraintBuffers(buffers, 3, null, 0, 3))
            {
                BodyHandle a = buffers.Spawn(BodyDescriptor.Box(new float3(0.5f), 1f, float3.zero));
                BodyHandle b = buffers.Spawn(BodyDescriptor.Box(new float3(0.5f), 1f, new float3(1f, 0f, 0f)));
                buffers.ApplyEdits();
                float3 p = float3.zero, q = new float3(0f, 0f, 1f);
                quaternion id = quaternion.identity;

                Assert.Throws<ArgumentException>(() => constraints.AddHinge(a, float3.zero, id, b, new float3(1f, 0f, 0f), id, p, p), "the same point twice is no axis");
                Assert.Throws<ArgumentException>(() => constraints.AddHinge(a, float3.zero, id, b, new float3(1f, 0f, 0f), id, p, new float3(0f, 0f, float.NaN)));
                Assert.Throws<ArgumentException>(() => constraints.AddHinge(a, new float3(float.PositiveInfinity, 0f, 0f), id, b, new float3(1f, 0f, 0f), id, p, q));
                Assert.Throws<ArgumentException>(() => constraints.AddHinge(a, float3.zero, new quaternion(0f, 0f, 0f, 0f), b, new float3(1f, 0f, 0f), id, p, q), "no rotation");
                Assert.AreEqual(0, constraints.Count, "a call that threw added nothing");

                Assert.IsTrue(constraints.AddHinge(a, float3.zero, id, b, new float3(1f, 0f, 0f), id, p, q).IsValid);
                Assert.AreEqual(2, constraints.Count);
                HingeJoints none = constraints.AddHinge(a, float3.zero, id, b, new float3(1f, 0f, 0f), id, p, q); // room for one joint, not for two
                Assert.IsFalse(none.IsValid);
                Assert.AreEqual(2, constraints.Count, "no half hinge was added");
            }
        }

        static void RequireCompute()
        {
            if (!SystemInfo.supportsComputeShaders)
                Assert.Ignore("Compute shaders are not supported on this device.");
        }
    }
}
