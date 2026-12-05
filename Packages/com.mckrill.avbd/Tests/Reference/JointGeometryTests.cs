using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;

namespace McKrill.Avbd.Tests
{
    /// <summary>
    /// The directed geometry records (<see cref="JointGeometryRecord"/>): the copy of a joint's geometry that each of its bodies streams in the primal sweep. They are written by stage G
    /// (<c>ConstraintListTests</c> compares them with the oracle's lists, record by record) and must stay equal to the master record while the solver changes it:
    /// ConstraintInit writes C0 to both copies every step, and the dual update writes a break or a yield to both. These tests run the stages that do it and compare the copies with the master.
    /// </summary>
    public class JointGeometryTests
    {
        // A short chain of dynamic bodies, jittered so that every joint starts with an error (C0 is not zero), pinned to the world at one end and joined to a fixed body at the other.
        static void BuildChain(AvbdBodyBuffers buffers, AvbdConstraintBuffers constraints, float fractureLinear)
        {
            const int count = 6;
            BodyHandle fixedBody = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 0f, new float3(count * 1.5f, 0f, 0f)));
            var chain = new BodyHandle[count];
            for (int i = 0; i < count; i++)
            {
                float jitter = 0.05f * (i % 3 - 1);
                chain[i] = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(i * 1.5f + jitter, jitter, 0f)));
            }

            constraints.AddJoint(BodyHandle.Invalid, chain[0], new float3(0f, 0f, 0f), new float3(-0.75f, 0f, 0f), fractureLinear: fractureLinear); // pinned to the world
            for (int i = 0; i + 1 < count; i++)
                constraints.AddJoint(chain[i], chain[i + 1], new float3(0.75f, 0f, 0f), new float3(-0.75f, 0f, 0f), fractureLinear: fractureLinear);
            constraints.AddJoint(chain[count - 1], fixedBody, new float3(0.75f, 0f, 0f), new float3(-0.75f, 0f, 0f), fractureLinear: fractureLinear);
            constraints.AddSpring(chain[1], chain[3], float3.zero, float3.zero, 20f); // a spring has a directed record too
            constraints.Rebuild();
        }

        // Every directed record of every joint, from where _JointDir says it is, against the master record.
        static void AssertCopiesEqualTheMaster(AvbdConstraintBuffers constraints, string what, out int copies, out int broken)
        {
            var master = new ConstraintRecord[constraints.RecordCount];
            constraints.ReadRecords(master, 0, master.Length);
            var geometry = new JointGeometryRecord[constraints.JointGeometry.count];
            var dir = new uint2[constraints.JointDir.count];
            constraints.JointGeometry.GetData(geometry);
            constraints.JointDir.GetData(dir);

            copies = 0;
            broken = 0;
            for (int j = 0; j < master.Length; j++)
            {
                GpuConstraintRecord g = ConstraintRecordCodec.Pack(master[j]);
                bool isBroken = (g.ident.z & (uint)ConstraintFlags.Broken) != 0u;
                if (isBroken)
                    broken++;
                for (int side = 0; side < 2; side++)
                {
                    uint place = side == 0 ? dir[j].x : dir[j].y;
                    if (place == AvbdConst.Invalid)
                        continue;
                    copies++;
                    JointGeometryRecord got = geometry[place];
                    string where = what + ": joint " + j + ", copy " + (side == 0 ? "A" : "B");
                    Assert.AreEqual(side == 0, (got.ident.z & JointGeometryFlags.SelfA) != 0u, where + ": which side it is for");
                    Assert.AreEqual((uint)j, got.ident.y, where + ": the joint it belongs to");
                    Assert.AreEqual(g.ident.z, got.ident.z & ~JointGeometryFlags.SelfA, where + ": flags and kind (a break is in both copies)");
                    Assert.AreEqual(g.ident.w, got.ident.w, where + ": plastic slot");
                    Assert.AreEqual(g.anchorA, got.anchorA, where + ": anchor on A");
                    Assert.AreEqual(g.anchorB, got.anchorB, where + ": anchor on B");
                    Assert.AreEqual(g.c0Lin, got.c0Lin, where + ": C0, linear row (and the torque arm)");
                    Assert.AreEqual(new float4(g.c0Ang.x, g.c0Ang.y, g.c0Ang.z, 0f), got.c0Ang, where + ": C0, angular row");
                }
            }
        }

        [Test]
        public void Gpu_ConstraintInit_WritesC0ToBothCopiesOfEveryJoint()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(64))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32))
            using (var solver = new AvbdSolver(buffers, AvbdSolverSettings.Default, null, constraints))
            {
                BuildChain(buffers, constraints, float.PositiveInfinity);
                AssertCopiesEqualTheMaster(constraints, "after the build", out int copiesBefore, out _);

                var before = new ConstraintRecord[constraints.RecordCount];
                constraints.ReadRecords(before, 0, before.Length);

                for (int step = 0; step < 3; step++)
                {
                    solver.Step();
                    AssertCopiesEqualTheMaster(constraints, "after step " + step, out int copies, out int broken);
                    Assert.AreEqual(copiesBefore, copies, "no copy appears or goes away without a list build");
                    Assert.AreEqual(0, broken);
                }

                // C0 is the error at the start of the step, so the jittered chain must have moved it: the comparison above is not between two zeros.
                var after = new ConstraintRecord[constraints.RecordCount];
                constraints.ReadRecords(after, 0, after.Length);
                bool changed = false;
                for (int j = 0; j < after.Length; j++)
                    changed |= math.any(after[j].c0Lin != before[j].c0Lin);
                Assert.IsTrue(changed, "ConstraintInit changed C0 of some joint");
                Assert.Greater(copiesBefore, after.Length, "the chain's joints have a copy for each of their solved bodies");
            }
        }

        [Test]
        public void Gpu_ABrokenJoint_IsBrokenInBothCopies_WithAndWithoutTheFusedDualUpdate()
        {
            RequireCompute();
            foreach (bool fused in new[] { true, false })
            {
                using (var buffers = new AvbdBodyBuffers(64))
                using (var constraints = new AvbdConstraintBuffers(buffers, 32))
                using (var solver = new AvbdSolver(buffers, AvbdSolverSettings.Default, null, constraints) { FuseDualUpdate = fused })
                {
                    // A linear fracture value that the first multipliers pass: the joints of the jittered chain break in the first steps.
                    BuildChain(buffers, constraints, 1e-3f);

                    for (int step = 0; step < 3; step++)
                        solver.Step();

                    AssertCopiesEqualTheMaster(constraints, fused ? "fused dual update" : "separate dual update", out int copies, out int broken);
                    Assert.Greater(broken, 0, "some joint broke, so the comparison covers the flags of a break");
                    Assert.Greater(copies, 0);
                }
            }
        }

        [Test]
        public void Gpu_WriteRecords_RefreshesTheCopies()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(64))
            using (var constraints = new AvbdConstraintBuffers(buffers, 32))
            {
                BodyHandle a = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, 0f, 0f)));
                BodyHandle b = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(1.5f, 0f, 0f)));
                constraints.AddJoint(a, b, new float3(0.75f, 0f, 0f), new float3(-0.75f, 0f, 0f));
                constraints.Rebuild();

                var records = new ConstraintRecord[constraints.RecordCount];
                constraints.ReadRecords(records, 0, records.Length);
                records[0].anchorA = new float4(0.5f, 0.25f, 0.125f, records[0].anchorA.w);
                records[0].c0Lin = new float4(1f, 2f, 3f, records[0].c0Lin.w);
                constraints.WriteRecords(records, 0, records.Length);

                AssertCopiesEqualTheMaster(constraints, "after WriteRecords", out int copies, out _);
                Assert.AreEqual(2, copies, "both bodies are solved: a copy each");
            }
        }

        static void RequireCompute()
        {
            if (!SystemInfo.supportsComputeShaders)
                Assert.Ignore("Compute shaders are not supported on this device.");
        }
    }
}
