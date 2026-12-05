using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using McKrill.Avbd.Reference;

namespace McKrill.Avbd.Tests
{
    /// <summary>
    /// The primal sweep is dispatched indirectly: stage C leaves the start and the size of every color on the GPU together with the
    /// arguments of one dispatch per color, and the host only knows how many colors there are. These tests check the arguments against the
    /// colors and that a sweep reaches every body of a color that is bigger than one thread group.
    /// </summary>
    public class IndirectSweepTests
    {
        const int ThreadsPerGroup = AvbdConst.GroupSize;

        // ---- the argument arithmetic (the C# mirror of ColorArgs) ----------------------------------------------------------

        [Test]
        public void GroupsFor_CoversEveryLaneOfEveryBodyOfAColorOnce()
        {
            var counts = new long[]
            {
                0, 1, ThreadsPerGroup - 1, ThreadsPerGroup, ThreadsPerGroup + 1, 300, 4096, 32768,
                (long)AvbdGraphColoring.RowGroups * ThreadsPerGroup - 1,
                (long)AvbdGraphColoring.RowGroups * ThreadsPerGroup,
                (long)AvbdGraphColoring.RowGroups * ThreadsPerGroup + 1,
                3L * AvbdGraphColoring.RowGroups * ThreadsPerGroup + 5,
            };

            foreach (long count in counts)
            {
                foreach (long longestList in new long[] { 0, 1, 2, 3, 14, 16, 17, 32, 33, 1000 })
                {
                    (uint x, uint y) = AvbdGraphColoring.GroupsFor(count, longestList);
                    long rowWidth = (long)AvbdGraphColoring.RowGroups * ThreadsPerGroup;
                    long items = count * AvbdGraphColoring.PrimalLanesFor(longestList); // the primal sweep has several threads per body
                    string what = "count " + count + ", longest list " + longestList;

                    Assert.LessOrEqual(x, (uint)AvbdGraphColoring.RowGroups, what + ": one dimension of a dispatch is at most 65535 groups");
                    Assert.GreaterOrEqual(y, 1u, what + ": at least one row, so the dispatch is a valid (empty) one");

                    // Thread (tx, ty) handles item ty * rowWidth + tx (lane item % lanes of body item / lanes). Every row but the last is full, so
                    // the items the dispatch reaches are [0, (y - 1) * rowWidth + x * 64), and the last group is the only one that can overshoot.
                    long reached = (y - 1) * rowWidth + (long)x * ThreadsPerGroup;
                    Assert.GreaterOrEqual(reached, items, what + ": reaches every lane of every body");
                    Assert.Less(reached - items, ThreadsPerGroup + (y > 1 ? rowWidth : 0), what + ": no whole group or row is wasted");
                    if (y > 1)
                        Assert.AreEqual((uint)AvbdGraphColoring.RowGroups, x, what + ": the rows of a big color are full width");
                }
            }

            Assert.AreEqual(((uint)0, (uint)1), AvbdGraphColoring.GroupsFor(0, 5), "an empty color is a 0 x 1 dispatch");
            Assert.AreEqual(((uint)38, (uint)1), AvbdGraphColoring.GroupsFor(300, 8), "300 bodies x 8 lanes = 2400 threads = 37.5 groups");
            Assert.AreEqual(((uint)75, (uint)1), AvbdGraphColoring.GroupsFor(300, 16), "300 bodies x 16 lanes = 4800 threads = 75 groups");
            Assert.AreEqual(((uint)4, (uint)1), AvbdGraphColoring.GroupsFor(15, 14), "15 bodies with 14 entries each: 16 lanes, 240 threads = 3.75 groups");
            Assert.AreEqual(((uint)1024, (uint)1), AvbdGraphColoring.GroupsFor(32768, 2), "32768 bodies x 2 lanes = 65536 threads = 1024 groups");
        }

        [Test]
        public void PrimalLanesFor_IsTheSmallestPowerOfTwoThatCoversTheLongestList_AndDividesAWave()
        {
            Assert.AreEqual(2, AvbdGraphColoring.PrimalLanesFor(0), "never one lane");
            Assert.AreEqual(2, AvbdGraphColoring.PrimalLanesFor(1));
            Assert.AreEqual(2, AvbdGraphColoring.PrimalLanesFor(2));
            Assert.AreEqual(4, AvbdGraphColoring.PrimalLanesFor(3));
            Assert.AreEqual(4, AvbdGraphColoring.PrimalLanesFor(4));
            Assert.AreEqual(8, AvbdGraphColoring.PrimalLanesFor(5));
            Assert.AreEqual(8, AvbdGraphColoring.PrimalLanesFor(8));
            Assert.AreEqual(16, AvbdGraphColoring.PrimalLanesFor(9));
            Assert.AreEqual(16, AvbdGraphColoring.PrimalLanesFor(14), "14 entries do not need 32 lanes");
            Assert.AreEqual(16, AvbdGraphColoring.PrimalLanesFor(16));
            Assert.AreEqual(32, AvbdGraphColoring.PrimalLanesFor(17));
            Assert.AreEqual(32, AvbdGraphColoring.PrimalLanesFor(32));
            Assert.AreEqual(32, AvbdGraphColoring.PrimalLanesFor(33), "a longer list is walked in strides");
            Assert.AreEqual(32, AvbdGraphColoring.PrimalLanesFor(4_000_000));
            for (long n = 0; n <= 80; n++)
            {
                int lanes = AvbdGraphColoring.PrimalLanesFor(n);
                Assert.AreEqual(0, 32 % lanes, lanes + " lanes of a body share a wave of 32 (and of 64)");
                Assert.AreEqual(0, ThreadsPerGroup % lanes, lanes + " lanes of a body share a thread group");
                Assert.GreaterOrEqual((long)lanes, Math.Min(n, AvbdGraphColoring.MaxPrimalLanes), "list " + n + ": a lane for every entry, up to the most lanes");
                if (lanes > AvbdGraphColoring.MinPrimalLanes)
                    Assert.Less(lanes / 2, n, "list " + n + ": half the lanes would not cover it");
            }
        }

        // ---- the GPU -------------------------------------------------------------------------------------------------------

        [Test]
        public void Gpu_ColorSchedule_HoldsTheStartSizeAndArgumentsOfEveryColor()
        {
            RequireCompute();
            const int links = 200; // a chain colors with two colors of 100 bodies, and a body has at most 2 list entries: 2 lanes per body, 4 thread groups each

            using (var buffers = new AvbdBodyBuffers(256))
            using (var constraints = new AvbdConstraintBuffers(buffers, 256))
            {
                var handles = new List<BodyHandle>();
                for (int i = 0; i < links; i++)
                    handles.Add(buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(i * 2f, 0f, 0f))));
                for (int i = 1; i < links; i++)
                    constraints.AddJoint(handles[i - 1], handles[i], new float3(1f, 0f, 0f), new float3(-1f, 0f, 0f));
                constraints.Rebuild();

                Assert.AreEqual(2, constraints.ColorCount);
                ColorSchedule schedule = constraints.ReadColorSchedule();

                Assert.AreEqual(100, schedule.Counts[0]);
                Assert.AreEqual(100, schedule.Counts[1]);
                Assert.AreEqual(0, schedule.Starts[0]);
                Assert.AreEqual(100, schedule.Starts[1]);
                Assert.AreEqual(links, schedule.Starts[2], "the starts end at the number of colored bodies");
                for (int c = 0; c < 2; c++)
                {
                    Assert.AreEqual(2, schedule.ListMax[c], "the longest list of color " + c + ": two joints");
                    Assert.AreEqual(4u, schedule.GroupsX[c], "groups of color " + c + ": 100 bodies x 2 lanes = 3.1 groups");
                    Assert.AreEqual(1u, schedule.GroupsY[c]);
                    Assert.AreEqual(1u, schedule.GroupsZ[c]);
                }

                // The buckets fill [start, start + size) of every color with that color's bodies only.
                uint[] bucketed = constraints.ReadColorBodies();
                var gpuColors = new uint[256];
                buffers.Color.GetData(gpuColors);
                for (int c = 0; c < 2; c++)
                    for (int k = 0; k < schedule.Counts[c]; k++)
                        Assert.AreEqual((uint)c, gpuColors[bucketed[schedule.Starts[c] + k]], "color " + c + ", entry " + k);
            }
        }

        [Test]
        public void Gpu_ColorSchedule_MatchesTheOracleColorSizes_AndTheArgumentMirror()
        {
            RequireCompute();
            for (int seed = 1; seed <= 6; seed++)
            {
                var solver = new ReferenceSolver();
                ConstraintTestScenes.RandomLattice(solver, 500 + seed);
                SceneArrays scene = ConstraintTestScenes.FromReference(solver, 64);
                ConstraintTopology expected = scene.BuildTopology();

                using (var buffers = new AvbdBodyBuffers(64))
                using (var constraints = new AvbdConstraintBuffers(buffers, 128))
                {
                    for (int i = 0; i < scene.descriptors.Count; i++)
                        buffers.Spawn(scene.descriptors[i]);
                    buffers.ApplyEdits();
                    for (int i = 0; i < scene.constraintCount; i++)
                        constraints.AddRecord(scene.constraints[i]);
                    constraints.Rebuild();

                    string what = "random scene " + seed;
                    Assert.AreEqual(expected.ColorCount, constraints.ColorCount, what);
                    ColorSchedule schedule = constraints.ReadColorSchedule();
                    int start = 0;
                    for (int c = 0; c < expected.ColorCount; c++)
                    {
                        Assert.AreEqual(expected.ColorSize(c), schedule.Counts[c], what + ": size of color " + c);
                        Assert.AreEqual(start, schedule.Starts[c], what + ": start of color " + c);
                        int longest = 0;
                        for (int k = 0; k < expected.ColorSize(c); k++)
                            longest = Math.Max(longest, (int)expected.Ranges[expected.ColorBodies[expected.ColorOffsets[c] + k]].range.y);
                        Assert.AreEqual(longest, schedule.ListMax[c], what + ": longest list of color " + c);
                        (uint x, uint y) = AvbdGraphColoring.GroupsFor(schedule.Counts[c], schedule.ListMax[c]);
                        Assert.AreEqual(x, schedule.GroupsX[c], what + ": groups x of color " + c);
                        Assert.AreEqual(y, schedule.GroupsY[c], what + ": groups y of color " + c);
                        Assert.AreEqual(1u, schedule.GroupsZ[c]);
                        start += schedule.Counts[c];
                    }
                }
            }
        }

        [Test]
        public void Gpu_Step_SolvesEveryBodyOfAColorBiggerThanOneThreadGroup()
        {
            RequireCompute();
            const int count = 300; // bodies without constraints share one color: five thread groups

            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            using (var buffers = new AvbdBodyBuffers(512))
            using (var solver = new AvbdSolver(buffers, settings))
            {
                for (int i = 0; i < count; i++)
                    buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(i * 2f, 10f, 0f)));

                solver.Step();

                var state = new BodyStateRecord[512];
                buffers.State.GetData(state);
                float drop = 10f - state[0].position.y;
                Assert.Greater(drop, 1e-4f, "gravity moved the first body");
                for (int i = 0; i < count; i++)
                    Assert.AreEqual(drop, 10f - state[i].position.y, 1e-6f, "body " + i + " moved like the first (the sweep reached it)");
            }
        }

        static void RequireCompute()
        {
            if (!SystemInfo.supportsComputeShaders)
                Assert.Ignore("Compute shaders are not supported on this device.");
        }
    }
}
