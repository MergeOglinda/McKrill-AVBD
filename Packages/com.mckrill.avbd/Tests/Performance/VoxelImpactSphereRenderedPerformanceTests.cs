using System.Collections;
using System.Diagnostics;
using NUnit.Framework;
using Unity.PerformanceTesting;
using UnityEngine;
using UnityEngine.TestTools;

namespace McKrill.Avbd.Tests.Performance
{
    /// <summary>
    /// <see cref="VoxelImpactSpherePerformanceTests"/> with rendering: the same scene and phases, with the shadows on and off, and a picture after every step (see
    /// <see cref="PerformanceRenderer"/> and <see cref="RenderedFrames"/> for what is drawn and timed). The voxels are drawn as spheres.
    /// The camera is that of the Voxel Impact Demo. The category is <c>PerformanceRendering</c>, so a run of the category <c>Performance</c> does not
    /// include these tests.
    /// </summary>
    [TestFixture]
    [Category("PerformanceRendering")]
    public sealed class VoxelImpactSphereRenderedPerformanceTests
    {
        static readonly ShadowMode[] ShadowModes = { ShadowMode.ShadowsOn, ShadowMode.ShadowsOff };

        [UnityTest, Performance, Timeout(3_600_000)]
        public IEnumerator Scenario6_VoxelImpact35k([ValueSource(nameof(ShadowModes))] ShadowMode shadows)
        {
            PerformanceHarness.RequireCompute();
            var config = new VoxelImpactConfig { sphereVoxels = true };
            TestContext.Out.WriteLine("Voxel impact, rendered: " + config);

            var build = Stopwatch.StartNew();
            using (var scene = new VoxelImpactScene(config))
            {
                AvbdSolver solver = scene.Solver;
                AvbdBodyBuffers bodies = scene.Bodies;
                PerformanceHarness.WaitForGpu(bodies); // the buffers are created and filled before the clock stops
                build.Stop();
                Measure.Custom(new SampleGroup("Build scene", SampleUnit.Millisecond), build.Elapsed.TotalMilliseconds);

                Assert.AreEqual(scene.PlannedJointCount, scene.JointCount, "the joint buffers must hold every joint");

                var view = RenderView.LookingAt(new Vector3(-20f, config.meetingHeight + 6f, -32f), new Vector3(0f, config.meetingHeight - 1f, 0f), 80f);
                using (var renderer = new PerformanceRenderer(bodies, view, shadows))
                {
                    IEnumerator frames = RenderedFrames.Prepare(renderer, "voxel-impact-spheres_" + shadows);
                    while (frames.MoveNext())
                        yield return frames.Current;

                    frames = RenderedFrames.Run(solver, bodies, renderer, "first", 1);
                    while (frames.MoveNext())
                        yield return frames.Current;
                    frames = RenderedFrames.Run(solver, bodies, renderer, "approach", VoxelImpactSpherePerformanceTests.ApproachSteps);
                    while (frames.MoveNext())
                        yield return frames.Current;
                    frames = RenderedFrames.Run(solver, bodies, renderer, "impact", VoxelImpactSpherePerformanceTests.ImpactSteps);
                    while (frames.MoveNext())
                        yield return frames.Current;
                }

                PerformanceHarness.Report("Bodies", bodies.AliveCount);
                PerformanceHarness.Report("Joints", scene.JointCount);
                PerformanceHarness.Report("Joints broken", scene.Constraints.BrokenCount);
                ContactSnapshot contacts = scene.Constraints.ReadContacts();
                PerformanceHarness.Report("Manifold slots in use", contacts.UsedSlots);
                PerformanceHarness.Report("Manifold overflow", contacts.Overflow);

                Assert.AreEqual(0, scene.Constraints.OverflowCount, "the joint buffers must hold every joint");
                Assert.AreEqual(0, bodies.OverflowCount, "the body buffers must hold every body");
            }
        }
    }
}
