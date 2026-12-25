using System.Collections;
using System.Diagnostics;
using NUnit.Framework;
using Unity.PerformanceTesting;
using UnityEngine;
using UnityEngine.TestTools;

namespace McKrill.Avbd.Tests.Performance
{
    /// <summary>
    /// <see cref="BrickRingPerformanceTests"/> with rendering: the same scene and phases, with the shadows on and off, and a picture after every step
    /// (see <see cref="PerformanceRenderer"/> and <see cref="RenderedFrames"/> for what is drawn and timed). The camera sees the whole ring from outside,
    /// on the side the ball comes from, so all 110k bricks are drawn. The category is <c>PerformanceRendering</c>, so a run of the category
    /// <c>Performance</c> does not include these tests.
    /// </summary>
    [TestFixture]
    [Category("PerformanceRendering")]
    public sealed class BrickRingRenderedPerformanceTests
    {
        static readonly ShadowMode[] ShadowModes = { ShadowMode.ShadowsOn, ShadowMode.ShadowsOff };

        [UnityTest, Performance, Timeout(3_600_000)]
        public IEnumerator Scenario5_BrickRing110k([ValueSource(nameof(ShadowModes))] ShadowMode shadows)
        {
            PerformanceHarness.RequireCompute();
            TestContext.Out.WriteLine("Brick ring, rendered: " + BrickRingScene.CountBricks() + " bricks, " + BrickRingPerformanceTests.Iterations + " iterations");

            var build = Stopwatch.StartNew();
            using (var scene = new BrickRingScene(BrickRingPerformanceTests.Iterations))
            {
                AvbdSolver solver = scene.Solver;
                AvbdBodyBuffers bodies = scene.Bodies;
                PerformanceHarness.WaitForGpu(bodies);
                build.Stop();
                Measure.Custom(new SampleGroup("Build scene", SampleUnit.Millisecond), build.Elapsed.TotalMilliseconds);

                float outside = BrickRingScene.Radius + 0.52f * BrickRingScene.Rows;
                var view = RenderView.LookingAt(new Vector3(-0.9f * outside, 24f, 1.35f * outside), new Vector3(0f, 8f, outside - 30f), 300f);
                using (var renderer = new PerformanceRenderer(bodies, view, shadows))
                {
                    IEnumerator frames = RenderedFrames.Prepare(renderer, "brick-ring_" + shadows);
                    while (frames.MoveNext())
                        yield return frames.Current;

                    frames = RenderedFrames.Run(solver, bodies, renderer, "first", 1);
                    while (frames.MoveNext())
                        yield return frames.Current;
                    frames = RenderedFrames.Run(solver, bodies, renderer, "lead-in", BrickRingPerformanceTests.LeadSteps - 1);
                    while (frames.MoveNext())
                        yield return frames.Current;
                    frames = RenderedFrames.Run(solver, bodies, renderer, "window", BrickRingPerformanceTests.WindowSteps);
                    while (frames.MoveNext())
                        yield return frames.Current;
                }

                PerformanceHarness.Report("Bodies", bodies.AliveCount);
                ContactSnapshot contacts = scene.Constraints.ReadContacts();
                PerformanceHarness.Report("Manifold slots in use", contacts.UsedSlots);
                PerformanceHarness.Report("Manifold overflow", contacts.Overflow);
                TestContext.Out.WriteLine("Manifold slots in use " + contacts.UsedSlots + " of " + scene.ManifoldSlots + ", overflow " + contacts.Overflow);

                Assert.AreEqual(BrickRingScene.CountBricks() + 2, bodies.AliveCount, "every brick, the ground and the ball must be spawned");
                Assert.AreEqual(0, bodies.OverflowCount, "the body buffers must hold every body");
            }
        }
    }
}
