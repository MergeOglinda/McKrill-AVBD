using System.Collections;
using System.Diagnostics;
using NUnit.Framework;
using Unity.PerformanceTesting;
using UnityEngine;
using UnityEngine.TestTools;

namespace McKrill.Avbd.Tests.Performance
{
    /// <summary>
    /// <see cref="FractureWallPerformanceTests"/> with rendering: the same scene, scenarios and phases, each with the shadows on and off, and a picture after
    /// every step (see <see cref="PerformanceRenderer"/> and <see cref="RenderedFrames"/> for what is drawn and timed). The camera stands in front of the first wall and sees all of it.
    /// The category is <c>PerformanceRendering</c>, so a run of the category <c>Performance</c> does not include these tests.
    /// </summary>
    [TestFixture]
    [Category("PerformanceRendering")]
    public sealed class FractureWallRenderedPerformanceTests
    {
        static readonly ShadowMode[] ShadowModes = { ShadowMode.ShadowsOn, ShadowMode.ShadowsOff };

        [UnityTest, Performance, Timeout(1_800_000)]
        public IEnumerator Scenario1_Shots2m_PlasticYieldOff([ValueSource(nameof(ShadowModes))] ShadowMode shadows)
        {
            return Run(new FractureWallConfig().WithShotSize(2f).WithPlasticJoints(false), shadows);
        }

        [UnityTest, Performance, Timeout(1_800_000)]
        public IEnumerator Scenario2_Shots2m_PlasticYieldOn([ValueSource(nameof(ShadowModes))] ShadowMode shadows)
        {
            return Run(new FractureWallConfig().WithShotSize(2f).WithPlasticJoints(true), shadows);
        }

        [UnityTest, Performance, Timeout(1_800_000)]
        public IEnumerator Scenario3_Shots1m_PlasticYieldOff([ValueSource(nameof(ShadowModes))] ShadowMode shadows)
        {
            return Run(new FractureWallConfig().WithShotSize(1f).WithPlasticJoints(false), shadows);
        }

        [UnityTest, Performance, Timeout(1_800_000)]
        public IEnumerator Scenario4_Shots1m_PlasticYieldOn([ValueSource(nameof(ShadowModes))] ShadowMode shadows)
        {
            return Run(new FractureWallConfig().WithShotSize(1f).WithPlasticJoints(true), shadows);
        }

        static IEnumerator Run(FractureWallConfig config, ShadowMode shadows)
        {
            PerformanceHarness.RequireCompute();
            TestContext.Out.WriteLine("Fracture wall, rendered: " + config);

            var build = Stopwatch.StartNew();
            using (var scene = new FractureWallScene(config))
            {
                AvbdSolver solver = scene.Solver;
                AvbdBodyBuffers bodies = scene.Bodies;
                PerformanceHarness.WaitForGpu(bodies); // the buffers are created and filled before the clock stops
                build.Stop();
                Measure.Custom(new SampleGroup("Build scene", SampleUnit.Millisecond), build.Elapsed.TotalMilliseconds);

                using (var renderer = new PerformanceRenderer(bodies, RenderView.Pitched(new Vector3(0f, 16.8f, -72.2f), 5f, 150f), shadows))
                {
                    IEnumerator frames = RenderedFrames.Prepare(renderer, "fracture-wall_" + shadows);
                    while (frames.MoveNext())
                        yield return frames.Current;

                    frames = RenderedFrames.Run(solver, bodies, renderer, "first", 1);
                    while (frames.MoveNext())
                        yield return frames.Current;
                    frames = RenderedFrames.Run(solver, bodies, renderer, "wall at rest", FractureWallPerformanceTests.RestSteps);
                    while (frames.MoveNext())
                        yield return frames.Current;

                    int fired = scene.ShootVolley();
                    Assert.AreEqual(config.volleySize, fired, "every shot of the volley must be spawned");
                    renderer.ReadBodies(); // the shots are drawn too
                    frames = RenderedFrames.Run(solver, bodies, renderer, "after shots", FractureWallPerformanceTests.ImpactSteps);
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
