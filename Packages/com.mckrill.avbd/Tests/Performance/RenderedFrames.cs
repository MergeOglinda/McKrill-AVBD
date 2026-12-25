using System.Collections;
using System.Diagnostics;
using Unity.PerformanceTesting;

namespace McKrill.Avbd.Tests.Performance
{
    /// <summary>
    /// The measured frames of the rendered performance tests. Each frame is one solver step and then one picture, each timed to the end of its GPU work,
    /// with three samples:
    /// <list type="bullet">
    /// <item><description><c>Step, phase</c>: the step, as in the tests without rendering.</description></item>
    /// <item><description><c>Render, phase</c>: the draw calls, the camera (with the shadow pass) and the wait for the picture.</description></item>
    /// <item><description><c>Frame, phase</c>: both, one after the other.</description></item>
    /// </list>
    /// The step and the rendering do not overlap here, as they can in a running game (a GPU may start on the next frame's work early, and
    /// <see cref="AvbdSolver.OverlapTailWithRendering"/> and <see cref="AvbdSolver.OverlapStepWithRendering"/> are off), so a sample of <c>Frame</c> is the
    /// cost of the two together, not the frame time of a demo. Each wait for the GPU adds the latency of one readback to its sample. One frame of the
    /// player loop passes between two samples, so the GPU is idle for a moment there.
    /// </summary>
    internal static class RenderedFrames
    {
        public static SampleGroup RenderGroup(string phase) => new SampleGroup("Render, " + phase, SampleUnit.Millisecond);

        public static SampleGroup FrameGroup(string phase) => new SampleGroup("Frame, " + phase, SampleUnit.Millisecond);

        /// <summary>
        /// Renders a few frames without stepping, so that the shaders are compiled and the pipeline's textures exist, and checks the picture.
        /// Run it to its end before the first <see cref="Run"/>.
        /// </summary>
        public static IEnumerator Prepare(PerformanceRenderer renderer, string name)
        {
            for (int i = 0; i < 3; i++)
            {
                renderer.Render();
                renderer.WaitForGpu();
                yield return null;
            }
            renderer.CheckPicture(name);
            yield return null;
        }

        /// <summary>Runs <paramref name="steps"/> frames and reports their samples under <paramref name="phase"/>.</summary>
        public static IEnumerator Run(AvbdSolver solver, AvbdBodyBuffers bodies, PerformanceRenderer renderer, string phase, int steps)
        {
            SampleGroup step = PerformanceHarness.StepGroup(phase);
            SampleGroup render = RenderGroup(phase);
            SampleGroup frame = FrameGroup(phase);
            var watch = new Stopwatch();
            for (int i = 0; i < steps; i++)
            {
                renderer.WaitForGpu(); // nothing of the frame before is left to do
                watch.Restart();
                solver.Step();
                PerformanceHarness.WaitForGpu(bodies);
                double stepMs = watch.Elapsed.TotalMilliseconds;
                renderer.Render();
                renderer.WaitForGpu();
                double frameMs = watch.Elapsed.TotalMilliseconds;

                Measure.Custom(step, stepMs);
                Measure.Custom(render, frameMs - stepMs);
                Measure.Custom(frame, frameMs);
                yield return null; // the queued draws last until the end of the frame
            }
        }
    }
}
