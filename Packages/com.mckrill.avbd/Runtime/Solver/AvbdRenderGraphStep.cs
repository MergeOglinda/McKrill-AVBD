using System.Collections.Generic;

namespace McKrill.Avbd
{
    /// <summary>
    /// The meeting point of <see cref="AvbdSolver"/> and the URP renderer feature (<c>AvbdRenderGraphFeature</c> in the Runtime.URP assembly): the feature says that it exists, the
    /// solver puts the steps that it wants the render graph to run on a list, and the feature takes them from it when a camera is rendered. Main thread only.
    /// </summary>
    internal static class AvbdRenderGraphStep
    {
        /// <summary>The number of renderer features that exist (made by <c>Create</c>, not yet disposed). While there is one, a step on the async compute queue is left to it.</summary>
        public static int FeatureCount;

        static readonly List<AvbdSolver> queued = new List<AvbdSolver>();

        public static void Queue(AvbdSolver solver)
        {
            if (!queued.Contains(solver))
                queued.Add(solver);
        }

        public static void Unqueue(AvbdSolver solver) => queued.Remove(solver);

        /// <summary>Moves the solvers whose step is queued into <paramref name="into"/> (which is cleared first), and takes their steps off the queue.</summary>
        public static void TakeAll(List<AvbdSolver> into)
        {
            into.Clear();
            for (int i = 0; i < queued.Count; i++)
                if (queued[i].TakeQueuedGraphStep())
                    into.Add(queued[i]);
            queued.Clear();
        }

        public static bool AnyQueued => queued.Count > 0;
    }
}
