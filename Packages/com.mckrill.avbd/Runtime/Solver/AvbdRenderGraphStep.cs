using System.Collections.Generic;

namespace McKrill.Avbd
{
    internal static class AvbdRenderGraphStep
    {
        public static int FeatureCount;

        static readonly List<AvbdSolver> queued = new List<AvbdSolver>();

        public static void Queue(AvbdSolver solver)
        {
            if (!queued.Contains(solver))
                queued.Add(solver);
        }

        public static void Unqueue(AvbdSolver solver) => queued.Remove(solver);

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
