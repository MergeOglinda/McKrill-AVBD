using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public static class AvbdScenes
    {
        public static void Ground(ReferenceSolver s)
        {
            s.Clear();
            s.AddBody(new float3(100f, 100f, 1f), 0f, 0.5f, new float3(0f, 0f, 0f), new float3(0f, 0f, 0f));
            s.AddBody(new float3(1f, 1f, 1f), 1f, 0.5f, new float3(0f, 0f, 4f));
        }

        public static void Stack(ReferenceSolver s)
        {
            s.Clear();
            s.AddBody(new float3(100f, 100f, 1f), 0f, 0.5f, new float3(0f, 0f, 0f));
            for (int i = 0; i < 10; i++)
                s.AddBody(new float3(1f, 1f, 1f), 1f, 0.5f, new float3(0f, 0f, i * 1.5f + 1f));
        }

        public static void Pyramid(ReferenceSolver s, int size = 16)
        {
            s.Clear();
            s.AddBody(new float3(100f, 100f, 1f), 0f, 0.5f, new float3(0f, 0f, -0.5f));

            for (int y = 0; y < size; y++)
                for (int x = 0; x < size - y; x++)
                    s.AddBody(new float3(1f, 0.5f, 0.5f), 1f, 0.5f,
                        new float3(x * 1.01f + y * 0.5f - size / 2f, 0f, y * 0.85f + 0.5f));
        }

        public static void Rope(ReferenceSolver s)
        {
            s.Clear();
            s.AddBody(new float3(100f, 100f, 1f), 0f, 0.5f, new float3(0f, 0f, -20f));

            AvbdBody prev = null;
            for (int i = 0; i < 20; i++)
            {
                AvbdBody curr = s.AddBody(new float3(1f, 0.5f, 0.5f), i == 0 ? 0f : 1f, 0.5f, new float3((float)i, 0f, 10f));
                if (prev != null)
                    s.AddJoint(prev, curr, new float3(0.5f, 0f, 0f), new float3(-0.5f, 0f, 0f));
                prev = curr;
            }
        }

        public static void Spring(ReferenceSolver s)
        {
            s.Clear();
            s.AddBody(new float3(100f, 100f, 1f), 0f, 0.5f, new float3(0f, 0f, 0f));

            AvbdBody anchor = s.AddBody(new float3(1f, 1f, 1f), 0f, 0.5f, new float3(0f, 0f, 14f));
            AvbdBody block = s.AddBody(new float3(2f, 2f, 2f), 1f, 0.5f, new float3(0f, 0f, 8f));
            s.AddSpring(anchor, block, float3.zero, float3.zero, 100f, 4f);
        }
    }
}
