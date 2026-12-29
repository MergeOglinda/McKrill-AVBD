using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public enum GaussSeidelMode
    {
        Sequential = 0,

        Colored = 1,
    }

    public sealed class AvbdSolverParams
    {
        public const float PenaltyMin = 1f;
        public const float PenaltyMax = 10000000000f;
        public const float CollisionMargin = 0.01f;
        public const float StickThreshold = 0.00001f;

        public float dt = 1f / 60f;

        public float3 gravity = new float3(0f, 0f, -10f);

        public int iterations = 10;

        public float alpha = 0.99f;

        public float betaLin = 10000f;

        public float betaAng = 100f;

        public float gamma = 0.999f;

        public GaussSeidelMode mode = GaussSeidelMode.Sequential;

        public bool canonicalizeQuatDifference = false;
    }

    public struct AvbdStepStats
    {
        public int manifolds;

        public int contacts;

        public int colors;

        public int solveFailures;
    }
}
