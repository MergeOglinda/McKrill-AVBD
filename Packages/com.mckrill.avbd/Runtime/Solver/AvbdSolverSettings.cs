using System;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    public struct AvbdSolverSettings
    {
        public float dt;

        public float3 gravity;

        public int iterations;

        public float alpha;

        public float betaLin;

        public float betaAng;

        public float gamma;

        public float penaltyMin;

        public float penaltyMax;

        public float sphereContactAngularDamping;

        public float sphereContactLinearDamping;

        public bool enableSleeping;

        public int sleepMinSteps;

        public float sleepDistance;

        public float sleepForce;

        public int sleepCheckInterval;

        public int sleepWakeRounds;

        public int islandIterations;

        public static AvbdSolverSettings Default => new AvbdSolverSettings
        {
            dt = 1f / 60f,
            gravity = new float3(0f, -10f, 0f),
            iterations = 10,
            alpha = 0.925f,
            betaLin = 1e4f,
            betaAng = 100f,
            gamma = 0.999f,
            penaltyMin = 1f,
            penaltyMax = 1e10f,
            sphereContactAngularDamping = 0f,
            sphereContactLinearDamping = 0f,
            enableSleeping = false,
            sleepMinSteps = 30,
            sleepDistance = 0.01f,
            sleepForce = 0.05f,
            sleepCheckInterval = 2,
            sleepWakeRounds = 2,
            islandIterations = 3,
        };

        public void Validate()
        {
            if (!(dt > 0f) || !math.isfinite(dt))
                throw new ArgumentException("dt must be finite and positive.", nameof(dt));
            if (!math.all(math.isfinite(gravity)))
                throw new ArgumentException("gravity must be finite.", nameof(gravity));
            if (iterations < 0)
                throw new ArgumentException("iterations must not be negative.", nameof(iterations));
            if (!(alpha >= 0f && alpha <= 1f))
                throw new ArgumentException("alpha must be between 0 and 1.", nameof(alpha));
            if (!(betaLin >= 0f) || !math.isfinite(betaLin))
                throw new ArgumentException("betaLin must be finite and not negative.", nameof(betaLin));
            if (!(betaAng >= 0f) || !math.isfinite(betaAng))
                throw new ArgumentException("betaAng must be finite and not negative.", nameof(betaAng));
            if (!(gamma >= 0f && gamma <= 1f))
                throw new ArgumentException("gamma must be between 0 and 1.", nameof(gamma));
            if (!(penaltyMin > 0f) || !math.isfinite(penaltyMin))
                throw new ArgumentException("penaltyMin must be finite and positive.", nameof(penaltyMin));
            if (!(penaltyMax >= penaltyMin) || !math.isfinite(penaltyMax))
                throw new ArgumentException("penaltyMax must be finite and at least penaltyMin.", nameof(penaltyMax));
            if (!(sphereContactAngularDamping >= 0f) || !math.isfinite(sphereContactAngularDamping))
                throw new ArgumentException("sphereContactAngularDamping must be finite and not negative.", nameof(sphereContactAngularDamping));
            if (!(sphereContactLinearDamping >= 0f) || !math.isfinite(sphereContactLinearDamping))
                throw new ArgumentException("sphereContactLinearDamping must be finite and not negative.", nameof(sphereContactLinearDamping));
            if (islandIterations < 0)
                throw new ArgumentException("islandIterations must not be negative.", nameof(islandIterations));
            if (enableSleeping)
            {
                if (sleepMinSteps < 1)
                    throw new ArgumentException("sleepMinSteps must be at least 1.", nameof(sleepMinSteps));
                if (!(sleepDistance >= 0f) || !math.isfinite(sleepDistance))
                    throw new ArgumentException("sleepDistance must be finite and not negative.", nameof(sleepDistance));
                if (!(sleepForce >= 0f) || !math.isfinite(sleepForce))
                    throw new ArgumentException("sleepForce must be finite and not negative.", nameof(sleepForce));
                if (sleepCheckInterval < 1)
                    throw new ArgumentException("sleepCheckInterval must be at least 1.", nameof(sleepCheckInterval));
                if (sleepWakeRounds < 0)
                    throw new ArgumentException("sleepWakeRounds must not be negative.", nameof(sleepWakeRounds));
            }
        }
    }
}
