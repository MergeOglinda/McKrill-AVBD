using System;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    /// <summary>
    /// Global solver constants (design doc section 1: one small set of constants, not per-record fields).
    /// The defaults match the upstream avbd-demo3d solver, except for the gravity direction (see <see cref="Default"/>).
    /// </summary>
    public struct AvbdSolverSettings
    {
        /// <summary>Time step in seconds.</summary>
        public float dt;

        /// <summary>Gravity acceleration vector. Applied to bodies with mass above zero.</summary>
        public float3 gravity;

        /// <summary>Solver iterations per step. Each iteration is one primal and one dual pass.</summary>
        public int iterations;

        /// <summary>Stabilization parameter. 1 is no stabilization, 0 is full.</summary>
        public float alpha;

        /// <summary>Penalty ramping rate of linear constraints.</summary>
        public float betaLin;

        /// <summary>Penalty ramping rate of angular constraints.</summary>
        public float betaAng;

        /// <summary>Warm-starting decay of multipliers and penalties.</summary>
        public float gamma;

        /// <summary>Lowest penalty a constraint row can have.</summary>
        public float penaltyMin;

        /// <summary>Highest penalty a constraint row can have.</summary>
        public float penaltyMax;

        /// <summary>
        /// Rolling resistance of spheres: the rate in 1/s at which the angular velocity of a sphere body decays while the sphere touches another body (a manifold
        /// with at least one contact point in its constraint list). Joints and springs do not exempt a sphere, so the spheres of a jointed object that touch each other
        /// or the ground are damped too. At the end of each step the angular velocity is multiplied by exp(-rate dt). A rolling sphere then slips a little against the
        /// ground, friction takes the slip out of its linear velocity, and it comes to rest instead of rolling on. 0 is off (the default; with
        /// <see cref="sphereContactLinearDamping"/> 0 too, the velocity update is then exactly the plain stage U). Boxes, and spheres without a contact, are not damped.
        /// </summary>
        public float sphereContactAngularDamping;

        /// <summary>
        /// Linear velocity damping of spheres: the rate in 1/s at which the linear velocity of a sphere body decays while the sphere touches another body, under
        /// the same conditions as <see cref="sphereContactAngularDamping"/>. At the end of each step the linear velocity is multiplied by exp(-rate dt). The whole
        /// velocity is damped, in the world frame: a sphere that falls while it touches another body, or rides on a moving one, is slowed as well. It does not
        /// hold a sphere still on a slope (gravity moves it within each step), it only lowers the speed of the creep. 0 is off (the default). Boxes, and spheres
        /// without a contact, are not damped.
        /// </summary>
        public float sphereContactLinearDamping;

        /// <summary>
        /// Lets bodies fall asleep (off by default: every other stage then runs exactly as without sleeping). A body is quiet in a step if its position has not moved further than
        /// <see cref="sleepDistance"/> from where it was <c>n</c> steps ago, where <c>n</c> counts the steps since it last was further. A driven body (one that the group rotator
        /// moved in this step, or that has the flag set by <c>AvbdGroupMover.SetDriven</c>) moves by the driver, so for it the test is the unbalanced force instead: it is quiet if
        /// the force on it is below <see cref="sleepForce"/>. A body that has been quiet for <see cref="sleepMinSteps"/> steps in a row, and whose neighbors (its joints and its
        /// contacts) that are awake in other islands are all as quiet, goes to sleep: it leaves the solve and is a fixed body to the others. Every <c>2 * sleepMinSteps</c> steps every awake
        /// body takes its current position as the new reference position and starts counting again.
        /// <para>
        /// Only the position counts, not the rotation: a body that turns on the spot is quiet.
        /// Sleeping is per <b>contact island</b> (<see cref="AvbdIslands"/>: the bodies that a chain of intact joints and contacts holds together, found on the GPU every step; a body with
        /// neither is an island of its own; static and kinematic bodies join nothing). The bodies of an island fall asleep together, when every awake one of them is quiet, and wake together when
        /// any of them wakes. It wakes when an awake body touches it, when a joint neighbor that is not quiet pulls on it, by an edit, an explosion, a force field, or a joint added to it. Moving
        /// a body with the group mover or the group rotator does not wake it.
        /// </para>
        /// </summary>
        public bool enableSleeping;

        /// <summary>
        /// Steps a body has to be quiet in a row before it can sleep: the length of the window in which it must not move further than <see cref="sleepDistance"/>. Every twice this many
        /// steps the reference positions and the counts of the awake bodies start again, so a body can take up to about twice this long to fall asleep after it comes to rest.
        /// </summary>
        public int sleepMinSteps;

        /// <summary>
        /// How far the position of a body may move, in meters, in <see cref="sleepMinSteps"/> steps and still be quiet. The position is compared with a reference position that is set when the
        /// body is first seen, every time it has moved further or is not quiet, and every <c>2 * sleepMinSteps</c> steps while it is awake. Its rotation is not looked at.
        /// </summary>
        public float sleepDistance;

        /// <summary>
        /// Unbalanced force below which a driven body is quiet, as the speed (m/s) that the force would give the body in one step: the size of the primal stage's right-hand side
        /// (the inertia term plus the forces of the constraints) times dt over the mass, and the angular part times the bounding radius. Only a driven body is tested with it: a driver
        /// moves such a body, so the distance it moved says nothing about whether it is at rest, and the force on it does. Every other body only has the distance test.
        /// </summary>
        public float sleepForce;

        /// <summary>The sleep test (which bodies fall asleep) runs every this many steps, and in the last step before the quiet counts start again. The quiet counters are updated every step.</summary>
        public int sleepCheckInterval;

        /// <summary>Rounds of the wake pass per step: a sleeping body wakes when a joint neighbor that is not quiet is awake, so a round wakes one more voxel deep into an object.</summary>
        public int sleepWakeRounds;

        /// <summary>
        /// Iterations of the islands computation (<see cref="AvbdIslands.MaxIterations"/>), which runs every step when sleeping is on or an <see cref="AvbdConnectivity"/> uses it. 0, the
        /// default of a settings value made with <c>new</c>, leaves the number the <see cref="AvbdIslands"/> has (3 at first). If the iterations run out, the labels are published as far as
        /// they got: a part of an island may keep a label of its own, and sleep on its own (<see cref="AvbdIslands.ReadStatus"/> and <see cref="AvbdIslands.ReadContactStatus"/> tell).
        /// </summary>
        public int islandIterations;

        /// <summary>
        /// 60 Hz, 10 iterations, upstream's stabilization constants, and gravity (0, -10, 0) for Unity's y-up world.
        /// Upstream's demo scenes are z-up and need gravity (0, 0, -10).
        /// </summary>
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

        /// <summary>Throws ArgumentException if a value is out of range.</summary>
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
