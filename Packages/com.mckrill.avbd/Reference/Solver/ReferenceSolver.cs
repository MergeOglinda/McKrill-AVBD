using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public sealed class ReferenceSolver
    {
        readonly List<AvbdBody> bodies = new List<AvbdBody>();
        readonly List<AvbdForce> forces = new List<AvbdForce>();
        readonly List<List<AvbdBody>> colorGroups = new List<List<AvbdBody>>();

        public AvbdSolverParams Params { get; } = new AvbdSolverParams();

        public AvbdStepStats Stats { get; private set; }

        public IReadOnlyList<AvbdBody> Bodies => bodies;

        public IReadOnlyList<AvbdForce> Forces => forces;

        public IReadOnlyList<List<AvbdBody>> ColorGroups => colorGroups;

        public AvbdBody AddBody(float3 size, float density, float friction, float3 position, float3 velocity = default)
        {
            var body = new AvbdBody(size, density, friction, position, velocity) { Index = bodies.Count };
            bodies.Add(body);
            return body;
        }

        public AvbdJoint AddJoint(
            AvbdBody bodyA, AvbdBody bodyB, float3 rA, float3 rB,
            float stiffnessLin = float.PositiveInfinity, float stiffnessAng = 0f, float fracture = float.PositiveInfinity,
            float yield = float.PositiveInfinity, float breakBend = float.PositiveInfinity,
            float fractureLin = float.PositiveInfinity, float yieldLin = float.PositiveInfinity, float breakStretch = float.PositiveInfinity)
        {
            var joint = new AvbdJoint(this, bodyA, bodyB, rA, rB, stiffnessLin, stiffnessAng, fracture, yield, breakBend, fractureLin, yieldLin, breakStretch);
            AddForce(joint);
            return joint;
        }

        public AvbdSpring AddSpring(AvbdBody bodyA, AvbdBody bodyB, float3 rA, float3 rB, float stiffness, float rest = -1f)
        {
            var spring = new AvbdSpring(this, bodyA, bodyB, rA, rB, stiffness, rest);
            AddForce(spring);
            return spring;
        }

        public AvbdIgnoreCollision AddIgnoreCollision(AvbdBody bodyA, AvbdBody bodyB)
        {
            var ignore = new AvbdIgnoreCollision(this, bodyA, bodyB);
            AddForce(ignore);
            return ignore;
        }

        public void AddForce(AvbdForce force)
        {
            forces.Add(force);
            force.BodyA?.Forces.Add(force);
            force.BodyB?.Forces.Add(force);
        }

        public void RemoveForce(AvbdForce force)
        {
            if (forces.Remove(force))
                DetachFromBodies(force);
        }

        public void Clear()
        {
            forces.Clear();
            bodies.Clear();
            colorGroups.Clear();
            Stats = default;
        }

        static void DetachFromBodies(AvbdForce force)
        {
            force.BodyA?.Forces.Remove(force);
            force.BodyB?.Forces.Remove(force);
        }

        public float3 QuatDifference(quaternion a, quaternion b)
        {
            return Params.canonicalizeQuatDifference ? AvbdQuat.Difference(a, b) : AvbdQuat.DifferenceRaw(a, b);
        }

        public void Step()
        {
            AvbdSolverParams p = Params;
            float dt = p.dt;
            float3 gravity = p.gravity;
            var stats = new AvbdStepStats();

            for (int i = bodies.Count - 1; i >= 0; i--)
            {
                AvbdBody bodyA = bodies[i];
                for (int j = i - 1; j >= 0; j--)
                {
                    AvbdBody bodyB = bodies[j];
                    float3 dp = bodyA.PositionLin - bodyB.PositionLin;
                    float r = bodyA.Radius + bodyB.Radius;
                    if (math.dot(dp, dp) <= r * r && !bodyA.ConstrainedTo(bodyB))
                        AddForce(new AvbdManifold(this, bodyA, bodyB));
                }
            }

            for (int i = forces.Count - 1; i >= 0; i--)
            {
                AvbdForce force = forces[i];
                if (!force.Initialize())
                {
                    DetachFromBodies(force);
                    forces.RemoveAt(i);
                }
                else if (force is AvbdManifold manifold)
                {
                    stats.manifolds++;
                    stats.contacts += manifold.NumContacts;
                }
            }

            for (int i = bodies.Count - 1; i >= 0; i--)
            {
                AvbdBody body = bodies[i];

                body.InertialLin = body.PositionLin + body.VelocityLin * dt;
                if (body.IsDynamic)
                    body.InertialLin += gravity * (dt * dt);
                body.InertialAng = AvbdQuat.IntegrateAngular(body.PositionAng, body.VelocityAng * dt);

                float3 accel = (body.VelocityLin - body.PrevVelocityLin) / dt;
                float gravityLength = math.length(gravity);
                float accelWeight = gravityLength > 0f
                    ? math.clamp(math.dot(accel, gravity) / (gravityLength * gravityLength), 0f, 1f)
                    : 0f;
                if (!math.isfinite(accelWeight))
                    accelWeight = 0f;

                body.InitialLin = body.PositionLin;
                body.InitialAng = body.PositionAng;
                if (body.IsDynamic)
                {
                    body.PositionLin = body.PositionLin + body.VelocityLin * dt + gravity * (accelWeight * dt * dt);
                    body.PositionAng = AvbdQuat.IntegrateAngular(body.PositionAng, body.VelocityAng * dt);
                }
            }

            colorGroups.Clear();
            if (p.mode == GaussSeidelMode.Colored)
                stats.colors = GraphColoring.Color(bodies, colorGroups);

            for (int it = 0; it < p.iterations; it++)
            {
                if (p.mode == GaussSeidelMode.Colored)
                {
                    for (int c = 0; c < colorGroups.Count; c++)
                    {
                        List<AvbdBody> group = colorGroups[c];
                        for (int k = 0; k < group.Count; k++)
                            PrimalUpdate(group[k], ref stats);
                    }
                }
                else
                {
                    for (int i = bodies.Count - 1; i >= 0; i--)
                        PrimalUpdate(bodies[i], ref stats);
                }

                for (int i = forces.Count - 1; i >= 0; i--)
                    forces[i].UpdateDual(p.alpha);
            }

            for (int i = bodies.Count - 1; i >= 0; i--)
            {
                AvbdBody body = bodies[i];
                body.PrevVelocityLin = body.VelocityLin;
                if (body.IsDynamic)
                {
                    body.VelocityLin = (body.PositionLin - body.InitialLin) / dt;
                    body.VelocityAng = QuatDifference(body.PositionAng, body.InitialAng) / dt;
                }
            }

            Stats = stats;
        }

        void PrimalUpdate(AvbdBody body, ref AvbdStepStats stats)
        {
            if (!body.IsDynamic)
                return;

            AvbdSolverParams p = Params;
            float dtSq = p.dt * p.dt;

            var system = new AvbdPrimalSystem
            {
                lhsLin = AvbdMat3.Diagonal(body.Mass / dtSq, body.Mass / dtSq, body.Mass / dtSq),
                lhsAng = AvbdMat3.Diagonal(body.Moment.x / dtSq, body.Moment.y / dtSq, body.Moment.z / dtSq),
                lhsCross = float3x3.zero,
                rhsLin = (body.Mass / dtSq) * (body.PositionLin - body.InertialLin),
                rhsAng = new float3(body.Moment.x, body.Moment.y, body.Moment.z) / dtSq
                         * QuatDifference(body.PositionAng, body.InertialAng),
            };

            for (int i = body.Forces.Count - 1; i >= 0; i--)
                body.Forces[i].UpdatePrimal(body, p.alpha, ref system);

            var a = new Mat6
            {
                ll = system.lhsLin,
                aa = system.lhsAng,
                al = system.lhsCross,
                la = math.transpose(system.lhsCross),
            };

            if (a.TrySolveLDLT(new Vec6(-system.rhsLin, -system.rhsAng), out Vec6 dx))
            {
                body.PositionLin = body.PositionLin + dx.lin;
                body.PositionAng = AvbdQuat.IntegrateAngular(body.PositionAng, dx.ang);
            }
            else
            {
                stats.solveFailures++;
            }
        }
    }
}
