using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public sealed class AvbdJoint : AvbdForce
    {
        public float3 rA;
        public float3 rB;
        public float3 C0Lin;
        public float3 C0Ang;
        public float3 penaltyLin;
        public float3 penaltyAng;
        public float3 lambdaLin;
        public float3 lambdaAng;

        public float stiffnessLin;

        public float stiffnessAng;

        public float fracture;

        public float fractureLin = float.PositiveInfinity;

        public float yieldLin = float.PositiveInfinity;

        public float breakStretch = float.PositiveInfinity;

        public float3 rAStart;

        public float yield = float.PositiveInfinity;

        public float breakBend = float.PositiveInfinity;

        public quaternion rest = quaternion.identity;

        public quaternion restStart = quaternion.identity;

        public float torqueArm;
        public bool broken;

        public AvbdJoint(
            ReferenceSolver solver, AvbdBody bodyA, AvbdBody bodyB, float3 rA, float3 rB,
            float stiffnessLin = float.PositiveInfinity, float stiffnessAng = 0f, float fracture = float.PositiveInfinity,
            float yield = float.PositiveInfinity, float breakBend = float.PositiveInfinity,
            float fractureLin = float.PositiveInfinity, float yieldLin = float.PositiveInfinity, float breakStretch = float.PositiveInfinity)
            : base(solver, bodyA, bodyB)
        {
            this.yield = yield;
            this.breakBend = breakBend;
            this.fractureLin = fractureLin;
            this.yieldLin = yieldLin;
            this.breakStretch = breakStretch;
            this.rA = rA;
            rAStart = rA;
            this.rB = rB;
            this.stiffnessLin = stiffnessLin;
            this.stiffnessAng = stiffnessAng;
            this.fracture = fracture;
            broken = false;

            penaltyLin = penaltyAng = float3.zero;
            lambdaLin = lambdaAng = float3.zero;
            torqueArm = math.lengthsq((bodyA != null ? bodyA.Size : float3.zero) + bodyB.Size);
        }

        float3 AnchorA() => BodyA != null ? AvbdQuat.Transform(BodyA.PositionLin, BodyA.PositionAng, rA) : rA;
        float3 AnchorB() => AvbdQuat.Transform(BodyB.PositionLin, BodyB.PositionAng, rB);
        quaternion RotationA() => BodyA != null ? BodyA.PositionAng : quaternion.identity;

        float3 AngularError() => Solver.QuatDifference(AvbdQuat.Mul(RotationA(), rest), BodyB.PositionAng);

        static float3x3 GeometricStiffnessBallSocket(int k, float3 v)
        {
            float d = -v[k];
            float3 c0 = new float3(d, 0f, 0f);
            float3 c1 = new float3(0f, d, 0f);
            float3 c2 = new float3(0f, 0f, d);
            if (k == 0) c0 += v;
            else if (k == 1) c1 += v;
            else c2 += v;
            return new float3x3(c0, c1, c2);
        }

        public override bool Initialize()
        {
            AvbdSolverParams p = Solver.Params;

            C0Lin = AnchorA() - AnchorB();
            C0Ang = AngularError() * torqueArm;

            lambdaLin = lambdaLin * p.alpha * p.gamma;
            lambdaAng = lambdaAng * p.alpha * p.gamma;
            penaltyLin = AvbdMat3.Clamp(penaltyLin * p.gamma, AvbdSolverParams.PenaltyMin, AvbdSolverParams.PenaltyMax);
            penaltyAng = AvbdMat3.Clamp(penaltyAng * p.gamma, AvbdSolverParams.PenaltyMin, AvbdSolverParams.PenaltyMax);

            penaltyLin = math.min(penaltyLin, new float3(stiffnessLin));
            penaltyAng = math.min(penaltyAng, new float3(stiffnessAng));

            return !broken;
        }

        public override void UpdatePrimal(AvbdBody body, float alpha, ref AvbdPrimalSystem system)
        {
            bool isA = body == BodyA;

            if (math.lengthsq(penaltyLin) > 0f)
            {
                float3x3 K = AvbdMat3.Diagonal(penaltyLin);
                float3 C = AnchorA() - AnchorB();

                if (float.IsInfinity(stiffnessLin))
                    C -= C0Lin * alpha;

                float3 F = penaltyLin * C + lambdaLin;

                float3x3 jLin = isA ? float3x3.identity : -float3x3.identity;
                float3x3 jAng = isA
                    ? AvbdQuat.Skew(-AvbdQuat.Rotate(BodyA.PositionAng, rA))
                    : AvbdQuat.Skew(AvbdQuat.Rotate(BodyB.PositionAng, rB));

                float3x3 jLinT = math.transpose(jLin);
                float3x3 jAngT = math.transpose(jAng);
                float3x3 jAngTk = math.mul(jAngT, K);

                system.lhsLin += math.mul(math.mul(jLinT, K), jLin);
                system.lhsAng += math.mul(jAngTk, jAng);
                system.lhsCross += math.mul(jAngTk, jLin);

                float3 r = isA ? AvbdQuat.Rotate(BodyA.PositionAng, rA) : -AvbdQuat.Rotate(BodyB.PositionAng, rB);
                float3x3 H =
                    GeometricStiffnessBallSocket(0, r) * F.x +
                    GeometricStiffnessBallSocket(1, r) * F.y +
                    GeometricStiffnessBallSocket(2, r) * F.z;
                system.lhsAng += AvbdMat3.Diagonalize(H);

                system.rhsLin += math.mul(jLinT, F);
                system.rhsAng += math.mul(jAngT, F);
            }

            if (math.lengthsq(penaltyAng) > 0f)
            {
                float3x3 K = AvbdMat3.Diagonal(penaltyAng);
                float3 C = AngularError() * torqueArm;

                if (float.IsInfinity(stiffnessAng))
                    C -= C0Ang * alpha;

                float3 F = penaltyAng * C + lambdaAng;

                float3x3 jAng = (isA ? float3x3.identity : -float3x3.identity) * torqueArm;
                float3x3 jAngT = math.transpose(jAng);

                system.lhsAng += math.mul(math.mul(jAngT, K), jAng);
                system.rhsAng += math.mul(jAngT, F);
            }
        }

        public override void UpdateDual(float alpha)
        {
            AvbdSolverParams p = Solver.Params;
            bool yielded = false;
            bool yieldedLin = false;

            if (math.lengthsq(penaltyLin) > 0f)
            {
                float3 C = AnchorA() - AnchorB();

                if (float.IsInfinity(stiffnessLin))
                {
                    C -= C0Lin * alpha;

                    lambdaLin = penaltyLin * C + lambdaLin;
                }

                if (!float.IsPositiveInfinity(yieldLin))
                {
                    float force = math.length(lambdaLin);
                    bool fractures = !float.IsPositiveInfinity(fractureLin) && force > fractureLin;
                    if (force > yieldLin && !fractures)
                    {
                        lambdaLin *= yieldLin / force;
                        yieldedLin = true;
                    }
                }

                if (!yieldedLin)
                    penaltyLin = math.min(penaltyLin + math.abs(C) * p.betaLin,
                        new float3(math.min(stiffnessLin, AvbdSolverParams.PenaltyMax)));
            }

            if (math.lengthsq(penaltyAng) > 0f)
            {
                float3 C = AngularError() * torqueArm;

                if (float.IsInfinity(stiffnessAng))
                {
                    C -= C0Ang * alpha;
                    lambdaAng = penaltyAng * C + lambdaAng;
                }

                if (!float.IsPositiveInfinity(yield))
                {
                    float force = math.length(lambdaAng);
                    bool fractures = !float.IsPositiveInfinity(fracture) && force > fracture;
                    if (force > yield && !fractures)
                    {
                        lambdaAng *= yield / force;
                        yielded = true;
                    }
                }

                if (!yielded)
                    penaltyAng = math.min(penaltyAng + math.abs(C) * p.betaAng,
                        new float3(math.min(stiffnessAng, AvbdSolverParams.PenaltyMax)));
            }

            bool bentOff = false;
            if (yielded)
            {
                rest = AvbdQuat.RestOf(RotationA(), BodyB.PositionAng);
                if (!float.IsPositiveInfinity(breakBend))
                    bentOff = AvbdQuat.BendAngle(restStart, rest) > breakBend;
                C0Ang = float3.zero;
            }

            bool stretchedOff = false;
            if (yieldedLin)
            {
                float3 anchorB = AnchorB();
                rA = BodyA != null ? AvbdQuat.Rotate(math.conjugate(BodyA.PositionAng), anchorB - BodyA.PositionLin) : anchorB;
                if (!float.IsPositiveInfinity(breakStretch))
                    stretchedOff = math.length(rA - rAStart) > breakStretch;
                C0Lin = float3.zero;
            }

            if (bentOff || stretchedOff || math.lengthsq(lambdaAng) > fracture * fracture || math.lengthsq(lambdaLin) > fractureLin * fractureLin)
            {
                penaltyLin = float3.zero;
                penaltyAng = float3.zero;
                lambdaLin = float3.zero;
                lambdaAng = float3.zero;
                broken = true;
            }
        }
    }
}
