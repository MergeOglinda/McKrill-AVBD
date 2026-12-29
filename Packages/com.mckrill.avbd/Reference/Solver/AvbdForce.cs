using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public struct AvbdPrimalSystem
    {
        public float3x3 lhsLin;
        public float3x3 lhsAng;
        public float3x3 lhsCross;
        public float3 rhsLin;
        public float3 rhsAng;
    }

    public abstract class AvbdForce
    {
        public ReferenceSolver Solver { get; }
        public AvbdBody BodyA { get; }
        public AvbdBody BodyB { get; }

        protected AvbdForce(ReferenceSolver solver, AvbdBody bodyA, AvbdBody bodyB)
        {
            Solver = solver;
            BodyA = bodyA;
            BodyB = bodyB;
        }

        public virtual bool AffectsDynamics => true;

        public abstract bool Initialize();

        public abstract void UpdatePrimal(AvbdBody body, float alpha, ref AvbdPrimalSystem system);

        public abstract void UpdateDual(float alpha);
    }
}
