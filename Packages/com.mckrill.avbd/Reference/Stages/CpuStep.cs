namespace McKrill.Avbd.Reference
{
    internal static class CpuStep
    {
        public static int Run(CpuBodyArrays bodies, ConstraintRecord[] constraints, int jointCount, CpuContacts contacts,
            int bodyCount, in AvbdSolverSettings settings, PlasticRecord[] plastic = null)
        {
            CpuPredict.Run(bodies, settings, bodyCount);
            contacts.Narrowphase(bodies, constraints, settings, bodyCount);
            ConstraintTopology topology = contacts.BuildTopology(bodies, constraints, jointCount, bodyCount);
            CpuConstraintInit.Run(bodies, constraints, jointCount, settings, plastic);

            int failures = 0;
            for (int it = 0; it < settings.iterations; it++)
            {
                failures += CpuPrimal.Sweep(bodies, constraints, topology, settings, plastic);
                CpuDual.Run(bodies, constraints, jointCount, settings, plastic);
                contacts.Dual(bodies, constraints, settings, bodyCount);
            }

            CpuVelocity.Run(bodies, settings, bodyCount, contacts.Touching(bodyCount));
            return failures;
        }

        public static int Run(CpuBodyArrays bodies, ConstraintRecord[] constraints, int constraintCount, ConstraintTopology topology,
            int bodyCount, in AvbdSolverSettings settings, PlasticRecord[] plastic = null)
        {
            CpuPredict.Run(bodies, settings, bodyCount);
            CpuConstraintInit.Run(bodies, constraints, constraintCount, settings, plastic);

            int failures = 0;
            for (int it = 0; it < settings.iterations; it++)
            {
                failures += CpuPrimal.Sweep(bodies, constraints, topology, settings, plastic);
                CpuDual.Run(bodies, constraints, constraintCount, settings, plastic);
            }

            CpuVelocity.Run(bodies, settings, bodyCount);
            return failures;
        }
    }
}
