using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    /// <summary>
    /// CPU oracle for stage U: the same arithmetic as Shaders/Compute/AvbdVelocity.compute, on <see cref="CpuBodyArrays"/>.
    /// Tests check it against <see cref="ReferenceSolver"/> and check the GPU kernel against it.
    /// </summary>
    internal static class CpuVelocity
    {
        public static void Run(CpuBodyArrays bodies, in AvbdSolverSettings settings, int count, bool[] touching = null)
        {
            float dt = settings.dt;
            // The contact damping of spheres (settings.sphereContactLinearDamping and sphereContactAngularDamping): a sphere that touches another body
            // (touching[slot], from CpuContacts.Touching) loses velocity and spin at those rates. Without the mask there is no contact data, and nothing is damped.
            float velocityKeep = touching != null && settings.sphereContactLinearDamping > 0f ? math.exp(-settings.sphereContactLinearDamping * dt) : 1f;
            float spinKeep = touching != null && settings.sphereContactAngularDamping > 0f ? math.exp(-settings.sphereContactAngularDamping * dt) : 1f;

            for (int slot = 0; slot < count; slot++)
            {
                uint flags = bodies.Flags[slot];
                if ((flags & (uint)BodyFlags.Free) != 0u)
                    continue;

                BodyMotionRecord v = bodies.Motion[slot];
                v.prevLinearVel = v.linearVel;

                if ((flags & (uint)BodyFlags.Kinematic) == 0u && bodies.Mass[slot].momentMass.w > 0f)
                {
                    BodyStateRecord s = bodies.State[slot];
                    v.linearVel = new float4((s.position.xyz - s.startPosition.xyz) / dt, 0f);
                    v.angularVel = new float4(AvbdQuat.DifferenceRaw(new quaternion(s.rotation), new quaternion(s.startRotation)) / dt, 0f);
                    if ((velocityKeep != 1f || spinKeep != 1f) && touching[slot] && BodyFlagLayout.KindOf(flags) == ShapeKind.Sphere)
                    {
                        v.linearVel = new float4(v.linearVel.xyz * velocityKeep, 0f);
                        v.angularVel = new float4(v.angularVel.xyz * spinKeep, 0f);
                    }
                }

                bodies.Motion[slot] = v;
            }
        }
    }
}
