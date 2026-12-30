using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    /// <summary>
    /// CPU oracle for stage U: the same arithmetic as Shaders/Compute/AvbdVelocity.compute, on <see cref="CpuBodyArrays"/>.
    /// Tests check it against <see cref="ReferenceSolver"/> and check the GPU kernel against it.
    /// </summary>
    internal static class CpuVelocity
    {
        public static void Run(CpuBodyArrays bodies, in AvbdSolverSettings settings, int count, float4[] rolling = null)
        {
            float dt = settings.dt;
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
                    if (rolling != null && settings.sphereRollingResistance > 0f && rolling[slot].w > 0f && BodyFlagLayout.KindOf(flags) == ShapeKind.Sphere)
                        ApplyRollingResistance(bodies, slot, rolling[slot], settings, ref v);
                }

                bodies.Motion[slot] = v;
            }
        }

        // The rolling resistance of the velocity kernel (VelocityContact). `contact`: xyz = the contact normal, w = the normal force.
        static void ApplyRollingResistance(CpuBodyArrays bodies, int slot, float4 contact, in AvbdSolverSettings settings, ref BodyMotionRecord v)
        {
            float3 n = contact.xyz;
            float loss = 5f / 7f * settings.sphereRollingResistance * contact.w / bodies.Mass[slot].momentMass.w * settings.dt;
            float spinLoss = loss / (0.5f * bodies.Shape[slot].sizeFriction.x);
            float3 along = v.linearVel.xyz - n * math.dot(v.linearVel.xyz, n);
            float speed = math.length(along);
            float spin = math.length(v.angularVel.xyz);

            if (speed <= loss && spin <= spinLoss)
            {
                BodyStateRecord s = bodies.State[slot];
                float3 move = s.position.xyz - s.startPosition.xyz;
                s.position.xyz -= move - n * math.dot(move, n);
                s.rotation = s.startRotation;
                bodies.State[slot] = s;
            }
            v.linearVel = new float4(v.linearVel.xyz - (speed > loss ? along * (loss / speed) : along), 0f);
            v.angularVel = new float4(v.angularVel.xyz * (spin > spinLoss ? 1f - spinLoss / spin : 0f), 0f);
        }
    }
}
