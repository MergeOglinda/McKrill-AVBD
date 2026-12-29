using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public sealed class AvbdBody
    {
        public int Index { get; internal set; }

        public float3 PositionLin;
        public quaternion PositionAng = quaternion.identity;

        public float3 InitialLin;
        public quaternion InitialAng = quaternion.identity;

        public float3 InertialLin;
        public quaternion InertialAng = quaternion.identity;

        public float3 VelocityLin;
        public float3 VelocityAng;
        public float3 PrevVelocityLin;

        public float3 Size;
        public float Mass;
        public float3 Moment;
        public float Friction;

        public float Radius;

        public readonly List<AvbdForce> Forces = new List<AvbdForce>();

        public int Color = -1;

        public bool IsDynamic => Mass > 0f;

        public AvbdBody(float3 size, float density, float friction, float3 position, float3 velocity)
        {
            PositionLin = position;
            VelocityLin = velocity;
            PrevVelocityLin = velocity;
            Size = size;
            Friction = friction;

            Mass = size.x * size.y * size.z * density;
            Moment = new float3(
                (size.y * size.y + size.z * size.z) / 12f * Mass,
                (size.x * size.x + size.z * size.z) / 12f * Mass,
                (size.x * size.x + size.y * size.y) / 12f * Mass);
            Radius = math.length(size * 0.5f);
        }

        public bool ConstrainedTo(AvbdBody other)
        {
            for (int i = 0; i < Forces.Count; i++)
            {
                AvbdForce f = Forces[i];
                if ((f.BodyA == this && f.BodyB == other) || (f.BodyA == other && f.BodyB == this))
                    return true;
            }
            return false;
        }
    }
}
