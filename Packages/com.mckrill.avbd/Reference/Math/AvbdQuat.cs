using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public static class AvbdQuat
    {
        public static float3 Difference(quaternion a, quaternion b)
        {
            float4 d = math.mul(a, math.conjugate(b)).value;
            float s = d.w < 0f ? -2f : 2f;
            return s * d.xyz;
        }

        public static quaternion IntegrateAngular(quaternion q, float3 dw)
        {
            quaternion dq = new quaternion(new float4(dw, 0f));
            float4 r = q.value + 0.5f * math.mul(dq, q).value;
            return math.normalize(new quaternion(r));
        }

        public static float3x3 RotatedDiagonal(quaternion q, float3 d)
        {
            float3x3 r = new float3x3(q);
            return math.mul(math.mul(r, float3x3.Scale(d)), math.transpose(r));
        }

        public static float3x3 Outer(float3 a, float3 b)
        {
            return new float3x3(a * b.x, a * b.y, a * b.z);
        }

        public static float3x3 Skew(float3 a)
        {
            return new float3x3(
                new float3(0f, a.z, -a.y),
                new float3(-a.z, 0f, a.x),
                new float3(a.y, -a.x, 0f));
        }

        public static quaternion Mul(quaternion a, quaternion b)
        {
            float4 p = a.value;
            float4 q = b.value;
            return new quaternion(new float4(
                p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y,
                p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x,
                p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w,
                p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z));
        }

        public static quaternion Conjugate(quaternion q)
        {
            float4 v = q.value;
            return new quaternion(new float4(-v.x, -v.y, -v.z, v.w));
        }

        public static quaternion Inverse(quaternion q)
        {
            float4 v = q.value;
            float lengthSq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            return new quaternion(new float4(-v.x, -v.y, -v.z, v.w) / lengthSq);
        }

        public static float3 Rotate(quaternion q, float3 v)
        {
            float3 u = q.value.xyz;
            float3 t = math.cross(u, v) * 2f;
            return v + t * q.value.w + math.cross(u, t);
        }

        public static float3 Transform(float3 qLin, quaternion qAng, float3 v)
        {
            return Rotate(qAng, v) + qLin;
        }

        public static float3 DifferenceRaw(quaternion a, quaternion b)
        {
            return Mul(a, Inverse(b)).value.xyz * 2f;
        }

        public static float3 JointAngularError(quaternion rotA, quaternion rotB, quaternion rest)
        {
            return DifferenceRaw(Mul(rotA, rest), rotB);
        }

        public static quaternion RestOf(quaternion rotA, quaternion rotB)
        {
            return math.normalize(Mul(Conjugate(rotA), rotB));
        }

        public static float BendAngle(quaternion from, quaternion to)
        {
            float4 d = Mul(Conjugate(from), to).value;
            return 2f * math.atan2(math.length(d.xyz), math.abs(d.w));
        }
    }
}
