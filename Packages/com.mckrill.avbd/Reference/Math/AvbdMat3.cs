using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    public static class AvbdMat3
    {
        public static float3x3 FromRows(float3 r0, float3 r1, float3 r2)
        {
            return math.transpose(new float3x3(r0, r1, r2));
        }

        public static float3 Row(float3x3 m, int i)
        {
            return new float3(m.c0[i], m.c1[i], m.c2[i]);
        }

        public static float3x3 Diagonal(float a, float b, float c)
        {
            return new float3x3(new float3(a, 0f, 0f), new float3(0f, b, 0f), new float3(0f, 0f, c));
        }

        public static float3x3 Diagonal(float3 d)
        {
            return Diagonal(d.x, d.y, d.z);
        }

        public static float3x3 Diagonalize(float3x3 m)
        {
            return Diagonal(math.length(m.c0), math.length(m.c1), math.length(m.c2));
        }

        public static float3 Clamp(float3 v, float lo, float hi)
        {
            return math.min(math.max(v, new float3(lo)), new float3(hi));
        }
    }
}
