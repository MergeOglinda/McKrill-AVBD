using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal static class SphereMassProperties
    {
        public static float4 Compute(float radius, float density)
        {
            float mass = 4f / 3f * math.PI * radius * radius * radius * density;
            float inertia = 0.4f * mass * radius * radius;
            return new float4(inertia, inertia, inertia, mass);
        }
    }
}
