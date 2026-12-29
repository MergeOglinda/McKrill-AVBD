using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal static class BoxMassProperties
    {
        public static float4 Compute(float3 size, float density)
        {
            float mass = size.x * size.y * size.z * density;
            return new float4(
                (size.y * size.y + size.z * size.z) / 12f * mass,
                (size.x * size.x + size.z * size.z) / 12f * mass,
                (size.x * size.x + size.y * size.y) / 12f * mass,
                mass);
        }
    }
}
