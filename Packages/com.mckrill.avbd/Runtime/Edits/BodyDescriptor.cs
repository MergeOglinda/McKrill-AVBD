using Unity.Mathematics;

namespace McKrill.Avbd
{
    public struct BodyDescriptor
    {
        public float3 position;

        public quaternion rotation;

        public float3 linearVelocity;
        public float3 angularVelocity;

        public float3 size;

        public bool sphere;

        public HeightfieldData heightfield;

        public float density;

        public float friction;

        public uint groupMask;

        public uint appearanceId;

        public bool kinematic;

        public static BodyDescriptor Sphere(float radius, float density, float3 position)
        {
            return new BodyDescriptor
            {
                position = position,
                rotation = quaternion.identity,
                size = new float3(radius * 2f),
                sphere = true,
                density = density,
                friction = 0.8f,
                groupMask = 0xFFFFFFFFu,
            };
        }

        public static BodyDescriptor Heightfield(HeightfieldData terrain, float3 position)
        {
            return new BodyDescriptor
            {
                position = position,
                rotation = quaternion.identity,
                size = terrain != null ? terrain.BoundingSize : float3.zero,
                heightfield = terrain,
                density = 0f,
                friction = 0.5f,
                groupMask = 0xFFFFFFFFu,
            };
        }

        public static BodyDescriptor Box(float3 size, float density, float3 position)
        {
            return new BodyDescriptor
            {
                position = position,
                rotation = quaternion.identity,
                size = size,
                density = density,
                friction = 0.5f,
                groupMask = 0xFFFFFFFFu,
            };
        }
    }
}
