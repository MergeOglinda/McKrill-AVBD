using System;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    public enum ForceKind
    {
        Constant = 1,

        GravityScale = 2,

        Drag = 3,

        Wing = 4,

        Spring = 5,
    }

    public enum ForceSpace
    {
        World = 0,

        Body = 1,
    }

    public struct ForceFieldDescriptor
    {
        public ForceKind kind;

        public uint groupMask;

        public float3 force;

        public ForceSpace space;

        public float scale;

        public float3 wind;

        public float linearDrag;

        public float quadraticDrag;

        public float buriedJoints;

        public float surfaceJoints;

        public float3 normal;

        public float area;

        public float airDensity;

        public float liftSlope;

        public float dragCoefficient;

        public float3 target;

        public float stiffness;

        public float dampingRatio;

        public float3 lineDirection;

        public float offsetGain;

        public static ForceFieldDescriptor Force(uint groupMask, float3 force, ForceSpace space = ForceSpace.World)
        {
            return new ForceFieldDescriptor { kind = ForceKind.Constant, groupMask = groupMask, force = force, space = space };
        }

        public static ForceFieldDescriptor GravityScale(uint groupMask, float scale)
        {
            return new ForceFieldDescriptor { kind = ForceKind.GravityScale, groupMask = groupMask, scale = scale };
        }

        public static ForceFieldDescriptor Drag(uint groupMask, float linear, float quadratic, float3 wind = default)
        {
            return new ForceFieldDescriptor { kind = ForceKind.Drag, groupMask = groupMask, linearDrag = linear, quadraticDrag = quadratic, wind = wind };
        }

        public static ForceFieldDescriptor ShieldedDrag(uint groupMask, float linear, float quadratic, float3 wind = default, float buriedJoints = 18f, float surfaceJoints = 13f)
        {
            return new ForceFieldDescriptor
            {
                kind = ForceKind.Drag, groupMask = groupMask, linearDrag = linear, quadraticDrag = quadratic, wind = wind,
                buriedJoints = buriedJoints, surfaceJoints = surfaceJoints,
            };
        }

        public static ForceFieldDescriptor Wing(uint groupMask, float3 normal, float area, float liftSlope = 4.5f, float dragCoefficient = 0.05f,
            float airDensity = 1.225f, float3 wind = default)
        {
            return new ForceFieldDescriptor
            {
                kind = ForceKind.Wing, groupMask = groupMask, normal = normal, area = area, liftSlope = liftSlope,
                dragCoefficient = dragCoefficient, airDensity = airDensity, wind = wind,
            };
        }

        public static ForceFieldDescriptor Spring(uint groupMask, float3 target, float stiffness, float dampingRatio = 1f, float3 lineDirection = default, float offsetGain = 0f)
        {
            return new ForceFieldDescriptor
            {
                kind = ForceKind.Spring, groupMask = groupMask, target = target, stiffness = stiffness, dampingRatio = dampingRatio,
                lineDirection = lineDirection, offsetGain = offsetGain,
            };
        }

        internal void Validate()
        {
            switch (kind)
            {
                case ForceKind.Constant:
                    RequireFinite(force);
                    if (space != ForceSpace.World && space != ForceSpace.Body)
                        throw new ArgumentException("Unknown force space.", nameof(space));
                    break;
                case ForceKind.GravityScale:
                    if (!float.IsFinite(scale))
                        throw new ArgumentException("A force field needs finite values.");
                    break;
                case ForceKind.Drag:
                    RequireFinite(wind);
                    if (!float.IsFinite(linearDrag) || !float.IsFinite(quadraticDrag) || linearDrag < 0f || quadraticDrag < 0f)
                        throw new ArgumentException("The drag coefficients must be finite and not negative.");
                    if (!float.IsFinite(buriedJoints) || !float.IsFinite(surfaceJoints) || buriedJoints < 0f || surfaceJoints < 0f)
                        throw new ArgumentException("The joint counts of the shielding must be finite and not negative.");
                    if (buriedJoints > 0f && !(surfaceJoints < buriedJoints))
                        throw new ArgumentException("The joints of an exposed body must be fewer than those of a shielded one.");
                    break;
                case ForceKind.Wing:
                    RequireFinite(wind);
                    RequireFinite(normal);
                    if (!(math.lengthsq(normal) > 1e-12f))
                        throw new ArgumentException("The normal of a wing must not be zero.", nameof(normal));
                    if (!float.IsFinite(area) || !(area > 0f))
                        throw new ArgumentException("The area of a wing must be above zero.", nameof(area));
                    if (!float.IsFinite(airDensity) || !(airDensity > 0f))
                        throw new ArgumentException("The density of the air must be above zero.", nameof(airDensity));
                    if (!float.IsFinite(liftSlope) || !float.IsFinite(dragCoefficient) || liftSlope < 0f || dragCoefficient < 0f)
                        throw new ArgumentException("The lift slope and the drag coefficient must be finite and not negative.");
                    break;
                case ForceKind.Spring:
                    RequireFinite(target);
                    if (!float.IsFinite(stiffness) || !float.IsFinite(dampingRatio) || stiffness < 0f || dampingRatio < 0f)
                        throw new ArgumentException("The stiffness and the damping ratio of a spring must be finite and not negative.");
                    RequireFinite(lineDirection);
                    if (!float.IsFinite(offsetGain) || offsetGain < 0f)
                        throw new ArgumentException("The offset gain of a spring must be finite and not negative.", nameof(offsetGain));
                    break;
                default:
                    throw new ArgumentException("Unknown force kind.", nameof(kind));
            }
        }

        static void RequireFinite(float3 v)
        {
            if (!math.all(math.isfinite(v)))
                throw new ArgumentException("A force field needs finite values.");
        }

        internal ForceFieldRecord ToRecord()
        {
            var r = new ForceFieldRecord { ident = new uint4((uint)kind, groupMask, 0u, 0u) };
            switch (kind)
            {
                case ForceKind.Constant:
                    r.value = new float4(force, 0f);
                    r.ident.z = space == ForceSpace.Body ? 1u : 0u;
                    break;
                case ForceKind.GravityScale:
                    r.coefficients = new float4(scale, 0f, 0f, 0f);
                    break;
                case ForceKind.Drag:
                    r.value = new float4(wind, 0f);
                    r.coefficients = new float4(linearDrag, quadraticDrag, buriedJoints, buriedJoints > 0f ? surfaceJoints : 0f);
                    break;
                case ForceKind.Wing:
                    r.value = new float4(wind, 0f);
                    r.axis = new float4(math.normalize(normal), 0f);
                    r.coefficients = new float4(liftSlope, dragCoefficient, 0.5f * airDensity * area, 0f);
                    break;
                case ForceKind.Spring:
                    r.value = new float4(target, 0f);
                    r.axis = new float4(math.lengthsq(lineDirection) > 1e-12f ? math.normalize(lineDirection) : float3.zero, 0f);
                    r.coefficients = new float4(stiffness, dampingRatio, offsetGain, 0f);
                    break;
            }
            return r;
        }
    }
}
