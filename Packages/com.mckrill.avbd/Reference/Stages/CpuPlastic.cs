using System;
using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    internal static class CpuPlastic
    {
        public static ref PlasticRecord Of(PlasticRecord[] plastic, in ConstraintRecord joint)
        {
            if (plastic == null)
                throw new InvalidOperationException("A plastic joint needs the plastic array.");
            return ref plastic[joint.ident.w];
        }

        public static quaternion RestOf(PlasticRecord[] plastic, in ConstraintRecord joint, ConstraintFlags flags)
        {
            return (flags & ConstraintFlags.Plastic) != 0 ? new quaternion(Of(plastic, joint).rest) : quaternion.identity;
        }
    }
}
