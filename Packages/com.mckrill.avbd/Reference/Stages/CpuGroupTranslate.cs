using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    internal static class CpuGroupTranslate
    {
        public static bool ResolveOffset(CpuBodyArrays bodies, int frameSlot, float3 offset, out float3 world)
        {
            world = offset;
            if (frameSlot < 0)
                return true;
            if (frameSlot >= bodies.Capacity || bodies.IsFree(frameSlot))
            {
                world = float3.zero;
                return false;
            }
            world = AvbdQuat.Rotate(new quaternion(bodies.State[frameSlot].rotation), offset);
            return true;
        }

        public static void Run(CpuBodyArrays bodies, int count, BodySelection group, int frameSlot, float3 offset, GroupRotateOptions options,
            ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
        {
            if (!ResolveOffset(bodies, frameSlot, offset, out float3 t))
                return;
            if (joints != null && records != null)
                PatchJoints(bodies, group, t, records, plastic, joints);
            TranslateBodies(bodies, count, group, t, options);
        }

        public static void TranslateBodies(CpuBodyArrays bodies, int count, BodySelection group, float3 t, GroupRotateOptions options)
        {
            for (int slot = 0; slot < count; slot++)
            {
                if (!CpuGroupRotate.IsMember(bodies, group, slot))
                    continue;
                BodyStateRecord s = bodies.State[slot];
                s.position = new float4(s.position.xyz + t, s.position.w);
                if ((options & GroupRotateOptions.ShiftStart) != 0)
                    s.startPosition = new float4(s.startPosition.xyz + t, s.startPosition.w);
                if ((options & (GroupRotateOptions.KeepStart | GroupRotateOptions.ShiftStart)) == 0)
                {
                    s.startPosition = s.position;
                    s.startRotation = s.rotation;
                }
                bodies.State[slot] = s;
                BodyMetaRecord meta = bodies.Meta[slot];
                meta.state.w = 1u;
                bodies.Meta[slot] = meta;
            }
        }

        public static void PatchJoints(CpuBodyArrays bodies, BodySelection group, float3 t, ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
        {
            for (int n = 0; n < joints.Count; n++)
            {
                int j = joints[n];
                if ((uint)j >= (uint)records.Length)
                    continue;

                ConstraintRecord c = records[j];
                ConstraintKind kind = ConstraintFlagLayout.KindOf(c.ident.z);
                ConstraintFlags flags = ConstraintFlagLayout.FlagsOf(c.ident.z);
                if ((uint)kind > (uint)ConstraintKind.Spring || (flags & ConstraintFlags.Broken) != 0)
                    continue;

                uint a = c.ident.x;
                uint b = c.ident.y;
                bool inA = a != AvbdConst.Invalid && a < (uint)bodies.Capacity && CpuGroupRotate.IsMember(bodies, group, (int)a);
                bool inB = b < (uint)bodies.Capacity && CpuGroupRotate.IsMember(bodies, group, (int)b);
                if (inA == inB)
                    continue;

                int mover = (int)(inA ? a : b);
                float3 shift = AvbdQuat.Rotate(AvbdQuat.Conjugate(new quaternion(bodies.State[mover].rotation)), t);
                if (inA)
                    c.anchorA = new float4(c.anchorA.xyz - shift, c.anchorA.w);
                else
                    c.anchorB = new float4(c.anchorB.xyz - shift, c.anchorB.w);
                records[j] = c;

                if (plastic != null && inA && kind == ConstraintKind.Joint && (flags & ConstraintFlags.PlasticLinear) != 0)
                {
                    PlasticRecord p = plastic[c.ident.w];
                    p.reserved = new float4(p.reserved.xyz - shift, p.reserved.w);
                    plastic[c.ident.w] = p;
                }
            }
        }
    }
}
