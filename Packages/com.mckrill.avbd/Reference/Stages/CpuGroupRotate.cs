using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    internal static class CpuGroupRotate
    {
        public static bool IsMember(CpuBodyArrays bodies, BodySelection group, int slot)
        {
            return !bodies.IsFree(slot) && group.Contains(slot) && bodies.Mass[slot].momentMass.w > 0f;
        }

        public static bool ResolvePivot(CpuBodyArrays bodies, int pivotSlot, float3 pivotLocal, out float3 pivot)
        {
            pivot = float3.zero;
            if ((uint)pivotSlot >= (uint)bodies.Capacity || bodies.IsFree(pivotSlot))
                return false;
            BodyStateRecord s = bodies.State[pivotSlot];
            pivot = s.position.xyz + AvbdQuat.Rotate(new quaternion(s.rotation), pivotLocal);
            return true;
        }

        public static void MovedPose(float3 position, quaternion rotation, float3 pivot, quaternion r, out float3 position2, out quaternion rotation2)
        {
            position2 = pivot + AvbdQuat.Rotate(r, position - pivot);
            rotation2 = new quaternion(math.normalize(AvbdQuat.Mul(r, rotation).value));
        }

        public static void Run(CpuBodyArrays bodies, int count, BodySelection group, int pivotSlot, float3 pivotLocal, quaternion rotation, GroupRotateOptions options,
            ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
        {
            if (!ResolvePivot(bodies, pivotSlot, pivotLocal, out float3 pivot))
                return;
            Apply(bodies, count, group, pivot, new quaternion(math.normalize(rotation.value)), options, records, plastic, joints);
        }

        public static void RunAboutLocalAxis(CpuBodyArrays bodies, int count, BodySelection group, int pivotSlot, float3 pivotLocal, float3 axisLocal, float angle, GroupRotateOptions options,
            ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
        {
            if (!ResolvePivot(bodies, pivotSlot, pivotLocal, out float3 pivot))
                return;
            float3 axis = AvbdQuat.Rotate(new quaternion(bodies.State[pivotSlot].rotation), math.normalize(axisLocal));
            float half = 0.5f * angle;
            Apply(bodies, count, group, pivot, new quaternion(math.normalize(new float4(axis * math.sin(half), math.cos(half)))), options, records, plastic, joints);
        }

        public static BodySelection MarkConnected(CpuBodyArrays bodies, int masterSlot, ConstraintRecord[] records, IReadOnlyList<int> links)
        {
            int capacity = bodies.Capacity;
            var marked = new BodySelection(capacity);
            if ((uint)masterSlot >= (uint)capacity || bodies.IsFree(masterSlot))
                return marked;
            marked.Set(masterSlot);
            bool changed = true;
            while (changed)
            {
                changed = false;
                for (int i = 0; i < links.Count; i++)
                {
                    int j = links[i];
                    if ((uint)j >= (uint)records.Length)
                        continue;
                    ConstraintRecord c = records[j];
                    if (!CpuIslands.IsEdge(bodies, c))
                        continue;
                    bool a = marked.Contains((int)c.ident.x);
                    bool b = marked.Contains((int)c.ident.y);
                    if (a == b)
                        continue;
                    marked.Set((int)(a ? c.ident.y : c.ident.x));
                    changed = true;
                }
            }
            return marked;
        }

        public static bool RunMarkedAboutLocalAxis(CpuBodyArrays bodies, int count, BodySelection candidates, BodySelection marks, int pivotSlot, float3 pivotLocal, float3 axisLocal, float angle,
            GroupRotateOptions options, ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
        {
            if (!marks.Contains(pivotSlot))
                return false;
            var group = new BodySelection(candidates.Capacity);
            for (int slot = 0; slot < candidates.Capacity; slot++)
            {
                if (candidates.Contains(slot) && marks.Contains(slot))
                    group.Set(slot);
            }
            RunAboutLocalAxis(bodies, count, group, pivotSlot, pivotLocal, axisLocal, angle, options, records, plastic, joints);
            return true;
        }

        static void Apply(CpuBodyArrays bodies, int count, BodySelection group, float3 pivot, quaternion r, GroupRotateOptions options,
            ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
        {
            if (joints != null && records != null)
                PatchJoints(bodies, group, pivot, r, records, plastic, joints);
            RotateBodies(bodies, count, group, pivot, r, options);
        }

        public static void RotateBodies(CpuBodyArrays bodies, int count, BodySelection group, float3 pivot, quaternion r, GroupRotateOptions options)
        {
            for (int slot = 0; slot < count; slot++)
            {
                if (!IsMember(bodies, group, slot))
                    continue;

                BodyStateRecord s = bodies.State[slot];
                MovedPose(s.position.xyz, new quaternion(s.rotation), pivot, r, out float3 position2, out quaternion rotation2);
                if ((options & GroupRotateOptions.ShiftStart) != 0)
                {
                    quaternion shifted = math.mul(math.mul(new quaternion(s.startRotation), math.conjugate(new quaternion(s.rotation))), rotation2);
                    s.startPosition = new float4(s.startPosition.xyz + (position2 - s.position.xyz), s.startPosition.w);
                    s.startRotation = math.normalize(shifted).value;
                }
                s.position = new float4(position2, s.position.w);
                s.rotation = rotation2.value;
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

        public static void PatchJoints(CpuBodyArrays bodies, BodySelection group, float3 pivot, quaternion r, ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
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
                bool inA = a != AvbdConst.Invalid && a < (uint)bodies.Capacity && IsMember(bodies, group, (int)a);
                bool inB = b < (uint)bodies.Capacity && IsMember(bodies, group, (int)b);
                if (inA == inB)
                    continue;

                int mover = (int)(inA ? a : b);
                BodyStateRecord before = bodies.State[mover];
                MovedPose(before.position.xyz, new quaternion(before.rotation), pivot, r, out float3 position2, out quaternion rotation2);
                quaternion inverse2 = AvbdQuat.Conjugate(rotation2);

                float3 Reexpress(float3 point)
                {
                    float3 world = before.position.xyz + AvbdQuat.Rotate(new quaternion(before.rotation), point);
                    return AvbdQuat.Rotate(inverse2, world - position2);
                }

                if (inA)
                    c.anchorA = new float4(Reexpress(c.anchorA.xyz), c.anchorA.w);
                else
                    c.anchorB = new float4(Reexpress(c.anchorB.xyz), c.anchorB.w);
                records[j] = c;

                if (plastic == null || kind != ConstraintKind.Joint)
                    continue;

                if (inA && (flags & ConstraintFlags.PlasticLinear) != 0)
                {
                    PlasticRecord p = plastic[c.ident.w];
                    p.reserved = new float4(Reexpress(p.reserved.xyz), p.reserved.w);
                    plastic[c.ident.w] = p;
                }

                if ((flags & ConstraintFlags.Plastic) != 0)
                {
                    quaternion rotA = a != AvbdConst.Invalid ? new quaternion(bodies.State[a].rotation) : quaternion.identity;
                    quaternion rotB = new quaternion(bodies.State[b].rotation);
                    quaternion rotA2 = inA ? rotation2 : rotA;
                    quaternion rotB2 = inA ? rotB : rotation2;
                    quaternion left = AvbdQuat.Mul(AvbdQuat.Conjugate(rotA2), rotA);
                    quaternion right = AvbdQuat.Mul(AvbdQuat.Conjugate(rotB), rotB2);

                    PlasticRecord p = plastic[c.ident.w];
                    p.rest = math.normalize(AvbdQuat.Mul(AvbdQuat.Mul(left, new quaternion(p.rest)), right).value);
                    p.restStart = math.normalize(AvbdQuat.Mul(AvbdQuat.Mul(left, new quaternion(p.restStart)), right).value);
                    plastic[c.ident.w] = p;
                }
            }
        }
    }
}
