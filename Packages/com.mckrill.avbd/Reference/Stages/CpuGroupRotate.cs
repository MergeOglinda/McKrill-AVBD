using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    /// <summary>
    /// CPU oracle of Shaders/Compute/AvbdGroupRotate.compute (<see cref="AvbdGroupRotator"/>). Any change to the kernels must be made here too. The group is a <see cref="BodySelection"/>
    /// directly: the scratch group mask bit the GPU uses to carry it from <c>Select</c> to the other kernels is not simulated (it is cleared again, so it changes nothing that stays).
    /// </summary>
    internal static class CpuGroupRotate
    {
        /// <summary>The bodies the rotation moves: not free, in the group, with mass (kinematic bodies are in).</summary>
        public static bool IsMember(CpuBodyArrays bodies, BodySelection group, int slot)
        {
            return !bodies.IsFree(slot) && group.Contains(slot) && bodies.Mass[slot].momentMass.w > 0f;
        }

        /// <summary>Oracle of <c>ResolvePivot</c>: the center of rotation in world space, or false if the pivot body is not in use.</summary>
        public static bool ResolvePivot(CpuBodyArrays bodies, int pivotSlot, float3 pivotLocal, out float3 pivot)
        {
            pivot = float3.zero;
            if ((uint)pivotSlot >= (uint)bodies.Capacity || bodies.IsFree(pivotSlot))
                return false;
            BodyStateRecord s = bodies.State[pivotSlot];
            pivot = s.position.xyz + AvbdQuat.Rotate(new quaternion(s.rotation), pivotLocal);
            return true;
        }

        /// <summary>The pose of a body after the rotation (<c>MovedPose</c>).</summary>
        public static void MovedPose(float3 position, quaternion rotation, float3 pivot, quaternion r, out float3 position2, out quaternion rotation2)
        {
            position2 = pivot + AvbdQuat.Rotate(r, position - pivot);
            rotation2 = new quaternion(math.normalize(AvbdQuat.Mul(r, rotation).value));
        }

        /// <summary>The whole call: the pivot, the joints (from the poses before the move), then the bodies.</summary>
        /// <param name="records">The joints in the CPU form, by constraint index.</param>
        /// <param name="plastic">The plastic joints' state in the CPU form, by plastic slot (<c>ident.w</c> of the joint); null if there is none.</param>
        public static void Run(CpuBodyArrays bodies, int count, BodySelection group, int pivotSlot, float3 pivotLocal, quaternion rotation, GroupRotateOptions options,
            ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
        {
            if (!ResolvePivot(bodies, pivotSlot, pivotLocal, out float3 pivot))
                return;
            Apply(bodies, count, group, pivot, new quaternion(math.normalize(rotation.value)), options, records, plastic, joints);
        }

        /// <summary>The call with the axis fixed to the pivot body (<c>AVBD_ROTATE_AXIS_LOCAL</c>): the world axis is the local one turned by the pose the pivot body has before the move.</summary>
        public static void RunAboutLocalAxis(CpuBodyArrays bodies, int count, BodySelection group, int pivotSlot, float3 pivotLocal, float3 axisLocal, float angle, GroupRotateOptions options,
            ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> joints)
        {
            if (!ResolvePivot(bodies, pivotSlot, pivotLocal, out float3 pivot))
                return;
            float3 axis = AvbdQuat.Rotate(new quaternion(bodies.State[pivotSlot].rotation), math.normalize(axisLocal));
            float half = 0.5f * angle;
            Apply(bodies, count, group, pivot, new quaternion(math.normalize(new float4(axis * math.sin(half), math.cos(half)))), options, records, plastic, joints);
        }

        /// <summary>
        /// Oracle of the walk that finds the group (<c>PivotGate</c>, <c>FloodInit</c>, <c>FloodPass</c>, <c>FloodNext</c>): the pivot body and every body joined to it through intact joints
        /// of <paramref name="links"/>, or null when the call does nothing. The GPU lets the threads of one pass see each other's additions, so it may need fewer passes than this level-by-level
        /// walk: the oracle is exact for the group, and for the pass count whenever the walk is clearly long enough or clearly too short.
        /// </summary>
        /// <param name="records">The joints in the CPU form, by constraint index.</param>
        /// <param name="blocked">A joint of <paramref name="pivotJoints"/> is broken (or not a constraint).</param>
        /// <param name="unfinished">The last of <paramref name="maxPasses"/> passes still added a body.</param>
        public static BodySelection FindConnected(int capacity, int pivotSlot, ConstraintRecord[] records, IReadOnlyList<int> links, IReadOnlyList<int> pivotJoints, int maxPasses,
            out bool blocked, out bool unfinished)
        {
            blocked = false;
            unfinished = false;
            for (int i = 0; i < pivotJoints.Count; i++)
            {
                int j = pivotJoints[i];
                if ((uint)j >= (uint)records.Length || (ConstraintFlagLayout.FlagsOf(records[j].ident.z) & ConstraintFlags.Broken) != 0)
                    blocked = true;
            }
            if (blocked)
                return null;

            var reached = new BodySelection(capacity);
            reached.Set(pivotSlot);
            var added = new List<int>();
            for (int pass = 0; pass < maxPasses; pass++)
            {
                added.Clear();
                for (int i = 0; i < links.Count; i++)
                {
                    int j = links[i];
                    if ((uint)j >= (uint)records.Length)
                        continue;
                    ConstraintRecord c = records[j];
                    if (ConstraintFlagLayout.KindOf(c.ident.z) != ConstraintKind.Joint || (ConstraintFlagLayout.FlagsOf(c.ident.z) & ConstraintFlags.Broken) != 0)
                        continue;
                    if (c.ident.x >= (uint)capacity || c.ident.y >= (uint)capacity)
                        continue;
                    bool a = reached.Contains((int)c.ident.x);
                    bool b = reached.Contains((int)c.ident.y);
                    if (a != b)
                        added.Add((int)(a ? c.ident.y : c.ident.x));
                }
                // The additions of a pass are seen by the next one (a body found twice counts once).
                int fresh = 0;
                for (int i = 0; i < added.Count; i++)
                {
                    if (!reached.Contains(added[i]))
                    {
                        reached.Set(added[i]);
                        fresh++;
                    }
                }
                unfinished = fresh > 0;
                if (fresh == 0)
                    break;
            }
            return unfinished ? null : reached;
        }

        /// <summary>The call that finds its group by the walk (<see cref="AvbdGroupRotator.RotateConnectedAboutLocalAxis"/>): nothing happens if the walk is blocked or unfinished.</summary>
        public static bool RunConnectedAboutLocalAxis(CpuBodyArrays bodies, int count, int pivotSlot, float3 pivotLocal, float3 axisLocal, float angle, GroupRotateOptions options,
            ConstraintRecord[] records, PlasticRecord[] plastic, IReadOnlyList<int> links, IReadOnlyList<int> pivotJoints, int maxPasses, IReadOnlyList<int> joints)
        {
            BodySelection group = FindConnected(bodies.Capacity, pivotSlot, records, links, pivotJoints, maxPasses, out _, out _);
            if (group == null)
                return false;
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

        /// <summary>Oracle of <c>RotateBodies</c>.</summary>
        public static void RotateBodies(CpuBodyArrays bodies, int count, BodySelection group, float3 pivot, quaternion r, GroupRotateOptions options)
        {
            for (int slot = 0; slot < count; slot++)
            {
                if (!IsMember(bodies, group, slot))
                    continue;

                BodyStateRecord s = bodies.State[slot];
                MovedPose(s.position.xyz, new quaternion(s.rotation), pivot, r, out float3 position2, out quaternion rotation2);
                s.position = new float4(position2, s.position.w);
                s.rotation = rotation2.value;
                s.startPosition = s.position;
                s.startRotation = s.rotation;
                bodies.State[slot] = s;

                if ((options & GroupRotateOptions.RotateVelocities) != 0)
                {
                    BodyMotionRecord v = bodies.Motion[slot];
                    v.linearVel = new float4(AvbdQuat.Rotate(r, v.linearVel.xyz), v.linearVel.w);
                    v.prevLinearVel = new float4(AvbdQuat.Rotate(r, v.prevLinearVel.xyz), v.prevLinearVel.w);
                    v.angularVel = new float4(AvbdQuat.Rotate(r, v.angularVel.xyz), v.angularVel.w);
                    bodies.Motion[slot] = v;
                }
            }
        }

        /// <summary>
        /// Oracle of <c>PatchJoints</c>. Reads the poses before the move, so call it before <see cref="RotateBodies"/>. Changes <paramref name="records"/> (the anchors) and
        /// <paramref name="plastic"/> (the rest rotation, the rest rotation at creation, and the anchor on A at creation).
        /// </summary>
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
                    continue; // the joint moves as a whole, or does not move

                int mover = (int)(inA ? a : b);
                BodyStateRecord before = bodies.State[mover];
                MovedPose(before.position.xyz, new quaternion(before.rotation), pivot, r, out float3 position2, out quaternion rotation2);
                quaternion inverse2 = AvbdQuat.Conjugate(rotation2);

                // The world point a body-space point of the mover is at now, in the frame the mover will have.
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
