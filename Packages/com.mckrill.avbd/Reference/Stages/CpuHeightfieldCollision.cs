using Unity.Mathematics;

namespace McKrill.Avbd.Reference
{
    /// <summary>
    /// CPU oracle of Include/AvbdHeightfieldCollision.hlsl: the heightfield body against a sphere (one contact: the surface under the center) or a box (one contact for every
    /// corner that is below the surface, the corner index as the feature key). Bodies are given at the start-of-step pose (PositionLin, PositionAng), with Size the full size of the
    /// shape record. The same contact merge as AvbdAddContact: a contact whose midpoint is within a thousandth of a meter of an earlier one is dropped.
    /// </summary>
    internal static class CpuHeightfieldCollision
    {
        const float MergeDistanceSq = 1.0e-6f;

        static float3 Corner(int k, float3 half)
        {
            return new float3((k & 1) != 0 ? half.x : -half.x, (k & 2) != 0 ? half.y : -half.y, (k & 4) != 0 ? half.z : -half.z);
        }

        /// <summary>
        /// Collides the heightfield (body A if <paramref name="heightfieldIsA"/>, else B) with the other body, a box or a sphere. Returns the number of contacts, writes them into
        /// <paramref name="contacts"/> (offsets in the body spaces) and the contact basis, whose first row is the normal from B to A.
        /// </summary>
        public static int Collide(HeightfieldData terrain, bool heightfieldIsA, bool otherIsBox, AvbdBody bodyA, AvbdBody bodyB, AvbdManifold.Contact[] contacts, ref float3x3 basis)
        {
            AvbdBody hf = heightfieldIsA ? bodyA : bodyB;
            AvbdBody other = heightfieldIsA ? bodyB : bodyA;
            quaternion inverse = AvbdQuat.Conjugate(hf.PositionAng);
            int count = 0;
            var mids = new float3[contacts.Length];

            void Add(float3 xA, float3 xB, int key)
            {
                float3 mid = (xA + xB) * 0.5f;
                for (int i = 0; i < count; i++)
                {
                    float3 d = mid - mids[i];
                    if (math.dot(d, d) < MergeDistanceSq)
                        return;
                }
                if (count >= BoxCollision.MaxContacts)
                    return;
                contacts[count] = new AvbdManifold.Contact
                {
                    featureKey = key,
                    rA = AvbdQuat.Rotate(AvbdQuat.Conjugate(bodyA.PositionAng), xA - bodyA.PositionLin),
                    rB = AvbdQuat.Rotate(AvbdQuat.Conjugate(bodyB.PositionAng), xB - bodyB.PositionLin),
                };
                mids[count] = mid;
                count++;
            }

            if (!otherIsBox)
            {
                float radius = other.Size.x * 0.5f;
                float3 c = AvbdQuat.Rotate(inverse, other.PositionLin - hf.PositionLin);
                if (!terrain.TrySampleFiltered(c.x, c.z, out float height, out float3 nLocal))
                    return 0;
                float d = nLocal.y * (c.y - height);
                if (!(d <= radius))
                    return 0;

                float3 n = AvbdQuat.Rotate(hf.PositionAng, nLocal);
                float3 onSphere = other.PositionLin - n * radius;
                float3 onTerrain = other.PositionLin - n * d;
                if (heightfieldIsA)
                {
                    basis = CpuContactMath.Basis(-n);
                    Add(onTerrain, onSphere, ContactLayout.SphereFeature);
                }
                else
                {
                    basis = CpuContactMath.Basis(n);
                    Add(onSphere, onTerrain, ContactLayout.SphereFeature);
                }
                return count;
            }

            float3 half = other.Size * 0.5f;
            float bestDepth = -1f;
            float3 bestNormal = new float3(0f, 1f, 0f);
            for (int k = 0; k < 8; k++)
            {
                float3 corner = other.PositionLin + AvbdQuat.Rotate(other.PositionAng, Corner(k, half));
                float3 c = AvbdQuat.Rotate(inverse, corner - hf.PositionLin);
                if (terrain.TrySampleFiltered(c.x, c.z, out float height, out float3 nLocal))
                {
                    float depth = height - c.y;
                    if (depth >= 0f && depth > bestDepth)
                    {
                        bestDepth = depth;
                        bestNormal = nLocal;
                    }
                }
            }
            if (bestDepth < 0f)
                return 0;

            float3 normal = AvbdQuat.Rotate(hf.PositionAng, bestNormal);
            basis = CpuContactMath.Basis(heightfieldIsA ? -normal : normal);
            for (int k = 0; k < 8; k++)
            {
                float3 corner = other.PositionLin + AvbdQuat.Rotate(other.PositionAng, Corner(k, half));
                float3 c = AvbdQuat.Rotate(inverse, corner - hf.PositionLin);
                if (terrain.TrySampleFiltered(c.x, c.z, out float height, out _) && c.y <= height)
                {
                    float3 surface = hf.PositionLin + AvbdQuat.Rotate(hf.PositionAng, new float3(c.x, height, c.z));
                    float3 onTerrain = corner - normal * math.dot(normal, corner - surface);
                    if (heightfieldIsA)
                        Add(onTerrain, corner, k);
                    else
                        Add(corner, onTerrain, k);
                }
            }
            return count;
        }
    }
}
