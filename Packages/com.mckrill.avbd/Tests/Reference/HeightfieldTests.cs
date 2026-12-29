using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using McKrill.Avbd.Reference;

namespace McKrill.Avbd.Tests
{
    /// <summary>
    /// The heightfield shape kind: the terrain data (<see cref="HeightfieldData"/>), the narrow phase (<see cref="CpuHeightfieldCollision"/> by hand, the GPU against it), the broadphase
    /// test (the GPU against <see cref="CpuBroadphase"/>), the ray cast, and a few steps of the solver. Y-up, like the Play Mode scenes.
    /// </summary>
    public class HeightfieldTests
    {
        const int Capacity = 64;
        const int ContactSlots = 256;
        const float Tolerance = 1e-4f;

        // ---- scenes ---------------------------------------------------------------------------------------------------

        // A bumpy terrain, 20 m x 20 m centered on the body, with slopes of up to about 40 degrees. The cells are not square (0.5 m along x, 0.4 m along z), so that a
        // mix-up of the two axes shows.
        static HeightfieldData Bumpy()
        {
            const int countX = 41, countZ = 51;
            var cell = new float2(0.5f, 0.4f);
            var heights = new float[countX * countZ];
            for (int j = 0; j < countZ; j++)
                for (int i = 0; i < countX; i++)
                {
                    float x = (i - (countX - 1) * 0.5f) * cell.x;
                    float z = (j - (countZ - 1) * 0.5f) * cell.y;
                    heights[j * countX + i] = 0.35f * math.sin(0.9f * x) + 0.3f * math.cos(0.7f * z) + 0.15f * math.sin(2.1f * x + 1.3f * z);
                }
            return HeightfieldData.CreateCentered(countX, countZ, cell, heights);
        }

        // Heights that rise by `slope` meters per meter along x, on a grid of 11 x 11 vertices, 1 m apart, centered.
        static HeightfieldData Ramp(float slope)
        {
            var heights = new float[11 * 11];
            for (int j = 0; j < 11; j++)
                for (int i = 0; i < 11; i++)
                    heights[j * 11 + i] = slope * (i - 5);
            return HeightfieldData.CreateCentered(11, 11, 1f, heights);
        }

        static float Range(System.Random rng, float lo, float hi) => lo + (float)rng.NextDouble() * (hi - lo);

        // The terrain body, turned about y and moved, and about forty small bodies around and just above and below its surface (spheres and turned boxes, some static).
        static List<BodyDescriptor> BumpyScene(int seed, quaternion terrainRotation)
        {
            HeightfieldData terrain = Bumpy();
            BodyDescriptor body = BodyDescriptor.Heightfield(terrain, new float3(1f, 0.3f, -2f));
            body.rotation = terrainRotation;
            var list = new List<BodyDescriptor> { body };

            var rng = new System.Random(seed);
            for (int i = 0; i < 44; i++)
            {
                float lx = Range(rng, -9f, 9f);
                float lz = Range(rng, -9f, 9f);
                float h = terrain.HeightAt(lx, lz);
                float dy = Range(rng, -0.5f, 1.2f);
                float density = i % 9 == 0 ? 0f : 1f;
                if (i % 3 == 0)
                {
                    float radius = Range(rng, 0.2f, 0.5f);
                    float3 world = body.position + math.mul(terrainRotation, new float3(lx, h + dy + radius, lz));
                    list.Add(BodyDescriptor.Sphere(radius, density, world));
                }
                else
                {
                    float3 size = new float3(Range(rng, 0.4f, 1.2f), Range(rng, 0.4f, 1.2f), Range(rng, 0.4f, 1.2f));
                    float3 world = body.position + math.mul(terrainRotation, new float3(lx, h + dy + size.y * 0.5f, lz));
                    BodyDescriptor box = BodyDescriptor.Box(size, density, world);
                    box.rotation = quaternion.Euler(Range(rng, -0.4f, 0.4f), Range(rng, 0f, 3f), Range(rng, -0.4f, 0.4f));
                    list.Add(box);
                }
            }
            return list;
        }

        // ---- the terrain data -----------------------------------------------------------------------------------------

        [Test]
        public void Data_SamplesAPlaneAndItsNormal()
        {
            HeightfieldData ramp = Ramp(0.5f);

            Assert.IsTrue(ramp.TrySample(1.5f, 0.3f, out float height, out float3 normal));
            Assert.AreEqual(0.75f, height, 1e-5f);
            ContactTests.AssertNear(math.normalize(new float3(-0.5f, 1f, 0f)), normal, 1e-5f, "normal of a slope that rises along x");

            Assert.IsFalse(ramp.TrySample(5.01f, 0f, out _, out _), "beyond the grid in x");
            Assert.IsFalse(ramp.TrySample(0f, -5.01f, out _, out _), "beyond the grid in z");
            Assert.IsTrue(ramp.TrySample(5f, 5f, out height, out _), "the far corner is inside");
            Assert.AreEqual(2.5f, height, 1e-5f);
            Assert.AreEqual(2.5f, ramp.MaxHeight);
            Assert.AreEqual(-2.5f, ramp.MinHeight);
            Assert.AreEqual(math.sqrt(1.25f), ramp.ReachScale, 1e-5f, "1 / normal.y of the slope");
        }

        static void AssertSurface(HeightfieldData terrain, float x, float z, float height, float3 normal, string what)
        {
            Assert.IsTrue(terrain.TrySample(x, z, out float h, out float3 n), what);
            Assert.AreEqual(height, h, 1e-6f, what);
            ContactTests.AssertNear(math.normalize(normal), n, 1e-6f, what);
        }

        [Test]
        public void Data_ACellIsTwoTriangles_SplitFromVertex00ToVertex11()
        {
            // One cell of 1 m with the corner (1, 0) raised: it is in the triangle below the diagonal only, the triangle above it stays flat.
            HeightfieldData cell = HeightfieldData.Create(2, 2, 1f, float2.zero, new[] { 0f, 1f, 0f, 0f });
            AssertSurface(cell, 0.75f, 0.25f, 0.5f, new float3(-1f, 1f, 1f), "the triangle with vertex (1, 0)");
            AssertSurface(cell, 0.25f, 0.75f, 0f, new float3(0f, 1f, 0f), "the triangle with vertex (0, 1)");
            Assert.IsTrue(cell.TrySample(0.5f, 0.5f, out float onDiagonal, out _));
            Assert.AreEqual(0f, onDiagonal, 1e-6f, "on the diagonal: between the vertices (0, 0) and (1, 1), not bilinear");
            Assert.AreEqual(math.sqrt(3f), cell.ReachScale, 1e-6f, "a slope of 1 along both axes");

            // The raised corner (1, 1) is an end of the diagonal, so both triangles have it.
            cell = HeightfieldData.Create(2, 2, 1f, float2.zero, new[] { 0f, 0f, 0f, 1f });
            AssertSurface(cell, 0.75f, 0.25f, 0.25f, new float3(0f, 1f, -1f), "below the diagonal");
            AssertSurface(cell, 0.25f, 0.75f, 0.25f, new float3(-1f, 1f, 0f), "above the diagonal");
            Assert.AreEqual(math.sqrt(2f), cell.ReachScale, 1e-6f);
        }

        [Test]
        public void Data_CellsNeedNotBeSquare()
        {
            // A cell of 2 m along x and 0.5 m along z that rises by 1 m along x.
            HeightfieldData cell = HeightfieldData.Create(2, 2, new float2(2f, 0.5f), float2.zero, new[] { 0f, 1f, 0f, 1f });
            Assert.AreEqual(2f, cell.ExtentX);
            Assert.AreEqual(0.5f, cell.ExtentZ);
            AssertSurface(cell, 1f, 0.1f, 0.5f, new float3(-0.5f, 1f, 0f), "half way along x");
            AssertSurface(cell, 0.5f, 0.4f, 0.25f, new float3(-0.5f, 1f, 0f), "a quarter of the way along x, on the other triangle");
            Assert.IsFalse(cell.TrySample(1f, 0.6f, out _, out _), "beyond the grid in z");
        }

        // The point of HeightfieldData.FromTerrain: the physics has the surface that Unity draws and queries.
        [Test]
        public void Data_FromTerrain_HasTheSurfaceOfTheUnityTerrain()
        {
            const int count = 33;
            var data = new TerrainData { heightmapResolution = count };
            data.size = new Vector3(64f, 20f, 32f); // cells of 2 m x 1 m
            var random = new System.Random(3);
            var source = new float[count, count];
            for (int z = 0; z < count; z++)
                for (int x = 0; x < count; x++)
                    source[z, x] = Range(random, 0f, 1f); // rough ground: the two diagonals of a cell differ by meters
            data.SetHeights(0, 0, source);

            GameObject go = Terrain.CreateTerrainGameObject(data);
            try
            {
                var corner = new Vector3(5f, -3f, 7f);
                go.transform.position = corner;
                Physics.SyncTransforms();
                var terrain = go.GetComponent<Terrain>();
                var collider = go.GetComponent<TerrainCollider>();
                HeightfieldData copy = HeightfieldData.FromTerrain(data);
                Assert.AreEqual(count, copy.CountX);
                Assert.AreEqual(count, copy.CountZ);
                Assert.AreEqual(new float2(2f, 1f), copy.CellSize);
                Assert.AreEqual(float2.zero, copy.Origin);

                for (int n = 0; n < 500; n++)
                {
                    float x = Range(random, 0.01f, 63.99f);
                    float z = Range(random, 0.01f, 31.99f);
                    Assert.IsTrue(copy.TrySample(x, z, out float height, out float3 normal));
                    Assert.AreEqual(terrain.SampleHeight(corner + new Vector3(x, 0f, z)), height, 0.01f, "Terrain.SampleHeight at " + x + ", " + z);
                    var ray = new Ray(corner + new Vector3(x, 100f, z), Vector3.down);
                    Assert.IsTrue(collider.Raycast(ray, out RaycastHit hit, 200f));
                    Assert.AreEqual(hit.point.y - corner.y, height, 0.01f, "TerrainCollider at " + x + ", " + z);
                    ContactTests.AssertNear(new float3(hit.normal.x, hit.normal.y, hit.normal.z), normal, 0.01f, "normal of the triangle at " + x + ", " + z);
                }
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
                UnityEngine.Object.DestroyImmediate(data);
            }
        }

        [Test]
        public void Data_AFlatTerrainHasHeightAndReachOne_AndABoundingBoxAroundTheGrid()
        {
            HeightfieldData flat = HeightfieldData.CreateFlat(30f, 20f, 1f, 0.25f);

            Assert.AreEqual(31, flat.CountX);
            Assert.AreEqual(21, flat.CountZ);
            Assert.AreEqual(1f, flat.ReachScale);
            Assert.IsTrue(flat.TrySample(-15f, 10f, out float h, out float3 n));
            Assert.AreEqual(0.25f, h);
            ContactTests.AssertNear(new float3(0f, 1f, 0f), n, 1e-6f, "normal");
            ContactTests.AssertNear(new float3(30f, 0.5f, 20f), flat.BoundingSize, 1e-5f, "bounding size");

            // An origin that is not centered: the box reaches the far side of the grid from the body's origin.
            HeightfieldData off = HeightfieldData.Create(3, 3, 2f, new float2(1f, -1f), new float[9]);
            ContactTests.AssertNear(new float3(10f, 0f, 6f), off.BoundingSize, 1e-5f, "bounding size of a grid that is off center: 2 * max(|1|, |5|), 2 * max(|-1|, |3|)");
        }

        [Test]
        public void Data_MaxOverIsAnUpperBoundOfTheSurface_AndMissesTheGridAsNegativeInfinity()
        {
            HeightfieldData terrain = Bumpy();
            var rng = new System.Random(5);
            for (int n = 0; n < 200; n++)
            {
                float x = Range(rng, -12f, 12f);
                float z = Range(rng, -12f, 12f);
                float ex = Range(rng, 0.05f, 3f);
                float ez = Range(rng, 0.05f, 3f);
                float top = terrain.MaxOver(x - ex, x + ex, z - ez, z + ez);
                for (int s = 0; s < 20; s++)
                {
                    float px = Range(rng, x - ex, x + ex);
                    float pz = Range(rng, z - ez, z + ez);
                    if (terrain.TrySample(px, pz, out float h, out _))
                        Assert.LessOrEqual(h, top + 1e-5f, "a point under the footprint is below the bound");
                }
            }
            Assert.AreEqual(float.NegativeInfinity, terrain.MaxOver(20f, 21f, 0f, 1f));
            Assert.AreEqual(terrain.MaxHeight, terrain.MaxOver(-10f, 10f, -10f, 10f), "a footprint over many vertices takes the highest of the grid");
        }

        [Test]
        public void Data_RejectsWhatIsNotATerrain()
        {
            Assert.Throws<ArgumentException>(() => HeightfieldData.CreateCentered(1, 4, 1f, new float[4]));
            Assert.Throws<ArgumentException>(() => HeightfieldData.CreateCentered(2, 2, 0f, new float[4]));
            Assert.Throws<ArgumentException>(() => HeightfieldData.CreateCentered(2, 2, new float2(1f, 0f), new float[4]));
            Assert.Throws<ArgumentException>(() => HeightfieldData.FromTerrain(null));
            Assert.Throws<ArgumentException>(() => HeightfieldData.CreateCentered(2, 2, 1f, new float[3]));
            Assert.Throws<ArgumentException>(() => HeightfieldData.CreateCentered(2, 2, 1f, new[] { 0f, 0f, float.NaN, 0f }));
        }

        [Test]
        public void Descriptor_MakesAStaticBodyOfTheHeightfieldKind_WithABoxAroundTheTerrain()
        {
            HeightfieldData terrain = Bumpy();
            SceneArrays scene = ConstraintTestScenes.FromDescriptors(new[] { BodyDescriptor.Heightfield(terrain, new float3(0f, 1f, 0f)) }, 4);

            Assert.AreEqual(ShapeKind.Heightfield, BodyFlagLayout.KindOf(scene.bodies.Flags[0]));
            Assert.AreEqual(BodyFlags.NoBroadphase, BodyFlagLayout.FlagsOf(scene.bodies.Flags[0]));
            Assert.AreEqual(0f, scene.bodies.Mass[0].momentMass.w, "static");
            ContactTests.AssertNear(terrain.BoundingSize, scene.bodies.Shape[0].sizeFriction.xyz, 1e-6f, "size");
            Assert.AreSame(terrain, scene.bodies.Heightfield);
            Assert.Throws<ArgumentException>(() =>
            {
                BodyDescriptor d = BodyDescriptor.Heightfield(terrain, float3.zero);
                d.sphere = true;
                new BodyEditQueue(4).Spawn(d);
            });
        }

        // ---- the narrow phase, by hand --------------------------------------------------------------------------------

        static CpuContacts Narrowphase(IList<BodyDescriptor> bodies, out ConstraintRecord[] records)
        {
            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            SceneArrays arrays = ConstraintTestScenes.FromDescriptors(bodies, Capacity);
            CpuContacts contacts = ContactTests.Oracle(arrays, out records);
            CpuPredict.Run(arrays.bodies, settings, arrays.bodyCount);
            contacts.Narrowphase(arrays.bodies, records, settings, arrays.bodyCount);
            return contacts;
        }

        static ConstraintRecord Contact(CpuContacts contacts, ConstraintRecord[] records, int a, int b, int k)
        {
            return records[contacts.ContactBase + (int)ContactLayout.PairIndex(a, b) * ContactLayout.MaxContactsPerPair + k];
        }

        static BodyDescriptor Flat() => BodyDescriptor.Heightfield(HeightfieldData.CreateFlat(10f, 10f, 1f), float3.zero);

        [Test]
        public void Oracle_ABoxOnFlatTerrain_HasTheContactsOfItsFourLowerCorners()
        {
            // The box (slot 1, A) is 5 cm into the terrain (slot 0, B).
            CpuContacts contacts = Narrowphase(new[] { Flat(), BodyDescriptor.Box(new float3(1f), 1f, new float3(0.3f, 0.45f, -0.2f)) }, out ConstraintRecord[] records);

            Assert.AreEqual(4u, contacts.PairCounts[(int)ContactLayout.PairIndex(1, 0)]);
            int[] keys = { 0, 1, 4, 5 }; // the corners with the -y bit: bit 0 = +x, bit 1 = +y, bit 2 = +z
            for (int k = 0; k < 4; k++)
            {
                ConstraintRecord c = Contact(contacts, records, 1, 0, k);
                Assert.AreEqual(keys[k], (int)c.ident.w, "feature key " + k + " is the corner index");
                ContactTests.AssertNear(new float3(0f, 1f, 0f), c.c0Ang.xyz, Tolerance, "normal (from B to A)");
                Assert.AreEqual(-0.05f + ContactLayout.CollisionMargin, c.c0Lin.x, Tolerance, "normal row of C0");
                Assert.AreEqual(0f, c.c0Lin.y, Tolerance, "no tangential error for a new contact");
                Assert.AreEqual(0f, c.c0Lin.z, Tolerance, "no tangential error for a new contact");
                Assert.AreEqual(0f, c.anchorB.y, Tolerance, "the anchor on the terrain is on the surface (the terrain's frame is the world frame here)");
            }
        }

        [Test]
        public void Oracle_ASphereOnASlope_ContactsAlongTheNormalUnderIt()
        {
            // The terrain rises by 0.5 per meter along x. The sphere (slot 1, A, radius 0.5) is above x = 0, its center 0.5 up: 0.447 from the plane of the slope.
            CpuContacts contacts = Narrowphase(new[] { BodyDescriptor.Heightfield(Ramp(0.5f), float3.zero), BodyDescriptor.Sphere(0.5f, 1f, new float3(0f, 0.5f, 0.3f)) }, out ConstraintRecord[] records);

            Assert.AreEqual(1u, contacts.PairCounts[(int)ContactLayout.PairIndex(1, 0)]);
            ConstraintRecord c = Contact(contacts, records, 1, 0, 0);
            float3 n = math.normalize(new float3(-0.5f, 1f, 0f));
            float distance = n.y * 0.5f;
            Assert.AreEqual(ContactLayout.SphereFeature, (int)c.ident.w);
            ContactTests.AssertNear(n, c.c0Ang.xyz, Tolerance, "normal (from B to A)");
            Assert.AreEqual(distance - 0.5f + ContactLayout.CollisionMargin, c.c0Lin.x, Tolerance, "normal row of C0");
            ContactTests.AssertNear(-n * 0.5f, c.anchorA.xyz, Tolerance, "anchor on the sphere");
        }

        [Test]
        public void Oracle_ASphereBeyondTheSurfaceOrTheGrid_HasNoContact_AndOneBelowIsPushedOut()
        {
            CpuContacts contacts = Narrowphase(new[]
            {
                Flat(),
                BodyDescriptor.Sphere(0.5f, 1f, new float3(0f, 0.6f, 0f)),   // 1 above the surface
                BodyDescriptor.Sphere(0.5f, 1f, new float3(30f, 0.1f, 0f)),  // 2 beside the grid
                BodyDescriptor.Sphere(0.5f, 1f, new float3(2f, -3f, 0f)),    // 3 far below the surface: the terrain has no bottom
            }, out ConstraintRecord[] records);

            Assert.AreEqual(0u, contacts.PairCounts[(int)ContactLayout.PairIndex(1, 0)]);
            Assert.AreEqual(0u, contacts.PairCounts[(int)ContactLayout.PairIndex(2, 0)]);
            Assert.AreEqual(1u, contacts.PairCounts[(int)ContactLayout.PairIndex(3, 0)]);
            ConstraintRecord c = Contact(contacts, records, 3, 0, 0);
            ContactTests.AssertNear(new float3(0f, 1f, 0f), c.c0Ang.xyz, Tolerance, "pushed up");
            Assert.AreEqual(-3.5f + ContactLayout.CollisionMargin, c.c0Lin.x, Tolerance, "3.5 m of penetration");
        }

        [Test]
        public void Oracle_ABoxBelowTheSurface_HasEightContacts_AndABoxThatTouchesNothingHasNone()
        {
            CpuContacts contacts = Narrowphase(new[]
            {
                Flat(),
                BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, -1f, 0f)),  // 1 under the surface
                BodyDescriptor.Box(new float3(1f), 1f, new float3(3f, 0.6f, 0f)), // 2 above it
            }, out ConstraintRecord[] records);

            Assert.AreEqual(8u, contacts.PairCounts[(int)ContactLayout.PairIndex(1, 0)]);
            for (int k = 0; k < 8; k++)
                Assert.AreEqual(k, (int)Contact(contacts, records, 1, 0, k).ident.w);
            Assert.AreEqual(0u, contacts.PairCounts[(int)ContactLayout.PairIndex(2, 0)]);
        }

        [Test]
        public void Oracle_TheTerrainAsBodyA_GivesTheNormalFromTheSphereToTheTerrain()
        {
            // The slot order decides A and B: a static terrain in slot 1 is body A, with the box in slot 0.
            CpuContacts contacts = Narrowphase(new[] { BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, 0.45f, 0f)), Flat() }, out ConstraintRecord[] records);

            Assert.AreEqual(4u, contacts.PairCounts[(int)ContactLayout.PairIndex(1, 0)]);
            ConstraintRecord c = Contact(contacts, records, 1, 0, 0);
            ContactTests.AssertNear(new float3(0f, -1f, 0f), c.c0Ang.xyz, Tolerance, "normal (from B, the box, to A, the terrain)");
            Assert.AreEqual(-0.05f + ContactLayout.CollisionMargin, c.c0Lin.x, Tolerance);
        }

        // ---- the GPU against the oracle -------------------------------------------------------------------------------

        static void RequireCompute()
        {
            if (!SystemInfo.supportsComputeShaders)
                Assert.Ignore("Compute shaders are not supported on this device.");
        }

        [Test]
        public void Gpu_Narrowphase_MatchesTheOracle_OnABumpyTurnedTerrain()
        {
            RequireCompute();
            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            // A terrain turned about y and tilted a little: every frame change is tested.
            List<BodyDescriptor> bodies = BumpyScene(11, quaternion.Euler(math.radians(4f), math.radians(25f), math.radians(-3f)));
            SceneArrays arrays = ConstraintTestScenes.FromDescriptors(bodies, Capacity);
            CpuContacts contacts = ContactTests.Oracle(arrays, out ConstraintRecord[] oracleRecords);

            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var constraints = new AvbdConstraintBuffers(buffers, 4, null, ContactSlots))
            {
                foreach (BodyDescriptor d in bodies)
                    buffers.Spawn(d);
                buffers.ApplyEdits();
                var gpu = new AvbdSolver(buffers, settings, null, constraints);
                constraints.Rebuild();

                int terrainContacts = 0;
                for (int round = 0; round < 3; round++)
                {
                    gpu.DispatchBroadphase();
                    gpu.DispatchPredict();
                    constraints.PrepareContacts();
                    gpu.DispatchNarrowphase();

                    CpuPredict.Run(arrays.bodies, settings, arrays.bodyCount);
                    contacts.Narrowphase(arrays.bodies, oracleRecords, settings, arrays.bodyCount);

                    ContactSnapshot snapshot = constraints.ReadContacts();
                    ConstraintRecord[] records = constraints.ReadContactRecords();
                    Assert.AreEqual(0, snapshot.DuplicatePairs, "round " + round + ": a pair holds two slots");
                    Assert.AreEqual(0, snapshot.Overflow, "round " + round + ": the pool ran out of slots");

                    int oraclePairs = 0;
                    for (int a = 1; a < arrays.bodyCount; a++)
                        for (int b = 0; b < a; b++)
                        {
                            int pair = (int)ContactLayout.PairIndex(a, b);
                            string what = "round " + round + " pair (" + a + ", " + b + ")";
                            Assert.AreEqual(contacts.PairCounts[pair], snapshot.CountOf(a, b), what + " contact count");
                            if (contacts.PairCounts[pair] == 0u)
                                continue;

                            oraclePairs++;
                            int slot = snapshot.SlotOf(a, b);
                            for (int k = 0; k < (int)contacts.PairCounts[pair]; k++)
                            {
                                ConstraintRecord expected = oracleRecords[contacts.ContactBase + pair * ContactLayout.MaxContactsPerPair + k];
                                // A terrain contact comes from a filtered sample, whose last bits are up to the GPU.
                                ContactTests.AssertRecordNear(expected, records[slot * ContactLayout.MaxContactsPerPair + k], b == 0 ? 1e-3f : Tolerance, what + " contact " + k);
                                if (b == 0)
                                    terrainContacts++;
                            }
                        }
                    Assert.AreEqual(oraclePairs, snapshot.SlotsWithContacts, "round " + round + ": the GPU has manifolds the oracle does not");
                }
                Assert.GreaterOrEqual(terrainContacts, 3 * 20, "the scene must make many terrain contacts in every round, or nothing was tested");
            }
        }

        static CpuBodyArrays ReadBodies(AvbdBodyBuffers buffers)
        {
            var bodies = new CpuBodyArrays(buffers.Capacity);
            buffers.ApplyEdits();
            buffers.State.GetData(bodies.State);
            buffers.Mass.GetData(bodies.Mass);
            buffers.Shape.GetData(bodies.Shape);
            buffers.Meta.GetData(bodies.Meta);
            buffers.Flags.GetData(bodies.Flags);
            bodies.Heightfield = buffers.HeightfieldTerrain;
            return bodies;
        }

        static SortedSet<ulong> ToSet(PairRecord[] pairs)
        {
            var set = new SortedSet<ulong>();
            foreach (PairRecord pair in pairs)
                set.Add(CpuBroadphase.Key(pair));
            return set;
        }

        [Test]
        public void Gpu_Broadphase_MatchesTheOracle_AndHasNoPairWithTheTerrain()
        {
            RequireCompute();
            AvbdShaderSet set = AvbdShaderSet.Load();
            Assert.IsNotNull(set?.Broadphase, "The AvbdShaderSet has no broadphase shader.");

            foreach (int seed in new[] { 3, 4, 5 })
            {
                List<BodyDescriptor> bodies = BumpyScene(seed, seed == 3 ? quaternion.identity : quaternion.Euler(math.radians(6f), math.radians(40f), math.radians(-5f)));
                using (var buffers = new AvbdBodyBuffers(Capacity))
                using (var broadphase = new AvbdBroadphase(set.Broadphase, Capacity, 1 << 12, 1 << 12))
                {
                    foreach (BodyDescriptor d in bodies)
                        buffers.Spawn(d);

                    broadphase.Run(buffers, null);
                    CpuBodyArrays held = ReadBodies(buffers);
                    PairRecord[] pairs = broadphase.ReadPairs();
                    SortedSet<ulong> expected = CpuBroadphase.Pairs(held, buffers.HighWaterMark, new ConstraintRecord[0], 0);
                    SortedSet<ulong> got = ToSet(pairs);

                    Assert.IsTrue(expected.SetEquals(got), "seed " + seed + ": expected " + expected.Count + " pairs, got " + got.Count);
                    foreach (PairRecord pair in pairs)
                        Assert.IsTrue(pair.BodyA != 0u && pair.BodyB != 0u, "seed " + seed + " pair (" + pair.BodyA + ", " + pair.BodyB + "): the terrain is not in the broadphase");
                    Assert.AreEqual(CpuBroadphase.Classification(held, buffers.HighWaterMark).LargeCount, broadphase.ReadClassification().LargeCount, "seed " + seed + ": the terrain is not a large body either");
                }
            }
        }

        [Test]
        public void Gpu_Broadphase_TheTerrainIsNotInTheBroadphase_EvenWhenItIsHalfOfTheBodies()
        {
            RequireCompute();
            AvbdShaderSet set = AvbdShaderSet.Load();
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var broadphase = new AvbdBroadphase(set.Broadphase, Capacity, 1 << 10, 1 << 10))
            {
                buffers.Spawn(Flat());
                buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, 0.45f, 0f)));

                broadphase.Run(buffers, null);
                Assert.AreEqual(0, broadphase.ReadPairs().Length, "the box touches the terrain only, which the heightfield stage handles");
                Assert.AreEqual(0, broadphase.ReadClassification().LargeCount);
            }
        }

        [Test]
        public void Oracle_HeightfieldCandidates_CoverEveryBodyThatTouchesTheTerrain_AndDropTheOnesHighAbove()
        {
            List<BodyDescriptor> bodies = BumpyScene(11, quaternion.Euler(math.radians(4f), math.radians(25f), math.radians(-3f)));
            SceneArrays arrays = ConstraintTestScenes.FromDescriptors(bodies, Capacity);
            CpuContacts contacts = ContactTests.Oracle(arrays, out ConstraintRecord[] oracleRecords);
            // The candidates come from the poses before the predict, the contacts from the start-of-step poses it stores.
            SortedSet<int> candidates = CpuBroadphase.HeightfieldCandidates(arrays.bodies, arrays.bodyCount, new ConstraintRecord[0], 0);
            CpuPredict.Run(arrays.bodies, AvbdSolverSettings.Default, arrays.bodyCount);
            contacts.Narrowphase(arrays.bodies, oracleRecords, AvbdSolverSettings.Default, arrays.bodyCount);

            int touching = 0;
            int solved = 0;
            for (int a = 1; a < arrays.bodyCount; a++)
            {
                if (arrays.bodies.Mass[a].momentMass.w > 0f)
                    solved++;
                if (contacts.PairCounts[(int)ContactLayout.PairIndex(a, 0)] > 0u)
                {
                    touching++;
                    Assert.IsTrue(candidates.Contains(a), "body " + a + " touches the terrain and must be a candidate");
                }
            }
            Assert.Greater(touching, 5);
            Assert.Less(candidates.Count, solved, "bodies high above the surface must be dropped");
        }

        // ---- the ray cast ---------------------------------------------------------------------------------------------

        static float Cast(AvbdRaycaster raycaster, float3 origin, float3 direction, float max)
        {
            raycaster.DispatchCast(origin, direction, max);
            var bits = new uint[AvbdRaycaster.ResultWords];
            raycaster.ResultBuffer.GetData(bits);
            return bits[0] == math.asuint(max) ? float.NaN : math.asfloat(bits[0]);
        }

        [Test]
        public void Gpu_Cast_HitsTheSurface_StartsInsideAtZero_AndMissesBesideTheGrid()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var raycaster = new AvbdRaycaster(buffers))
            {
                buffers.Spawn(BodyDescriptor.Heightfield(Ramp(0.5f), float3.zero));

                Assert.AreEqual(4.25f, Cast(raycaster, new float3(1.5f, 5f, 0.3f), new float3(0f, -1f, 0f), 100f), 1e-4f, "straight down onto the slope (height 0.75 there)");
                Assert.AreEqual(0f, Cast(raycaster, new float3(1.5f, -1f, 0.3f), new float3(0f, -1f, 0f), 100f), 1e-6f, "a ray that starts below the surface is inside");
                Assert.AreEqual(6.4f, Cast(raycaster, new float3(-6f, 0.2f, 0.3f), new float3(1f, 0f, 0f), 100f), 1e-3f, "along x from outside the grid, into the slope at x = 0.4");
                Assert.IsTrue(float.IsNaN(Cast(raycaster, new float3(6f, 5f, 0f), new float3(0f, -1f, 0f), 100f)), "beside the grid");
                Assert.IsTrue(float.IsNaN(Cast(raycaster, new float3(1.5f, 5f, 0.3f), new float3(0f, 1f, 0f), 100f)), "pointing away");
                Assert.IsTrue(float.IsNaN(Cast(raycaster, new float3(1.5f, 5f, 0.3f), new float3(0f, -1f, 0f), 4f)), "the surface is 4.25 away and the ray reaches 4");
            }
        }

        [Test]
        public void Gpu_Cast_FindsTheSameSurfaceAsTheSamplingOfTheTerrain_OnABumpyTurnedTerrain()
        {
            RequireCompute();
            HeightfieldData terrain = Bumpy();
            quaternion turn = quaternion.Euler(math.radians(5f), math.radians(30f), 0f);
            float3 position = new float3(2f, 0.5f, -1f);
            BodyDescriptor body = BodyDescriptor.Heightfield(terrain, position);
            body.rotation = turn;

            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var raycaster = new AvbdRaycaster(buffers))
            {
                buffers.Spawn(body);
                var rng = new System.Random(21);
                int hits = 0;
                for (int n = 0; n < 60; n++)
                {
                    // A ray from above the terrain (in its frame) toward a point of it, so that most of them hit.
                    float3 target = new float3(Range(rng, -9f, 9f), 0f, Range(rng, -9f, 9f));
                    float3 originLocal = target + new float3(Range(rng, -4f, 4f), 4f, Range(rng, -4f, 4f));
                    float3 directionLocal = math.normalize(target - originLocal);
                    float3 origin = position + math.mul(turn, originLocal);
                    float3 direction = math.mul(turn, directionLocal);

                    // The first point where the ray is below the surface, by stepping and then bisecting.
                    float expected = float.NaN;
                    float previous = 0f;
                    for (float t = 0f; t < 30f; t += 0.002f)
                    {
                        float3 p = originLocal + directionLocal * t;
                        if (terrain.TrySample(p.x, p.z, out float h, out _) && p.y <= h)
                        {
                            float lo = previous, hi = t;
                            for (int i = 0; i < 30; i++)
                            {
                                float mid = 0.5f * (lo + hi);
                                float3 q = originLocal + directionLocal * mid;
                                if (terrain.TrySample(q.x, q.z, out float hq, out _) && q.y <= hq)
                                    hi = mid;
                                else
                                    lo = mid;
                            }
                            expected = hi;
                            break;
                        }
                        previous = t;
                    }

                    float got = Cast(raycaster, origin, direction, 100f);
                    if (float.IsNaN(expected))
                    {
                        Assert.IsTrue(float.IsNaN(got), "ray " + n + ": the surface is not hit, but the GPU found " + got);
                        continue;
                    }
                    hits++;
                    Assert.AreEqual(expected, got, 0.01f, "ray " + n);
                }
                Assert.Greater(hits, 40, "most rays must hit, or nothing was tested");
            }
        }

        // ---- the solver on terrain ------------------------------------------------------------------------------------

        static void StepMany(AvbdSolver solver, int steps)
        {
            for (int i = 0; i < steps; i++)
                solver.Step();
        }

        [Test]
        public void Gpu_Step_ABoxAndASphereComeToRestOnFlatTerrain()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var constraints = new AvbdConstraintBuffers(buffers, 4, null, ContactSlots))
            {
                buffers.Spawn(Flat());
                BodyHandle box = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(-2f, 2f, 0f)));
                BodyHandle ball = buffers.Spawn(BodyDescriptor.Sphere(0.5f, 1f, new float3(2f, 2.5f, 0.5f)));
                var solver = new AvbdSolver(buffers, AvbdSolverSettings.Default, null, constraints);

                StepMany(solver, 240);

                var state = new BodyStateRecord[Capacity];
                var motion = new BodyMotionRecord[Capacity];
                buffers.State.GetData(state);
                buffers.Motion.GetData(motion);
                Assert.AreEqual(0.5f, state[box.Slot].position.y, 0.03f, "the box rests on its face");
                Assert.AreEqual(0.5f, state[ball.Slot].position.y, 0.03f, "the sphere rests on its radius");
                Assert.Less(math.length(motion[box.Slot].linearVel.xyz), 0.05f);
                Assert.Less(math.length(motion[ball.Slot].linearVel.xyz), 0.05f);
                Assert.AreEqual(0, constraints.ReadSolveFailures());
            }
        }

        [Test]
        public void Gpu_Step_ABoxLyingOnAGentleSlope_StaysWhereItIs()
        {
            // 0.2 m per meter is 11 degrees; the friction (0.5 for both) holds a box up to 27 degrees.
            RequireCompute();
            const float slope = 0.2f;
            float angle = math.atan(slope);
            float3 normal = math.normalize(new float3(-slope, 1f, 0f));
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var constraints = new AvbdConstraintBuffers(buffers, 4, null, ContactSlots))
            {
                buffers.Spawn(BodyDescriptor.Heightfield(Ramp(slope), float3.zero));
                BodyDescriptor d = BodyDescriptor.Box(new float3(1f), 1f, normal * 0.52f);
                d.rotation = quaternion.RotateZ(angle);
                BodyHandle box = buffers.Spawn(d);
                var solver = new AvbdSolver(buffers, AvbdSolverSettings.Default, null, constraints);

                StepMany(solver, 180);

                var state = new BodyStateRecord[Capacity];
                buffers.State.GetData(state);
                float3 p = state[box.Slot].position.xyz;
                Assert.Less(math.length(p - normal * 0.5f), 0.15f, "within 15 cm of where it was put (on the slope, half a meter along its normal)");
            }
        }

        // ---- the ground's region of the manifold pool -----------------------------------------------------------------

        // One step of stage B, P and N, as the narrow phase test above.
        static ContactSnapshot Collide(AvbdSolver solver, AvbdConstraintBuffers constraints)
        {
            solver.DispatchBroadphase();
            solver.DispatchPredict();
            constraints.PrepareContacts();
            solver.DispatchNarrowphase();
            return constraints.ReadContacts();
        }

        [Test]
        public void Gpu_GroundContacts_TakeSlotsOfTheirOwnRegion_AndGiveThemBack()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var constraints = new AvbdConstraintBuffers(buffers, 4, null, 16, 0, 8))
            {
                BodyHandle terrain = buffers.Spawn(Flat());
                BodyHandle lower = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, 0.45f, 0f)));
                BodyHandle upper = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(0f, 1.4f, 0f)));
                var solver = new AvbdSolver(buffers, AvbdSolverSettings.Default, null, constraints);
                constraints.Rebuild();

                ContactSnapshot two = Collide(solver, constraints);
                Assert.AreEqual(16, two.SlotOf(lower.Slot, terrain.Slot), "the ground's region starts after the slots of the pairs of bodies");
                Assert.Less(two.SlotOf(upper.Slot, lower.Slot), 16);
                Assert.GreaterOrEqual(two.SlotOf(upper.Slot, lower.Slot), 0);
                Assert.AreEqual(1, two.HighWater);
                Assert.AreEqual(1, two.GroundHighWater);
                Assert.AreEqual(15, two.FreeSlots);
                Assert.AreEqual(7, two.GroundFreeSlots);
                Assert.AreEqual(4u, two.CountOf(lower.Slot, terrain.Slot));

                ContactSnapshot again = Collide(solver, constraints);
                Assert.AreEqual(16, again.SlotOf(lower.Slot, terrain.Slot), "the manifold keeps its slot");
                Assert.AreEqual(7, again.GroundFreeSlots);
                Assert.AreEqual(0, again.DuplicatePairs);

                buffers.Remove(lower);
                ContactSnapshot removed = Collide(solver, constraints);
                Assert.AreEqual(0, removed.UsedSlots);
                Assert.AreEqual(16, removed.FreeSlots);
                Assert.AreEqual(8, removed.GroundFreeSlots);
                Assert.AreEqual(0, removed.Overflow);
            }
        }

        [Test]
        public void Gpu_GroundContacts_WithAFullRegion_AreCountedAndTakeTheSlotWhenItIsFree()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(Capacity))
            using (var constraints = new AvbdConstraintBuffers(buffers, 4, null, 16, 0, 1))
            {
                BodyHandle terrain = buffers.Spawn(Flat());
                BodyHandle a = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(-2f, 0.45f, 0f)));
                BodyHandle b = buffers.Spawn(BodyDescriptor.Box(new float3(1f), 1f, new float3(2f, 0.45f, 0f)));
                var solver = new AvbdSolver(buffers, AvbdSolverSettings.Default, null, constraints);
                constraints.Rebuild();

                ContactSnapshot full = Collide(solver, constraints);
                Assert.AreEqual(1, full.UsedSlots, "one of the two boxes has the only slot");
                Assert.AreEqual(1, full.Overflow);
                Assert.AreEqual(16, full.FreeSlots, "the ground does not take the slots of the pairs of bodies");

                BodyHandle held = full.SlotOf(a.Slot, terrain.Slot) >= 0 ? a : b;
                BodyHandle other = held.Slot == a.Slot ? b : a;
                buffers.Remove(held);
                ContactSnapshot next = Collide(solver, constraints);
                Assert.AreEqual(16, next.SlotOf(other.Slot, terrain.Slot));
                Assert.AreEqual(1, next.UsedSlots);
            }
        }

        [Test]
        public void Gpu_OnlyOneHeightfieldAtATime_AndItsShapeIsNotEditable_AndItCanBeReplaced()
        {
            RequireCompute();
            using (var buffers = new AvbdBodyBuffers(Capacity))
            {
                BodyHandle first = buffers.Spawn(Flat());
                Assert.IsTrue(first.IsValid);
                Assert.AreEqual(first, buffers.HeightfieldBody);
                Assert.Throws<InvalidOperationException>(() => buffers.Spawn(Flat()));
                Assert.IsFalse(buffers.SetShape(first, new float3(1f), 1f), "the shape of a terrain cannot be edited");
                Assert.IsFalse(buffers.SetRadius(first, 1f, 1f));

                Assert.IsTrue(buffers.Remove(first));
                Assert.IsNull(buffers.HeightfieldTerrain);
                BodyHandle second = buffers.Spawn(BodyDescriptor.Heightfield(Bumpy(), float3.zero));
                Assert.IsTrue(second.IsValid);
                Assert.AreEqual(41, buffers.Heightfield.width);
                Assert.AreEqual(51, buffers.Heightfield.height);
            }
        }
    }
}
