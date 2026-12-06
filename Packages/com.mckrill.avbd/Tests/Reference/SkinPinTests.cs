using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;
using UnityEngine;
using McKrill.Avbd.Reference;

namespace McKrill.Avbd.Tests
{
    /// <summary>
    /// The pin constraint and the skinning kernel. The oracles are checked by hand (a closed-form solution of one body, the force limit, a target that moves, an explosion that still moves
    /// a pinned voxel), and the GPU kernels are checked against the oracles.
    /// </summary>
    public class SkinPinTests
    {
        const float Dt = 1f / 60f;

        // ---- a scene of boxes and pins on the CPU --------------------------------------------------------------

        sealed class Scene
        {
            public CpuBodyArrays bodies;
            public ConstraintRecord[] constraints;
            public int constraintCount;
            public int bodyCount;
            public ConstraintTopology topology;
            public List<BodyDescriptor> descriptors = new List<BodyDescriptor>();

            public float3 Position(int slot) => bodies.State[slot].position.xyz;
            public quaternion Rotation(int slot) => new quaternion(bodies.State[slot].rotation);
            public float Mass(int slot) => bodies.Mass[slot].momentMass.w;
        }

        static Scene MakeScene(List<BodyDescriptor> descriptors, ConstraintRecord[] constraints)
        {
            var scene = new Scene
            {
                bodies = new CpuBodyArrays(64),
                constraints = constraints,
                constraintCount = constraints.Length,
                bodyCount = descriptors.Count,
                descriptors = descriptors,
            };
            var queue = new BodyEditQueue(64);
            var commands = new List<EditCommand>();
            foreach (BodyDescriptor d in descriptors)
                queue.Spawn(d);
            queue.Drain(commands);
            scene.bodies.Apply(commands);

            var solved = new bool[scene.bodyCount];
            for (int s = 0; s < scene.bodyCount; s++)
            {
                uint flags = scene.bodies.Flags[s];
                solved[s] = (flags & ((uint)BodyFlags.Free | (uint)BodyFlags.Kinematic)) == 0u && scene.bodies.Mass[s].momentMass.w > 0f;
            }
            scene.topology = new ConstraintTopology();
            scene.topology.Build(constraints, constraints.Length, solved, scene.bodyCount);
            Array.Copy(scene.topology.Ranges, scene.bodies.Range, scene.bodyCount);
            return scene;
        }

        static Scene OneVoxel(ConstraintRecord pin, float3 position)
        {
            return MakeScene(new List<BodyDescriptor> { BodyDescriptor.Box(new float3(1f), 1f, position) }, new[] { pin });
        }

        static AvbdSolverSettings Settings(float3 gravity, int iterations)
        {
            AvbdSolverSettings s = AvbdSolverSettings.Default;
            s.dt = Dt;
            s.gravity = gravity;
            s.iterations = iterations;
            return s;
        }

        // One step in the order of AvbdSolver.Step, with explosions in the predict stage.
        static void Step(Scene scene, in AvbdSolverSettings settings, CpuExplosion[] explosions = null, int explosionCount = 0)
        {
            CpuPredict.Run(scene.bodies, settings, scene.bodyCount, explosions, explosionCount);
            CpuConstraintInit.Run(scene.bodies, scene.constraints, scene.constraintCount, settings);
            for (int it = 0; it < settings.iterations; it++)
            {
                Assert.AreEqual(0, CpuPrimal.Sweep(scene.bodies, scene.constraints, scene.topology, settings), "no solve may fail");
                CpuDual.Run(scene.bodies, scene.constraints, scene.constraintCount, settings);
            }
            CpuVelocity.Run(scene.bodies, settings, scene.bodyCount);
        }

        static float AngleBetween(quaternion a, quaternion b) => 2f * math.acos(math.min(1f, math.abs(math.dot(a.value, b.value))));

        // ---- the pin, by hand ---------------------------------------------------------------------------------------

        [Test]
        public void Oracle_APinMovesABodyTowardItsTarget_ByTheClosedFormOfOneSweep()
        {
            // No gravity, no velocity: the predicted pose is the start pose. One body, one linear row: (m / dt^2) (x - x0) + k (x - t) = 0, so x = k t / (m / dt^2 + k).
            const float k = 600f;
            Scene scene = OneVoxel(ConstraintRecordFactory.Pin(0u, k, float.PositiveInfinity, 0f, 0f, new float3(1f, 0f, 0f), quaternion.identity), float3.zero);
            float m = scene.Mass(0);
            Step(scene, Settings(float3.zero, 1));

            float expected = k / (m / (Dt * Dt) + k);
            Assert.AreEqual(expected, scene.Position(0).x, 1e-5f);
            Assert.AreEqual(0f, scene.Position(0).y, 1e-6f);
            Assert.AreEqual(0f, scene.Position(0).z, 1e-6f);
            Assert.AreEqual(0f, AngleBetween(scene.Rotation(0), quaternion.identity), 1e-5f, "a pin with no angular stiffness leaves the rotation alone");
        }

        [Test]
        public void Oracle_TheForceLimitCutsThePull_AndTheMatrixIsTheSecantStiffness()
        {
            // The pull k * d = 600 N is cut to 100 N, so the row adds 100 / d = 100 to the matrix instead of 600: dx = 100 / (m / dt^2 + 100).
            const float k = 600f;
            const float limit = 100f;
            Scene scene = OneVoxel(ConstraintRecordFactory.Pin(0u, k, limit, 0f, 0f, new float3(1f, 0f, 0f), quaternion.identity), float3.zero);
            float m = scene.Mass(0);
            Step(scene, Settings(float3.zero, 1));

            Assert.AreEqual(limit / (m / (Dt * Dt) + limit), scene.Position(0).x, 1e-5f);
        }

        [Test]
        public void Oracle_APinBelowTheLimitActsAsASpring_AndAboveItTheForceStopsGrowing()
        {
            // Within the limit the force is k d: the same body at half the distance has half the force (the closed form of one sweep: x = k t / (m / dt^2 + k) for every t).
            Scene near = OneVoxel(ConstraintRecordFactory.Pin(0u, 300f, 1000f, 0f, 0f, new float3(0.5f, 0f, 0f), quaternion.identity), float3.zero);
            Scene far = OneVoxel(ConstraintRecordFactory.Pin(0u, 300f, 1000f, 0f, 0f, new float3(1f, 0f, 0f), quaternion.identity), float3.zero);
            Step(near, Settings(float3.zero, 1));
            Step(far, Settings(float3.zero, 1));
            Assert.AreEqual(2f * near.Position(0).x, far.Position(0).x, 1e-5f, "below the limit the pull is proportional to the distance");

            // Above it, a target 10 times as far pulls (almost) as hard: the first-sweep move at 10 m is the one of a force of 50 N.
            Scene limited = OneVoxel(ConstraintRecordFactory.Pin(0u, 300f, 50f, 0f, 0f, new float3(10f, 0f, 0f), quaternion.identity), float3.zero);
            Scene limitedFar = OneVoxel(ConstraintRecordFactory.Pin(0u, 300f, 50f, 0f, 0f, new float3(100f, 0f, 0f), quaternion.identity), float3.zero);
            Step(limited, Settings(float3.zero, 1));
            Step(limitedFar, Settings(float3.zero, 1));
            float m = limited.Mass(0);
            float massTerm = m / (Dt * Dt);
            Assert.AreEqual(50f / (massTerm + 50f / 10f), limited.Position(0).x, 1e-5f);
            Assert.AreEqual(50f / (massTerm + 50f / 100f), limitedFar.Position(0).x, 1e-5f);
        }

        [Test]
        public void Oracle_TheForceLimitDecidesWhetherAPinCanHoldTheWeightOfAVoxel()
        {
            // A voxel of mass 1 weighs 10 N. A pin that can pull with 5 N lets it fall; one that can pull with 50 N holds it, and it sags by m g / k.
            const float k = 1e4f;
            Scene weak = OneVoxel(ConstraintRecordFactory.Pin(0u, k, 5f, 0f, 0f, float3.zero, quaternion.identity), float3.zero);
            Scene strong = OneVoxel(ConstraintRecordFactory.Pin(0u, k, 50f, 0f, 0f, float3.zero, quaternion.identity), float3.zero);
            AvbdSolverSettings settings = Settings(new float3(0f, -10f, 0f), 10);
            for (int i = 0; i < 120; i++)
            {
                Step(weak, settings);
                Step(strong, settings);
            }
            Assert.Less(weak.Position(0).y, -1.5f, "5 N cannot hold 10 N: the voxel falls");
            Assert.AreEqual(-10f / k, strong.Position(0).y, 5e-3f, "50 N holds it, at the sag of a spring");
        }

        [Test]
        public void Oracle_TheAngularRowTurnsABodyTheShortWayToItsTarget()
        {
            // The target is 0.4 rad about z, written as the quaternion with a negative w (the same rotation): the body must turn 0.4 rad one way, not 2 pi - 0.4 the other.
            quaternion target = quaternion.AxisAngle(new float3(0f, 0f, 1f), 0.4f);
            ConstraintRecord pin = ConstraintRecordFactory.Pin(0u, 0f, 0f, 400f, float.PositiveInfinity, float3.zero, new quaternion(-target.value));
            Scene scene = OneVoxel(pin, float3.zero);
            AvbdSolverSettings settings = Settings(float3.zero, 5);
            float before = AngleBetween(scene.Rotation(0), target);
            for (int i = 0; i < 60; i++)
                Step(scene, settings);
            Assert.AreEqual(0.4f, before, 1e-5f);
            Assert.Less(AngleBetween(scene.Rotation(0), target), 0.01f, "the body ends at the target");
            Assert.Greater(scene.Rotation(0).value.z * target.value.z, 0f, "and on the same side of the double cover as it started on");
        }

        [Test]
        public void Oracle_APinHasNoSecondBody_AndLeavesTheBodiesItDoesNotNameAlone()
        {
            // Two bodies, a pin on the first only. The second falls as if there were no pin, and the pin makes no edge: the two have the same color.
            var bodies = new List<BodyDescriptor>
            {
                BodyDescriptor.Box(new float3(1f), 1f, float3.zero),
                BodyDescriptor.Box(new float3(1f), 1f, new float3(5f, 0f, 0f)),
            };
            Scene scene = MakeScene(bodies, new[] { ConstraintRecordFactory.Pin(0u, 1000f, 0f, 0f, 0f, new float3(0f, 3f, 0f), quaternion.identity) });
            Assert.AreEqual(1, scene.topology.ColorCount, "a pin is a world pin: no edge, so one color");
            Assert.AreEqual(1u, scene.topology.Ranges[0].range.y, "the pinned body has the pin in its list");
            Assert.AreEqual(0u, scene.topology.Ranges[1].range.y, "the other has nothing");

            AvbdSolverSettings settings = Settings(new float3(0f, -10f, 0f), 10);
            Step(scene, settings);
            Assert.AreEqual(5f, scene.Position(1).x, 1e-6f);
            Assert.AreEqual(-10f * Dt * Dt, scene.Position(1).y, 1e-6f, "free fall, as without the pin");
            Assert.Greater(scene.Position(0).y, 0f, "the pinned body is pulled up toward its target");
        }

        // ---- the explosion still moves a pinned voxel -----------------------------------------------------------------

        // The largest distance from the target that a voxel reaches in `steps` steps after a blast next to it, with no gravity.
        static float BlastDisplacement(ConstraintRecord pin, int steps, out float finalDistance)
        {
            Scene scene = OneVoxel(pin, float3.zero);
            AvbdSolverSettings settings = Settings(float3.zero, 10);
            var blast = new[] { new CpuExplosion { center = new float3(-1f, 0f, 0f), radius = 3f, impulse = 10f, seed = 1u } };
            float largest = 0f;
            for (int i = 0; i < steps; i++)
            {
                Step(scene, settings, i == 0 ? blast : null, i == 0 ? 1 : 0);
                largest = math.max(largest, math.length(scene.Position(0) - pin.penaltyLin.xyz));
            }
            finalDistance = math.length(scene.Position(0) - pin.penaltyLin.xyz);
            return largest;
        }

        [Test]
        public void Oracle_AnExplosionStillMovesAPinnedVoxel_AndItComesBack()
        {
            ConstraintRecord noPin = ConstraintRecordFactory.Pin(0u, 0f, 0f, 0f, 0f, float3.zero, quaternion.identity); // both rows off: the same voxel with nothing tying it
            ConstraintRecord pin = ConstraintRecordFactory.Pin(0u, 2000f, 200f, 0f, 0f, float3.zero, quaternion.identity);

            float free = BlastDisplacement(noPin, 30, out _);
            float pinned = BlastDisplacement(pin, 30, out _);
            Assert.Greater(pinned, 0.03f, "the blast moves a voxel that is pinned (it gets 4.4 m/s from the blast, and the spring stops it within a few centimeters)");
            Assert.Less(pinned, free, "the pin holds it back");

            BlastDisplacement(pin, 400, out float settled);
            Assert.Less(settled, 0.02f, "and the pin brings it back to its target when the blast is over");
        }

        [Test]
        public void Oracle_ALowForceLimitLetsABlastCarryAVoxelAway()
        {
            // The same blast and the same stiffness: with a limit of 20 N the pin cannot stop the voxel within the distance where an unlimited one does.
            ConstraintRecord unlimited = ConstraintRecordFactory.Pin(0u, 2000f, float.PositiveInfinity, 0f, 0f, float3.zero, quaternion.identity);
            ConstraintRecord limited = ConstraintRecordFactory.Pin(0u, 2000f, 20f, 0f, 0f, float3.zero, quaternion.identity);
            float held = BlastDisplacement(unlimited, 60, out _);
            float carried = BlastDisplacement(limited, 60, out _);
            Assert.Greater(carried, 4f * held, "a 20 N pin lets the voxel go much farther than a pin that pulls as hard as it needs to");
        }

        // ---- skinning ------------------------------------------------------------------------------------------

        static SkinVoxelRecord Voxel(int pin, float3 rest, quaternion restRotation, int[] bones, float[] weights)
        {
            int Bone(int i) => i < bones.Length ? bones[i] : 0;
            uint2 packed = SkinVoxelRecord.PackBones(Bone(0), Bone(1), Bone(2), Bone(3));
            float4 w = float4.zero;
            for (int i = 0; i < weights.Length; i++)
                w[i] = weights[i];
            return new SkinVoxelRecord
            {
                ident = new uint4((uint)pin, packed.x, packed.y, (uint)bones.Length),
                weights = w,
                restPosition = new float4(rest, 0f),
                restRotation = restRotation.value,
            };
        }

        [Test]
        public void Skinning_OneBone_IsTheBoneMatrixTimesTheRestOffset()
        {
            quaternion turn = quaternion.AxisAngle(math.normalize(new float3(1f, 2f, -1f)), 0.9f);
            float3 move = new float3(3f, -1f, 2f);
            float4x4[] bones = { float4x4.identity, float4x4.TRS(move, turn, new float3(1f)) };
            quaternion restRotation = quaternion.AxisAngle(new float3(0f, 1f, 0f), 0.3f);
            float3 rest = new float3(0.5f, 0.25f, -0.75f);
            SkinVoxelRecord voxel = Voxel(0, rest, restRotation, new[] { 1 }, new[] { 1f });

            CpuSkinning.Target(voxel, bones, out float3 position, out quaternion rotation);
            float3 expected = math.rotate(turn, rest) + move;
            Assert.AreEqual(0f, math.length(expected - position), 1e-5f);
            Assert.AreEqual(0f, AngleBetween(math.mul(turn, restRotation), rotation), 1e-3f);
            Assert.GreaterOrEqual(rotation.value.w, 0f, "the target rotation has a non-negative w");
        }

        [Test]
        public void Skinning_ABoneWithAUniformScale_ScalesThePositionButNotTheRotation()
        {
            quaternion turn = quaternion.AxisAngle(new float3(0f, 0f, 1f), 0.5f);
            float4x4[] bones = { float4x4.TRS(new float3(1f, 0f, 0f), turn, new float3(2f)) };
            SkinVoxelRecord voxel = Voxel(0, new float3(1f, 0f, 0f), quaternion.identity, new[] { 0 }, new[] { 1f });
            CpuSkinning.Target(voxel, bones, out float3 position, out quaternion rotation);
            Assert.AreEqual(0f, math.length(math.rotate(turn, new float3(2f, 0f, 0f)) + new float3(1f, 0f, 0f) - position), 1e-5f);
            Assert.AreEqual(0f, AngleBetween(turn, rotation), 1e-3f);
        }

        [Test]
        public void Skinning_TwoBones_BlendThePositionAndTheRotation()
        {
            // Bone 0 stays, bone 1 turns 90 degrees about y and moves by (2, 0, 0). A voxel at the origin that they move half each: halfway in position, 45 degrees in rotation.
            quaternion quarter = quaternion.AxisAngle(new float3(0f, 1f, 0f), math.PI * 0.5f);
            float4x4[] bones = { float4x4.identity, float4x4.TRS(new float3(2f, 0f, 0f), quarter, new float3(1f)) };
            SkinVoxelRecord voxel = Voxel(0, float3.zero, quaternion.identity, new[] { 0, 1 }, new[] { 0.5f, 0.5f });
            CpuSkinning.Target(voxel, bones, out float3 position, out quaternion rotation);
            Assert.AreEqual(0f, math.length(position - new float3(1f, 0f, 0f)), 1e-5f);
            Assert.AreEqual(math.PI * 0.25f, AngleBetween(quaternion.identity, rotation), 1e-3f);

            // Weights 0.25 / 0.75 put it a quarter of the way for the position.
            voxel.weights = new float4(0.25f, 0.75f, 0f, 0f);
            CpuSkinning.Target(voxel, bones, out position, out _);
            Assert.AreEqual(1.5f, position.x, 1e-5f);
        }

        [Test]
        public void Skinning_TheQuaternionOfABasis_IsTheRotationOfTheBasis_InEveryBranch()
        {
            var rng = new System.Random(11);
            var rotations = new List<quaternion>
            {
                quaternion.identity,
                quaternion.AxisAngle(new float3(1f, 0f, 0f), math.PI),
                quaternion.AxisAngle(new float3(0f, 1f, 0f), math.PI),
                quaternion.AxisAngle(new float3(0f, 0f, 1f), math.PI),
            };
            for (int i = 0; i < 500; i++)
            {
                var axis = math.normalize(new float3((float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f) + 1e-3f);
                rotations.Add(quaternion.AxisAngle(axis, (float)rng.NextDouble() * 2f * math.PI));
            }
            foreach (quaternion q in rotations)
            {
                float3x3 m = new float3x3(q);
                quaternion back = CpuSkinning.QuaternionOfBasis(m.c0, m.c1, m.c2);
                Assert.AreEqual(1f, math.length(back.value), 1e-4f, "unit length");
                float3 v = new float3(0.3f, -0.8f, 0.5f);
                Assert.AreEqual(0f, math.length(math.rotate(q, v) - math.rotate(back, v)), 1e-4f);
            }
        }

        // ---- a target that moves ---------------------------------------------------------------------------------

        [Test]
        public void Oracle_APinnedVoxelFollowsASkeletonThatMovesAndTurns()
        {
            // One bone that moves 1 m/s in x and turns 1 rad/s about y; a voxel pinned 0.5 m from the bone's origin. After a while the voxel is where the skeleton puts it.
            float3 rest = new float3(0.5f, 0f, 0.25f);
            ConstraintRecord pin = ConstraintRecordFactory.Pin(0u, 5000f, float.PositiveInfinity, 2000f, float.PositiveInfinity, rest, quaternion.identity);
            Scene scene = OneVoxel(pin, rest);
            SkinVoxelRecord[] voxels = { Voxel(0, rest, quaternion.identity, new[] { 0 }, new[] { 1f }) };
            AvbdSolverSettings settings = Settings(float3.zero, 10);

            float4x4[] bones = new float4x4[1];
            float time = 0f;
            for (int i = 0; i < 240; i++)
            {
                time += Dt;
                bones[0] = float4x4.TRS(new float3(time, 0f, 0f), quaternion.AxisAngle(new float3(0f, 1f, 0f), time), new float3(1f));
                CpuSkinning.Run(voxels, 1, bones, scene.constraints);
                Step(scene, settings);
            }

            CpuSkinning.Target(voxels[0], bones, out float3 targetPosition, out quaternion targetRotation);
            Assert.AreEqual(0f, math.length(scene.Position(0) - targetPosition), 0.02f, "position");
            Assert.AreEqual(0f, AngleBetween(scene.Rotation(0), targetRotation), 0.02f, "rotation");
            Assert.Greater(targetPosition.x, 3f, "the skeleton has moved a long way");
        }

        // ---- GPU ---------------------------------------------------------------------------------------------

        static void RequireCompute()
        {
            if (!SystemInfo.supportsComputeShaders)
                Assert.Ignore("Compute shaders are not supported on this device.");
        }

        static quaternion RandomRotation(System.Random rng)
        {
            var axis = math.normalize(new float3((float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f) + 1e-3f);
            return quaternion.AxisAngle(axis, (float)rng.NextDouble() * 2f * math.PI);
        }

        [Test]
        public void Gpu_Skinning_MatchesTheOracle()
        {
            RequireCompute();
            const int boneCount = 6;
            const int voxelCount = 300;
            var rng = new System.Random(4);

            using (var buffers = new AvbdBodyBuffers(512))
            using (var constraints = new AvbdConstraintBuffers(buffers, 512))
            using (var pins = new AvbdSkeletonPins(constraints, boneCount, voxelCount,
                       new SkinPinSettings { linearStiffness = 100f, maxForce = 10f, angularStiffness = 10f, maxTorque = 1f }))
            {
                for (int i = 0; i < voxelCount; i++)
                {
                    BodyHandle body = buffers.Spawn(BodyDescriptor.Box(new float3(0.5f), 1f, new float3(i, 0f, 0f)));
                    int influences = 1 + i % 4;
                    var bones = new int[influences];
                    var weights = new float[influences];
                    for (int k = 0; k < influences; k++)
                    {
                        bones[k] = (i + 2 * k) % boneCount;
                        weights[k] = 0.1f + (float)rng.NextDouble();
                    }
                    float3 rest = new float3((float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble()) * 4f - 2f;
                    Assert.AreEqual(i, pins.AddVoxel(body, rest, RandomRotation(rng), bones, weights));
                }
                constraints.Rebuild();

                var matrices = new float4x4[boneCount];
                for (int b = 0; b < boneCount; b++)
                {
                    // Bones that turn alike, so that a blend of them stays a sensible rotation, and one with a uniform scale.
                    quaternion turn = math.slerp(quaternion.identity, RandomRotation(rng), 0.3f);
                    matrices[b] = float4x4.TRS(new float3((float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble()) * 6f - 3f, turn, new float3(b == 2 ? 1.5f : 1f));
                }
                pins.SetBoneMatrices(matrices);
                pins.Apply();

                var gpu = new ConstraintRecord[voxelCount];
                constraints.ReadRecords(gpu);
                for (int i = 0; i < voxelCount; i++)
                {
                    CpuSkinning.Target(pins.VoxelRecord(i), matrices, out float3 position, out quaternion rotation);
                    Assert.AreEqual(ConstraintKind.Pin, ConstraintFlagLayout.KindOf(gpu[i].ident.z), "voxel " + i + ": still a pin");
                    Assert.AreEqual(0f, math.length(gpu[i].penaltyLin.xyz - position), 1e-4f * math.max(1f, math.length(position)), "voxel " + i + " position");
                    Assert.Greater(math.abs(math.dot(gpu[i].penaltyAng, rotation.value)), 1f - 1e-5f, "voxel " + i + " rotation");
                    Assert.AreEqual(100f, gpu[i].anchorA.w, "the pin's own words are untouched");
                    Assert.AreEqual(10f, gpu[i].anchorA.x);
                }
            }
        }

        [Test]
        public void Gpu_APrimalSweepWithPinsAndSprings_MatchesTheOracle()
        {
            RequireCompute();
            const int count = 10;
            var rng = new System.Random(9);
            var descriptors = new List<BodyDescriptor>();
            var records = new List<ConstraintRecord>();
            for (int i = 0; i < count; i++)
            {
                BodyDescriptor d = BodyDescriptor.Box(new float3(1f), 1f, new float3(1.2f * i, 0.1f * (i % 3), 0f));
                d.rotation = math.slerp(quaternion.identity, RandomRotation(rng), 0.1f);
                descriptors.Add(d);
            }
            // The pins on every other body (some with a limit that is reached, some with an angular row), the springs between neighbors.
            for (int i = 0; i < count; i += 2)
            {
                float3 target = descriptors[i].position + new float3((float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f, (float)rng.NextDouble() - 0.5f) * 0.6f;
                quaternion targetRotation = math.slerp(quaternion.identity, RandomRotation(rng), 0.2f);
                float maxForce = i % 4 == 0 ? 100f : float.PositiveInfinity;
                float maxTorque = i % 4 == 0 ? 20f : float.PositiveInfinity;
                records.Add(ConstraintRecordFactory.Pin((uint)i, 2000f, maxForce, i % 3 == 0 ? 0f : 500f, maxTorque, target, targetRotation));
            }
            for (int i = 0; i + 1 < count; i++)
                records.Add(ConstraintRecordFactory.Spring((uint)i, (uint)(i + 1), new float3(0.5f, 0f, 0f), new float3(-0.5f, 0f, 0f), 500f, 0.3f));

            AvbdSolverSettings settings = AvbdSolverSettings.Default;
            settings.iterations = 1;
            Scene oracle = MakeScene(descriptors, records.ToArray());

            using (var buffers = new AvbdBodyBuffers(64))
            using (var constraints = new AvbdConstraintBuffers(buffers, 64))
            {
                var handles = new BodyHandle[count];
                for (int i = 0; i < count; i++)
                    handles[i] = buffers.Spawn(descriptors[i]);
                buffers.ApplyEdits();
                foreach (ConstraintRecord r in records)
                {
                    if (ConstraintFlagLayout.KindOf(r.ident.z) == ConstraintKind.Pin)
                        Assert.GreaterOrEqual(constraints.AddPin(handles[(int)r.ident.y], r.anchorA.w, r.anchorA.x, r.anchorB.w, r.anchorB.x, r.penaltyLin.xyz, new quaternion(r.penaltyAng)), 0);
                    else
                        Assert.GreaterOrEqual(constraints.AddSpring(handles[(int)r.ident.x], handles[(int)r.ident.y], r.anchorA.xyz, r.anchorB.xyz, r.anchorA.w, r.anchorB.w), 0);
                }
                constraints.Rebuild();
                Assert.IsTrue(constraints.HasPins);
                Assert.AreEqual(oracle.topology.ColorCount, constraints.ColorCount, "the same coloring: a pin makes no edge");

                var solver = new AvbdSolver(buffers, settings, null, constraints);
                solver.DispatchPredict();
                solver.DispatchSolveHeader();
                solver.DispatchPrimalSweep();

                CpuPredict.Run(oracle.bodies, settings, count);
                Assert.AreEqual(0, CpuPrimal.Sweep(oracle.bodies, oracle.constraints, oracle.topology, settings));
                Assert.AreEqual(0, constraints.ReadSolveFailures());

                var state = new BodyStateRecord[64];
                buffers.State.GetData(state);
                float moved = 0f;
                for (int s = 0; s < count; s++)
                {
                    float3 expected = oracle.Position(s);
                    for (int k = 0; k < 3; k++)
                        Assert.AreEqual(expected[k], state[s].position[k], 2e-3f * math.max(1f, math.abs(expected[k])), "slot " + s + " position[" + k + "]");
                    for (int k = 0; k < 4; k++)
                        Assert.AreEqual(oracle.bodies.State[s].rotation[k], state[s].rotation[k], 2e-4f, "slot " + s + " rotation[" + k + "]");
                    moved = math.max(moved, math.length(expected - descriptors[s].position));
                }
                Assert.Greater(moved, 1e-3f, "the sweep must move the bodies, or the comparison proves nothing");
            }
        }
    }
}
