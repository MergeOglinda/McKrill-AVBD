using System;
using System.Collections.Generic;
using NUnit.Framework;
using Unity.Mathematics;

namespace McKrill.Avbd.Tests
{
    /// <summary>The CPU-side parts of sleeping: the settings, the wake request of the edit queue and its mirror of the edit kernel.</summary>
    public class SleepTests
    {
        [Test]
        public void Settings_SleepingIsOffByDefaultAndDefaultsValidate()
        {
            AvbdSolverSettings s = AvbdSolverSettings.Default;
            Assert.IsFalse(s.enableSleeping);
            s.enableSleeping = true;
            Assert.DoesNotThrow(s.Validate);
        }

        [Test]
        public void Settings_SleepValuesAreCheckedOnlyWhenSleepingIsOn()
        {
            AvbdSolverSettings s = AvbdSolverSettings.Default;
            s.sleepMinSteps = 0;
            Assert.DoesNotThrow(s.Validate); // off: ignored
            s.enableSleeping = true;
            Assert.Throws<ArgumentException>(s.Validate);

            s.sleepMinSteps = 10;
            s.sleepThreshold = -1f;
            Assert.Throws<ArgumentException>(s.Validate);
            s.sleepThreshold = 5e-3f;
            s.sleepForce = float.NaN;
            Assert.Throws<ArgumentException>(s.Validate);
            s.sleepForce = 0.05f;
            s.sleepCheckInterval = 0;
            Assert.Throws<ArgumentException>(s.Validate);
            s.sleepCheckInterval = 1;
            s.sleepWakeRounds = -1;
            Assert.Throws<ArgumentException>(s.Validate);
            s.sleepWakeRounds = 0;
            Assert.DoesNotThrow(s.Validate);
        }

        [Test]
        public void Settings_IslandIterationsDefaultAndValidation()
        {
            Assert.AreEqual(3, AvbdSolverSettings.Default.islandIterations);
            AvbdSolverSettings s = AvbdSolverSettings.Default;
            s.islandIterations = -1;
            Assert.Throws<ArgumentException>(s.Validate); // checked with or without sleeping: an AvbdConnectivity uses the islands too
            s.islandIterations = 0; // what a settings value made with new has: leaves the iterations of the AvbdIslands as they are
            Assert.DoesNotThrow(s.Validate);
        }

        [Test]
        public void Wake_IsASetCommandWithTheWakeField()
        {
            var queue = new BodyEditQueue(8);
            BodyHandle handle = queue.Spawn(BodyDescriptor.Box(new float3(1f), 1f, float3.zero));
            queue.Drain(new List<EditCommand>());

            Assert.IsTrue(queue.Wake(handle));
            var commands = new List<EditCommand>();
            queue.Drain(commands);

            Assert.AreEqual(1, commands.Count);
            Assert.AreEqual(EditKind.Set, commands[0].Kind);
            Assert.AreEqual(handle.Slot, commands[0].Slot);
            Assert.AreEqual(EditFields.Wake, commands[0].Fields);
        }

        [Test]
        public void Wake_OfAStaleHandleDoesNothing()
        {
            var queue = new BodyEditQueue(8);
            BodyHandle handle = queue.Spawn(BodyDescriptor.Box(new float3(1f), 1f, float3.zero));
            queue.Remove(handle);
            queue.Drain(new List<EditCommand>());

            Assert.IsFalse(queue.Wake(handle));
        }

        [Test]
        public void Flags_DrivenAndWakeDoNotOverlapTheOthers()
        {
            uint all = (uint)(BodyFlags.Free | BodyFlags.Kinematic | BodyFlags.Asleep | BodyFlags.Driven | BodyFlags.Wake);
            Assert.AreEqual(5, math.countbits(all));
        }
    }
}
