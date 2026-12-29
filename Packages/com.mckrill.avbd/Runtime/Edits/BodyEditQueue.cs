using System;
using System.Collections.Generic;
using Unity.Mathematics;

namespace McKrill.Avbd
{
    internal sealed class BodyEditQueue
    {
        sealed class Pending
        {
            public int slot;
            public bool startAlive;
            public bool finalAlive;
            public bool respawned;
            public EditCommand command;
        }

        readonly BodySlotAllocator allocator;
        readonly bool[] gpuAlive;
        readonly Dictionary<int, Pending> bySlot = new Dictionary<int, Pending>();
        readonly List<Pending> order = new List<Pending>();

        public BodyEditQueue(int capacity)
        {
            allocator = new BodySlotAllocator(capacity);
            gpuAlive = new bool[capacity];
        }

        public int Capacity => allocator.Capacity;

        public int AliveCount => allocator.AliveCount;

        public int HighWaterMark => allocator.HighWaterMark;

        public int OverflowCount { get; private set; }

        public int PendingSlotCount => order.Count;

        public bool IsAlive(BodyHandle handle) => allocator.IsAlive(handle);

        public uint FreeSerial => allocator.FreeSerial;

        public bool TryGetHandleSince(int slot, uint since, out BodyHandle handle) => allocator.TryGetHandleSince(slot, since, out handle);

        public BodyHandle Spawn(in BodyDescriptor d)
        {
            ValidateDescriptor(d);

            if (!allocator.TryAllocate(out BodyHandle handle))
            {
                OverflowCount++;
                return BodyHandle.Invalid;
            }

            Pending p = Touch(handle.Slot);
            p.finalAlive = true;
            p.respawned = true;
            p.command = EncodeSpawn(handle.Slot, d);
            return handle;
        }

        public void SpawnBatch(IReadOnlyList<BodyDescriptor> descriptors, BodyHandle[] handles, bool spatialOrder)
        {
            if (descriptors == null) throw new ArgumentNullException(nameof(descriptors));
            if (handles == null) throw new ArgumentNullException(nameof(handles));
            int count = descriptors.Count;
            if (handles.Length < count)
                throw new ArgumentException("handles must have room for " + count + " handles.", nameof(handles));

            var positions = new float3[count];
            for (int i = 0; i < count; i++)
            {
                BodyDescriptor d = descriptors[i];
                ValidateDescriptor(d);
                positions[i] = d.position;
            }

            int[] order = null;
            if (spatialOrder)
                order = SpatialOrder.Order(positions);

            for (int k = 0; k < count; k++)
            {
                int i = order != null ? order[k] : k;
                handles[i] = Spawn(descriptors[i]);
            }
        }

        public bool Remove(BodyHandle handle)
        {
            if (!allocator.IsAlive(handle))
                return false;

            int slot = handle.Slot;
            Pending p = Touch(slot);
            allocator.Free(handle);
            p.finalAlive = false;
            p.respawned = false;
            return true;
        }

        public bool SetPose(BodyHandle handle, float3 position, quaternion rotation)
        {
            RequireFinite(position, nameof(position));
            float4 q = NormalizeRotation(rotation);
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            p.command.position = new float4(position, 0f);
            p.command.rotation = q;
            Mark(p, EditFields.Pose);
            return true;
        }

        public bool SetVelocity(BodyHandle handle, float3 linear, float3 angular)
        {
            RequireFinite(linear, nameof(linear));
            RequireFinite(angular, nameof(angular));
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            p.command.linearVel = new float4(linear, 0f);
            p.command.angularVel = new float4(angular, 0f);
            Mark(p, EditFields.Velocity);
            return true;
        }

        public bool SetShape(BodyHandle handle, float3 size, float density)
        {
            RequireSize(size);
            RequireNonNegative(density, nameof(density));
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            p.command.sizeFriction = new float4(size, p.command.sizeFriction.w);
            p.command.momentMass = BoxMassProperties.Compute(size, density);
            Mark(p, EditFields.Shape);
            return true;
        }

        public bool SetRadius(BodyHandle handle, float radius, float density)
        {
            if (!(radius > 0f) || !math.isfinite(radius))
                throw new ArgumentException("radius must be finite and positive.", nameof(radius));
            RequireNonNegative(density, nameof(density));
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            p.command.sizeFriction = new float4(new float3(radius * 2f), p.command.sizeFriction.w);
            p.command.momentMass = SphereMassProperties.Compute(radius, density);
            Mark(p, EditFields.Shape);
            return true;
        }

        public bool SetFriction(BodyHandle handle, float friction)
        {
            RequireNonNegative(friction, nameof(friction));
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            p.command.sizeFriction = new float4(p.command.sizeFriction.xyz, friction);
            Mark(p, EditFields.Friction);
            return true;
        }

        public bool SetGroupMask(BodyHandle handle, uint groupMask)
        {
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            p.command.meta.y = groupMask;
            Mark(p, EditFields.GroupMask);
            return true;
        }

        public bool SetAppearanceId(BodyHandle handle, uint appearanceId)
        {
            RequireAppearance(appearanceId);
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            p.command.meta.z = appearanceId;
            Mark(p, EditFields.Appearance);
            return true;
        }

        public bool SetKinematic(BodyHandle handle, bool kinematic)
        {
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            uint bit = (uint)BodyFlags.Kinematic;
            p.command.meta.x = kinematic ? (p.command.meta.x | bit) : (p.command.meta.x & ~bit);
            Mark(p, EditFields.Kinematic);
            return true;
        }

        public bool Wake(BodyHandle handle)
        {
            if (!allocator.IsAlive(handle))
                return false;

            Pending p = Touch(handle.Slot);
            Mark(p, EditFields.Wake);
            return true;
        }

        public int Drain(List<EditCommand> output)
        {
            int before = output.Count;
            for (int i = 0; i < order.Count; i++)
            {
                Pending p = order[i];
                gpuAlive[p.slot] = p.finalAlive;

                if (!p.startAlive && !p.finalAlive)
                    continue;

                if (!p.finalAlive)
                    output.Add(EncodeRemove(p.slot));
                else if (p.respawned)
                    output.Add(p.command);
                else if (p.command.header.z != 0u)
                    output.Add(p.command);
            }
            bySlot.Clear();
            order.Clear();
            return output.Count - before;
        }

        Pending Touch(int slot)
        {
            if (!bySlot.TryGetValue(slot, out Pending p))
            {
                p = new Pending { slot = slot, startAlive = gpuAlive[slot], finalAlive = gpuAlive[slot] };
                p.command.header = new uint4((uint)EditKind.Set, (uint)slot, 0u, 0u);
                bySlot.Add(slot, p);
                order.Add(p);
            }
            return p;
        }

        static void Mark(Pending p, EditFields field)
        {
            if (!p.respawned)
                p.command.header.z |= (uint)field;
        }

        static EditCommand EncodeSpawn(int slot, in BodyDescriptor d)
        {
            float4 q = NormalizeRotation(d.rotation);
            BodyFlags flags = d.kinematic ? BodyFlags.Kinematic : BodyFlags.None;
            float3 size = d.sphere ? new float3(d.size.x) : d.size;
            if (d.heightfield != null)
            {
                size = d.heightfield.BoundingSize;
                flags |= BodyFlags.NoBroadphase;
            }
            return new EditCommand
            {
                header = new uint4((uint)EditKind.Spawn, (uint)slot, (uint)EditFields.All, 0u),
                position = new float4(d.position, 0f),
                rotation = q,
                linearVel = new float4(d.linearVelocity, 0f),
                angularVel = new float4(d.angularVelocity, 0f),
                momentMass = d.heightfield != null ? float4.zero : d.sphere ? SphereMassProperties.Compute(d.size.x * 0.5f, d.density) : BoxMassProperties.Compute(size, d.density),
                sizeFriction = new float4(size, d.friction),
                meta = new uint4(BodyFlagLayout.Pack(flags, d.heightfield != null ? ShapeKind.Heightfield : d.sphere ? ShapeKind.Sphere : ShapeKind.Box), d.groupMask, d.appearanceId, 0u),
            };
        }

        static EditCommand EncodeRemove(int slot)
        {
            return new EditCommand { header = new uint4((uint)EditKind.Remove, (uint)slot, 0u, 0u) };
        }

        static void ValidateDescriptor(in BodyDescriptor d)
        {
            RequireFinite(d.position, nameof(d.position));
            RequireFinite(d.linearVelocity, nameof(d.linearVelocity));
            RequireFinite(d.angularVelocity, nameof(d.angularVelocity));
            NormalizeRotation(d.rotation);
            if (d.heightfield != null)
            {
                if (d.sphere)
                    throw new ArgumentException("A heightfield is not a sphere.", nameof(d.sphere));
            }
            else if (d.sphere)
                RequireSize(new float3(d.size.x));
            else
                RequireSize(d.size);
            RequireNonNegative(d.density, nameof(d.density));
            RequireNonNegative(d.friction, nameof(d.friction));
            RequireAppearance(d.appearanceId);
        }

        static float4 NormalizeRotation(quaternion rotation)
        {
            float4 v = rotation.value;
            if (!math.all(math.isfinite(v)) || math.lengthsq(v) <= 0f)
                throw new ArgumentException("rotation must be finite and non-zero.", nameof(rotation));
            return math.normalize(rotation).value;
        }

        static void RequireFinite(float3 v, string name)
        {
            if (!math.all(math.isfinite(v)))
                throw new ArgumentException(name + " must be finite.", name);
        }

        static void RequireSize(float3 size)
        {
            if (!math.all(math.isfinite(size)) || math.any(size <= 0f))
                throw new ArgumentException("size must be finite and positive in every dimension.", nameof(size));
        }

        static void RequireNonNegative(float value, string name)
        {
            if (!math.isfinite(value) || value < 0f)
                throw new ArgumentException(name + " must be finite and not negative.", name);
        }

        static void RequireAppearance(uint appearanceId)
        {
            if (appearanceId == AvbdConst.Invalid)
                throw new ArgumentException("appearanceId 0xFFFFFFFF is reserved for free slots.", nameof(appearanceId));
        }
    }
}
