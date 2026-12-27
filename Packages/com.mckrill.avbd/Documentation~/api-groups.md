# Groups

This page describes the classes that pick bodies by group mask and change them on the GPU: `AvbdGroupLabeler`, `AvbdGroupMover` and `GroupBitAllocator`. The CPU never reads the bodies for these tasks.

A group is the set of bodies whose group mask has at least one bit in common with a mask that you give. For the group mask, see [Concepts](concepts.md).

`AvbdGroupLabeler` and `AvbdGroupMover` hold GPU resources. Both have a `Dispose` function. After `Dispose`, their other functions throw an `ObjectDisposedException`. `GroupBitAllocator` holds no GPU resources and has no `Dispose` function.

## AvbdGroupLabeler

`AvbdGroupLabeler` changes the group masks of the bodies near a point. A typical use is a click. A ray cast finds a point. The labeler puts a bit on all bodies near it. A force field with this bit then acts on them.

### Constructor

```csharp
public AvbdGroupLabeler(AvbdBodyBuffers bodies, AvbdShaderSet shaderSet = null)
```

The `bodies` parameter cannot be null. Use `null` for `shaderSet` to load the shader set of the package. The constructor throws an `InvalidOperationException` if the shader set or its group label shader is missing.

### Label

```csharp
public void Label(float3 center, float radius, uint setBits, uint clearBits)
```

Gives each body that is within `radius` of `center` the group mask `(mask | setBits) & ~clearBits`. A body is within the radius if the box of the body is not more than `radius` from the point. A point inside the box has the distance 0.

| Parameter | Description |
| --- | --- |
| `center` | The point, in world space. It must be finite. |
| `radius` | The distance, in meters. It must be finite and not negative. The value 0 selects the bodies that contain the point. |
| `setBits` | The bits to set in the group mask. |
| `clearBits` | The bits to clear in the group mask. |

The function applies the pending body edits first. It then runs on the GPU in the order of the other calls. It uses the poses that the last step made. Static bodies and kinematic bodies are also labeled. Only free slots are not.

Throws an `ArgumentException` if the center or the radius is not valid.

### ClearAll

```csharp
public void ClearAll(uint bits)
```

Clears `bits` from the group mask of all bodies.

### Example

```csharp
uint selected = 1u << 3;

labeler.ClearAll(selected);                       // The old selection is cleared.
labeler.Label(hitPoint, 2f, selected, 0u);        // All bodies within 2 m get the bit.
solver.AddForceField(ForceFieldDescriptor.Force(selected, new float3(0f, 500f, 0f)));
```

## AvbdGroupMover

`AvbdGroupMover` moves a group of bodies directly. It adds a translation to the position, or sets the velocity, or does both. It is not a force and not a kinematic body. No force or impulse acts. Only the pose and the velocity of the body change. The mass, the inertia, the shape, the friction, the flags and the group mask stay the same.

The mover never moves static bodies or free slots. It moves kinematic bodies.

### Constructor

```csharp
public AvbdGroupMover(AvbdBodyBuffers bodies, AvbdShaderSet shaderSet = null)
```

The `bodies` parameter cannot be null. Use `null` for `shaderSet` to load the shader set of the package. The constructor throws an `InvalidOperationException` if the shader set or its group move shader is missing.

### Move

```csharp
public void Move(uint groupMask, GroupMoveFields fields,
                 float3 translation, float3 linearVelocity, float3 angularVelocity)
```

For each body of the group, `Move` writes the values that `fields` names. The other values stay as they are.

| Flag of `GroupMoveFields` | Effect |
| --- | --- |
| `None` | Nothing changes. |
| `Position` | Adds `translation` to the position. It also resets the start pose of the step, as `SetPose` does. |
| `LinearVelocity` | Sets the linear velocity to `linearVelocity`. It also sets the previous linear velocity. |
| `AngularVelocity` | Sets the angular velocity to `angularVelocity`. |

The rotation does not change. The function applies the pending body edits first. It then runs on the GPU in the order of the other calls. All values must be finite. If `groupMask` is 0, the function does nothing.

### Shortcuts

| Function | Same as `Move` with |
| --- | --- |
| `Translate(uint groupMask, float3 translation)` | `Position` |
| `MoveWithVelocity(uint groupMask, float3 translation, float3 linearVelocity)` | `Position` and `LinearVelocity` |
| `SetVelocity(uint groupMask, float3 linearVelocity, float3 angularVelocity)` | `LinearVelocity` and `AngularVelocity` |

### BeginHold and Hold

Use these two functions to hold a group at a point that follows your pointer. The group keeps its arrangement. A body that you hold does not sink or lag, even when gravity or a push acts on it.

```csharp
public void BeginHold(uint groupMask, float3 point)
public void Hold(uint groupMask, float3 point, float3 linearVelocity)
```

`BeginHold` remembers, on the GPU, where each body of the group is relative to `point`. Nothing moves. It remembers kinematic bodies too, but not static bodies or free slots. A body that joins the group later is not held. Call `BeginHold` again to remember a new arrangement.

`Hold` puts each body that `BeginHold` remembered at `point` plus its own offset. It also sets the linear velocity of the body, and the previous linear velocity, to `linearVelocity`. The position is absolute. So the next call undoes what a step did to the body. Call `Hold` in every frame while you hold the group.

Give the velocity of the point as `linearVelocity`. When you let go of the group, the bodies then keep moving in the way that you moved them. This makes it possible to throw them. `Hold` does not change the angular velocity or the rotation. It does nothing before `BeginHold`.

`BeginHold` and `Hold` throw an `ArgumentException` for a value that is not finite.

### Example

```csharp
const uint grabbed = 1u << 4;

// At the start of the grab:
mover.BeginHold(grabbed, pointerWorld);

// In every frame while the button is down:
mover.Hold(grabbed, pointerWorld, pointerVelocity);
```

### SetDriven

```csharp
public void SetDriven(uint groupMask, bool driven)
```

Marks the bodies of the group as driven, or removes the mark. The mark has an effect only with sleeping on. The sleep test of a driven body uses the unbalanced force on the body, not the distance that it moves. See [Sleeping](sleeping.md#driven-bodies).

The function applies the pending body edits first. A group mask of 0 does nothing. The mark stays until you remove it.

`Move`, `Hold` and `SetDriven` do not wake a sleeping body. Call `AvbdBodyBuffers.Wake` to wake it.

## GroupBitAllocator

`GroupBitAllocator` gives out single bits of the group mask for temporary groups, and takes them back. The group rotator uses it. A group that lives for the length of one call needs its bit only until the GPU has finished its work. The bit is then free for the next call. Thus you can rotate many groups in one frame with a few bits.

The allocator gives out only the bits of its **reserved mask**. These bits belong to the allocator. A call that uses a bit sets it on exactly the bodies of its group. It clears the bit on all bodies when it is done. Do not use these bits for groups of your own.

### Constructor

```csharp
public GroupBitAllocator(uint reservedMask = GroupBitAllocator.DefaultReservedMask)
```

The reserved mask must not be 0. The default is `DefaultReservedMask`, which is bits 24 to 31 (8 bits).

### Members

| Member | Description |
| --- | --- |
| `DefaultReservedMask` | A constant. Bits 24 to 31. |
| `ReservedMask` | The bits that this allocator gives out. |
| `Capacity` | The number of bits that this allocator gives out. |
| `InUse` | The number of bits that are taken now. |
| `InUseMask` | The bits that are taken now, as a mask. |
| `TryAcquire(out uint bit)` | Takes the lowest free bit. Returns `false` and a zero mask if all bits are taken. |
| `Acquire()` | Takes the lowest free bit, as a mask with one bit set. Throws an exception if all bits are taken. |
| `Release(uint bit)` | Gives a bit back. It throws an exception if the bit is not taken from this allocator. |
| `Rent()` | Takes a bit and returns a `GroupBitAllocator.Lease`. The bit goes back when you dispose the lease. |

### Lease

A `Lease` is a struct. `Lease.Bit` is the mask with exactly one bit set. `Lease.Dispose` gives the bit back. Use a `using` statement.

```csharp
using (GroupBitAllocator.Lease lease = allocator.Rent())
{
    labeler.Label(point, 1f, lease.Bit, 0u);
    mover.Translate(lease.Bit, new float3(0f, 1f, 0f));
    labeler.ClearAll(lease.Bit);   // Clear the bit before you release it.
}
```
