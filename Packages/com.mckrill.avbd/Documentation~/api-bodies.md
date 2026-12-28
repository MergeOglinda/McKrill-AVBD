# Bodies

This page describes the classes that make and change bodies: `AvbdBodyBuffers`, `BodyDescriptor`, `BodyHandle`, `BodySelection`, `BodyBufferCapacity` and `SpatialOrder`.

## BodyDescriptor

`BodyDescriptor` is a struct that holds the data to spawn one body. Do not fill all fields yourself. Use `BodyDescriptor.Box` or `BodyDescriptor.Sphere`, and then change the fields that you need.

### Fields

| Field | Description |
| --- | --- |
| `position` | The position of the center of mass, in meters. |
| `rotation` | The orientation. The package normalizes it when the body is spawned. It must be finite and not zero. |
| `linearVelocity` | The start velocity, in m/s. |
| `angularVelocity` | The start angular velocity, in rad/s. |
| `size` | The full width of a box in each dimension, in meters. Each component must be above 0. For a sphere, only `size.x` is used. It is the diameter. |
| `sphere` | `true` for a sphere. `false` for a box. The shape cannot change after the spawn. |
| `density` | The mass for each volume. Use 0 for a static body. It must not be negative. |
| `friction` | The friction coefficient. It must not be negative. |
| `groupMask` | The group bits of the body. A new body from `Box` or `Sphere` has all bits set. |
| `appearanceId` | A number for your own use, for example an index in a table of colors. The package stores it with the body. It does not use it. The value 0xFFFFFFFF is reserved. |
| `kinematic` | `true` for a kinematic body. You move it. The solver does not solve it. |

### Box

```csharp
public static BodyDescriptor Box(float3 size, float density, float3 position)
```

Makes a box at rest. The rotation is the identity rotation. The friction is 0.5. All group bits are set.

### Sphere

```csharp
public static BodyDescriptor Sphere(float radius, float density, float3 position)
```

Makes a solid sphere at rest. The radius must be above 0. The rotation is the identity rotation. The friction is 0.8. All group bits are set. The mass is 4/3 pi r^3 times the density.

A sphere touches a box or a sphere in one contact point.

### Heightfield

```csharp
public static BodyDescriptor Heightfield(HeightfieldData terrain, float3 position)
```

Makes a static ground from a grid of heights. Refer to [Heightfield](api-heightfield.md).

## BodyHandle

`BodyHandle` identifies a body. For the rules about handles, see [Concepts](concepts.md).

| Member | Description |
| --- | --- |
| `BodyHandle.Invalid` | A static property. The invalid handle. It is equal to `default(BodyHandle)`. |
| `IsValid` | `true` if the handle is not the invalid handle. |
| `Slot` | The row of the body in the GPU arrays. The value has no meaning for an invalid handle. |
| `Equals(BodyHandle)`, `==`, `!=` | Compare two handles. Two handles are equal if the slot and the generation are equal. |

## AvbdBodyBuffers

`AvbdBodyBuffers` owns the GPU arrays of the bodies. It records edits on the CPU and applies them on the GPU.

### Constructor

```csharp
public AvbdBodyBuffers(int capacity, int commandBatchSize = DefaultCommandBatchSize,
                       ComputeShader editShader = null)
```

| Parameter | Description |
| --- | --- |
| `capacity` | The number of body slots. It cannot change later. It must be from 1 to `BodyBufferCapacity.MaxBodies`. |
| `commandBatchSize` | The number of edit commands that the package uploads in one dispatch. A larger batch of edits uses more dispatches. It must be from 1 to `MaxCommandBatchSize`. |
| `editShader` | The edit compute shader. Use `null` to take the shader of the package. |

Throws an `ArgumentOutOfRangeException` for a capacity or batch size that is not supported. Throws an `InvalidOperationException` if the device does not support compute shaders or if the edit shader is missing.

### Constants

| Constant | Value | Description |
| --- | --- | --- |
| `DefaultCommandBatchSize` | 1024 | The default batch size. |
| `MaxCommandBatchSize` | 4,194,240 | The largest batch size. |

### Spawn

```csharp
public BodyHandle Spawn(in BodyDescriptor descriptor)
```

Reserves a slot and records a spawn edit. Returns the handle of the new body. Returns `BodyHandle.Invalid` if all slots are in use. In this case `OverflowCount` increases by 1.

Throws an `ArgumentException` for a value that is not finite or is out of range.

### SpawnBatch

```csharp
public void SpawnBatch(IReadOnlyList<BodyDescriptor> descriptors, BodyHandle[] handles,
                       bool spatialOrder = true)
```

Spawns many bodies in one call. After the call, `handles[i]` is the handle of `descriptors[i]`. The array `handles` must have room for all handles.

If `spatialOrder` is `true`, the package puts the bodies in Z-curve order of their positions. Bodies that are close in space are then close in memory. The solver reads partner bodies by slot. A pile that you spawn in this order runs faster than a pile that you spawn layer by layer. The package makes this order one time at the spawn. It never moves a body later. Set `spatialOrder` to `false` to keep the order of the list.

The spatial order has an effect only on a new buffer. The package uses a freed slot first. The order is then not kept.

The package checks all descriptors before it spawns the first body. If one descriptor is not valid, the call throws an `ArgumentException` and no slot is used. A body that does not find a slot gets the invalid handle. `OverflowCount` counts these bodies.

Throws an `ArgumentNullException` if `descriptors` or `handles` is null.

### Remove

```csharp
public bool Remove(BodyHandle handle)
```

Frees the body. Returns `false` for an invalid handle or a stale handle. Do not remove a body that has a joint or a spring.

### Change a body

All the functions in this table record an edit. They return `true` if the handle is valid and alive. They return `false` for an invalid handle or a stale handle. They throw an `ArgumentException` for a value that is not finite or is out of range.

| Function | Description |
| --- | --- |
| `SetPose(BodyHandle handle, float3 position, quaternion rotation)` | Teleports the body. It also resets the start pose of the body for the step. The rotation must be finite and not zero. |
| `SetVelocity(BodyHandle handle, float3 linear, float3 angular)` | Sets the velocities, in m/s and rad/s. It also resets the previous velocity that the solver uses for the adaptive warm start. |
| `SetShape(BodyHandle handle, float3 size, float density)` | Sets the size of a box and calculates the mass and inertia again from the density. Density 0 makes the body static. Use it for box bodies. |
| `SetRadius(BodyHandle handle, float radius, float density)` | Sets the radius of a sphere and calculates the mass and inertia again. Use it for bodies that you spawned as a sphere. The radius must be above 0. |
| `SetFriction(BodyHandle handle, float friction)` | Sets the friction coefficient. It must not be negative. |
| `SetGroupMask(BodyHandle handle, uint groupMask)` | Sets the group mask. |
| `SetAppearanceId(BodyHandle handle, uint appearanceId)` | Sets the number for your own use. The value 0xFFFFFFFF is reserved. |
| `SetKinematic(BodyHandle handle, bool kinematic)` | Makes the body kinematic or not kinematic. |
| `Wake(BodyHandle handle)` | Asks a sleeping body to wake before the next step. It does nothing to a body that is awake. |

With sleeping on, each function in this table also wakes a sleeping body, but `SetAppearanceId` does not. `Remove` does not wake the bodies that stay. See [Sleeping](sleeping.md).

### ApplyEdits

```csharp
public int ApplyEdits()
```

Uploads the recorded edits and runs the edit kernel. Returns the number of commands that it applied. The package merges all edits that you made to one slot in one batch into one command.

`AvbdSolver.Step` calls this function. Call it yourself only if you need the edits on the GPU before the next step. An example is before you read back a buffer.

While the solver records a step for the asynchronous compute queue, do not call `ApplyEdits` if edits are pending. The call then throws an `InvalidOperationException`.

### Status

| Member | Description |
| --- | --- |
| `Capacity` | The number of slots. |
| `AliveCount` | The number of bodies that are alive. It includes edits that are not applied yet. |
| `HighWaterMark` | One more than the highest slot that was ever used. |
| `OverflowCount` | The number of spawn calls that failed because all slots were in use. |
| `HasPendingEdits` | `true` if edits wait for `ApplyEdits`. |
| `IsAlive(BodyHandle handle)` | `true` if the handle is for a body that is alive. It is `false` for an invalid handle and for a stale handle. |

### Asynchronous work

| Member | Description |
| --- | --- |
| `HasAsyncWork` | `true` while the solver has work on the asynchronous compute queue that reads these buffers, and the graphics queue does not yet wait for it. |
| `WaitForAsyncWork()` | Makes the graphics queue wait for the asynchronous work of the solver. It returns at once on the CPU. If no work exists, it does nothing. |

Call `WaitForAsyncWork` before you write the body buffers yourself, before you read the velocities, and before you read any buffer back. You can draw the poses without a wait.

### Buffers

The properties in this table are `GraphicsBuffer` objects. You can read them in your own shaders or read them back to the CPU. Do not write them.

| Property | Description |
| --- | --- |
| `State` | The state of each body. 64 bytes for each body. The first two `float4` values are the position (xyz) and the rotation quaternion (xyzw). The other two `float4` values are the start pose of the step. |
| `Pose` | A copy of the position and rotation of each body. 32 bytes for each body. |
| `RenderState` | The buffer to use for drawing. It has the same layout as `State`. See [Rendering](rendering.md). |
| `RenderStateIsCopy` | `true` if `RenderState` is a copy that the solver made. It is `false` if `RenderState` is `State`. |

The buffers `Inertial`, `Mass`, `Motion`, `Shape`, `Meta`, `Range`, `Flags`, `Color` and `Solve` hold the other data of the bodies. They are for tools and for tests. Their layout is internal and can change. For the layout, read `Docs/design/gpu-data-layout.md` in the repository.

To read the poses on the CPU, call `WaitForAsyncWork` and then use `State.GetData`. A read-back makes the CPU wait for the GPU. Do not do it in every frame in a large scene.

### Dispose

```csharp
public void Dispose()
```

Releases all buffers. You can call it more than one time.

## BodyBufferCapacity

`BodyBufferCapacity` is a static class that tells you the limits of the body buffers.

| Member | Description |
| --- | --- |
| `BytesPerBody` | A constant. The GPU memory for one body slot in all body arrays. The value is 296 bytes. |
| `MaxBodies` | A constant. The largest capacity. The value is 33,554,431. |
| `BodyArrayBytes(int capacity)` | Returns the total number of bytes of the body arrays for a capacity. It does not include the edit command buffer. |
| `TryValidate(int capacity, out string error)` | Returns `true` if the capacity is supported. If not, it sets `error`. |
| `Validate(int capacity)` | Throws an `ArgumentOutOfRangeException` if the capacity is not supported. |

## BodySelection

`BodySelection` is a set of body slots. It holds one bit for each slot. One million slots use 128 KB.

Make a selection on the CPU. Give it to `AvbdGroupRotator`. The GPU then selects the whole group in one dispatch. The selection holds slots, not handles. If a slot becomes free and a new body uses it, the new body is in the selection. Make the selection when you use it, or call `Clear` for the bodies that you remove.

### Constructor

```csharp
public BodySelection(int capacity)
```

The capacity is the number of slots. It must be the `Capacity` of the `AvbdBodyBuffers` object that you use the selection with.

### Members

| Member | Description |
| --- | --- |
| `Capacity` | The number of slots that the selection can hold. |
| `Count` | The number of slots in the selection. |
| `IsEmpty` | `true` if the selection has no slots. |
| `Contains(int slot)`, `Contains(BodyHandle handle)` | `true` if the slot is in the selection. |
| `Set(int slot)`, `Set(BodyHandle handle)` | Adds a slot. |
| `SetRange(int first, int count)` | Adds the slots from `first` to `first + count - 1`. Use it for a run of bodies that you spawned together. |
| `Clear(int slot)`, `Clear(BodyHandle handle)` | Removes a slot. |
| `Clear()` | Removes all slots. |

## SpatialOrder

`SpatialOrder` is a static class. It calculates the Z-curve (Morton) order of points. `AvbdBodyBuffers.SpawnBatch` uses it. You can use it to sort your own data in the same order. It uses only the CPU.

| Member | Description |
| --- | --- |
| `BitsPerAxis` | A constant. The number of bits of each axis in a key. The value is 21. A key has 63 bits. |
| `Keys(IReadOnlyList<float3> positions)` | Returns a Morton key for each point. The function puts the points on a cube grid of 2^21 cells for each axis. The grid covers the bounding box of the finite points. A point that is not finite gets the key 0. |
| `Order(IReadOnlyList<float3> positions)` | Returns the order for the points. `result[k]` is the index of the point that goes to rank `k`. Points with equal keys keep their input order. |
| `Interleave(uint x, uint y, uint z)` | Returns the bits of `x`, `y` and `z` interleaved. Only the low 21 bits of each value are used. |
