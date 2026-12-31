# Concepts

This page explains the terms and rules that apply to all classes of the package.

## Bodies, slots and handles

A **body** is a box or a sphere. A body is a row in the GPU buffers of an `AvbdBodyBuffers` object. The row number is the **slot** of the body.

When you spawn a body, you get a `BodyHandle`. A handle holds the slot and a generation number. When you remove a body, a new body can use its slot again. The new body gets a new generation number. An old handle for the slot does not match the new generation number. It is **stale**. A stale handle can never change a newer body.

- `default(BodyHandle)` and `BodyHandle.Invalid` are the invalid handle.
- `BodyHandle.IsValid` is true if the handle is not the invalid handle. It does not tell you if the body is alive. To find this, call `AvbdBodyBuffers.IsAlive`.
- Functions that change a body return `false` for an invalid handle or a stale handle.
- Functions that add a constraint throw an `ArgumentException` for an invalid handle or a stale handle.

## Body types

The density of a body sets the type of the body.

| Type | How to make it | Behavior |
| --- | --- | --- |
| Dynamic | Density above 0. | The solver moves the body. Forces, contacts and joints act on it. |
| Static | Density 0. | The body never moves. It collides with dynamic bodies. |
| Kinematic | `BodyDescriptor.kinematic` or `AvbdBodyBuffers.SetKinematic`. | The solver does not move the body. You move the body. |

The shape of a body cannot change after you spawn it. A body is a box or a sphere.

## Sleeping bodies

The solver can stop the work on bodies that are at rest. This is off by default. A sleeping body does not move until the solver or your code wakes it. Some changes to a scene do not wake a body. See [Sleeping](sleeping.md).

## Edits are delayed

`Spawn`, `Remove` and the `Set` functions of `AvbdBodyBuffers` only record an edit on the CPU. They return at once. The edits go to the GPU when you call `AvbdBodyBuffers.ApplyEdits`. `AvbdSolver.Step` calls it for you. Other functions that write the body buffers also call it. These are the functions of the group mover, the group labeler, the group rotator, the connectivity (`AvbdConnectivity.Refresh`) and the ray caster.

If you spawn a body and then call `Remove` for the same handle before the package applies the edits, it merges the two edits. The GPU does not see the body.

## Capacity is fixed

Each buffer object has a fixed capacity. You give the capacity when you make the object. It cannot change.

- `AvbdBodyBuffers.Spawn` returns `BodyHandle.Invalid` if all slots are in use. It adds 1 to `OverflowCount`.
- `AvbdConstraintBuffers.AddJoint` returns -1 if all constraint slots are in use. It adds 1 to `OverflowCount` of the constraint buffers.
- A fixed capacity uses GPU memory at once. A body slot uses `BodyBufferCapacity.BytesPerBody` bytes.

Always check the returned handle or index. Make the capacity large enough for the largest scene that you need.

## Units and frames

The package uses SI units.

| Quantity | Unit |
| --- | --- |
| Length and position | meter |
| Time | second |
| Velocity | meter per second |
| Angle and angular velocity | radian and radian per second |
| Force | newton |
| Density | mass per volume (kilogram per cubic meter) |

The world frame is the Unity frame. The y axis points up. The default gravity is (0, -10, 0). The reference solver of the upstream project uses a z-up frame. If you port a scene from that project, set the gravity to (0, 0, -10).

Each body has its own **body frame**. The origin of the body frame is the center of mass of the body. The axes of the body frame are the axes of the body. Functions that take a local point or a local direction use this frame. For example, the joint anchors `rA` and `rB` are in the body frames of the two bodies.

Sizes: `BodyDescriptor.size` holds the full width of a box in each dimension. For a sphere, `size.x` holds the diameter.

## Group masks

Each body has a 32-bit **group mask**. Many functions select bodies with a mask. A body is in the selection if its group mask and the selection mask have at least one bit in common.

A new body has all 32 bits set. This body is in every group. To make groups, give each body only the bits of its groups. Use `BodyDescriptor.groupMask` or `AvbdBodyBuffers.SetGroupMask`.

Force fields, the group mover and the group labeler use group masks. The group rotator uses one scratch bit of the group mask. The top 8 bits (bits 24 to 31) are reserved for this by default. See [Groups](api-groups.md).

## Order of GPU work

All package calls that use the GPU submit their work in the order of the calls. The GPU runs the work in this order. For example, a ray cast that you start after `Step` sees the poses that this step made.

Functions that read data back from the GPU wait for the GPU. Examples are `AvbdConstraintBuffers.ReadIntactJointLinks` and `AvbdConnectivity.ReadMarks`. These functions are slow. Use them for a click or a test. Do not use them in every frame.

Results of the ray caster come back asynchronously. A few frames can pass between the cast and the callback.

## Threads

Call all functions of the package from the main thread of Unity. The classes are not thread safe.

## Asynchronous compute

`AvbdSolver` can run parts of a step on the asynchronous compute queue of the GPU. See `OverlapTailWithRendering` and `OverlapStepWithRendering`. Both options are off by default.

When one of these options is on, work can still run on the GPU when `Step` returns. To read the body buffers or to write them yourself, call `AvbdBodyBuffers.WaitForAsyncWork` first. The functions of the package call it when they need it.

## Constraint limits

- You cannot remove a joint or a spring after you add it. A joint that breaks stays in the buffer as a broken joint.
- Do not remove a body that has a joint or a spring. The package does not support this.
- Joints and springs are applied when `AvbdConstraintBuffers.Rebuild` runs. `AvbdSolver.Step` calls `Rebuild` when constraints are pending. A rebuild reads data back from the GPU. Add constraints in groups, not in every frame.

## Dispose

`AvbdBodyBuffers`, `AvbdConstraintBuffers`, `AvbdSolver` and the helper classes hold GPU buffers. All of them have a `Dispose` function. Call it when you do not need the object. If you do not call it, the GPU memory stays in use.

Dispose objects in the opposite order from the order of creation. The solver does not own the body buffers or the constraint buffers that you give it.
