# Problems

This page lists the exceptions, the error values and the problems that you can find when you use the package. Each entry gives the cause and the action to take.

## Error values

| What you see | Cause | Action |
| --- | --- | --- |
| `AvbdBodyBuffers.Spawn` returns `BodyHandle.Invalid`. | All body slots are in use. `OverflowCount` increases. | Make the capacity larger, or remove bodies. Always check `IsValid` on the handle. |
| `AddJoint` or `AddSpring` returns -1. | All constraint slots are in use, or (for a plastic joint) all plastic slots are in use. | Make the `capacity` or the `plasticCapacity` larger. |
| `AddHinge` returns `HingeJoints.None`. | There is no room for 2 joints. | Make the `capacity` larger. |
| A function that changes a body returns `false`. | The handle is invalid or stale. The body was removed. | Do not keep handles of removed bodies. Use `IsAlive` to test a handle. |
| `AddForceField` returns `ForceFieldHandle.Invalid`. | 16 force fields exist already (`MaxForceFields`). | Remove a field that you do not need. |
| `Explode` returns `false`. | 16 explosions are queued for the next step, or the body is not alive. | Wait for the next step and try again. |

## Exceptions

| Exception | Cause | Action |
| --- | --- | --- |
| `ArgumentException` from `Spawn` or a `Set` function. | A value is not finite or is out of range. For example, the size is 0, the density is negative, or the rotation is zero. | Check the values. See [Bodies](api-bodies.md). |
| `ArgumentException` from `AddJoint`, `AddHinge` or `AddSpring`. | A body handle is stale or invalid, the two bodies are the same, a value is not finite, or a limit does not obey the rules for the other values. | See the list of rules in [Constraints](api-constraints.md). |
| `InvalidOperationException` from `AddJoint`. | The joint is plastic, but the constraint buffers have no plastic capacity. | Make the buffers with a `plasticCapacity` above 0. |
| `InvalidOperationException` ("The AvbdShaderSet asset was not found"). | The asset of the shader set is missing. | Make sure that the package is complete. Do not remove the `Resources` folder of the package. |
| `InvalidOperationException` ("Compute shaders are not supported"). | The device does not support compute shaders. | Use a device that supports them. |
| `InvalidOperationException` from `ApplyEdits`. | You called it with pending edits while the solver records a step for the asynchronous compute queue. | Do not call it in a `BeforeVelocityUpdate` handler or in a `RenderStateReady` handler. |
| `ArgumentOutOfRangeException` from a constructor. | A capacity is out of range. | Use the limits in [Bodies](api-bodies.md) and [Constraints](api-constraints.md). |
| `ObjectDisposedException`. | You used an object after `Dispose`. | Make a new object, or do not use the old one. |

## Problems in the simulation

### The bodies pass through each other

The constraint buffers have no contact capacity. Make them with a `contactCapacity` above 0. See [Constraints](api-constraints.md).

### The bodies collide, but some contacts are missing

The manifold slots are all in use. A pair of touching bodies that finds no free slot gets no contacts. Make the `contactCapacity` larger.

### A joint has no effect

- A joint is active only after `Rebuild`. `Step` calls it for you. If you read data before the first step, call `Rebuild`.
- Check the stiffness. A joint with `stiffnessAng` 0 has no angle lock. A joint with a finite `stiffnessLin` is soft.
- Check the anchors. They must be in the body frames, not in world space. Only the anchor `rA` of a joint to the world (invalid `bodyA`) is in world space.

### A joint does not break

- The angular `fracture` value has an effect only if `stiffnessAng` is `float.PositiveInfinity`.
- The `fractureLinear` value has an effect only if `stiffnessLin` is `float.PositiveInfinity`.
- Check the value. If the value is too high, the joint does not break.

### A joint that must give way breaks at once

The fracture value is lower than the yield value. Make the fracture value higher. `AddJoint` writes a warning in this case.

### The scene is upside down, or gravity has the wrong direction

The default gravity is (0, -10, 0). Unity uses y up. If you use data from the upstream demo (z up), set `AvbdSolverSettings.gravity` to (0, 0, -10).

### The solver skips solves

`AvbdConstraintBuffers.ReadSolveFailures` returns a count above 0. This is the number of primal solves that the solver skipped, because the 6x6 system was not positive definite. In these solves the solver did not update the body. Call `ClearStatus`, run some steps, and read the count again. If the count keeps growing, the scene has a numeric problem. Make a small scene that shows the problem and report it.

### A body stays in the air

Sleeping is on, and the body sleeps. This can occur after you remove the body below it, or after you change the gravity. It can also occur after you move the body with `AvbdGroupMover` or `AvbdGroupRotator`. Call `AvbdBodyBuffers.Wake`. See [What does not wake a body](sleeping.md#what-does-not-wake-a-body).

### A kinematic body goes through other bodies

Sleeping is on, and the other bodies sleep. A kinematic body does not wake them. Call `AvbdBodyBuffers.Wake` for the bodies near the kinematic body.

### Bodies stay asleep after you turn sleeping off

The solver cannot wake bodies when `enableSleeping` is `false`. See [Turn sleeping off](sleeping.md#turn-sleeping-off).

### Bodies do not fall asleep

See [Bodies do not fall asleep](sleeping.md#bodies-do-not-fall-asleep).

## Problems with the GPU

### The CPU waits for the GPU

These functions read data back from the GPU, and the CPU waits for it: `AvbdConstraintBuffers.Rebuild`, `BrokenCount`, `ReadIntactJointLinks`, `ReadSolveFailures`, `AvbdConnectivity.ReadMarks`, `AvbdConnectivity.ReadStatus`, the `Read` functions of `AvbdIslands` and `GraphicsBuffer.GetData` on a body buffer. Do not call them in every frame in a large scene.

### The data that I read back is not current

The asynchronous compute modes can leave work on the GPU after `Step` returns. Call `AvbdBodyBuffers.WaitForAsyncWork` before you read or write a body buffer.

### The picture is one frame late

`OverlapStepWithRendering` is on. The GPU draws the poses of the end of the last step while the new step runs. Set the option to `false` if you do not accept this. See [Rendering](rendering.md).

## Memory

The GPU memory use depends on the capacities that you give.

| Buffer | Memory |
| --- | --- |
| Body arrays | `BodyBufferCapacity.BytesPerBody` (296) bytes for each body slot. |
| Contacts | A contact capacity of 500,000 uses 272 MB. |
| Sleeping | Approximately 40 more bytes for each body slot, when sleeping is on. |

Use `BodyBufferCapacity.BodyArrayBytes` to find the memory of the body arrays for a capacity.
