# Group rotation

This page describes the classes that turn and move a part of an object, for example a flap of a wing or a landing gear: `AvbdGroupRotator`, `GroupRotateSet`, `AvbdConnectivity` and the group drives.

## What the classes do

`AvbdGroupRotator` turns a group of bodies about a point on the GPU. It also turns the joints that join the group to the rest of the object. Thus the group stays one piece, and no joint pulls it back. For example, a lower arm turns relative to an upper arm, and the joints at the elbow turn with it.

The CPU does not read the bodies or the joints. The solver runs each call in order with the steps and the edits before and after it.

Use these classes in this way:

1. Select the bodies of the part with a `BodySelection`.
2. Find the joints that join the part to the rest. Use the indices that `AddJoint` returned. Call `AvbdConstraintBuffers.Rebuild` after you add them.
3. Call a function of `AvbdGroupRotator`, or add a drive to `AvbdGroupRotationDriver` to turn the part a little in each step.

## Terms

| Term | Meaning |
| --- | --- |
| Group | The bodies that turn. You give them as a `BodySelection`. |
| Pivot body, pivot point | The body that holds the center of rotation, and the point in the frame of this body. The GPU finds the world position when the call runs. The pivot body can be in the group. |
| Border joint | A joint with exactly one body in the group. These joints are patched. A joint with both bodies in the group, or none, is not changed. |
| Master | A body in the core of an object. A body is connected if intact joints join it to the master. |
| Candidates | The bodies that can turn, for example the voxels of a plate. A candidate turns only if it is connected to the master. |

## How the rotation works

- The bodies turn as a teleport, as `AvbdGroupMover` moves bodies. The new position is `pivot + R * (position - pivot)`. The new rotation is `R * rotation`. The start pose follows, unless you set an option (see `GroupRotateOptions`).
- The velocities do not change. Each velocity vector is the same after the rotation as before it.
- Static bodies and free slots never turn. Kinematic bodies turn.
- A border joint stays where it is in the world and keeps its deformation. The joint does not apply a force because of the rotation.
- A plastic joint gets a new rest rotation that matches the turn. A joint that is not plastic has no rest rotation. If it has an angle lock, it keeps pulling the bodies to the relative rotation that they had. The package then writes a warning one time. Make such joints plastic (use a large `yield`) to turn them.
- Multipliers and penalties are not changed.

## AvbdGroupRotator

### Constructor

```csharp
public AvbdGroupRotator(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints = null,
                        GroupBitAllocator bits = null, AvbdShaderSet shaderSet = null)
```

| Parameter | Description |
| --- | --- |
| `bodies` | The bodies to turn. |
| `constraints` | The joints that you can list in a call. Use `null` if you never list joints. |
| `bits` | Where the scratch bit of a call comes from. Use `null` to make an allocator with `GroupBitAllocator.DefaultReservedMask`. Share one allocator with all classes that use scratch bits. |
| `shaderSet` | The compute shaders. Use `null` to load the shader set of the package. |

### Members

| Member | Description |
| --- | --- |
| `Bits` | The `GroupBitAllocator` that the rotator uses. |
| `ValidateInput` | If `true`, each call checks the joint lists: each index is in range, has the right kind, and is listed only one time. The default is `false`, because the checks walk every listed joint on the CPU. Turn it on in tests and while you build the lists. The kernels ignore an index that is out of range, a constraint of the wrong kind and a broken joint. A joint that you list two times is patched two times. |
| `Dispose()` | Releases the GPU buffers of the rotator. You can call it more than one time. |

### Rotate (quaternion)

```csharp
public void Rotate(BodySelection group, BodyHandle pivotBody, float3 pivotLocal,
                   quaternion rotation, IReadOnlyList<int> joints = null,
                   GroupRotateOptions options = GroupRotateOptions.None)
```

Turns the bodies of `group` by `rotation` about a point. Patches the joints in `joints` that cross the border of the group.

| Parameter | Description |
| --- | --- |
| `group` | The bodies to turn. The capacity of the selection must be the capacity of the body buffers. An empty selection does nothing. |
| `pivotBody` | The body that holds the center of rotation. It must be alive. |
| `pivotLocal` | The center of rotation in the frame of `pivotBody`, in meters. |
| `rotation` | The rotation in world space. It must not be zero. The package normalizes it. |
| `joints` | The indices of the joints (or springs) to patch, without repeats. Use `null` for none. The joints need a `Rebuild` after you add them. |
| `options` | See `GroupRotateOptions`. |

### Rotate (axis and angle)

```csharp
public void Rotate(BodySelection group, BodyHandle pivotBody, float3 pivotLocal,
                   float3 axis, float angle, IReadOnlyList<int> joints = null,
                   GroupRotateOptions options = GroupRotateOptions.None)
```

Turns the group about a world-space axis through the pivot point. `angle` is in radians. The axis must not be zero.

### RotateAboutLocalAxis

```csharp
public void RotateAboutLocalAxis(BodySelection group, BodyHandle pivotBody, float3 pivotLocal,
                                 float3 axisLocal, float angle,
                                 IReadOnlyList<int> joints = null,
                                 GroupRotateOptions options = GroupRotateOptions.None)
```

The same as `Rotate`, but you give the axis in the frame of the pivot body. The GPU turns it to a world axis with the pose that the body has when the call runs. Thus the axis stays fixed to the pivot body. Use it for the hinge of a plate that is attached to a body that has turned or tilted.

### RotateConnectedAboutLocalAxis

```csharp
public void RotateConnectedAboutLocalAxis(AvbdConnectivity connectivity, BodySelection group,
                                          BodyHandle pivotBody, float3 pivotLocal,
                                          float3 axisLocal, float angle,
                                          IReadOnlyList<int> joints = null,
                                          GroupRotateOptions options = GroupRotateOptions.None)
```

The same as `RotateAboutLocalAxis`, but only the bodies of `group` that are connected to the master turn. `group` holds the candidates. A candidate that is not marked, for example a voxel of the plate that broke off, stays where it is. If the pivot body is not marked, nothing turns. A joint that is broken is skipped. A joint with both bodies in the turning set, or both outside it, is not changed.

This call does not find the marks. It uses the marks that the last `AvbdConnectivity.Refresh` made. Call `Refresh` first. One `Refresh` in each frame is enough for all rotations.

### Translate

```csharp
public void Translate(BodySelection group, float3 offset,
                      IReadOnlyList<int> joints = null,
                      GroupRotateOptions options = GroupRotateOptions.None)
```

Moves the bodies of `group` by `offset` (a vector in world space, in meters), as a teleport. The border joints are patched so that the joint stays where it is in the world and keeps its deformation. The velocities do not change. A plastic joint needs nothing more, because a translation does not change a rotation.

### TranslateConnected

```csharp
public void TranslateConnected(AvbdConnectivity connectivity, BodySelection group,
                               BodyHandle frameBody, float3 offsetLocal,
                               IReadOnlyList<int> joints = null,
                               GroupRotateOptions options = GroupRotateOptions.None)
```

The same as `Translate`, but only the connected candidates move. `offsetLocal` is in the frame of `frameBody`. The GPU turns it by the rotation that the body has when the call runs. Thus a slide that is fixed to the aircraft moves with the aircraft. If the frame body is not marked, nothing moves. If `frameBody` is `BodyHandle.Invalid`, the offset is in world space and no body must be marked. This call also uses the marks of the last `Refresh`.

### MoveTo and RotateTo

```csharp
public void MoveTo(BodySelection group, BodyHandle referenceBody, float3 referenceLocal,
                   float3 target, float maxDistance = float.PositiveInfinity,
                   IReadOnlyList<int> joints = null,
                   GroupRotateOptions options = GroupRotateOptions.None,
                   AvbdConnectivity connectivity = null)

public void RotateTo(BodySelection group, BodyHandle referenceBody, float3 pivotLocal,
                     quaternion target, float maxAngle = float.PositiveInfinity,
                     IReadOnlyList<int> joints = null,
                     GroupRotateOptions options = GroupRotateOptions.None,
                     AvbdConnectivity connectivity = null)
```

`MoveTo` moves the group by the offset that takes a point of the reference body to `target` in world space. The whole group moves by this offset. It keeps its shape. The reference body does not have to be in the group. `maxDistance` limits the offset, in meters. The direction does not change. If the reference body is free, nothing moves.

`RotateTo` turns the group about `pivotLocal` (a point in the frame of the reference body) by the rotation from the present orientation of the reference body to `target` in world space. It takes the short way. The reference body stays where it is. `maxAngle` limits the angle, in radians.

If you give a `connectivity`, only the marked bodies of the group move or turn. If the reference body is not marked, nothing moves or turns.

### Sets on the GPU

The functions above upload the group and the joint list in each call. If you turn the same part in every frame, use a `GroupRotateSet`. It puts the candidates and the joints on the GPU one time.

```csharp
public GroupRotateSet CreateSet(BodySelection candidates, IReadOnlyList<int> joints = null)
```

Makes a set. The set is a snapshot. It does not follow later changes of `candidates` or `joints`. The package checks the joints here (the constraint buffers must have a `Rebuild` after the last add), and not in each call. Dispose the set when you do not turn the part any more. Dispose it before you dispose the rotator.

| Member of `GroupRotateSet` | Description |
| --- | --- |
| `IsEmpty` | `true` if the candidates were empty when the set was made. A rotation of an empty set does nothing. |
| `JointCount` | The number of joints that the set patches. |
| `Dispose()` | Releases the GPU buffers of the set. |

These functions are the same as the functions above, but they use a set. They do not upload and do not check the lists. They all need an `AvbdConnectivity`:

```csharp
public void RotateConnectedSetAboutLocalAxis(AvbdConnectivity connectivity, GroupRotateSet set,
    BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal, float angle,
    GroupRotateOptions options = GroupRotateOptions.None)

public void TranslateConnectedSet(AvbdConnectivity connectivity, GroupRotateSet set,
    BodyHandle frameBody, float3 offsetLocal,
    GroupRotateOptions options = GroupRotateOptions.None)

public void MoveToConnectedSet(AvbdConnectivity connectivity, GroupRotateSet set,
    BodyHandle referenceBody, float3 referenceLocal, float3 target,
    float maxDistance = float.PositiveInfinity,
    GroupRotateOptions options = GroupRotateOptions.None)

public void RotateToConnectedSet(AvbdConnectivity connectivity, GroupRotateSet set,
    BodyHandle referenceBody, float3 pivotLocal, quaternion target,
    float maxAngle = float.PositiveInfinity,
    GroupRotateOptions options = GroupRotateOptions.None)
```

### RotateAll

```csharp
public void RotateAll(IReadOnlyList<GroupRotation> rotations)
```

Applies the rotations one after the other, in the order of the list. Each rotation starts from what the rotations before it left. The GPU finds the pivot of the second rotation in the poses after the first rotation. A frame can rotate more groups than the group mask has bits, because each rotation gives its bit back.

`GroupRotation` is a struct. Its fields are the parameters of `Rotate`: `group`, `pivotBody`, `pivotLocal`, `rotation`, `joints` and `options`. The constructor takes them in this order. `joints` and `options` are optional.

### GroupRotateOptions

`GroupRotateOptions` is a flags enum. It sets what the call does with the start pose of the bodies. The velocity update uses the start pose: the velocity of a body is its move in the step divided by `dt`.

| Value | Description |
| --- | --- |
| `None` | The start pose is set to the new pose. The move is a jump that gives no velocity. The bodies leave the step at rest. This is the default. |
| `KeepStart` | The start pose does not change. The velocity update then gives each body a velocity from the whole move of the step, including this move. Use it for a move between the solve and the velocity update, in a `BeforeVelocityUpdate` handler. |
| `ShiftStart` | The start pose moves by the same amount as the body. The move gives no velocity and takes none away. A body that was moving leaves the step with the same motion. Use it for a part that you turn about a hinge of a body that flies. Do not use it together with `KeepStart`. The call throws an `ArgumentException` if you do. |

The values `AxisInPivotFrame` and `OnlyConnected` are for the package. Do not give them in a call.

## AvbdConnectivity

`AvbdConnectivity` finds which bodies of an object are still joined to its master body. A plate that broke off the object is not marked. Use one instance for each object.

The marks are the **island** of the master body: the bodies that intact joints hold to the master. The solver finds the islands of the whole scene on the GPU one time in each step, after the last dual update. Sleeping uses the same islands. When you create an `AvbdConnectivity`, the solver starts to find the islands in each step. `Refresh` only turns the label of the master into marks. It is one dispatch and does not read data back. Many objects share the one computation.

A joint to a body that is not dynamic (the world, a static body or a kinematic body) does not hold bodies together. Thus a kinematic master is alone in its island. A joint between two objects makes the two objects one island.

### Constructor

```csharp
public AvbdConnectivity(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints,
                        AvbdShaderSet shaderSet = null)
```

### SetObject

```csharp
public void SetObject(BodyHandle master)
```

Sets the object. Nothing is marked until `Refresh`. The old marks are cleared. Call it again to change the master.

| Parameter | Description |
| --- | --- |
| `master` | A body in the core of the object. It must be alive. If you remove it later, nothing is marked. |

### Refresh

```csharp
public void Refresh()
public void Refresh(bool computeIslands)
```

Marks the bodies that are in the island of the master. It uses the labels of the last islands computation, which the step made. It applies the pending body edits first. It runs in order with the work that you submitted before it. Call it before the rotations of a frame. The marks are a snapshot. A joint that breaks after the last step is not seen until the next step and the next `Refresh`. Nothing is marked until the solver has made the labels one time.

`Refresh(true)` finds the islands first. Use it outside `AvbdSolver.Step`, for example in a test or a tool, where nothing else finds the islands. Do not use it in a step. The step has found the islands already.

### Other members

| Member | Description |
| --- | --- |
| `Master` | The master body that you gave to the last `SetObject`. |
| `HasObject` | `true` after `SetObject`. |
| `ReadMarks()` | Returns a `BodySelection` of the bodies that the last `Refresh` marked. It reads the GPU and waits. Use it for tests, not in every frame. |
| `ReadStatus()` | Returns `(bool valid, bool limitHit)`. `valid` is `true` if a `Refresh` made marks from labels. `limitHit` is `true` if the last islands computation ran out of iterations (`AvbdSolverSettings.islandIterations`). The marks are then those of an earlier computation. It reads the GPU and waits. |
| `Dispose()` | Releases the GPU buffers and tells the solver that the islands are not needed for this object. You can call it more than one time. |

## AvbdGroupRotationDriver

`AvbdGroupRotationDriver` turns and moves groups of bodies a little in each step of an `AvbdSolver`. It does this inside the step, between the last solve and the velocity update. It uses `AvbdSolver.BeforeVelocityUpdate`.

With the default start pose handling (`GroupStartPose.Keep`), the velocity update gives a velocity to each body that turned. The plate then leaves the step with the motion that it had. The next step continues this motion, pushes on what the plate touches, and loads the joints that hold the plate.

You can drive many groups. Each drive has its own target, speed limit and set. The driver applies the drives one after the other, in the order that you added them. If two groups share bodies, the order decides the result.

For each `AvbdConnectivity` that has drives, the driver calls `Refresh` one time in each step, after the solve. The solver finds the islands before this call. The marks are never older than the step. Two drives that use the same connectivity share one `Refresh`.

### Constructor

```csharp
public AvbdGroupRotationDriver(AvbdSolver solver, AvbdGroupRotator rotator)
```

Make `rotator` for the same bodies and constraints. It must live longer than the driver, or you must dispose the driver first.

### GroupStartPose

| Value | Description |
| --- | --- |
| `Keep` | The turn gives the bodies a velocity. This is the default. |
| `Reset` | The move is a jump. The bodies leave the step at rest. |
| `Shift` | The move gives no velocity and takes none away. |

You set the start pose handling when you add a drive. You cannot change it later. A driver can hold drives of all kinds. Add the drives with `Reset` before the drives that keep the start pose of the same bodies.

### AddDrive (rotation)

```csharp
public GroupRotationDrive AddDrive(AvbdConnectivity connectivity, GroupRotateSet set,
                                   BodyHandle pivotBody, float3 pivotLocal, float3 axisLocal,
                                   float maxAngularSpeed,
                                   GroupStartPose startPose = GroupStartPose.Keep)
```

Adds a rotation of the bodies of a set about an axis that is fixed to a pivot body. `pivotLocal` and `axisLocal` are in the frame of the pivot body. Only the bodies of the set that are connected to the master turn. Nothing turns while the pivot body is not marked.

`maxAngularSpeed` is in radians per second. It must be above 0. `float.PositiveInfinity` means no limit. The drive starts at angle 0 with target 0. Set `TargetAngle` to start a turn.

| Member of `GroupRotationDrive` | Description |
| --- | --- |
| `TargetAngle` | The angle, in radians, that the group must have turned in all, from where it was when you made the drive. A positive angle is a right-handed turn about the axis. Each step turns the group toward this angle by at most `MaxAngularSpeed * dt`. |
| `Angle` | The angle that the steps have asked for so far. It is kept on the CPU. A step in which the group did not turn on the GPU still counts. It reaches `TargetAngle` exactly. |
| `MaxAngularSpeed` | The largest turn for each second, in radians. It must be above 0. Infinity is allowed. |
| `IsDone` | `true` when `Angle` is `TargetAngle`. |
| `Restart()` | Sets `Angle` and `TargetAngle` to 0. The next target is relative to where the group is now. The group does not move. |
| `PivotBody` | The pivot body. |
| `StartPose` | The start pose handling of the drive. |

### AddTranslationDrive

```csharp
public GroupTranslationDrive AddTranslationDrive(AvbdConnectivity connectivity,
    GroupRotateSet set, BodyHandle frameBody, float maxSpeed,
    GroupStartPose startPose = GroupStartPose.Keep)
```

Adds a translation of a set. The vector is in the frame of `frameBody`. If `frameBody` is `BodyHandle.Invalid`, it is in world space. Only the connected bodies of the set move. Nothing moves while the frame body is not marked. The drive starts at offset 0 with target 0.

| Member of `GroupTranslationDrive` | Description |
| --- | --- |
| `TargetOffset` | The offset, in meters, that the group must have moved in all, from where it was when you made the drive. It is in the frame of `FrameBody`. |
| `Offset` | The offset that the steps have asked for so far. |
| `MaxSpeed` | The largest move for each second, in meters. It must be above 0. Infinity is allowed. |
| `IsDone` | `true` when `Offset` is `TargetOffset`. |
| `Restart()` | Sets `Offset` and `TargetOffset` to 0. |
| `FrameBody` | The frame body. |

### AddMoveToDrive and AddRotateToDrive

```csharp
public GroupMoveToDrive AddMoveToDrive(AvbdConnectivity connectivity, GroupRotateSet set,
    BodyHandle referenceBody, float3 referenceLocal, float maxSpeed,
    GroupStartPose startPose = GroupStartPose.Keep)

public GroupRotateToDrive AddRotateToDrive(AvbdConnectivity connectivity, GroupRotateSet set,
    BodyHandle referenceBody, float3 pivotLocal, float maxAngularSpeed,
    GroupStartPose startPose = GroupStartPose.Keep)
```

These drives go to an absolute target. They have no "done" state. The target is a position or an orientation, not an amount. The GPU knows where the body is, but the CPU does not. So the drive does the same in each step until you disable it. A body that something pushed away is brought back. Both drives start disabled.

| Member | Description |
| --- | --- |
| `GroupMoveToDrive.TargetPosition` | The world position that the reference point of the reference body must reach. Set it before the step. |
| `GroupMoveToDrive.MaxSpeed` | The largest move for each second, in meters. |
| `GroupMoveToDrive.Enabled` | `false` (default): the steps do nothing. Set it to `true` to move the group. |
| `GroupMoveToDrive.ReferenceBody` | The body whose point is brought to the target. |
| `GroupRotateToDrive.TargetRotation` | The world orientation that the reference body must have. |
| `GroupRotateToDrive.MaxAngularSpeed` | The largest turn for each second, in radians. |
| `GroupRotateToDrive.Enabled` | `false` (default): the steps do nothing. Set it to `true` to turn the group. |
| `GroupRotateToDrive.ReferenceBody` | The body whose orientation is brought to the target. It is also the center of the turn. |

### Other members

| Member | Description |
| --- | --- |
| `DriveCount` | The number of drives that you added and did not remove. |
| `RemoveDrive(GroupDrive drive)` | Stops a drive. The group stays where it is. You can call it more than one time. If the drive belongs to another driver, nothing happens. |
| `Dispose()` | Stops the driver. It drops the drives. The sets, the connectivities and the rotator belong to you. Dispose them yourself. You can call it more than one time. |

### Example

This code turns a flap by 30 degrees in 0.5 seconds.

```csharp
// Setup. "flap" is a BodySelection of the flap voxels.
// "hingeJoints" are the joints between the flap and the wing.
var rotator = new AvbdGroupRotator(bodies, constraints);
var connectivity = new AvbdConnectivity(bodies, constraints);
connectivity.SetObject(masterVoxel);
GroupRotateSet set = rotator.CreateSet(flap, hingeJoints);
var driver = new AvbdGroupRotationDriver(solver, rotator);
GroupRotationDrive drive = driver.AddDrive(connectivity, set, hingeVoxel,
    float3.zero, new float3(1f, 0f, 0f), maxAngularSpeed: math.radians(60f));

// At the time of the command:
drive.TargetAngle = math.radians(30f);

// At the end:
driver.Dispose();
set.Dispose();
connectivity.Dispose();
rotator.Dispose();
```
