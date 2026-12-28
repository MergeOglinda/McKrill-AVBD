# Constraints

This page describes `AvbdConstraintBuffers`. This class holds the joints, the hinges, the springs and the contacts of a world.

## Overview

| Constraint | How to make it | Description |
| --- | --- | --- |
| Joint | `AddJoint` | A ball-socket joint with an optional angle lock. A joint can break, or give way (plastic joint). |
| Hinge | `AddHinge` | Two ball-socket joints on a line. The two bodies turn about this line. |
| Spring | `AddSpring` | A spring between a point of each of two bodies. |
| Contact | `contactCapacity` | The solver finds contacts itself. You give only the capacity. |

`AddJoint`, `AddHinge` and `AddSpring` record the constraint on the CPU. The constraint is not active until the next `Rebuild`. `AvbdSolver.Step` calls `Rebuild` if constraints are pending.

## Constructor

```csharp
public AvbdConstraintBuffers(AvbdBodyBuffers bodies, int capacity,
                             AvbdShaderSet shaderSet = null,
                             int contactCapacity = 0, int plasticCapacity = 0,
                             int? groundContactCapacity = null)
```

| Parameter | Description |
| --- | --- |
| `bodies` | The body buffers that the constraints refer to. It cannot be null. |
| `capacity` | The number of joints and springs. It cannot change later. It must be from 1 to `MaxConstraints`. Use 1 if you add no joints. |
| `shaderSet` | The compute shaders. Use `null` to load the shader set of the package. |
| `contactCapacity` | The number of manifold slots (see below). Use 0 for a world without contacts. The largest value is `MaxContactManifolds`. |
| `plasticCapacity` | The number of joints that can give way (plastic joints). Use 0 if no joint gives way. It must not be more than `capacity`. |
| `groundContactCapacity` | The number of manifold slots for contacts with the heightfield body (the ground). Use `null` for the smaller of `contactCapacity` and the body capacity. Use 0 if there is no heightfield. The largest value is `MaxContactManifolds`. It must be 0 if `contactCapacity` is 0. |

The constructor throws an `ArgumentOutOfRangeException` if a number is out of range. It throws an `InvalidOperationException` if the device does not support compute shaders or if the shader set is missing.

### Constants

| Constant | Value | Description |
| --- | --- | --- |
| `MaxConstraints` | 10,000,000 | The largest value of `capacity`. |
| `MaxContactManifolds` | 500,000 | The largest value of `contactCapacity`. This size uses 272 MB. |

## Contacts

If `contactCapacity` is above 0, the world has contacts. The solver then runs the broadphase and the narrow phase in each step. The bodies collide. If `contactCapacity` is 0, the bodies pass through each other.

A manifold slot holds the contacts of one pair of touching bodies. A pair has up to 8 contact points. Use a capacity of a few slots for each touching pair of bodies. A body in a stack or in a pyramid touches about three other bodies. A pair that finds no free slot gets no contacts until a slot is free.

Contacts with the heightfield body use their own slots, after the `contactCapacity` slots. Each body that touches the ground uses one of these slots. A body that finds no free ground slot gets no ground contacts until a slot is free. These slots use memory also if there is no heightfield. Set `groundContactCapacity` to 0 to save this memory. Refer to [Heightfield](api-heightfield.md).

The contacts use the `friction` of the two bodies. A sphere touches a box or a sphere in one contact point.

| Member | Description |
| --- | --- |
| `HasContacts` | `true` if the object has a contact capacity above 0. |
| `ContactCapacity` | The number of manifold slots for pairs of bodies. |
| `GroundContactCapacity` | The number of manifold slots for contacts with the heightfield body. |

## AddJoint

```csharp
public int AddJoint(
    BodyHandle bodyA, BodyHandle bodyB, float3 rA, float3 rB,
    float stiffnessLin = float.PositiveInfinity, float stiffnessAng = 0f,
    float fracture = float.PositiveInfinity,
    float yield = float.PositiveInfinity, float bendLimit = float.PositiveInfinity,
    float fractureLinear = float.PositiveInfinity, float yieldLinear = float.PositiveInfinity,
    float stretchLimit = float.PositiveInfinity)
```

Adds a ball-socket joint with an optional angle lock. Returns the index of the constraint. Returns -1 if all constraint slots are in use, or if no plastic capacity remains. In this case `OverflowCount` increases by 1.

The joint keeps the anchor point `rA` on body A and the anchor point `rB` on body B at the same place in the world.

### Parameters

| Parameter | Description |
| --- | --- |
| `bodyA` | The first body. If the handle is not valid, the joint is a pin to the world. Then `rA` is a point in world space. |
| `bodyB` | The second body. It must be alive. It must not be the same body as `bodyA`. |
| `rA` | The anchor on body A, in the body frame of A (or in world space if `bodyA` is not valid). |
| `rB` | The anchor on body B, in the body frame of B. |
| `stiffnessLin` | The stiffness of the linear row. Use a number that is 0 or more. Use `float.PositiveInfinity` for a hard joint. |
| `stiffnessAng` | The stiffness of the angle lock. Use 0 for no angle lock. Use a number above 0 for a soft lock. Use `float.PositiveInfinity` for a hard lock. |
| `fracture` | The joint breaks when the norm of the angular multiplier is above this value. It must not be negative. Use `float.PositiveInfinity` for a joint that does not break. It has an effect only if `stiffnessAng` is `float.PositiveInfinity`. |
| `yield` | A finite value makes the joint plastic (see below). It is the norm of the angular multiplier above which the joint gives way. It must be above 0. |
| `bendLimit` | A plastic joint breaks when it has bent more than this angle, in radians, from its original rest rotation. It must be above 0 and not more than pi. It needs a finite `yield`. |
| `fractureLinear` | The joint breaks when the norm of the linear multiplier is above this value. It needs `stiffnessLin` to be `float.PositiveInfinity`. |
| `yieldLinear` | A finite value makes the linear row plastic. It is the norm of the linear multiplier above which the row gives way. It must be above 0. It needs `stiffnessLin` to be `float.PositiveInfinity`. |
| `stretchLimit` | A linear plastic joint breaks when the anchor on body A has moved more than this distance, in meters, from where it was. It must be above 0 and finite. It needs a finite `yieldLinear`. |

### Plastic joints

A normal joint is rigid, or it breaks. A plastic joint gives way. When the multiplier is above the yield value, the solver holds the multiplier at the yield value. The joint keeps the bend (or the stretch) that it has, and it does not spring back.

- A plastic joint needs buffers that you made with a `plasticCapacity` above 0. If the capacity is 0, `AddJoint` throws an `InvalidOperationException`.
- An angular yield needs a hard angle lock (`stiffnessAng` is `float.PositiveInfinity`).
- A linear yield needs a hard linear row (`stiffnessLin` is `float.PositiveInfinity`).
- Make the fracture value higher than the yield value. If the fracture value is lower, the joint breaks before it can give way. `AddJoint` writes a warning one time for each constraint buffer object.
- A soft row has no multiplier. A joint that must break or give way cannot have a soft row. If you need a soft joint that breaks, use a hard joint and add a spring (`AddSpring`) next to it.

### Exceptions

`AddJoint` throws an `ArgumentException` in these cases:

- `bodyA` is a stale handle.
- `bodyB` is invalid or stale.
- `bodyA` and `bodyB` are the same body.
- An anchor is not finite.
- A stiffness is negative.
- `fracture` or `fractureLinear` is negative.
- A value does not obey the needs in the table above.

It throws an `InvalidOperationException` if the joint is plastic and the buffers have no plastic capacity.

### Example

A rigid joint that breaks, between the right face of box `a` and the left face of box `b`. Each box is 1 m wide.

```csharp
int index = constraints.AddJoint(
    a, b,
    new float3(0.5f, 0f, 0f), new float3(-0.5f, 0f, 0f),
    stiffnessLin: float.PositiveInfinity,
    stiffnessAng: float.PositiveInfinity,
    fracture: 5000f);
if (index < 0)
    Debug.LogWarning("No room for the joint.");
```

## AddHinge

```csharp
public HingeJoints AddHinge(
    BodyHandle bodyA, float3 positionA, quaternion rotationA,
    BodyHandle bodyB, float3 positionB, quaternion rotationB,
    float3 axisPoint1, float3 axisPoint2,
    float stiffness = float.PositiveInfinity, float fractureLinear = float.PositiveInfinity,
    float yieldLinear = float.PositiveInfinity, float stretchLimit = float.PositiveInfinity,
    float friction = 0f)
```

Adds a hinge. A hinge is two ball-socket joints without an angle lock. The anchors of the two joints are two points of a line. This line is the hinge axis. The two bodies cannot move apart at these two points. Thus they can only turn about the axis, relative to each other.

Without `friction`, the hinge turns freely. It has no angle limit, no motor and no damping. Inertia, gravity, drag and contacts act on it.

You give the axis in world space. You also give the pose that each body has now. The buffers do not read the poses back. The package uses the poses to calculate the anchors in the two body frames, so that the joints start satisfied.

### Parameters

| Parameter | Description |
| --- | --- |
| `bodyA`, `positionA`, `rotationA` | The first body and its pose now. If `bodyA` is not valid, it is the world. The axis points are then the anchors as they are. |
| `bodyB`, `positionB`, `rotationB` | The second body and its pose now. |
| `axisPoint1`, `axisPoint2` | Two points of the axis, in world space. They must be more than 0.0001 m apart. The hinge is then stiffer about the other axes. Put them far apart, they do not need to be near the bodies. |
| `stiffness` | The stiffness of the two linear rows. Use `float.PositiveInfinity` for a hard hinge. |
| `fractureLinear` | Each of the two joints breaks when the norm of its linear multiplier is above this value. It needs a hard hinge. If one joint breaks, the other joint stays. It is then a ball joint. |
| `yieldLinear` | As in `AddJoint`. It needs a hard hinge and a plastic capacity above 0. |
| `stretchLimit` | As in `AddJoint`. It needs a finite `yieldLinear`. |
| `friction` | Friction for the hinge to turn against. Above 0, the first joint gets a hard angular row with this value as its angular yield. A load across the axis uses part of the value. It needs a plastic capacity above 0 (one plastic joint for each hinge). It works with soft and hard hinges. |

A hinge has no angular fracture and no bend limit.

Several hinges with the same two axis points between different pairs of bodies are consistent. They share the load. Use this to hang a plate on a row of voxels.

### Return value

Returns a `HingeJoints` struct. A hinge needs room for 2 joints. If there is not enough room, the function adds nothing and returns `HingeJoints.None`.

| Member of `HingeJoints` | Description |
| --- | --- |
| `First` | The index of the joint at the first axis point. |
| `Second` | The index of the joint at the second axis point. |
| `IsValid` | `true` if the hinge was added. |
| `HingeJoints.None` | The result when there was no room. |

Throws an `ArgumentException` if a position, a rotation or an axis point is not finite, if a rotation is zero, or if the two axis points are the same point. It also throws an `ArgumentException` for the reasons that `AddJoint` lists. An example is a stale handle.

## AddSpring

```csharp
public int AddSpring(BodyHandle bodyA, BodyHandle bodyB, float3 rA, float3 rB,
                     float stiffness, float rest = -1f)
```

Adds a spring between a point on body A and a point on body B. Both points are in body frames. Returns the index of the constraint, or -1 if all slots are in use.

| Parameter | Description |
| --- | --- |
| `bodyA`, `bodyB` | The two bodies. Both must be alive. They must be different bodies. |
| `rA`, `rB` | The two points, each in the frame of its body. |
| `stiffness` | The stiffness. It must be finite and not negative. |
| `rest` | The rest length, in meters. A negative value means the distance between the two points at the time of the next `Rebuild`. |

Throws an `ArgumentException` for a stale or invalid handle, for the same body twice, or for a value that is not finite.

## Rebuild

```csharp
public void Rebuild()
```

Applies the pending body edits. Then it completes and uploads the new constraints. It builds the constraint list of each body and colors the constraint graph. It does this on the GPU.

`AvbdSolver.Step` calls `Rebuild` if constraints are pending. Call it yourself only if you need the constraints at once. For example, call it before you give joint indices to `AvbdGroupRotator`.

`Rebuild` reads data back from the GPU, and the CPU waits for it. Call it when the set of constraints changes. Do not call it in every frame.

## Status and counts

| Member | Description |
| --- | --- |
| `Capacity` | The number of joints and springs that the object can hold. |
| `Count` | The number of constraints that you added, including those that are not uploaded yet. |
| `OverflowCount` | The number of add calls that failed because no slot was free. |
| `HasPendingChanges` | `true` if you added constraints since the last `Rebuild`. |
| `HasPlasticJoints` | `true` if the object has a plastic capacity above 0. |
| `PlasticCapacity` | The number of joints that can be plastic. |
| `PlasticCount` | The number of plastic joints that you added. |
| `BrokenCount` | The number of joints and springs that broke, as of the last list build. The first read after a build waits for the GPU. Do not read it in every frame. |
| `ReadIntactJointLinks(List<int2> links)` | Clears `links` and fills it with one entry for each joint that is not broken and joins two bodies. `x` and `y` are the slots of the two bodies. Springs and joints to the world are not in the list. Returns the number of joints. It reads all constraint records back from the GPU. Use it for a click, not in every frame. |
| `ReadSolveFailures()` | Returns the number of primal solves that the solver skipped since the last `ClearStatus`, because the 6x6 system was not positive definite. |
| `ClearStatus()` | Sets the solve failure count to 0. |

With `ReadIntactJointLinks` you can walk the joint graph on the CPU. For example, you can find all bodies that a joint holds to one body.

## Graph coloring

The solver solves bodies in groups of one color. Bodies of one color do not share a constraint. The properties in this section tune this coloring. The defaults are good for most scenes. Change them only after you measured with a GPU trace.

| Member | Default | Description |
| --- | --- | --- |
| `ColorCount` | | The number of colors that the primal stage dispatches in each iteration. After `Rebuild` it is the exact number of colors. After a step with contacts it is an upper limit that is a few above the colors in use. |
| `PersistentColoring` | `true` | With contacts, the solver keeps the colors of the last step. It colors again only the bodies that now have the color of a neighbor. The CPU does not wait for the GPU. If you set `false`, the solver colors from scratch in every step and waits for the result. It has an effect only with `GraphColoringOrder.Hashed`. |
| `ColoringFreshInterval` | 64 | The number of steps with kept colors between two colorings from scratch. The value 0 colors from scratch in every step. |
| `ColoringOrder` | `Hashed` | Which body gets a color first. See below. A change takes effect at the next `Rebuild`. |
| `ColoringReductionPasses` | 0 | The number of color reduction passes after each coloring from scratch. Fewer colors mean fewer dispatches of the primal sweep. A lattice of voxels needs about one sixth fewer colors with 4 passes. A change takes effect at the next `Rebuild`. |
| `LastColoringRounds` | | The number of rounds that the last coloring needed. |

### GraphColoringOrder

| Value | Description |
| --- | --- |
| `Hashed` | A hash of the slot decides which body is first. The chains are short, and few rounds are needed. This is the default. |
| `SlotOrder` | A higher slot is first. The coloring is the same as the coloring of the reference solver. Use it to compare the GPU solver with the reference solver. |

## Dispose

```csharp
public void Dispose()
```

Releases all buffers of the object. You can call it more than one time. After `Dispose`, other members throw an `ObjectDisposedException`.
