# Sleeping

This page describes how bodies sleep and wake. It also describes the settings and functions that control this.

A sleeping body does not move, and the solver does not solve it. This saves time in the solver iterations when many bodies are at rest. A sleeping body still uses time in the broadphase and in the [island](#islands) pass. Measure your scene to find if sleeping makes the step faster.

Sleeping is off by default.

Read [What does not wake a body](#what-does-not-wake-a-body) before you use sleeping. Some changes to a scene need a call of `Wake`.

## Turn sleeping on

Set `enableSleeping` in the solver settings. Start from `AvbdSolverSettings.Default`.

```csharp
AvbdSolverSettings settings = AvbdSolverSettings.Default;
settings.enableSleeping = true;
var solver = new AvbdSolver(bodies, settings, null, constraints);
```

If you make the struct with `new`, all sleep fields are 0. The solver then rejects the settings.

## Terms

| Term | Meaning |
| --- | --- |
| Sleep | The state of a body that the solver does not move and does not solve. |
| Wake | The change from sleep to the normal state. |
| Dynamic body | A body with a mass above 0 that is not kinematic. Only dynamic bodies can sleep. |
| Quiet | A body is quiet in a step if it passes the sleep test. |
| Island | A set of dynamic bodies that joints or contacts hold together. See [Islands](#islands). |
| Driven body | A body that your code moves with a driver. See [Driven bodies](#driven-bodies). |

## When a body falls asleep

The solver does the sleep test for each dynamic body that is awake.

### The quiet test

A body has a reference position. The body is quiet if its position is not more than `sleepDistance` from the reference position. The solver counts the quiet steps.

- If the body moves farther than `sleepDistance`, the count goes to 0. The new position becomes the reference position.
- Each `2 * sleepMinSteps` steps, each awake body gets a new reference position, and its count starts again.

The test uses only the position. It does not use the rotation. A body that turns about its own center is quiet.

With the default values, a body that moves slower than approximately 0.02 m/s can fall asleep.

### The conditions

The bodies of an island fall asleep together. All these conditions must be true:

1. Each awake dynamic body of the island was quiet for `sleepMinSteps` steps in sequence.
2. No spring connects the island to an awake body of a different island that does not obey condition 1.

The solver checks the conditions every `sleepCheckInterval` steps. It also checks them in the last step before the counts start again.

After a body stops, it can take up to approximately `2 * sleepMinSteps` steps until it falls asleep.

## What a sleeping body does

- Its position and rotation do not change. Its velocities are 0.
- Gravity and force fields do not move it.
- Other bodies collide with it as they collide with a static body.
- The solver keeps the forces of its joints and contacts. It uses them again when the body wakes.
- A joint of a sleeping body does not break, unless the other body of the joint is an awake dynamic body.
- The package draws it and ray casts find it, as usual.

A sleeping body is not a static body. Its type does not change.

## When a body wakes

The solver wakes bodies at the start of a step, before the prediction. When one body of an island wakes, all sleeping bodies of the island wake.

| Cause | Details |
| --- | --- |
| An awake dynamic body comes near. | The test is the test of the broadphase. The two bodies do not have to touch. The constraint buffers must have contacts. |
| You change the body. | `SetPose`, `SetVelocity`, `SetShape`, `SetRadius`, `SetFriction`, `SetGroupMask` and `SetKinematic`. `SetAppearanceId` does not wake a body. |
| You call `Wake`. | See [Wake a body](#wake-a-body). |
| You add a joint, a hinge or a spring to the body. | `AddJoint`, `AddHinge` and `AddSpring`. |
| An explosion reaches the body. | The position of the body is inside the radius. The explosion then acts on the body in the same step. |
| A force field acts on a group of the body. | See the table below. |
| A joint or a spring connects the body to an awake dynamic body that is not quiet. | The wake goes through a chain of springs in `sleepWakeRounds` rounds for each step. |

A force field wakes a sleeping body in these cases:

| Kind of field | It wakes a body if |
| --- | --- |
| `Constant` | The force is not zero. |
| `GravityScale` | The scale is not 1. |
| `Drag`, `ShieldedDrag`, `Wing` | The wind is not zero. |
| `Spring` | Always. |

A field that acts on a body wakes it in each step. Thus the body does not stay asleep.

### Wake a body

```csharp
public bool Wake(BodyHandle handle)    // AvbdBodyBuffers
```

Asks a sleeping body to wake before the next step. The function records an edit, as the `Set` functions do. It returns `false` for an invalid handle or a stale handle. It does nothing to a body that is awake.

You do not have to call `Wake` for each body of an island. One body of the island is sufficient.

## What does not wake a body

The changes in this table do not wake a sleeping body. Call `Wake` when you make one of them.

| Change | What you see if you do not call `Wake` | Action |
| --- | --- | --- |
| You remove a body that holds other bodies up. | The sleeping bodies stay in the air. | Call `Wake` for a body that stays, in the same frame as `Remove`. |
| You move or spawn a kinematic body or a static body. | The new or moved body goes into the sleeping bodies. | Call `Wake` for the bodies near it. For a body that moves, do this in each frame. |
| You remove the heightfield body, or spawn a new one to change its heights. | The sleeping bodies stay where they are. They can stay in the air or in the ground. | Call `Wake` for the bodies on it. |
| You move a kinematic body that has a joint to a sleeping body. | The sleeping body does not follow. | Call `Wake` for the sleeping body. |
| You move bodies with `AvbdGroupMover` (`Move` or `Hold`). | The bodies move, but they stay asleep. They can stay in the air. | Call `Wake` for the bodies. While you hold bodies, do this in each frame. |
| You move bodies with `AvbdGroupRotator` or with a group drive. | The bodies move, but they stay asleep. | Call `Wake` before you start the move. |
| You change `gravity` or other solver settings. | The sleeping bodies do not react. | Call `Wake` for the bodies. |

## Turn sleeping off

**Caution:** If you set `enableSleeping` to `false`, the bodies that sleep stay asleep. The solver can no longer wake them.

Wake all bodies and run one step before you turn sleeping off.

```csharp
// "handles" holds the handles of your bodies.
foreach (BodyHandle handle in handles)
    bodies.Wake(handle);
solver.Step();    // Sleeping is still on. The bodies wake in this step.

AvbdSolverSettings settings = solver.Settings;
settings.enableSleeping = false;
solver.Settings = settings;
```

For this procedure, `sleepMinSteps` must be 2 or more. Then no body can fall asleep again in the same step.

## Driven bodies

A driver moves a body from your code. The distance that such a body moves does not tell if it is at rest. Thus the sleep test for a driven body uses the unbalanced force on the body.

A body is driven in these cases:

- `AvbdGroupRotator` or a group drive moved it since the last velocity update. You do not have to mark it.
- You marked it with `AvbdGroupMover.SetDriven`. See [Groups](api-groups.md).

A driven body is quiet if the unbalanced force on it is not more than `sleepForce`. The force is given as a speed: the speed in m/s that the force gives the body in one step.

The count of a body starts again when the body starts or stops to be driven.

`Move` and `Hold` of `AvbdGroupMover` do not mark a body as driven.

## Settings

All fields are in `AvbdSolverSettings`.

| Field | Default | Description |
| --- | --- | --- |
| `enableSleeping` | `false` | Lets bodies sleep. |
| `sleepMinSteps` | 30 | The number of quiet steps in sequence before a body can sleep. It must be 1 or more. |
| `sleepDistance` | 0.01 | The largest distance, in meters, from the reference position for a quiet body. It must be finite and not negative. |
| `sleepForce` | 0.05 | The largest unbalanced force for a quiet driven body, as a speed in m/s. It must be finite and not negative. |
| `sleepCheckInterval` | 2 | The solver does the sleep check every this many steps. It must be 1 or more. |
| `sleepWakeRounds` | 2 | The number of wake rounds through joints and springs in each step. It must not be negative. |
| `islandIterations` | 3 | The number of iterations of the island pass. The value 0 keeps `AvbdIslands.MaxIterations`. It must not be negative. |

The solver checks the `sleep...` fields only if `enableSleeping` is `true`.

## Adjust the settings

### Bodies do not fall asleep

- One body that moves keeps its full island awake. A pile and a jointed object are each one island.
- Check the force fields. A field that acts on a body does not let it sleep.
- If bodies at rest shake a small amount, make `sleepDistance` larger.
- If spheres roll for a long time, set `sphereContactAngularDamping`. If they continue to move slowly on a slope, set `sphereContactLinearDamping` also. See [Solver](api-solver.md).
- An awake body near a sleeping island wakes it in each step. Find why the near body does not fall asleep.

### Bodies fall asleep while they move slowly

Make `sleepDistance` smaller, or make `sleepMinSteps` larger.

## Islands

An island is a set of dynamic bodies that are held together. The package finds the islands on the GPU. It does this again in each step, after the solver iterations. A body with no joint and no contact is an island of its own.

There are two kinds of island:

| Kind | What holds the bodies together | Used by |
| --- | --- | --- |
| Joint island | Joints that are not broken. | `AvbdConnectivity`. See [Group rotation](api-group-rotation.md). |
| Contact island | Joints that are not broken, and contacts. | Sleeping. |

These items do not hold bodies together:

- Springs.
- Joints to the world.
- Joints and contacts with a static body or a kinematic body. Thus the ground, a box or a [heightfield](api-heightfield.md), does not make one island of all the bodies on it.

The island pass runs a fixed number of iterations. If this number is too small, one island can get two or more labels. Then the parts can fall asleep separately. If this occurs, make `islandIterations` larger.

### AvbdIslands

`AvbdConstraintBuffers.Islands` gives the `AvbdIslands` object of the constraint buffers. You do not need it to use sleeping. Use it for tests and tools.

Each body slot gets a label. The label is the smallest slot of the bodies in the island.

| Member | Description |
| --- | --- |
| `MaxIterations` | The number of iterations of each pass. At least 1. The default is 3. `AvbdSolver.Step` replaces it with `islandIterations` if `islandIterations` is above 0. |
| `CompressPasses` | The number of pointer-jumping passes after each iteration. At least 1. The default is 4. |
| `Compute(AvbdConstraintBuffers constraints, bool contacts = false)` | Finds the joint islands. If `contacts` is `true`, it also finds the contact islands. `Step` calls it for you. |
| `ReadContactLabels()` | Returns the contact island label of each body slot. |
| `ReadContactStatus()` | Returns `(bool lastDone, bool ranOut)` for the contact islands. `ranOut` is `true` if the iterations were not sufficient to check the result. The labels can still be correct. |
| `ReadLabels()` | Returns the joint island label of each body slot. |
| `ReadStatus()` | Returns `(bool published, bool lastDone, bool ranOut)` for the joint islands. |

The `Read` functions make the CPU wait for the GPU. Do not call them in each frame.

The constraint buffers dispose the object. Do not dispose it yourself.

## Find if a body sleeps

The package has no public function that tells if a body sleeps. For a test or a tool, read bit 2 of the body's word in `AvbdBodyBuffers.Flags`. The layout of this buffer is internal and can change.

## Memory

When you turn sleeping on, the package makes more GPU buffers. They use approximately 40 bytes for each body slot. The package keeps them until you dispose the solver and the constraint buffers.

## The JSON Mesh Import demo

The demo has the toggle *Sleeping objects* and sliders for `sleepMinSteps`, `sleepDistance` and `sleepForce`. The demo does not wake bodies when you turn the toggle off. Use Reset to start again.
