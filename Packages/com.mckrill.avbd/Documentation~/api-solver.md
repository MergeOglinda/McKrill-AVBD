# Solver

This page describes `AvbdSolver` and `AvbdSolverSettings`.

## AvbdSolverSettings

`AvbdSolverSettings` is a struct that holds the constants of the solver. Get a struct with good values from `AvbdSolverSettings.Default`. Then change the fields that you need.

```csharp
AvbdSolverSettings settings = AvbdSolverSettings.Default;
settings.iterations = 20;
```

### Fields

| Field | Default | Description |
| --- | --- | --- |
| `dt` | 1/60 | The time of one step, in seconds. It must be finite and above 0. |
| `gravity` | (0, -10, 0) | The gravity acceleration. It acts on bodies with a mass above 0. It must be finite. |
| `iterations` | 10 | The number of solver iterations in one step. One iteration is one primal pass and one dual pass. More iterations give a stiffer result and take more time. It must not be negative. |
| `alpha` | 0.925 | The stabilization parameter. The value 1 gives no stabilization. The value 0 gives full stabilization. It must be from 0 to 1. |
| `betaLin` | 10000 | The rate at which the penalty of linear constraints grows. It must be finite and not negative. |
| `betaAng` | 100 | The rate at which the penalty of angular constraints grows. It must be finite and not negative. |
| `gamma` | 0.999 | The decay of the multipliers and penalties that the solver keeps from the last step (warm start). It must be from 0 to 1. |
| `penaltyMin` | 1 | The lowest penalty that a constraint row can have. It must be finite and above 0. |
| `penaltyMax` | 1e10 | The highest penalty that a constraint row can have. It must be finite and not less than `penaltyMin`. |
| `sphereContactAngularDamping` | 0 | The rolling resistance of spheres. See below. |
| `sphereContactLinearDamping` | 0 | The linear velocity damping of spheres. See below. |
| `enableSleeping` | `false` | Lets bodies that are at rest sleep. See [Sleeping](sleeping.md). |
| `sleepMinSteps` | 30 | The number of quiet steps before a body can sleep. |
| `sleepDistance` | 0.01 | The largest distance, in meters, that a quiet body moves from its reference position. |
| `sleepForce` | 0.05 | The largest unbalanced force for a quiet driven body, as a speed in m/s. |
| `sleepCheckInterval` | 2 | The number of steps between two sleep checks. |
| `sleepWakeRounds` | 2 | The number of wake rounds through joints and springs in each step. |
| `islandIterations` | 3 | The number of iterations of the island pass. See [Islands](sleeping.md#islands). |

The defaults of `alpha`, `betaLin`, `betaAng`, `gamma`, `penaltyMin` and `penaltyMax` are the values of the upstream avbd-demo3d solver. Change them only if you know the AVBD method.

### Rolling resistance of spheres

`sphereContactAngularDamping` is a rate in 1/s. A sphere body that touches another body loses angular velocity at this rate. At the end of each step, the solver multiplies the angular velocity of the sphere by `exp(-rate * dt)`. A rolling sphere then slips a little on the ground. Friction removes the slip from the linear velocity, and the sphere comes to rest.

- The value 0 switches the damping off. This is the default.
- The damping does not act on boxes.
- The damping does not act on a sphere in the air.
- The damping also acts on a sphere that has a joint or a spring, if the sphere touches another body.

### Linear velocity damping of spheres

`sphereContactLinearDamping` is a rate in 1/s. A sphere body that touches another body loses linear velocity at this rate. At the end of each step, the solver multiplies the linear velocity of the sphere by `exp(-rate * dt)`. The value 0 switches the damping off. This is the default.

The damping acts on the same spheres as `sphereContactAngularDamping`. It decreases the velocity in all directions. Thus a sphere also falls more slowly while it touches another body, and it follows a moving body less well.

On a slope, a sphere does not stop fully, because gravity moves it in each step. The two damping values only decrease its speed. With large values of both, the speed is approximately `g * sin(angle) * dt / 1.4` for a solid sphere. At 60 Hz and 5 degrees, this is approximately 1 cm/s. A sphere this slow can fall asleep. See [Sleeping](sleeping.md).

### Validate

```csharp
public void Validate()
```

Throws an `ArgumentException` if a value is out of range. The solver calls this function when you give it settings.

## AvbdSolver

`AvbdSolver` runs the solver stages on the GPU for the bodies of one `AvbdBodyBuffers` object. The solver does not own the body buffers or the constraint buffers. You must dispose them yourself.

### Constructor

```csharp
public AvbdSolver(AvbdBodyBuffers bodies, AvbdSolverSettings settings,
                  AvbdShaderSet shaderSet = null, AvbdConstraintBuffers constraints = null)
```

| Parameter | Description |
| --- | --- |
| `bodies` | The bodies to simulate. It cannot be null. |
| `settings` | The solver constants. |
| `shaderSet` | The compute shaders. Use `null` to load the shader set of the package. |
| `constraints` | The joints, springs and contacts. Use `null` for a world of free bodies without constraints. |

If you give no constraint buffers, the solver makes an empty set of its own when the first step runs. The solver releases this set in `Dispose`.

If the constraint buffers have a contact capacity above 0, the solver runs the broadphase and the narrow phase in each step. Then the bodies collide.

The constructor throws an `InvalidOperationException` if the shader set or a shader of the set is missing.

### Settings

```csharp
public AvbdSolverSettings Settings { get; set; }
```

The current settings. The new values apply at the next step. The setter throws an `ArgumentException` for a value that is out of range.

### Step

```csharp
public void Step()
```

Runs one step of the simulation. The step advances the simulation by `Settings.dt`. Call it one time for each time step.

The step does these tasks in this order:

1. It applies the pending body edits.
2. It rebuilds the constraints, if you added constraints since the last rebuild.
3. It runs the broadphase, if the world has contacts.
4. If sleeping is on, it wakes bodies.
5. It runs the prediction.
6. It runs the narrow phase, if the world has contacts.
7. It runs the solver iterations (a primal pass and a dual pass in each iteration).
8. It finds the islands, if sleeping is on or an `AvbdConnectivity` exists.
9. It raises the `BeforeVelocityUpdate` event.
10. It updates the velocities.
11. If sleeping is on, it puts bodies that are at rest to sleep. It does this every `sleepCheckInterval` steps. It also does this in the last step before the quiet counts start again.

Call `Step` from the main thread only. Do not call it from a `BeforeVelocityUpdate` handler.

A rebuild of the constraints reads data from the GPU, and the CPU waits for it. A step with contacts does not wait.

### Dispose

```csharp
public void Dispose()
```

Releases the constraint buffers that the solver made for itself, if any, and the broadphase. You can call it more than one time.

## Explosions

An explosion gives a radial impulse to the bodies near a point. You queue an explosion. The next `Step` applies it.

A body in range receives a velocity change of `impulse * (1 - distance / radius)^2 / mass` along the line from the center. Thus a light body flies faster than a heavy body. At the edge of the radius the change is zero. The impulse acts a little away from the center of mass, so the body also gets a small spin.

An explosion does not act on static bodies or on kinematic bodies. It wakes the sleeping bodies in its radius (see [Sleeping](sleeping.md)). The constraints and contacts solve the step as usual. Thus a structure of joined bodies is loaded through its joints.

### Explode (world position)

```csharp
public bool Explode(float3 center, float radius, float impulse)
```

| Parameter | Description |
| --- | --- |
| `center` | The position of the explosion in world space. |
| `radius` | The reach, in meters. It must be above 0. |
| `impulse` | The impulse, in N s, that a body at the center receives. A negative value makes an implosion. |

Returns `false` if `MaxExplosionsPerStep` explosions are already queued for the next step. The explosion is then dropped.

Throws an `ArgumentException` if a value is not finite or if the radius is not above 0.

### Explode (point on a body)

```csharp
public bool Explode(BodyHandle body, float3 localCenter, float radius, float impulse)
```

The same as the function above, but `localCenter` is a point in the body frame of `body`. The GPU converts the point to a world position at the start of the step. It uses the pose that the last step made. Use this function when the explosion was requested some frames ago, for example after a ray cast. The explosion then goes off where the point of the body is now.

Returns `false` if the body is not alive or if the queue is full. If you remove a body before the step applies the explosion, there is no explosion.

### Related members

| Member | Description |
| --- | --- |
| `MaxExplosionsPerStep` | A constant. The largest number of explosions that one step applies. The value is 16. |
| `PendingExplosionCount` | The number of explosions that are queued for the next step. |

## Force fields

The solver holds force fields. A force field acts on a group of bodies in each step. For the functions `AddForceField`, `UpdateForceField`, `RemoveForceField`, `IsForceFieldAlive` and `ForceFieldCount`, see [Force fields](api-forces.md).

## Events

### BeforeVelocityUpdate

```csharp
public event System.Action BeforeVelocityUpdate;
```

The solver raises this event in each step. It is raised after the last solver iteration and before the velocity update. At this point the constraints are solved. The solver marks the joints that broke in this step as broken.

A handler can move bodies. Some handlers keep the start pose of the bodies (see `GroupRotateOptions.KeepStart`). Then the velocity update gives each body a velocity from the full move of the step. This includes the move of the handler. `AvbdGroupRotationDriver` uses this event.

Rules for a handler:

- It runs on the main thread, inside `Step`.
- It must not call `Step`.
- It must not wait for the GPU, read data back or upload data.
- If it adds or removes bodies or constraints, the changes apply at the start of the next step.
- If it throws an exception, the velocity update still runs. Then the exception leaves `Step`.

When the event has a handler, the solver does not use `OverlapTailWithRendering`. The tail then runs in the normal way, because the tail writes poses that the renderer can draw at the same time. Add a handler only when you have work to do.

When `OverlapStepWithRendering` is on, the solver records the step. The handler then runs while the solver records the step, not inside `Step`. Thus the handler can only issue work that is recorded with the step. The dispatches of `AvbdGroupRotator` and `AvbdConnectivity` do this by themselves.

### RenderStateReady

```csharp
public System.Action RenderStateReady { get; set; }
```

A callback that `Step` calls when it is possible to issue the rendering of the frame. It is used with `OverlapStepWithRendering`. The solver calls the callback after it issues the copy of the poses and before it records the dispatches of the step. Typically the handler draws the bodies. The GPU then starts the rendering while the CPU records the step.

The handler must not call a function that waits for the GPU, writes the buffers or reads the buffers back. It must not call `ApplyEdits` or `WaitForAsyncWork`. See [Rendering](rendering.md).

## Options for speed

All options in this section are properties. They take effect at the next step.

| Property | Default | Description |
| --- | --- | --- |
| `FuseDualUpdate` | `true` | Runs the dual update of the joints and contacts inside the primal sweeps. One dual pass runs after the last sweep. The result is the same, apart from rounding. Compare the two settings in a GPU trace on your scene. |
| `OverlapTailWithRendering` | `false` | Runs the final dual update and the velocity update on the asynchronous compute queue. They then overlap the work that the graphics queue does next. Use it when URP shadows are on. |
| `OverlapStepWithRendering` | `false` | Runs the complete step on the asynchronous compute queue. The graphics queue draws the previous step. The picture is one frame behind the physics. This option replaces `OverlapTailWithRendering` when you set both. |

Whether an option makes the simulation faster depends on the GPU and the scene. The two queues share the shader cores. Measure before you decide.

If you use one of the overlap options, call `AvbdBodyBuffers.WaitForAsyncWork` before you read back any buffer or write a body buffer yourself. For details, see [Rendering](rendering.md).

### Status properties

| Member | Description |
| --- | --- |
| `AsyncComputeSupported` | A static property. It is `true` if the GPU and the graphics API support an asynchronous compute queue and graphics fences. |
| `LastStepUsedAsyncTail` | `true` if the last step ran its tail on the asynchronous compute queue. |
| `LastStepUsedAsyncStep` | `true` if the last step ran completely on the asynchronous compute queue. |
| `LastStepUsedRenderGraph` | `true` if the URP renderer feature ran the last step in the render graph of a camera. |

If the platform does not support asynchronous compute, the options have no effect. The step then runs as usual.

## Broadphase

If the constraint buffers have contacts, the solver runs the broadphase for you. You do not need these functions.

| Member | Description |
| --- | --- |
| `BroadphaseEnabled` | `true` if `Step` runs the broadphase. |
| `EnableBroadphase(int dynamicPairCapacity, int staticPairCapacity = 1024)` | Makes `Step` run the broadphase with the given pair capacities. If the world has contacts, this call replaces the broadphase that the solver made. If the world has no contacts, nothing uses the pairs. Then the call only costs time. Use it for tools and tests. |
| `DisableBroadphase()` | Stops the broadphase and releases its buffers. It throws an `InvalidOperationException` if the world has contacts, because the narrow phase reads the pairs. |
