# Force fields

A force field is a force that acts on a group of bodies in each step. Use a force field for wind, thrust, lift on a wing, a slow fall, or a pull to a point.

The solver adds the acceleration of a field to the inertial target of each body. This is the same place where gravity acts. Thus contacts and joints resist the field in the same way as they resist gravity.

## Select the bodies of a field

A field acts on the bodies whose group mask has at least one bit in common with `groupMask` of the field. A new body has all bits set. So it is in every group.

Give each body the group mask of its groups. For an airplane, you can use the bit 1 for the wings and the bit 2 for all other parts. A field with `groupMask` 1 then acts on the wings only.

Static bodies and kinematic bodies are never moved by a field. A body that is in several groups gets the sum of the fields of these groups.

To set the group mask of a body, use `BodyDescriptor.groupMask` or `AvbdBodyBuffers.SetGroupMask`. To label the bodies near a point on the GPU, use `AvbdGroupLabeler` (see [Groups](api-groups.md)).

## Sleeping bodies

With sleeping on, a force field that acts on a sleeping body wakes it. See [When a body wakes](sleeping.md#when-a-body-wakes).

## Functions of AvbdSolver

### AddForceField

```csharp
public ForceFieldHandle AddForceField(in ForceFieldDescriptor field)
```

Adds a force field. It acts in each step from now until you remove it. Returns the handle of the field. Returns `ForceFieldHandle.Invalid` if `MaxForceFields` fields exist already.

Throws an `ArgumentException` if a value is not valid for the kind of the field.

### UpdateForceField

```csharp
public bool UpdateForceField(ForceFieldHandle handle, in ForceFieldDescriptor field)
```

Replaces what a field does. The kind can change too. Use it to change a thrust or a gravity scale while the simulation runs. The new values apply from the next step. Returns `false` if the handle is stale or invalid.

Throws an `ArgumentException` if a value is not valid for the kind of the field.

### RemoveForceField

```csharp
public bool RemoveForceField(ForceFieldHandle handle)
```

Removes a field. A new field can use its slot. The old handle stays stale. Returns `false` if the handle is stale or invalid.

### Other members

| Member | Description |
| --- | --- |
| `IsForceFieldAlive(ForceFieldHandle handle)` | `true` if the handle is for a field that was not removed. |
| `ForceFieldCount` | The number of fields in use. |
| `MaxForceFields` | A constant. The largest number of fields that a solver holds at the same time. The value is 16. |

## ForceFieldHandle

`ForceFieldHandle` identifies a force field. A handle goes stale when its field is removed. So an old handle can never change a newer field.

| Member | Description |
| --- | --- |
| `ForceFieldHandle.Invalid` | The invalid handle. It is equal to `default(ForceFieldHandle)`. |
| `IsValid` | `true` if the handle is not the invalid handle. |
| `Equals`, `==`, `!=` | Compare two handles. |

## ForceFieldDescriptor

`ForceFieldDescriptor` is a struct that describes a field. Do not fill the fields yourself. Use one of the factory functions below.

### Force

```csharp
public static ForceFieldDescriptor Force(uint groupMask, float3 force,
                                         ForceSpace space = ForceSpace.World)
```

A constant force, in newtons, on each body of the group. The force is not a total that the bodies share. Each body gets the full force.

`ForceSpace.World` gives the force in world space. `ForceSpace.Body` gives the force in the frame of the body. The force then turns with the body. Use it for a thrust along the z axis of a body.

### GravityScale

```csharp
public static ForceFieldDescriptor GravityScale(uint groupMask, float scale)
```

Makes gravity `scale` times as strong for the group. The value 1 changes nothing. The value 0.2 gives a body that floats down. The value 0 gives a body that hangs in the air. A negative value gives a body that falls up.

### Drag

```csharp
public static ForceFieldDescriptor Drag(uint groupMask, float linear, float quadratic,
                                        float3 wind = default)
```

A force against the velocity of the body relative to the air. The air moves with the velocity `wind`. The value zero gives still air. For a relative velocity v, the force is `linear * v + quadratic * |v| * v`.

| Parameter | Description |
| --- | --- |
| `linear` | The linear drag coefficient, in N s/m. It must not be negative. |
| `quadratic` | The quadratic drag coefficient, in N s^2/m^2. It must not be negative. |
| `wind` | The velocity of the air, in m/s. |

### ShieldedDrag

```csharp
public static ForceFieldDescriptor ShieldedDrag(uint groupMask, float linear, float quadratic,
                                                float3 wind = default,
                                                float buriedJoints = 18f, float surfaceJoints = 13f)
```

The same as `Drag`, but the drag of a body gets smaller if the body has more joints. Use it for objects that are made of many voxels. A voxel in the middle of the object feels no wind. A voxel on the surface feels all of the wind. A voxel that broke off feels the wind too, because it has fewer joints.

| Parameter | Description |
| --- | --- |
| `buriedJoints` | The number of joints of a body that is fully shielded. The body gets no drag with this number of joints or more. |
| `surfaceJoints` | The number of joints of a body that is fully exposed. The body gets all of the drag with this number of joints or fewer. |

The drag falls in a straight line between the two numbers. The defaults are the values of a voxel with 18 neighbor joints (`--connectivity 18` of the voxelizer). A voxel on a flat face has 13 joints. `surfaceJoints` must be less than `buriedJoints`. The joint count is the count of the constraint list of the body at the last list build. It is at most one step old. Contacts do not count.

### Wing

```csharp
public static ForceFieldDescriptor Wing(uint groupMask, float3 normal, float area,
                                        float liftSlope = 4.5f, float dragCoefficient = 0.05f,
                                        float airDensity = 1.225f, float3 wind = default)
```

Lift and drag of a flat plate that moves through the air. Give it to the bodies that form the wings of an airplane. For a plate with the area `area`, the normal `n` and the relative air velocity `v`, the force is `-q (liftSlope (v^ . n) n + dragCoefficient v^)`. Here `q = 0.5 * airDensity * area * |v|^2` and `v^` is the direction of `v`. The part of the force across the flow is lift.

The wing has no stall. The force keeps growing with the sine of the angle of attack.

| Parameter | Description |
| --- | --- |
| `normal` | The normal of the plate, in the frame of the body. It is the direction of lift for a body that flies level. It must not be zero. It does not have to be a unit vector. |
| `area` | The area of the plate, in m^2. It must be above 0. |
| `liftSlope` | The lift for each unit of the sine of the angle of attack, as a coefficient. Use 2 pi for a thin airfoil and 4 to 5 for a real wing. It must not be negative. |
| `dragCoefficient` | The drag of the plate at zero angle of attack, as a coefficient. It must not be negative. |
| `airDensity` | The density of the air, in kg/m^3. It must be above 0. |
| `wind` | The velocity of the air, in m/s. |

### Spring

```csharp
public static ForceFieldDescriptor Spring(uint groupMask, float3 target, float stiffness,
                                          float dampingRatio = 1f,
                                          float3 lineDirection = default, float offsetGain = 0f)
```

A damped spring that pulls the centroid of the group to a point. The force on each body of the group is `stiffness * (target - centroid)`. So a group of n bodies is pulled with n times this force. Each body also gets a damping force against its own velocity. The damping force is `2 * dampingRatio * sqrt(stiffness * m) * v`. Here `m` is the mass of the body and `v` is its velocity.

The centroid is the centroid of the bodies of the group at the start of the step. The sum of their offsets from the target must stay below 2 million meters. The GPU holds the sum in a fixed-point number of 32 bits.

Every body of the group gets the same force. The group keeps its shape. Use it to hold a set of blocks or to drag them.

| Parameter | Description |
| --- | --- |
| `target` | The point that the centroid is pulled to, in world space. |
| `stiffness` | The stiffness, in N/m. It must not be negative. |
| `dampingRatio` | The damping ratio. The value 1 is critical damping. The value 0 is no damping. It must not be negative. |
| `lineDirection` | A direction (not zero) of a line through `target`. It is used with `offsetGain`. The value zero (the default) gives no line. |
| `offsetGain` | How much the stiffness grows with the distance of the centroid from the line, in 1/m. The stiffness is `stiffness * (1 + offsetGain * d)`. Here `d` is the distance in meters. The value 0 gives a constant stiffness. It must not be negative. |

For a grab with the mouse, use the line of sight through the target as `lineDirection`. The farther the group is from the center of the view, the harder the spring pulls it back.

### Fields of the struct

The struct has public fields. You can change them after you make the struct. The factory functions set the fields that apply to their kind.

| Field | Used by |
| --- | --- |
| `kind` | All. A `ForceKind`: `Constant`, `GravityScale`, `Drag`, `Wing` or `Spring`. |
| `groupMask` | All. |
| `force`, `space` | `Constant`. |
| `scale` | `GravityScale`. |
| `wind` | `Drag` and `Wing`. |
| `linearDrag`, `quadraticDrag` | `Drag`. |
| `buriedJoints`, `surfaceJoints` | `Drag`. The value 0 for `buriedJoints` gives the full drag to every body. |
| `normal`, `area`, `airDensity`, `liftSlope`, `dragCoefficient` | `Wing`. |
| `target`, `stiffness`, `dampingRatio`, `lineDirection`, `offsetGain` | `Spring`. |

## Example

This code makes the bodies of the group 1 fall slowly. It then adds a wind that pushes all bodies of the group 2.

```csharp
const uint lightBodies = 1u << 0;
const uint windBodies = 1u << 1;

ForceFieldHandle slow = solver.AddForceField(ForceFieldDescriptor.GravityScale(lightBodies, 0.3f));
solver.AddForceField(ForceFieldDescriptor.Drag(windBodies, 0.5f, 0f, new float3(10f, 0f, 0f)));

// Later: make gravity normal again.
solver.UpdateForceField(slow, ForceFieldDescriptor.GravityScale(lightBodies, 1f));
```
