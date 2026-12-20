# Ray casts

This page describes `AvbdRaycaster` and `AvbdRayHit`.

`AvbdRaycaster` casts a ray against the bodies on the GPU. It tests every body that is alive, against the pose and the size in the GPU buffers. The CPU does not read the poses. Only the answer comes back. The answer is 32 bytes.

The answer comes back asynchronously. `Cast` returns at once. The solver calls the callback a few frames later, on the main thread.

## Constructor

```csharp
public AvbdRaycaster(AvbdBodyBuffers bodies, AvbdShaderSet shaderSet = null)
```

The `bodies` parameter cannot be null. Use `null` for `shaderSet` to load the shader set of the package. The constructor throws an `InvalidOperationException` if the shader set or its ray cast shader is missing.

## Cast

There are two overloads. Both start the cast on the GPU in the order of the other calls. Thus a step or an edit that you queued before the call is included. The poses are the poses that the last step made.

```csharp
public void Cast(float3 origin, float3 direction, float maxDistance,
                 Action<bool, float> onResult)

public void Cast(float3 origin, float3 direction, float maxDistance,
                 Action<AvbdRayHit> onResult)
```

| Parameter | Description |
| --- | --- |
| `origin` | The start of the ray, in world space. It must be finite. |
| `direction` | The direction of the ray. It does not have to be a unit vector. It must not be zero. |
| `maxDistance` | The largest distance that counts. It must be above 0. |
| `onResult` | The callback. The package calls it on the main thread when the result is back. It is not called if you dispose the ray caster first. It cannot be null. |

The first overload gives only two values: `hit` (a body was hit) and the distance along the ray, in units of the normalized direction. The distance is 0 if the ray starts inside a box.

The second overload gives an `AvbdRayHit`. The answer arrives a few frames after the cast. The body has moved by then. So the `AvbdRayHit` tells you which body was hit and where, in the frame of that body. You can use this to follow the body.

Both overloads throw an `ArgumentNullException` if `onResult` is null. They throw an `ArgumentException` if a value is not finite, if the direction is zero, or if `maxDistance` is not above 0. They throw an `ObjectDisposedException` after `Dispose`.

## AvbdRayHit

`AvbdRayHit` is a read-only struct.

| Field | Description |
| --- | --- |
| `hit` | `true` if the ray hit a body within the maximum distance. |
| `distance` | The distance along the ray to the nearest hit, in meters. For a miss, it is the maximum distance. It is 0 if the ray starts inside a box. |
| `body` | The body that was hit. `BodyHandle.Invalid` for a miss. It is also invalid if the body was removed before the answer arrived. |
| `localPoint` | The hit point in the frame of `body`. It is relative to the center of mass, along the axes of the body. It turns and moves with the body. It is zero if there is no body. |
| `localDirection` | The unit direction of the ray in the frame of `body`. It is zero if there is no body. |

The body is the body that held the slot when you cast the ray.

To find the world position of the hit point later, use the pose of the body in the body buffers: `position + rotate(rotation, localPoint)`.

## SpheresAsBoxes

```csharp
public bool SpheresAsBoxes { get; set; }
```

By default, a ray hits a sphere as a sphere. If you set `SpheresAsBoxes` to `true`, a ray hits a sphere as the cube around it. The side of the cube is the diameter. The cube turns with the sphere.

Use this if you draw a sphere body as a cube, for example a voxel of an object that has spheres as parts. The ray then hits the body where the picture is. It cannot pass through the gaps between neighboring spheres. The hit is on the surface of the cube. So the distance is never longer than the distance to the sphere. `localPoint` and `localDirection` are in the frame of the sphere, as always.

The setting applies to all spheres and to all casts that you start after the change. The default is `false`.

## Dispose

```csharp
public void Dispose()
```

Releases the GPU buffers. Casts that are not finished do not call their callback.

## Example

This code casts a ray from the camera. It gives an upward velocity to the body that was hit.

```csharp
void OnClick(Ray ray)
{
    raycaster.Cast(ray.origin, ray.direction, 100f, hit =>
    {
        if (!hit.hit)
            return;
        // The body has moved since the cast. Use the handle, not the old position.
        if (bodies.IsAlive(hit.body))
            bodies.SetVelocity(hit.body, new float3(0f, 5f, 0f), float3.zero);
    });
}
```
