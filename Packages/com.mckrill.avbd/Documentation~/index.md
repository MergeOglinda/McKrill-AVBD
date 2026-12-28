# McKrill AVBD user guide

McKrill AVBD is a physics solver for Unity. It runs on the GPU. It uses the Augmented Vertex Block Descent (AVBD) method.

The package keeps bodies as rows in GPU buffers. A body is not a GameObject. This makes it possible to simulate many thousands of bodies.

This guide tells you how to use the public API of the package. It does not describe the internal design. For the internal design, read the files in the `Docs/design` folder of the repository.

## How to read this guide

1. Read [Getting started](getting-started.md). It shows a complete scene that you can copy.
2. Read [Concepts](concepts.md). It explains handles, units, group masks and the rules for threads and capacity.
3. Use the reference pages to find a class or a function.

## Pages

| Page | Content |
| --- | --- |
| [Getting started](getting-started.md) | Install the package. Make a world. Draw it. Remove it. |
| [Concepts](concepts.md) | Terms and rules that apply to all classes. |
| [Solver](api-solver.md) | `AvbdSolver` and `AvbdSolverSettings`. Step the simulation. Add explosions. |
| [Bodies](api-bodies.md) | `AvbdBodyBuffers`, `BodyDescriptor`, `BodyHandle`, `BodySelection`, `BodyBufferCapacity` and `SpatialOrder`. |
| [Constraints](api-constraints.md) | `AvbdConstraintBuffers`. Joints, hinges, springs, plastic joints and contacts. |
| [Sleeping](sleeping.md) | Rules for sleep and wake. The sleep settings, `Wake`, `SetDriven` and `AvbdIslands`. |
| [Force fields](api-forces.md) | `ForceFieldDescriptor` and the force field functions of the solver. |
| [Groups](api-groups.md) | `AvbdGroupLabeler`, `AvbdGroupMover` and `GroupBitAllocator`. |
| [Group rotation](api-group-rotation.md) | `AvbdGroupRotator`, `AvbdConnectivity` and the group drives. |
| [Heightfield](api-heightfield.md) | `HeightfieldData` and the heightfield body: a ground with hills and valleys. |
| [Ray casts](api-raycaster.md) | `AvbdRaycaster` and `AvbdRayHit`. |
| [Rendering](rendering.md) | `AvbdShaderSet`, the box shader, `RenderState` and the URP renderer feature. |
| [Problems](troubleshooting.md) | Exceptions, error values and their causes. |

## Conventions in this guide

- The namespace of all public classes is `McKrill.Avbd`. The URP feature is in the same namespace.
- Words in `code font` are names from the package or from Unity.
- Vector types are `float3` and `quaternion` from `Unity.Mathematics`.
- The package uses SI units: meters, seconds, kilograms, newtons and radians.
- The guide uses "must" for a rule that you must obey. The guide uses "can" for an option.
- The guide uses simplified technical English (ASD-STE100) as far as is possible. Names of classes, functions and GPU terms are technical names. They are not changed.

## Status of the package

The version is 0.1.0. The API can change before version 1.0. Read the [changelog](../CHANGELOG.md) before you update.

The reference configuration is Windows, DX12 and an RTX 3060 Ti. Windows with Vulkan is also a Tier 1 platform. The package needs Unity 6.6 (6000.6) or later and the Universal Render Pipeline (URP).
