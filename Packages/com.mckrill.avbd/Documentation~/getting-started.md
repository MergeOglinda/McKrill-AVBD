# Getting started

## Requirements

- Unity 6.6 (6000.6) or later.
- The Universal Render Pipeline (URP). URP 17.6.0 is part of Unity 6.6.
- A GPU that supports compute shaders.

The package depends on these packages: `com.unity.render-pipelines.universal`, `com.unity.burst`, `com.unity.collections` and `com.unity.test-framework`. The Package Manager installs them for you.

## Install the package

1. Open the Package Manager in Unity (**Window > Package Manager**).
2. Select **Add package from git URL**.
3. Enter this URL:

```
https://github.com/MergeOglinda/McKrill-AVBD.git?path=/Packages/com.mckrill.avbd
```

To use a fixed version, add a tag to the end of the URL. For example, add `#0.1.0`.

## Import a sample

The package has samples that show the API in use. To import a sample, select the package in the Package Manager. Then open the **Samples** tab and select **Import**.

| Sample | What it shows |
| --- | --- |
| GPU Pyramid Demo | Boxes and contacts. You shoot boxes at a pyramid. |
| GPU Fracture Wall Demo | Joints that break. |
| GPU Brick Ring Demo | A large scene that is drawn from the solver buffers. |
| JSON Mesh Import Demo | Objects made of voxels with joints, hinges and group rotation. |
| Voxel Object Editor Demo | An editor for voxel objects. It does not run the solver. |

## The parts of a world

A simulation world has three objects. Make them in this order.

1. `AvbdBodyBuffers` holds the bodies.
2. `AvbdConstraintBuffers` holds the joints, the springs and the contacts. It is optional, but you need it for collisions.
3. `AvbdSolver` runs the steps.

You must dispose all three objects when you stop. Dispose them in the opposite order: solver, constraints, bodies.

## A minimal scene

This script makes a ground box and a ball. The ball falls on the ground. The script does not draw the bodies. For the drawing, see [Rendering](rendering.md).

```csharp
using McKrill.Avbd;
using Unity.Mathematics;
using UnityEngine;

public class MinimalWorld : MonoBehaviour
{
    AvbdBodyBuffers bodies;
    AvbdConstraintBuffers constraints;
    AvbdSolver solver;
    BodyHandle ground;
    BodyHandle ball;

    void Start()
    {
        // Room for 1000 bodies.
        bodies = new AvbdBodyBuffers(1000);

        // Room for 1 joint (the minimum) and 4000 contact pairs.
        constraints = new AvbdConstraintBuffers(bodies, 1, null, 4000);

        solver = new AvbdSolver(bodies, AvbdSolverSettings.Default, null, constraints);

        // A density of 0 makes a body static.
        ground = bodies.Spawn(BodyDescriptor.Box(new float3(20f, 1f, 20f), 0f, new float3(0f, -0.5f, 0f)));
        ball = bodies.Spawn(BodyDescriptor.Sphere(0.5f, 100f, new float3(0f, 5f, 0f)));
    }

    void Update()
    {
        solver.Step();
    }

    void OnDestroy()
    {
        solver?.Dispose();
        constraints?.Dispose();
        bodies?.Dispose();
    }
}
```

Notes on the script:

- `AvbdSolverSettings.Default` uses a time step of 1/60 second and gravity of (0, -10, 0). Each call to `Step` advances the simulation by this time step. The solver does not read `Time.deltaTime`.
- The `null` in the constructors tells the package to load its own shader set.
- The last argument of `AvbdConstraintBuffers` is the number of contact pairs. If this number is 0, the bodies do not collide.

## Draw the bodies

The solver does not draw. The bodies are rows in a GPU buffer, and no GameObject exists for them. The package has a shader that draws boxes from the body buffer. The shader needs no read-back to the CPU.

This code draws the bodies of the minimal scene as boxes. Add it to the script above.

```csharp
// Add this struct and the fields below to the class, and add "using System.Runtime.InteropServices;" at the top of the file.
// One entry for each box that you draw. The size is 32 bytes. The shader reads the same layout.
[StructLayout(LayoutKind.Sequential)]
struct BoxInstance
{
    public uint slot;
    public float sizeX, sizeY, sizeZ;
    public float4 color;
}

Material boxMaterial;
GraphicsBuffer instanceBuffer;
Mesh cubeMesh;
GameObject meshSource;

void SetUpDrawing()
{
    boxMaterial = new Material(AvbdShaderSet.Load().InstancedBoxes);
    meshSource = GameObject.CreatePrimitive(PrimitiveType.Cube);
    cubeMesh = meshSource.GetComponent<MeshFilter>().sharedMesh;
    meshSource.SetActive(false);

    var instances = new[]
    {
        new BoxInstance { slot = (uint)ground.Slot, sizeX = 20f, sizeY = 1f, sizeZ = 20f, color = new float4(0.3f, 0.3f, 0.35f, 1f) },
        new BoxInstance { slot = (uint)ball.Slot, sizeX = 1f, sizeY = 1f, sizeZ = 1f, color = new float4(0.9f, 0.4f, 0.2f, 1f) },
    };
    instanceBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, instances.Length, 32);
    instanceBuffer.SetData(instances);
    boxMaterial.SetBuffer("_Instances", instanceBuffer);
}

void DrawBodies()
{
    boxMaterial.SetBuffer("_Poses", bodies.RenderState);
    boxMaterial.SetVector("_LightDirection", new Vector4(0.4f, 0.8f, 0.4f, 0f).normalized);
    boxMaterial.SetColor("_LightColor", Color.white);
    boxMaterial.SetColor("_AmbientColor", new Color(0.35f, 0.37f, 0.40f));
    var renderParams = new RenderParams(boxMaterial)
    {
        // The CPU does not know where the bodies are. Use bounds that contain the scene.
        worldBounds = new Bounds(Vector3.zero, new Vector3(100000f, 100000f, 100000f)),
    };
    Graphics.RenderMeshPrimitives(renderParams, cubeMesh, 0, 2);
}
```

Call `SetUpDrawing` at the end of `Start`. Call `DrawBodies` in `Update` after `solver.Step()`. Release `instanceBuffer` and destroy `boxMaterial` and `meshSource` in `OnDestroy`.

The slot of a body is the row of the body in the GPU buffers. Always use `BodyHandle.Slot` to find the slot of a body.

The ball is a sphere. The box shader draws it as a cube of the same diameter. The package does not have a draw shader for spheres.

## Remove the world

Dispose the objects in this order: `AvbdSolver`, `AvbdConstraintBuffers`, `AvbdBodyBuffers`. You can call the `Dispose` functions more than one time. Release the buffers and materials that you made yourself.

## Next steps

- Read [Concepts](concepts.md) for the rules that apply to all classes.
- Read [Constraints](api-constraints.md) to join bodies with joints.
- Read [Rendering](rendering.md) for the render state, shadows and the asynchronous modes.
