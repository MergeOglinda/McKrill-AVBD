# Rendering

This page describes how to draw the bodies: `AvbdShaderSet`, the box shader, `AvbdVoxelSurface`, `AvbdBodyBuffers.RenderState` and `AvbdRenderGraphFeature`. It also describes the asynchronous compute modes of the solver.

The solver does not draw. The poses of the bodies are in a GPU buffer. Draw them with a shader that reads this buffer. No read-back to the CPU is necessary.

## AvbdShaderSet

`AvbdShaderSet` is a `ScriptableObject`. It holds a reference to each compute shader and each draw shader of the package. The asset is in a `Resources` folder of the package. So it is always in a player build.

All classes of the package load this asset when you give them `null` as the shader set. You can also load it yourself.

### Load

```csharp
public static AvbdShaderSet Load()
```

Loads the shader set. Returns `null` if the asset is missing.

### ResourcePath

```csharp
public const string ResourcePath
```

The path of the asset, relative to any `Resources` folder.

### Draw shaders

| Field | Description |
| --- | --- |
| `InstancedBoxes` | The shader `McKrill/AVBD Instanced Boxes`. It draws one box for each instance. It reads the poses from the body buffers. See below. |
| `BlockChunks` | A shader that draws the smooth surface pieces of voxel blocks. The vertices of a piece are relative to its block. The shader moves them with the pose of the block. The samples use it. |

### Compute shaders

The other fields are the compute shaders of the solver stages and tools: `Smoke`, `BodyEdits`, `Predict`, `Primal`, `Dual`, `Velocity`, `Narrowphase`, `Coloring`, `Broadphase`, `Lists`, `Raycast`, `GroupLabel`, `GroupMove`, `GroupRotate` and `VoxelSurface`. The classes of the package use them. You do not need them in your own code.

## The box shader

The shader `McKrill/AVBD Instanced Boxes` draws boxes from the body buffer. Use it with `Graphics.RenderMeshPrimitives`. The mesh must be a unit cube (from -0.5 to 0.5 on each axis).

The shader needs two structured buffers on the material.

| Material buffer | Content |
| --- | --- |
| `_Poses` | The pose buffer of the solver. Give it `AvbdBodyBuffers.RenderState`. |
| `_Instances` | One entry for each box that you draw. You make this buffer. |

One entry of `_Instances` is 32 bytes:

| Field | Type | Description |
| --- | --- | --- |
| `slot` | `uint` | The slot of the body (`BodyHandle.Slot`). |
| `sizeX`, `sizeY`, `sizeZ` | `float` | The size of the box, in meters. |
| `color` | `float4` | The color. These are the final colors. If the project uses the linear color space, convert the colors to linear first. |

The shader also reads these material values: `_LightDirection` (a unit vector that points to the light), `_LightColor` and `_AmbientColor`. The shader has one fixed directional light and ambient light. Set these values on the material.

Notes:

- The shader draws a sphere as a cube. The side of the cube is the diameter.
- One instance draws one body. You decide which bodies you draw. You can use a different `_Instances` buffer for each group of bodies.
- The shader has two sub-shaders. The sub-shader for URP has a lit pass and a shadow caster pass. The boxes cast shadows and receive the shadows of the main light. To get shadows, set `shadowCastingMode` to `On` and `receiveShadows` to `true` in the `RenderParams` of the draw.
- The sub-shader for the built-in pipeline has one pass. It does not cast or receive shadows.
- If you remove a body, remove its entry from `_Instances`. The slot can hold a new body later.

See [Getting started](getting-started.md) for a complete example.

## Continuous voxel surfaces

A voxel object is a set of bodies on a lattice. Each body is drawn at its own pose. Thus a voxel that moves or bends against its neighbors makes a visible step in the surface. `AvbdVoxelSurface` removes the step.

- A corner of the lattice belongs to a maximum of 8 voxels. `AvbdVoxelSurface` computes each corner from the voxels that are still joined there. It takes the mean of the points that they give to the corner.
- Each voxel is drawn as a cube that is deformed to its 8 corners. The same applies to the smooth surface pieces of the block chunk shader.
- Voxels that are joined share the corners of their common face. Thus their surfaces meet, and a step becomes a slope.
- When a joint breaks, the voxels get separate corners, and a crack opens.
- A rigid motion of an object does not change its picture.
- Where joined voxels are stretched apart or bent, the surface narrows or opens (see [Gaps and narrowing](#gaps-and-narrowing)).

This is for drawing only. The collision shapes, the contacts and the ray caster do not change. Where the deformation is large, a contact can look a little different from the drawn surface.

### Faces that are not drawn

While a material is bound, the shaders do not draw the faces that you cannot see.

- A face of a voxel is hidden if the voxel across it is joined at all 4 corners of the face.
- This applies to the faces of the boxes and to the cut faces of the surface chunks.
- A face of a box is hidden only if the drawing of the neighbor fills its face towards the box.
- When the joint breaks, or a gap opens at a corner of the face, the faces are drawn again.
- Each box fills its full cell, also if its size is smaller. Thus there are no gaps between joined voxels, and you cannot see into the object through a gap.

The vertex shader runs for the hidden faces, but it stops early and the GPU does not rasterize them.

### HideCoveredFaces

`HideCoveredFaces` (default `true`) controls the faces that are not drawn. If it is `false`, the two compute passes that find these faces are skipped (`SurfaceCoveredCorners` in `Refresh` and `SurfaceHiddenFaces` in `Update`), and all faces are drawn. A change applies at the next `Refresh`.

### Gaps and narrowing

Both work on two voxels that share a face and are still joined. They change the drawing only.

| Property | Default | Effect |
| --- | --- | --- |
| `GapScale` | 1 | The size of the gap on the outer side of a bend. At 1, the sides of the gap are where the bodies put them. Above 1, the gap is exaggerated. At 0, joined voxels always meet. |
| `Narrowing` | 0.5 | How much the material narrows across the direction of a stretch, like a Poisson's ratio. Voxels that are pressed together widen. At 0, this is off. |

- At each shared corner, each of the two voxels has its own point for the corner. The gap starts to open when the points are 0.03 cells apart along the axis of the face, and it is fully open at 0.15 cells.
- The inner side of a bend stays closed.
- A large stretch without a bend opens gaps too.
- Narrowing moves each side of an object by about `Narrowing` × strain × cell size / 2. A thick object thus narrows less, in proportion, than a thin one.
- Rigid joints barely stretch or bend. The effects show mostly after plastic yield.
- Inside an object, small slivers can appear where open and closed corners meet.

### Smooth lighting

`SmoothLighting` (default `true`) blends the normals across voxels that are joined, from a frame of half floats (20 bytes) at each voxel corner.

If it is `false`, each voxel is shaded by the shape of its own cell, and `Update` skips one dispatch and reads no frames. The shading can change abruptly between voxels that are deformed against each other. The shape of the surface does not change.

### Deformed vertices

`Update` deforms the vertices one time for each frame, on the GPU, and writes the finished positions and normals to a buffer (16 bytes for each vertex). The main pass and all shadow passes read this buffer. The buffer has one entry for each vertex of the box mesh for each voxel (24 for Unity's cube, that is 384 bytes for each voxel), and one entry for each vertex of the chunk mesh.

- Without `SetBoxMesh`, the box shader draws every box rigidly.
- Without `SetChunkVertices`, the chunk shader draws every chunk rigidly.

### Use

```csharp
// After the joints are added.
constraints.Rebuild();
var surface = new AvbdVoxelSurface(bodies, constraints);
surface.Add(voxelBodies, cells, cellSize, joints); // one time for each object
surface.SetBoxMesh(cubeMesh);                      // the mesh that draws the voxels
surface.SetChunkVertices(positions, normals, blocks, chunkInstanceBuffer); // only if you draw chunks

// In each frame.
surface.Refresh();   // before the steps
solver.Step();
surface.Update();    // one time, before the draw
surface.Bind(boxMaterial);
surface.Bind(chunkMaterial);
// Then draw the boxes and chunks as usual.

// At the end.
surface.Dispose();
```

### AvbdVoxelSurface

```csharp
public AvbdVoxelSurface(AvbdBodyBuffers bodies, AvbdConstraintBuffers constraints, AvbdShaderSet shaderSet = null)
```

### Add

```csharp
public void Add(IReadOnlyList<BodyHandle> voxelBodies, IReadOnlyList<int3> cells, float cellSize, IReadOnlyList<int> joints, IReadOnlyList<byte> filledFaces = null)
```

Adds one voxel object.

| Parameter | Description |
| --- | --- |
| `voxelBodies` | The body of each voxel. An invalid handle is ignored. |
| `cells` | The lattice cell of each voxel. Two voxels cannot have the same cell. |
| `cellSize` | The edge of a cell, in meters. A body can be smaller than the cell. |
| `joints` | The constraint indices of the joints that hold surfaces together. A joint is ignored if it does not join two voxels of this object whose cells touch. So you can give the list of the whole scene. |
| `filledFaces` | For each voxel, the faces of its cell that its drawing fills. Bits 0 to 5 are the faces -x, +x, -y, +y, -z and +z. `null` means all faces of all voxels, which is correct for boxes. For a voxel that you draw as a surface chunk, give the result of `FindCutFaces`. |

Rules:

- The axes of the lattice are the local axes of the bodies. All voxels of an object must have the same rotation when you make the object. The center of each voxel must be at the center of its cell.
- Call `AvbdConstraintBuffers.Rebuild` before `Add`.
- Do not give the joints that let two voxels turn against each other, for example hinges. Voxels that share a corner are drawn as one piece.

### FindCutFaces and ChunkBlock

```csharp
public static byte FindCutFaces(IReadOnlyList<float3> positions, IReadOnlyList<float3> normals, IReadOnlyList<int> triangles, float cellSize, int[] triangleFaces)
public static uint ChunkBlock(uint block, int face)
```

Use these functions when you make a mesh of surface chunks for the block chunk shader. Without them, the surface draws all triangles of the chunks.

`FindCutFaces` examines one chunk. It finds the triangles that are on a face of the cell and point out of the cell. The positions are relative to the center of the cell.

- It writes one entry of `triangleFaces` for each triangle: the face (0 to 5), or -1.
- It returns the faces of the cell that these triangles fill completely. Give this value to `Add` as the `filledFaces` entry of the voxel.

`ChunkBlock` returns the `TEXCOORD0` value of a vertex: the block number, and the face if `face` is not -1. All 3 vertices of a cut triangle must have the face. If a vertex is also used by a different triangle, make a copy of the vertex. A block number must be less than 2^29.

The mesh must not be on the lattice planes, or `FindCutFaces` can take a part of the surface as a cut face. The voxelizer of this package moves the mesh off these planes.

### Refresh

```csharp
public void Refresh()
```

Finds which voxels are still joined at each corner. Call it one time in each frame, before the steps. A crack opens one frame after a joint breaks. `Refresh` makes the GPU wait for the asynchronous work of the last step. Do not call it between `AvbdSolver.Step` and the draw, or from `RenderStateReady`.

### Update

```csharp
public void Update()
```

Computes the corners from the poses in `AvbdBodyBuffers.RenderState`. Call it before the draw. You can call it from `RenderStateReady`. The voxels of the surface are not visible until `Update` has run one time.

If you use `AvbdRenderGraphFeature` without `RenderStateReady`, the corners are one more frame behind than the other bodies.

### Bind and Unbind

```csharp
public void Bind(Material material)
public static void Unbind(Material material)
```

`Bind` gives the material the corner buffers and enables the shader keyword `AVBD_VOXEL_SURFACE`. Use it on the materials of the box shader and of the block chunk shader. Call it after the last `Add`. `Unbind` disables the keyword. Then all bodies are drawn rigidly again.

A body that is not a voxel of the surface is drawn rigidly, also with `Bind`. When you remove the body of a voxel, the surface removes the voxel.

### Cost

`Refresh` adds three compute dispatches for each frame. `Update` adds two. Their cost grows with `CornerCount` and `VoxelCount`. The vertex shader reads the 8 corners of a voxel for each vertex of a face that it draws, and also in each shadow pass. The surface uses approximately 560 bytes of GPU memory for each voxel, and a small amount for each corner and link. Measure the cost on your scene.

## RenderState

```csharp
public GraphicsBuffer RenderState { get; }
public bool RenderStateIsCopy { get; }
```

`AvbdBodyBuffers.RenderState` is the buffer to draw from. Its layout is the layout of `AvbdBodyBuffers.State`.

- If `OverlapStepWithRendering` is off, `RenderState` is `State` itself.
- If `OverlapStepWithRendering` is on, `RenderState` is a copy of `State`. The solver makes the copy at the start of each step, before the physics of the step runs. The copy holds the poses of the end of the last step. The GPU draws this copy while the physics of the new step runs on the asynchronous compute queue. The picture is one frame behind the physics.

The buffer changes when you change the option. Bind it to the material every frame, or when `RenderStateIsCopy` changes. Do not bind it only one time.

## Asynchronous compute modes

The solver can run parts of a step on the asynchronous compute queue. Then the compute work and the rendering work overlap on the GPU. Both options are off by default. See [Solver](api-solver.md) for the properties.

| Option | What runs on the compute queue | Use it when |
| --- | --- | --- |
| `OverlapTailWithRendering` | The final dual update and the velocity update. | URP shadows are on. These tasks then overlap the shadow passes. |
| `OverlapStepWithRendering` | The complete step. | You accept a picture that is one frame behind the physics, and a measurement shows a gain. |

Rules for the options:

- The options have an effect only if `AvbdSolver.AsyncComputeSupported` is `true`.
- When work can still run on the GPU after `Step` returns, call `AvbdBodyBuffers.WaitForAsyncWork` before you read a body buffer back or write one yourself.
- Measure the result on your scene and your GPU. The overlap gives a gain only if the GPU has free shader cores.

### RenderStateReady

If you use `OverlapStepWithRendering`, you can draw from a handler. Set `AvbdSolver.RenderStateReady`. The solver calls the handler when the copy of the poses is issued and before it records the step. Issue the draw calls in the handler. The GPU then starts the rendering while the CPU records the step. In the handler, do not call a function that waits for the GPU, writes the buffers or reads the buffers back.

## AvbdRenderGraphFeature

`AvbdRenderGraphFeature` is a URP renderer feature. It runs the step of a solver inside the URP render graph, in front of the shadow pass. Use it together with `OverlapStepWithRendering`.

### Set up

1. Select the URP renderer asset.
2. Select **Add Renderer Feature**.
3. Select **AVBD Step**.
4. Set `OverlapStepWithRendering` to `true` on the solver.

The feature does nothing for solvers that do not use the option. If the feature is not in the renderer, or if no camera renders in a frame, the solver runs the step from `AvbdSolver.Step` as usual. `AvbdSolver.LastStepUsedRenderGraph` tells you if the render graph ran the last step.

### What the feature does

In each rendered frame, the feature adds three passes for each solver whose step is queued.

1. **Copy** (graphics queue, before the shadow passes). It copies the poses of the end of the last step to `RenderState`.
2. **Step** (asynchronous compute queue). It runs all dispatches of the step. It waits for the copy.
3. **Join** (graphics queue, after the rendering). The graphics queue waits for the step here, in the same frame. No fence goes across frames.

The shadow pass and the main pass read only `RenderState`. The step does not write it. Thus the passes run at the same time as the step.

## Problems with drawing

| Problem | Cause and action |
| --- | --- |
| Nothing is drawn. | The bounds of the draw are wrong. The CPU does not know where the bodies are. Set `RenderParams.worldBounds` to a large box. |
| Bodies are at the wrong place or jump. | The slot in `_Instances` is not the slot of the body. Use `BodyHandle.Slot`. Bind `RenderState` every frame. |
| The colors are too bright. | The project uses the linear color space. Convert the colors to linear. |
| No shadows. | Set `shadowCastingMode` to `On` and `receiveShadows` to `true`. Use the URP sub-shader (a URP project). |
