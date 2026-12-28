# Heightfield

This page describes `HeightfieldData` and `BodyDescriptor.Heightfield`. Use them to give a world a ground with hills and valleys.

## Overview

A heightfield is a grid of heights. The solver uses it as a static ground. It obeys these rules:

- The ground is solid below its surface. It has no bottom. The solver pushes a body out if the body goes through the surface.
- There is no ground outside the grid. A body that goes off the grid can fall.
- Each point of the grid has only one height. Thus the ground cannot have caves or overhangs.
- Only one heightfield body can be in an `AvbdBodyBuffers` at one time.
- The package does not draw the ground. Refer to [Show the ground](#show-the-ground).

## Add a heightfield to a world

1. Make the `AvbdBodyBuffers`. Include one body slot for the ground.
2. Make the `AvbdConstraintBuffers` with a `contactCapacity` above 0.
3. Put the heights in a `float` array, row by row.
4. Make a `HeightfieldData` from the array.
5. Spawn the body that `BodyDescriptor.Heightfield` returns.
6. Make sure that the handle is valid.

```csharp
var bodies = new AvbdBodyBuffers(1024);
var constraints = new AvbdConstraintBuffers(bodies, 1, contactCapacity: 4096);

// 257 x 257 vertices at intervals of 1 m. The grid is 256 m x 256 m.
const int count = 257;
var heights = new float[count * count];
for (int j = 0; j < count; j++)       // z
    for (int i = 0; i < count; i++)   // x
        heights[j * count + i] = 0.5f * math.sin(i * 0.1f) * math.sin(j * 0.1f);

HeightfieldData terrain = HeightfieldData.CreateCentered(count, count, 1f, heights);
BodyHandle ground = bodies.Spawn(BodyDescriptor.Heightfield(terrain, float3.zero));
```

## Grid

The grid is in the local frame of the heightfield body. Vertex (i, j) is at this local position:

```
x = Origin.x + i * CellSize
y = the height of the vertex
z = Origin.y + j * CellSize
```

The index of vertex (i, j) in the array is `j * CountX + i`. The cells are square. `CountX` and `CountZ` can be different.

The position and the rotation of the body put the grid in the world.

## Surface

In each cell, the surface is the bilinear interpolation of the four heights at the corners.

The package calculates a slope at each vertex. It blends the slopes of four vertices to get a normal. Thus the normal does not change suddenly between two cells. On curved ground, this normal is not exactly the normal of the surface.

The collision reads the heights through the texture filter of the GPU. The filter uses 8-bit fractions of a cell. Thus on a slope, a contact can be a small distance from the surface that `TrySample` returns.

## HeightfieldData

`HeightfieldData` contains the heights. You cannot change the object after you make it.

### Create

```csharp
public static HeightfieldData Create(int countX, int countZ, float cellSize,
                                     float2 origin, float[] heights)
```

| Parameter | Description |
| --- | --- |
| `countX` | The number of vertices along the local x axis. The minimum is 2. |
| `countZ` | The number of vertices along the local z axis. The minimum is 2. |
| `cellSize` | The distance between adjacent vertices, in meters. It must be above 0. |
| `origin` | The local x and z of vertex (0, 0). |
| `heights` | The heights in meters. The array must have `countX * countZ` values. |

The function makes a copy of the array. It throws an `ArgumentException` if a value is not finite or is out of range.

### CreateCentered

```csharp
public static HeightfieldData CreateCentered(int countX, int countZ,
                                             float cellSize, float[] heights)
```

Makes a grid with its center at the local origin of the body.

### CreateFlat

```csharp
public static HeightfieldData CreateFlat(float sizeX, float sizeZ,
                                         float cellSize, float height = 0f)
```

Makes a flat grid with its center at the local origin. The grid is not smaller than `sizeX` by `sizeZ`. It can be larger, because it contains only full cells.

For a flat ground, a large `cellSize` uses less memory. The collision result is the same.

### Limits

| Limit | Value |
| --- | --- |
| `HeightfieldData.MaxVerticesPerSide` | 16,384 vertices along one axis. |
| `HeightfieldData.MaxVertices` | 16,785,409 vertices in the grid. This is 4097 x 4097. |
| Device | `countX` and `countZ` must not be more than `SystemInfo.maxTextureSize`. |

### Members

| Member | Description |
| --- | --- |
| `CountX`, `CountZ` | The number of vertices along each axis. |
| `CellSize` | The distance between adjacent vertices, in meters. |
| `Origin` | The local x and z of vertex (0, 0). |
| `ExtentX`, `ExtentZ` | The width of the grid along each axis, in meters. |
| `MinHeight`, `MaxHeight` | The minimum and maximum height of the vertices. |
| `Heights` | The heights, row by row. You can only read them. |
| `ReachScale` | A factor that the solver uses to find spheres near a slope. It is 1 for a flat grid. |
| `BoundingSize` | The size of a box around the body position that contains the full grid. |
| `Height(i, j)` | The height of one vertex. |
| `Vertex(i, j)` | The local position of one vertex. |
| `TrySample(x, z, out height, out normal)` | The height and the normal at a local position. Returns `false` outside the grid. |
| `HeightAt(x, z, outside)` | The height at a local position. Returns `outside` for a position outside the grid. |
| `MaxOver(xMin, xMax, zMin, zMax)` | A height that is not below the surface in a local rectangle. |

`MaxOver` returns `MaxHeight` if the rectangle touches more than 256 vertices. It returns negative infinity if the rectangle does not touch the grid.

## The heightfield body

```csharp
public static BodyDescriptor Heightfield(HeightfieldData terrain, float3 position)
```

Makes a static body for the grid. `terrain` must not be null. `position` is the world position of the local origin. The friction is 0.5. All group bits are set.

You can set the `rotation` field of the descriptor before you spawn the body.

### Change the body

| Task | Procedure |
| --- | --- |
| Move or turn the ground. | Call `SetPose`. |
| Change the friction. | Call `SetFriction`. |
| Change the heights. | Call `Remove`. Make a new `HeightfieldData`. Spawn a new body. |

`SetShape` and `SetRadius` return `false` for the heightfield body.

With sleeping on, a change of the ground does not wake the bodies on it. Call `Wake` for these bodies. See [Sleeping](sleeping.md).

NOTE: You cannot spawn a heightfield body while the solver records a step for the asynchronous compute queue.

`AvbdBodyBuffers` has these members for the ground:

| Member | Description |
| --- | --- |
| `HeightfieldBody` | The handle of the heightfield body. It is invalid if there is none. |
| `HeightfieldTerrain` | The `HeightfieldData` of the body, or null. |
| `Heightfield` | The texture that contains the heights. The package replaces it when you add or remove the body. |

## Contacts

Only dynamic bodies touch the ground. Static bodies and kinematic bodies do not touch it. A body does not start to touch the ground if a joint or a spring connects them.

| Body | Contacts |
| --- | --- |
| Box | One contact for each corner below the surface. The maximum is 8. |
| Sphere | One contact below its center. |

All contacts of one box use one normal. This is the normal below the corner that is the deepest.

The friction of a contact is the square root of the product of the two `friction` values.

### Contact capacity

The ground contacts have their own manifold slots. Each body that touches the ground uses one slot. Set the number of slots with `groundContactCapacity`. If you do not set it, it is the smaller of `contactCapacity` and the body capacity.

If no slot is free, a body gets no ground contacts until a slot becomes free. Refer to [Constraints](api-constraints.md).

### Limits of the collision

- The collision of a box uses only its corners. An edge or a face can go through a sharp ridge if no corner is below the surface.
- Make the cells larger than the small bodies. This decreases the effect of the first limit.
- A sphere can go into a wall that is approximately vertical. The collision starts when the center of the sphere is above the wall.
- A sphere gets no contact when its center is outside the grid.

## Ray casts

`AvbdRaycaster` hits the ground. The hit body is the heightfield body. A ray that starts below the surface, in the area of the grid, hits at distance 0. Refer to [Ray casts](api-raycaster.md).

## Show the ground

Use one of these two methods:

- Make a mesh from the vertices of the `HeightfieldData`. The JSON mesh import demo does this.
- Use a Unity `Terrain` and copy its heights into a `HeightfieldData`.

### Copy a Unity Terrain

The terrain must be square, because the heightfield has only one cell size.

```csharp
TerrainData data = unityTerrain.terrainData;
int n = data.heightmapResolution;                  // 4097 or less
float[,] source = data.GetHeights(0, 0, n, n);     // [z, x], from 0 to 1
Vector3 corner = unityTerrain.transform.position;

var heights = new float[n * n];
for (int z = 0; z < n; z++)
    for (int x = 0; x < n; x++)
        heights[z * n + x] = corner.y + source[z, x] * data.size.y;

HeightfieldData terrain = HeightfieldData.Create(
    n, n, data.size.x / (n - 1), new float2(corner.x, corner.z), heights);
bodies.Spawn(BodyDescriptor.Heightfield(terrain, float3.zero));
```

The copy and the Unity terrain have the same heights at the vertices. Between the vertices, they can be different. Unity draws two flat triangles in each cell, but the heightfield surface is curved.

At a large distance, Unity draws the terrain with less detail. Thus, far from the camera, you can see bodies above or below the ground.

The physics does not get the holes, the trees or the objects of the Unity terrain.

## Memory

The heights and the slopes use 12 bytes for each vertex on the GPU. The `HeightfieldData` object uses 12 more bytes for each vertex in main memory.

| Grid | GPU memory |
| --- | --- |
| 501 x 501 | 3 MB |
| 1025 x 1025 | 13 MB |
| 2049 x 2049 | 50 MB |
| 4097 x 4097 | 201 MB |

The ground contact slots use memory too. Refer to [Constraints](api-constraints.md).

## Errors

| What you see | Cause | Action |
| --- | --- | --- |
| `ArgumentException` from `Create`. | A count, the cell size or a height is not permitted. | Obey the limits on this page. |
| `ArgumentException` from `SpawnBatch`. | The list contains more than one heightfield. | Spawn only one. |
| `InvalidOperationException` from `Spawn`: a second heightfield. | There is a heightfield body already. | Remove it first. |
| `InvalidOperationException` from `Spawn`: texture size or format. | The device cannot use this grid. | Use a smaller grid or a different device. |
| `InvalidOperationException` from `Step`: no heightfield shader. | The shader set is not complete. | Use the shader set of the package. |
| Bodies fall through the ground. | The world has no contact capacity, or no ground slot is free. | Increase `contactCapacity` or `groundContactCapacity`. |
