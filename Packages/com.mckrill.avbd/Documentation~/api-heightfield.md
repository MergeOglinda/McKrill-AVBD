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
x = Origin.x + i * CellSize.x
y = the height of the vertex
z = Origin.y + j * CellSize.y
```

The index of vertex (i, j) in the array is `j * CountX + i`. The cells can have different sizes along x and z. `CountX` and `CountZ` can be different.

The position and the rotation of the body put the grid in the world.

## Surface

Each cell is two flat triangles. The line from vertex (i, j) to vertex (i + 1, j + 1) divides the cell. A Unity terrain divides its cells in the same way.

```
(i, j+1) +----+ (i+1, j+1)
         |   /|
         |  / |
         | /  |
         |/   |
  (i, j) +----+ (i+1, j)
```

The collision, the ray casts and `TrySample` use this surface.

The normal at a position is the normal of the triangle at that position. Thus the normal changes suddenly at the edge of a triangle. On rough ground, a sphere that rolls can show small bumps. Use smaller cells to make the changes of the normal smaller.

## HeightfieldData

`HeightfieldData` contains the heights. You cannot change the object after you make it.

### Create

```csharp
public static HeightfieldData Create(int countX, int countZ, float2 cellSize,
                                     float2 origin, float[] heights)
```

| Parameter | Description |
| --- | --- |
| `countX` | The number of vertices along the local x axis. The minimum is 2. |
| `countZ` | The number of vertices along the local z axis. The minimum is 2. |
| `cellSize` | The distance between adjacent vertices along x and z, in meters. Both values must be above 0. A `float` gives square cells. |
| `origin` | The local x and z of vertex (0, 0). |
| `heights` | The heights in meters. The array must have `countX * countZ` values. |

The function makes a copy of the array. It throws an `ArgumentException` if a value is not finite or is out of range.

### CreateCentered

```csharp
public static HeightfieldData CreateCentered(int countX, int countZ,
                                             float2 cellSize, float[] heights)
```

Makes a grid with its center at the local origin of the body.

### FromTerrain

```csharp
public static HeightfieldData FromTerrain(TerrainData terrain)
```

Makes a copy of the surface of a Unity terrain. The copy has the same vertices and the same triangles as the heightmap. Vertex (0, 0) is at the local origin. The heights are from 0 to `size.y` of the terrain.

Refer to [Use a Unity Terrain](#use-a-unity-terrain).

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
| `CellSize` | The distance between adjacent vertices along x (`.x`) and z (`.y`), in meters. |
| `Origin` | The local x and z of vertex (0, 0). |
| `ExtentX`, `ExtentZ` | The width of the grid along each axis, in meters. |
| `MinHeight`, `MaxHeight` | The minimum and maximum height of the vertices. |
| `Heights` | The heights, row by row. You can only read them. |
| `ReachScale` | A factor that the solver uses to find spheres near a slope. It is 1 for a flat grid. |
| `BoundingSize` | The size of a box around the body position that contains the full grid. |
| `Height(i, j)` | The height of one vertex. |
| `Vertex(i, j)` | The local position of one vertex. |
| `TrySample(x, z, out height, out normal)` | The height and the normal of the triangle at a local position. Returns `false` outside the grid. |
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

The package does not draw the ground. Use one of these two methods:

- Use a Unity `Terrain`. Copy its surface with `HeightfieldData.FromTerrain`. The JSON mesh import demo does this.
- Make your own mesh from the vertices of the `HeightfieldData`. Use the triangles that [Surface](#surface) shows.

### Use a Unity Terrain

Unity draws the terrain and gives your game code its usual tools, for example `Terrain.SampleHeight` and `TerrainCollider`. The solver uses a copy of the surface, only for its physics.

1. Make a `HeightfieldData` from the `TerrainData`.
2. Spawn the heightfield body at the position of the terrain.

```csharp
HeightfieldData copy = HeightfieldData.FromTerrain(unityTerrain.terrainData);
BodyHandle ground = bodies.Spawn(
    BodyDescriptor.Heightfield(copy, unityTerrain.GetPosition()));
```

Do not set the `rotation` field of this descriptor. A Unity terrain ignores the rotation and the scale of its transform.

The copy has these limits:

- The copy does not change when you change the terrain. Remove the body, make a new copy and spawn a new body.
- The copy does not have the holes, the trees or the detail objects of the terrain.
- One `AvbdBodyBuffers` has one heightfield. If your world has many terrain tiles, make one `HeightfieldData` from all of their heights.
- At a large distance, Unity draws the terrain with less detail. Thus, far from the camera, you can see bodies a small distance above or below the ground. Decrease `Terrain.heightmapPixelError` to make this difference smaller.

## Memory

The heights use 4 bytes for each vertex on the GPU. The `HeightfieldData` object uses 4 more bytes for each vertex in main memory.

| Grid | GPU memory |
| --- | --- |
| 513 x 513 | 1 MB |
| 1025 x 1025 | 4 MB |
| 2049 x 2049 | 17 MB |
| 4097 x 4097 | 67 MB |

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
