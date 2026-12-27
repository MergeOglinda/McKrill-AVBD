# STL and OBJ voxelizer

`voxelize_stl.py` turns a triangle mesh (an STL or OBJ file) into a **solid** set of voxels and writes them, together with the
joints between neighboring voxels, as JSON. In Unity (and in the AVBD package) each voxel is a box body and each joint
is a ball socket joint that links two neighboring boxes.

The only dependency is `numpy`. Nothing here needs Unity.

```
python3 Tools/Voxelize/voxelize_stl.py model.stl -o model.voxels.json --voxel-size 0.1
python3 Tools/Voxelize/voxelize_stl.py model.stl -o model.voxels.json --resolution 64 --zup-to-yup
python3 Tools/Voxelize/voxelize_stl.py model.obj -o model.voxels.json --voxel-size 0.1
python3 Tools/Voxelize/voxelize_stl.py model.stl -o model.voxels.json --voxel-size 0.1 --smooth
python3 Tools/Voxelize/voxelize_stl.py model.stl -o model.voxels.json --voxel-size 0.1 --min-fill 0.3
```

## Options

| Option | Meaning |
|---|---|
| `mesh` | The mesh file. A name that ends with `.obj` (any case) is read as a Wavefront OBJ, anything else as an STL (binary or ASCII, detected from the file). |
| `-o`, `--output` | Output file. Default: the mesh file's name with `.voxels.json`. |
| `--voxel-size S` | Grid size as the edge length of a voxel, in output units (mesh units times `--scale`). |
| `--resolution N` | Grid size as the number of voxels along the longest side of the mesh. Exactly one of `--voxel-size` and `--resolution` is required. |
| `--surface center` (default) | A voxel is solid if its **center** is inside the mesh, that is inside at least one of its shells (see *How the fill works*). The voxel volume is close to the mesh volume. |
| `--surface touch` | A voxel is solid if it touches or is inside the mesh. Conservative: the result contains the mesh. |
| `--min-fill F` | Instead of `--surface` (not together with it): a voxel is solid if at least the share `F` of its **volume** is inside the mesh, `F` above 0 and at most 1. See *Threshold on the volume*. |
| `--connectivity 6` (default) | Joint every voxel to its 6 face neighbors. `18` adds the 12 edge neighbors, `26` adds the 8 corner neighbors. |
| `--scale F` | Multiplies the mesh first, for example `0.001` for a mesh in millimeters. |
| `--zup-to-yup` | Rotates the mesh from a z-up frame (most CAD tools) to Unity's y-up frame: `(x, y, z) -> (x, z, -y)`. |
| `--smooth` | Also bake the smooth surface of the mesh into the voxels on the surface (see *Smooth surface* below). Larger files. |
| `--crease D` | With `--smooth`: the angle in degrees up to which the normals of neighboring triangles are smoothed (default 50); a sharper edge keeps its crease. |
| `--remove-box X0,Y0,Z0,X1,Y1,Z1` | Cuts a box out of the mesh before anything else, and can be given more than once (see *Removing a part of the model*). The numbers are in the frame and units of the mesh file, before `--scale` and `--zup-to-yup`. A box with a negative first number needs the form `--remove-box=-1,2,3,4,5,6`. |
| `--max-cells N` | Refuses a grid with more cells than this (default 200 million) instead of running out of memory. |

The grid starts at the minimum corner of the (scaled, rotated) mesh. The script prints the voxel count, the joint count
and the voxel volume next to the mesh volume, which is a quick check of the resolution.

## OBJ files

Only the vertices (`v`) and the faces (`f`) of an OBJ are used. A face corner can be `v`, `v/vt`, `v//vn` or `v/vt/vn`, with 1-based or negative (relative) indices, and a line can continue on the next one with a trailing `\`. A face with more than three corners is split into a fan of triangles: that is right for triangles and convex quads (the usual case) and wrong for a concave polygon. Normals, texture coordinates, materials, groups and objects are ignored, so all objects of a file become one mesh. The same rules as for an STL apply to the mesh: it should be closed, and an OBJ is often y-up already, so `--zup-to-yup` is only for files from a z-up tool. A bad file stops the script with the line number.

## How the fill works

1. Every voxel that a triangle touches is marked (triangle against box overlap test).
2. The space outside the mesh is found by a flood fill from a corner of the padded grid.
3. Everything that is not outside is solid. This fills the interior of a surface-only mesh, and also **closed cavities**
   inside the mesh (there is no way to get in, so they are treated as solid).
4. With `--surface center`, voxels on the boundary whose center is outside the mesh are removed again. Whether a center
   is inside is decided by counting ray crossings, which does not depend on the winding (orientation) of the triangles.
   The crossings are counted **for every shell on its own**, and a center is inside if it is inside any shell. A shell
   is a set of triangles that are connected through shared vertices (vertices at the same place, to a ten-millionth of the
   size of the mesh); a mesh built from several pieces has one shell per piece. Pieces that are put partly inside each
   other therefore make up the *union* of the pieces: counted together, the crossings in the overlap would cancel each
   other and the voxels there, next to the outside, would be missing.

With `--min-fill`, step 4 removes the voxels on the boundary that have less than the share `F` of their volume inside.

## Threshold on the volume (`--min-fill`)

`--min-fill F` makes a voxel only where enough of the cell is filled. A low `F` (0.1) keeps thin parts and makes the object larger than the mesh; a high `F` (0.9) makes it smaller and drops thin parts. `0.5` gives about the volume of the mesh, like `--surface center`, but not the same voxels.

- The share is the volume of the union of the shells inside the cell, divided by the volume of the cell. It is measured with 16 x 16 rays along z through each cell: exact along z, sampled along x and y. A flat face that is perpendicular to x or y is therefore seen in steps of 1/16 of a cell (an error of at most 1/32).
- A voxel that misses `F` by less than 0.003 is kept, so a voxel that is exactly at the threshold (half filled at `--min-fill 0.5`, full at `--min-fill 1`) is solid. A voxel with 0.3% of its volume inside or less is never solid.
- As with `--surface center`, a closed cavity is solid whatever `F` is.
- The grid starts at the minimum corner of the mesh, so the last cell along an axis can be only partly filled while the first one is full. With a high `F`, a symmetric mesh can then lose a layer on one side only.
- With `--smooth`, the mesh in a removed cell goes to a neighboring voxel (see *Smooth surface*). With a high `F`, a thin part can have no voxel around it; the script warns that those pieces are not drawn.

## Output format

JSON, `"format": "mckrill-avbd-voxels"`, `"version": 1`. The arrays are flat arrays of integers so that Unity's
`JsonUtility` can read them.

```json
{
  "format": "mckrill-avbd-voxels",
  "version": 1,
  "source": "model.stl",
  "voxelSize": 0.1,
  "origin": [0.0, 0.0, 0.0],
  "gridDimensions": [10, 4, 6],
  "connectivity": 6,
  "surface": "center",
  "voxelCount": 3,
  "jointCount": 2,
  "voxels": [0,0,0, 1,0,0, 2,0,0],
  "joints": [0,1, 1,2]
}
```

| Field | Meaning |
|---|---|
| `surface` | `"center"`, `"touch"` or, with `--min-fill`, `"fill"`. |
| `minFill` | Optional, only with `--min-fill`: the threshold. Readers that do not know the key ignore it (the Voxel Object Editor Demo keeps `surface` but not `minFill` when it saves). |
| `voxelSize` | Edge length of a voxel (and of its box body). |
| `origin` | Minimum corner of voxel `(0,0,0)`, in the output frame. |
| `gridDimensions` | Number of cells along x, y, z. |
| `voxels` | `3 * voxelCount` integers: the `(i, j, k)` index of each solid voxel, ordered by `i`, then `j`, then `k`. The position of a triple in this list (0, 1, 2, ...) is the **voxel number**. |
| `joints` | `2 * jointCount` integers: pairs of voxel numbers. The voxelizer writes each pair of neighbors once. A file may also join two voxels that are not neighbors (the Voxel Object Editor Demo makes them); a pair joins two different voxels. |
| `voxelOffsets` | Optional, not written by the script: `3 * voxelCount` numbers, each from -0.5 to 0.5: how far each voxel is from the middle of its cell, in cells. The Voxel Object Editor Demo writes it when a voxel was moved off the grid; a reader that does not know it puts every voxel in the middle of its cell. |

Voxel `n` with index `(i, j, k)` is a box of size `voxelSize` on all three sides, centered at

```
origin + (i + 0.5, j + 0.5, k + 0.5) * voxelSize
```

The anchor of a joint is the midpoint of the two voxel centers: for face neighbors the center of the shared face, for
edge neighbors the middle of the shared edge, for corner neighbors the shared corner, and for two voxels that are far apart the middle of the line between them.

With `--smooth` the file also has the arrays of the chunks (see below). They are optional and only added, so the format stays version 1 and a reader that does not know them ignores them.

The *Voxel Object Editor Demo* sample can add one more optional key, `labels`: `[{"name": "arm", "voxels": [3, 4, 5]}, ...]`, a name (1 to 64 characters, no space at either end) and the numbers of the voxels that have it (positions in `voxels`, as in `joints`). A voxel can be in several labels and the order of the labels is kept. The script does not write labels, and readers that do not know the key ignore it. The *JSON Mesh Import Demo* sample reads them too: `f18.json` has the labels `master`, `left_elevator` and `right_elevator`, which the demo's F-18 orbit uses.

The *Voxel Object Editor Demo* can also write the optional key `hinges`: one entry for each hinge of the object, `{"name": "left_elevator_hinge", "piece": "left_elevator", "center": "left_pivot", "axis": [0, 0, 1], "axisPoints": [x1, y1, z1, x2, y2, z2], "pairs": [a0, b0, a1, b1, ...]}`. A hinge lets a piece of the object turn about an axis. `piece` is the label of the rotating voxels, `center` the label of the one voxel that the axis passes through, and `axis` the direction of the axis (the frame of the file). `axisPoints` are two points on that axis in the frame of the file (the extent of the piece along the axis, at least one voxel apart), and `pairs` are voxel numbers, two for each joint that is a hinge joint: the joints with one end in the piece and one end outside it. Every pair is also a pair of `joints`. The editor needs `name`, `piece`, `center` and `axis` (it finds the pairs again from the labels and the joints); the *JSON Mesh Import Demo* needs `axisPoints` and `pairs` only, and makes a hinge (two ball joints at the two points, `AvbdConstraintBuffers.AddHinge`) of each pair instead of an ordinary joint, so the piece turns about the axis relative to what it is joined to. A hinge can also have `stiffness`, `linearFracture`, `linearYield` and `stretchLimit` (meters), each a property as in the joint sets below: what the hinge joints get instead of the demo's settings and of a joint set. `friction` (mode 2 and a number above 0) makes the hinge resist turning. A file whose hinges are inconsistent (a pair that is not a joint, an axis point that is not a number) is refused by the demo. The script does not write hinges, and readers that do not know the key ignore it (the pairs are then ordinary joints, which hold the piece fixed).

The editor's *Properties* tool writes two more optional keys, the property sets (a label that carries properties). `voxelSets`: `[{"name": "heavy", "density": {"mode": 2, "value": 3}, "friction": {"mode": 2, "value": 0.9}, "voxels": [3, 4, 5]}, ...]`, voxel numbers, each voxel in at most one set. `density` is a multiple of the density that the *JSON Mesh Import Demo*'s voxel mass gives (1 is as it is) and `friction` is the friction coefficient. `jointSets`: `[{"name": "weak", "scope": "inside", "stiffness": {"mode": 1}, "fracture": {"mode": 2, "value": 50}, "pairs": [a0, b0, a1, b1, ...]}, ...]`, with `stiffness`, `fracture`, `yield`, `bendLimit` (degrees), `linearFracture`, `linearYield` and `stretchLimit` (meters) as properties, and the pairs of voxel numbers of the joints that take them (every pair is also in `joints`, and in at most one set). A property is `{"mode": 0}` (or left out) for as the program has it, `{"mode": 1}` for off (infinite: a rigid joint, a joint that never breaks, no limit; not for voxel properties) and `{"mode": 2, "value": x}` for a number. `name` is the name of the label (the editor keeps the properties on the label, `scope` is `inside`, `touching` or `border` for it); the demo needs only the properties and the voxels or pairs. The demo applies them on top of its own settings (a soft joint has no linear limits, a bend limit needs a yield limit, a stretch limit needs a linear yield limit); a pair that is also a hinge pair gives the hinge its stiffness and linear limits. Inconsistent sets (a number out of range, a pair that is not a joint) make the demo refuse the file. Readers that do not know the keys ignore them.

### Reading it in Unity

```csharp
[System.Serializable]
class VoxelData
{
    public string format;
    public int version;
    public float voxelSize;
    public float[] origin;
    public int[] gridDimensions;
    public int connectivity;
    public int voxelCount;
    public int jointCount;
    public int[] voxels;
    public int[] joints;
}

var data = JsonUtility.FromJson<VoxelData>(json);
for (int n = 0; n < data.voxelCount; n++)
{
    var center = new Vector3(
        data.origin[0] + (data.voxels[3 * n] + 0.5f) * data.voxelSize,
        data.origin[1] + (data.voxels[3 * n + 1] + 0.5f) * data.voxelSize,
        data.origin[2] + (data.voxels[3 * n + 2] + 0.5f) * data.voxelSize);
    // spawn a box body of size data.voxelSize at center
}
for (int m = 0; m < data.jointCount; m++)
{
    int a = data.joints[2 * m], b = data.joints[2 * m + 1];
    // ball socket joint between body a and body b, anchored at the midpoint of their centers
}
```

The package's *JSON Mesh Import Demo* sample does this: it reads a list of voxel files, spawns the boxes and joints on the GPU solver and lets you shoot or blow them up (`Packages/com.mckrill.avbd/Samples~/JsonMeshImportDemo`, which also has a ready-made `VoxelMeshData` class that reads and checks the file).

## Removing a part of the model (`--remove-box`)

A model that was welded together from parts has no seam where a part meets the rest: the parts share vertices, so the part is not a shell of its own that could be left out. `--remove-box` subtracts a box from the solid instead (`mesh_edit.py`). The mesh outside the box stays; the cut is **closed**, so the result is still a watertight surface and the fill does not leak into the inside through the place where the part was.

```
python3 Tools/Voxelize/voxelize_stl.py AS7-Ar.stl -o Atlas.json --scale 0.2 --zup-to-yup --resolution 62 --surface touch --connectivity 18 --smooth \
        --remove-box 51.34,40.0,33.6,54.48,46.2,38.70
```

- The box is axis-aligned and in the **frame and units of the mesh file**, before `--scale` and `--zup-to-yup` (z is up in this file). Open the mesh in a viewer that shows coordinates, or find the extent of the part with a few lines of numpy, and give a box that is a hair larger than the part on the sides where it is in the air, and ends at the surface it grows out of on the side where it is attached.
- The cut is made in **one shell**: the one that has the most triangles reaching into the box. A different shell that happens to touch the box (the sleeve beside a pod, say) is a separate part and is not touched. If the part is a shell of its own and lies wholly inside the box, it just goes away.
- Every face of the box that is inside the solid gets a cap, the cross-section of the solid with the face (the inside test is the ray test of the fill, so the winding of the triangles does not matter); a face in the air gets none. A box that cuts into a second part below the first leaves a flat cut there. The script prints what it did (`--remove-box ...: cut N triangles of shell S ...`) and stops if the box reaches no triangle.
- The cap is made from triangles of its own, so the edges of the cut can have T-junctions (a vertex of a cap on the edge of a neighbor). That is no hole: the fill and `--smooth` do not care. The check of the input for open edges is made on the file as it is, before the cut.

## Smooth surface (`--smooth`)

The voxels are boxes, so an object made of them looks like a pile of cubes. With `--smooth` the script also bakes, for each voxel on the surface, a **chunk**: the piece of the original mesh's surface that lies in that voxel's cell, as a closed triangle mesh. A renderer that draws every surface block as its chunk (rigidly bound to the block) shows the smooth surface of the STL while the object is intact, and a block that breaks off is still a block: a curved outside and flat faces where it was cut from its neighbors. Voxels that are not on the surface get no chunk and stay plain cubes. The physics is not affected: the bodies are still the boxes.

How a chunk is made (`smooth_chunks.py`):

1. The triangles are clipped (exactly, Sutherland-Hodgman) against the cell boxes they cross. The corner normals are smoothed over the neighbors of a corner (angle weighted, up to `--crease` degrees) before the clipping, so the normals are continuous across the cells.
2. A mesh of several shells (pieces that share no vertices) is the union of them, as in the voxel fill. The winding of every shell is turned outward on its own: a shell whose triangles agree about their winding (every edge is run as often in one direction as in the other) is kept or turned as a whole, by the sign of its volume, and only in other shells is each triangle tested by itself. The wall of a closed cavity (the script fills it) is a shell that is inside another one, so it is left out: it cannot be seen. The inside tests of the caps are made shell by shell (inside any of them), and the pieces of a shell that are inside another shell are left out. A piece that the surface of another shell crosses is split into small triangles and each is judged by its center, so along the line in which two shells meet a chunk can be open by a sliver (a few percent of a cell face at most).
3. Mesh in a cell that has no voxel (the surface bulges past the voxels' edge, with `--surface center` or `--min-fill`) goes to the nearest voxel around it, so it is not lost. That piece can lie up to one cell away from its block.
4. On every face of a cell that borders a cell of **another chunk** that is solid there, the chunk gets a flat cap: the cross-section of the mesh with that face, triangulated. Both neighbors get a cap, so each chunk is closed and, alone, a solid piece.

All chunks of a file are stored in a few flat arrays:

| Field | Meaning |
|---|---|
| `chunkCount` | Number of chunks. |
| `chunkVoxels` | `chunkCount` voxel numbers, increasing: chunk `c` belongs to voxel `chunkVoxels[c]`. |
| `chunkVertexStart`, `chunkTriangleStart` | `chunkCount + 1` integers each, starting at 0: chunk `c` has the vertices `chunkVertexStart[c]` to `chunkVertexStart[c + 1] - 1` and the triangles `chunkTriangleStart[c]` to `chunkTriangleStart[c + 1] - 1`. |
| `chunkPositions`, `chunkNormals` | Three floats for each vertex: the position **relative to the center of the voxel**, in the units of the file (the pose of the block moves it, so the positions are valid for any block pose), and the unit normal. Positions have 5 decimals and normals 3. |
| `chunkTriangles` | Three integers for each triangle, counted from the first vertex **of the chunk**. Counterclockwise seen from outside, so a left-handed engine such as Unity sees them clockwise from outside, which is its front face. |

Numbers from the shipped samples (voxel size 0.25 and 0.2): about 40 to 46 triangles per chunk (60% of them caps), 250 to 870 KB for the whole file. The triangle count follows the resolution of the STL: a finely tessellated mesh gives many tiny triangles in each chunk, so decimate the mesh first if the file is too large.

Time and memory: the inside tests and the other-shell tests of the baking are vectorized (a few seconds for a million points); the clipping of the triangles against the cells and the caps are Python loops over the triangles. A mesh of 445 thousand triangles (the 22 MB `AS7-Ar.stl`, at a grid of 49 x 62 x 26) takes about 3 minutes and produces a file of about 80 MB, because the triangle count of the chunks follows the STL's: decimate such a mesh first if you do not need that much detail.

Limits of the method: the mesh must be closed (the caps need a reliable inside test); a part thinner than a cell can be left without its own chunk; the sum of the chunk volumes equals the mesh volume only up to about 0.1% (the script nudges the mesh by a tiny amount so that no triangle lies exactly on a cell face).

### The sample meshes

`make_sample_meshes.py` writes the STL meshes of the shipped samples (`Sphere.stl`, `Torus.stl` and `Cube.stl`, with a cavity). The files in `Packages/com.mckrill.avbd/Samples~/JsonMeshImportDemo/Resources/JsonMeshImportDemo` were made with:

```
python3 Tools/Voxelize/make_sample_meshes.py some/folder
D=Packages/com.mckrill.avbd/Samples~/JsonMeshImportDemo/Resources/JsonMeshImportDemo
python3 Tools/Voxelize/voxelize_stl.py some/folder/Sphere.stl -o $D/Sphere.json --voxel-size 0.25 --zup-to-yup --smooth
python3 Tools/Voxelize/voxelize_stl.py some/folder/Torus.stl  -o $D/Torus.json  --voxel-size 0.2  --zup-to-yup --smooth
python3 Tools/Voxelize/voxelize_stl.py some/folder/Cube.stl   -o $D/Cube.json   --voxel-size 0.25 --smooth
```

The tests check that the voxels, joints and chunks of the shipped files are what these commands give.

## Limits

- The mesh should be **closed** (watertight). For an open mesh the flood fill can leak into the inside and leave it
  empty. The script warns when it finds a **hole**: an edge that belongs to only one triangle (it says where, as a box in the mesh's coordinates). An edge that belongs
  to three or more triangles (two parts of the mesh that touch along an edge, which the welded models of games and CAD often have) is only a **note**: it opens nothing
  and closes nothing, the outside cannot get through it, and the fill and `--smooth` are not affected.
- Pieces that share vertices with each other (two boxes that touch in a corner or along an edge, with the vertices at the same place) are one shell, so
  the overlap rule does not apply between them, in the voxel fill and in `--smooth` alike.
- With `--smooth`, a mesh whose shells overlap gets chunks that make up the union, except along the line in which the surfaces meet, where a chunk can be open by a sliver (see *Smooth surface*). A face of the mesh that lies on the plane between two cells (within about a ten-thousandth of a cell) next to a cell that the other shell makes solid can get a doubled face there; the offset of the mesh that the baking applies (`GUARD`) keeps most meshes clear of it.
- Features thinner than about one voxel can vanish with `--surface center`; use `--surface touch`, a low `--min-fill` or a smaller voxel.
- The grid has to fit in memory: `--max-cells` stops runs that would not.
- Large voxel counts mean many bodies and joints. At `--connectivity 6` there are about 3 joints per voxel.

## Tests

```
python3 -I Tools/Voxelize/test_voxelize_stl.py
```
