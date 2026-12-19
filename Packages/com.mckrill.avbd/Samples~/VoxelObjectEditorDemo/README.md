# Voxel Object Editor Demo

Loads a voxel file (the JSON that `Tools/Voxelize/voxelize_stl.py` writes from an STL mesh, the same files the *JSON Mesh Import Demo* spawns), lets you **add and remove voxels and joints** with the mouse, and **saves the edited object** as a voxel file. There is no simulation here: the voxels and joints are only drawn. To see an edited object fall apart, put the saved file in the *JSON Mesh Import Demo*'s folder (see below).

## Run it

1. Open **Window > Package Manager**, select **McKrill AVBD**, open the **Samples** tab and press **Import** next to *Voxel Object Editor Demo*.
2. Open the imported scene `VoxelObjectEditor` and press **Play**, or add the *Voxel Object Editor Demo* component to any scene (**GameObject > McKrill AVBD > Voxel Object Editor Demo**).

The project needs a render pipeline that draws the package's instanced box shader (the one the other demos use) and compute buffer support. The scene has no camera or light of its own; the component makes them when the scene has none.

## What is drawn

Every voxel is a box and every joint is a thin orange bar between the centers of the two voxels it joins. The voxels are drawn at 80% of their cell so that the joints can be seen between them (**View > Voxel size on the screen**; 100% hides the joints inside the boxes). The mouse picks what is drawn: with the voxels drawn smaller, a click, a hover or a brush goes through the gaps between the boxes to the voxels behind them, so deeper voxels of an object can be selected, removed or labeled without clearing the ones in front. A joint between voxels that share an edge or a corner is a diagonal bar, and a joint between voxels that are not neighbors is a long bar drawn in **cyan** (it can run through other voxels: draw them smaller, or use the Cut joint tool to find it). Over 300 000 joints are not drawn (the panel says so); the editing still works.

## The tools (left click)

The **tool buttons** are in a row at the bottom of the screen (or the keys 1 to 6), and the **options of the chosen tool** (the brush, the Select modes and so on) are in a panel on the right. The panel on the left has everything else: the status, undo and redo, and the groups (Selection, Mirror, Labels, Joints, View, Files, Smooth chunks, Controls).

| Tool | Key | What it does |
| --- | --- | --- |
| Add voxel | `1` | Click a face of a voxel to add a voxel next to it. Click empty space to add one on the grid layer (the grid is drawn at the bottom of the layer; `[` and `]`, or the buttons, change the layer). A green box shows where the voxel goes. Drag to paint. *Brush* makes it a cube of up to 5 x 5 x 5 voxels. With *Join a new voxel to its neighbors* on, the new voxel gets a joint to every neighbor that the connectivity says. |
| Remove voxel | `2` | Click a voxel to remove it, together with every joint that ends at it. Drag to remove more; the brush works here too. |
| Joint | `3` | Click a voxel (it turns magenta), then any other voxel, next to it or far away: the two are joined. If they already have a joint it is cut instead. The second voxel is the start of the next joint, so a chain of clicks joins a row of voxels. `Esc`, or a click on the same voxel or on nothing, clears the selection. |
| Cut joint | `4` | Click a joint (an orange bar) to remove it. The joint closest to the mouse ray is taken, so it can also be one inside the object: draw the voxels smaller to see what you cut. |
| Select | `5` | Picks voxels for the Selection group (drawn in cyan). Six modes: **Paint** (click or drag over voxels, with the brush), **Rectangle** (drag a rectangle on the screen: every voxel whose center is inside it is selected, also those behind others; a click selects one voxel), **Part** (click a voxel to select every voxel joined to it, directly or through others), **Volume** (a box or a sphere drawn in the scene, see below), **Path** (a chain of joints between two voxels, see below) and **Move** (drag the selected voxels, see below). The selection **stays until you clear it** (the *Clear* button of the Selection group, or `Esc`): every click or drag adds to it, also after you used another tool, and a click on nothing leaves it. The two buttons at the top of the tool, **Add to selection** and **Remove from selection**, set whether Paint, Rectangle, Part, Path and *Select inside* (`Enter`) add to the selection or take from it; with *Remove* the brush, the part and the voxels inside the volume are previewed in red. Hold `Ctrl` for the opposite of the button. |
| Label paint | `6` | Click or drag over voxels to give them the **active label** (the brush works here too); hold `Shift` to take the label away. |
| Properties | `8` | Gives the selected voxels and their joints **properties** (density, friction, joint stiffness and strength) as a named set (see *Property sets* below). |
| Hinge | `7` | Makes a **hinge**: a piece of the object that turns about an axis (see *Hinges* below). The tool has no mouse action; everything is in its options. |

`Ctrl+Z` and `Ctrl+Y` (or `Ctrl+Shift+Z`) undo and redo, up to 200 edits; a drag is one edit, so is *Rebuild all joints*. Selecting is not an edit: it is not saved and undo does not change it. `Right drag` looks around, `W A S D Q E` move, all relative to the view (`Q` and `E` go down and up along the camera's own up direction; `Shift` is three times faster, and the speed is adjustable, see **Camera speed**), the wheel sets the camera speed, `Home` frames the object, `F` shows or hides the smooth surface (**View > Smooth surface**), `G` is the Move mode, `Ctrl+S` saves, `Ctrl+A` selects all, `Delete` removes the selected voxels, `Esc` cancels a drag, clears the joint start or the path start or, if there is none, the selection.

**Joints of the whole object** (panel): the *connectivity* (6: face neighbors, 18: and edge neighbors, 26: and corner neighbors) used for new voxels and for **Rebuild all joints**, which replaces the joints between neighbors by the ones that connectivity gives (the toggle *Rebuild keeps joints between voxels that are not neighbors*, on by default, leaves the long joints alone; off, they go too); **Remove all joints** (every voxel becomes a free body); **Count parts** (the groups of voxels joined to each other, and how many voxels have no joint at all, which is a quick way to find a piece that an edit cut off).

## Camera speed

**View > Camera speed** is a slider (0.1 to 1000 m/s, logarithmic) with *Slower*, *Faster* and *Fit the object*. It is the speed of `W A S D Q E` (`Shift` is three times that) and the **mouse wheel** changes it too (up is faster; there is no forward and back with the wheel). The speed you set is kept when you frame the object (`Home`) or load another one; *Fit the object* sets it from the size of the object again, which is also what happens until you change it.

## Volume: select what a box or a sphere holds

Select tool, **Volume** mode. Pick *Box* or *Sphere*, then click a voxel: a volume (3 x 3 x 3 cells, or a sphere of radius 2 cells) is made around it, or *Make it in the middle of the object*. The volume is drawn in violet with lines and **handles that show through the voxels**: a square at each face of the box (at the points of the axes for a sphere) that you drag to resize it, and a larger pink one in the middle that you drag to move it along the ground (hold `Shift` when you press it to move it up and down). A click on a voxel puts the middle of the volume there. With *Snap to whole cells* on (default) the faces and the movement are whole cells, a sphere's radius half cells, so a box holds exactly the cells between its faces; off, everything is continuous. A voxel is inside when its **center** is inside; the voxels that are inside are drawn in yellow and counted in the panel. **Select inside** (`Enter`) adds them to the selection, *Replace selection* makes them the selection and *Take out* removes them from it.

### Moving the selection

**Move** mode (`G`): press on a selected voxel and drag. The selected voxels move along the ground by whole cells (`Shift` at the press: up and down); a green ghost of the selection's skin shows where they land, red when a voxel that does not move is in the way (then nothing is moved). Releasing the button applies the move as **one undo step**; `Esc` while dragging cancels. The voxels take with them the joints between them (so the joints keep their length), their labels, their smooth-surface chunk and their place in the selection. The joints between a moved voxel and one left behind are cut, unless *Keep the joints to the voxels left behind* is on (they then stretch, or shrink); *Join the moved voxels to the voxels they land next to* adds joints to the new neighbors for the connectivity. With *The volume moves with the voxels* on, the volume follows the move, so the same voxels stay inside it. Together: draw a volume, press `Enter`, press `G`, drag.

## Path: a chain of joints between two voxels

Select tool, **Path** mode. Click a voxel for the start (it turns magenta) and another one for the end: the voxels of the route are added to the selection (or taken out of it with the *Remove from selection* button; `Ctrl` does the opposite), the route is drawn in pink, and the status line gives its voxels, joints, length and depth. While you move the mouse over other voxels the route to the one under it is previewed in yellow (for objects of up to 20 000 voxels; a search can take long on a bigger one). Only **joints** are followed, so the two voxels must be in the same part (a message says so when no chain joins them), and a long joint is one step. The route is chosen by the toggle:

- **Shortest**: the chain with the least total length, the sum of the distances between the voxel centers of its joints.
- **Most protected**: the chain that stays deepest inside the object. The *depth* of a voxel is the number of layers of voxels between it and the outside: 1 if one of the 26 cells around it is empty, 2 if it touches only voxels of depth 1 (and has none of its 26 neighbors empty), and so on. A joint costs its length divided by the square of the depth of its voxels (the mean of the two), so the route takes a longer way if that keeps it away from the surface: on a 15-voxel cube, between two points on one face 10 cells apart, the shortest route runs along the face, and the most protected one dives to the third layer and comes back (15 voxels instead of 11). Near the ends of a route, and where the object is thin, there is nowhere deeper to go, so it stays on the surface there. Both routes report their minimum and mean depth, so the two can be compared: use *Clear* between them.

## Property sets

The **Properties** tool (`8`) changes properties of voxels and joints for a selection, as a **named set**. A set is a **label that carries properties**: select voxels, type a name, choose the properties and press **Apply to the selection**, and the voxels get the label and the label gets the properties (as one undo step). *Apply to the set* changes the properties of the set only; *Remove its properties* removes them (the label stays). Clicking a label in the list loads its properties into the fields. A star marks the labels that have properties.

Each property has three choices: **demo** (the set does not change it: the JSON Mesh Import Demo's own settings apply), **off** (infinite) and **set** (a number).
- **Voxel properties:** *Density*, a multiple of the density that the demo's voxel mass gives (1 is as it is; 3 is three times as heavy), and *Friction*, the coefficient.
- **Joint properties:** *Stiffness* (off is a rigid joint, a number is a soft joint, which cannot have the linear limits), *Fracture*, *Yield* and *Bend limit* (degrees) for the angular row and *Lin. fracture*, *Lin. yield* and *Stretch limit* (meters) for the linear one. Off means that the joint never breaks, never yields, or has no limit. Which joints of the set's voxels get them is the **scope**: *inside* (both ends in the set), *touching* (at least one end in the set) or *border* (one end in the set and one outside, for instance to make the seam between a piece and the rest weak).

The joints that a set changes are drawn in **violet** (hinge joints stay green). The fields are the whole definition of the set: a kind that is not ticked is removed from it. The sets follow the labels, so a voxel that is added, moved, mirrored, merged or removed keeps its set with its label, and undo and redo work as for labels. A voxel (or a joint) that two sets claim takes the first set in the order of the labels. Merging an object brings the properties of its labels along: for a label of the same name that this object already has, a kind it already has (voxel or joint properties) is kept and one it lacks is taken, which also changes the voxels that were already here with that label; the status line names those labels.

The file gets optional `voxelSets` and `jointSets` arrays (see `Tools/Voxelize/README.md`): each set with its properties and the voxels, or the pairs of voxels, that take them. The **JSON Mesh Import Demo** applies them when it builds the object: the density and friction of the voxels, and the stiffness and the limits of the joints, on top of its own settings.

## Hinges

A hinge lets a piece of the object turn about an axis, for an elevator, a door or a landing gear leg. Pick the **Hinge** tool (`7`); its options (right panel) are:

- **Name** of the hinge.
- **Rotating piece (label)**: the label of the voxels that turn. Make it with the Labels group first (select the voxels, type a name, *Create from selection*).
- **Center of rotation (label of one voxel)**: a label that holds exactly one voxel. The axis passes through the middle of that voxel.
- **Axis of rotation**: the direction (three numbers, in the frame of the object; the buttons set X, Y or Z).

When the fields are right, the panel says what it found (the size of the piece, the two points of the axis, how many joints the frontier of the piece has and how many neighbor pairs have none) and the button **Create the hinge joints** works. It makes the hinge and joins every voxel of the piece to the voxels next to it that are outside the piece (at the connectivity of the object) where there is no joint yet, as **one undo step**. The joints that cross the frontier of the piece (one end in it, one end outside) are the hinge joints; they are drawn in **green**, and the axis of every hinge is drawn as a yellow line with a small cross at the center voxel while the Hinge tool is chosen. The axis runs as far along the piece as the piece does (at least one voxel), so that the hinge is stiff about the other axes. A hinge with the same name is replaced (**Update**); *Edit* puts the fields of a hinge back in the tool, *Select the piece* selects its voxels and *Delete* removes the hinge (the joints stay, as ordinary joints).

The hinge joints are not a list of their own: they are found from the labels and the joints whenever they are needed, so a joint that is cut there is no hinge joint any more, a joint added across the frontier is one, moving or removing voxels keeps the hinge consistent, and renaming a label renames it in the hinge. A joint across the frontier of two hinges belongs to the first one. If a label of a hinge is deleted, or the center label does not hold exactly one voxel, the hinge cannot be resolved and is **left out of the file** (the status line says so after saving).

The file gets an optional `hinges` array (see `Tools/Voxelize/README.md`): the name, the two labels and the axis for the editor to edit it again, and the two points of the axis and the pairs of voxels for the **JSON Mesh Import Demo**, which makes a hinge (two ball joints on the axis, `AvbdConstraintBuffers.AddHinge`) of each pair instead of an ordinary joint. Merging an object does not bring its hinges along, and mirroring does not mirror them. The editor does not simulate: try the hinge in the JSON Mesh Import Demo.

## Selection and labels

**Selection** (panel): the number of voxels selected; *Select all*, *Clear*, *Invert*; *Grow* (adds the voxels that share a face with the selection) and *Shrink* (takes out the selected voxels that have a face neighbor that is not selected); *Select loose* (adds the voxels without any joint); and *Remove the selected voxels*, which is one edit that undo takes back.

**Labels** (panel): a label is a name and a set of voxels, and a voxel can have any number of labels. Type a name and press **Create from selection** (if there is a label of that name, the selection is added to it). The labels are listed with the number of voxels; click one to make it the **active label**, then *Select its voxels* (adds them to the selection), *Give it to the selection*, *Take it from the selection*, *Delete label* (the voxels stay) or, with a new name in the box, *Rename active*. With *Give the active label to new voxels* on, voxels added with the Add voxel tool get it. Label paint gives it with the mouse. *Color the voxels by label* shows each labeled voxel in the color of its first label (the color comes from the name); the hovered voxel's labels are in the panel. Removing a voxel takes it out of its labels. Creating, deleting, renaming and giving or taking labels can be undone.

The labels are saved in the file as an optional `labels` array, `[{"name": "arm", "voxels": [3, 4, 5]}, ...]` (a name and voxel numbers, as the joints have), in the order they were made; see `Tools/Voxelize/README.md`. The JSON Mesh Import Demo ignores the key, so a labeled file loads there as before. The shipped `Cube` has three labels to try.

## Loading and saving

The panel's **Files** group lists the objects of `Resources/VoxelObjectEditorDemo` (the sample ships a cube, a sphere and a torus, made from the files of the JSON Mesh Import Demo without the smooth-surface chunks, so they have none to keep) and the `.json` files in the save folder. Type a path and press **Load this path** to open any voxel file, and **Save** writes the object to the path in the box. The default path is in `Application.persistentDataPath/VoxelObjectEditorDemo`, which is where **Saved files** looks; type another path (for example one inside your project's `Assets`) to save somewhere else.

- A file that was not loaded from that path and already exists is not overwritten by the first click on **Save**: the panel asks you to press it again.
- Loading or **New block** with unsaved edits asks you to press the same button again.
- A voxel file needs at least one voxel, so an empty object is not saved.
- The file is written the way `voxelize_stl.py` writes it (see `Tools/Voxelize/README.md`): the grid is moved so that the lowest voxel has index 0 and the origin moves with it, so no voxel changes its place in the world; the voxels are in the order i, j, k; each joint is a pair of voxel numbers. The format version, the voxel size, the connectivity, `surface` and `source` are kept from the file that was loaded (after a merge, from the object that was there first).

### Merging another object into the current one

Turn on **Merge** in the Files group: the objects of the sample, the saved files and *Load this path* (which then says *Merge this path*) now **add** the object to the current one instead of replacing it, with no question about unsaved edits, and the merge is one undo step. The voxels, joints, labels and smooth-surface chunks of the other object are added; a label of the same name is merged into the existing one. The voxel size must be the same (a message says so otherwise); the grids are lined up by their origins, so each voxel keeps its place in the world. Where the other object goes:

- **As saved**: at its place in the world. Cells that already have a voxel keep it and the other object's voxel is skipped (with its joints), which the status line reports; merging an object into itself skips everything.
- **Beside**: touching the current object on its +x side, at the height and depth it has in the world.
- **On top**: touching the current object from above, at the x and z it has in the world.

*Join the new voxels to the voxels they touch* also adds joints between them and the current object's voxels at the seam, for the connectivity; off (the default), the two stay separate parts until you join them. The new voxels are **selected**, so press `G` and drag to put them where you want (or use the Volume mode and the Move mode together), then undo or join as needed. The merged object is unsaved until you press Save; its name and file are the current object's.

### Re-baking the smooth surface after edits

The **Smooth chunks** group bakes the smooth surface of the original mesh into the voxels that are there now (`SmoothChunkBaker`, a C# port of `Tools/Voxelize/smooth_chunks.py`; `MeshFileReader` reads the `.stl` or `.obj`). Type the path of the mesh, the **Scale** it was voxelized with (`--scale`), switch **z-up** on if `--zup-to-yup` was used, and press **Re-bake the chunks**. The file stores the name of the mesh (`source`, shown in the panel) but not where it is, nor the scale or the axes, so they have to be given again; a wrong scale or axis leaves the mesh somewhere else than the object, and the re-bake then says it made no chunks and changes nothing. It is one undo step. **View > Smooth surface** shows the result.

- **A removed voxel gives its mesh to the nearest voxel that is still there.** The mesh in a cell that has no voxel (a removed one, or a cell the surface crosses that never had one) goes to the voxel whose box is nearest to that piece of mesh, wherever it is: not only to one of the 26 cells around it, as in the Python baker. So deleting a whole part leaves its surface glued to the voxels nearest to it, as a skin that reaches out of them. **Reach** limits how far, in cells; 0 is no limit. The status line says how many cells went to a voxel more than one cell away, and how far the farthest went.
- The chunks are baked for every voxel at once, replacing the ones the voxels had (also those from the file). A voxel the mesh does not reach (an interior voxel, or one added in empty space) has none. **Keep the chunks of voxels that the mesh does not reach** leaves their old chunk alone, for voxels that came from another mesh by a merge or were moved: a re-bake from one mesh would take that surface away from them.
- A voxel that was **moved** is baked from the mesh at its new cell, not from the place it came from: the mesh there is another part of the surface or nothing. Re-bake before moving, or keep the old chunks with the switch above.
- The re-bake works from the mesh as it was voxelized: cuts of `--remove-box` (they cut the mesh, not the voxels) are not applied, so the mesh of a removed box comes back as skin on the nearest voxels. **Crease** is the angle (degrees) up to which neighboring triangles are smoothed.
- It runs in the background, on several threads (**Threads**: 0 is all processors but one). The panel shows the stage it is in and a **Cancel** button; the editor stays usable, and edits made meanwhile are not in the chunks (the status line says so; the result is dropped if another object was loaded). When it is done the status line gives the time of the mesh read and of the bake, with the stages that took most. The ray tests, the clipping, the caps and the welding are split over the threads in pieces that are joined in a fixed order, so the chunks are the same whatever the number of threads. The mesh is nudged by a thousandth of a cell, as in the Python baker, so a re-bake of an unedited object is the file's chunks to within that, not bit for bit.

### Using the result in the JSON Mesh Import Demo

Copy the saved file into a `Resources/JsonMeshImportDemo` folder of the project (the imported sample's one, for example) and press Play or **Reset** in that demo. The file is read there like any other voxel file.

## Limits

- **The smooth surface is kept for the voxels that stay, and only for them.** A file made with `--smooth` has a baked piece of the smooth surface (a chunk) for each voxel on the outside. The editor loads them, leaves them alone, and writes the chunk of every voxel that is still there when you save (the panel says on how many voxels the smooth surface is). A voxel you remove loses its chunk (undo brings it back, and so does adding a voxel at the same cell again: it is the same piece of the mesh). A voxel you add has no chunk and is a cube in the JSON Mesh Import Demo, next to smooth blocks. The chunks of the voxels beside a removed one are not recut by the edit itself: each still has the flat face that it got where the removed voxel touched it, which now shows, and a voxel that the removal exposed stays a box. To get a smooth surface that follows the edits, bake it again from the original mesh in the **Smooth chunks** group (see above). The editor draws the chunks with **View > Smooth surface**. The chunk arrays of a file that are inconsistent are left out, and loading says so.
- **A joint can join any two voxels.** A file from the voxelizer has joints between voxels that share a face, an edge or a corner, but the editor makes, keeps, loads and saves joints between any two different voxels (a rod or a rope between two parts of the object); the panel counts those that are not between neighbors. Removing a voxel removes all its joints, long ones too. A joint of a voxel to itself is refused (a file with one is not loaded by the JSON Mesh Import Demo). The JSON Mesh Import Demo anchors a joint at the middle between the two voxel centers, so a long joint is a rigid rod from there: its two voxels are held at the distance they have in the file, and they do not collide with each other.
- Voxels can be added outside the grid of the file, also at negative indices; the saved file has a grid and an origin that contain them.
- **Moving** needs whole cells and free targets: voxels do not rotate, merge or push others. A moved voxel's smooth-surface chunk moves with it (it is the voxel's own piece of the mesh); the chunk of a voxel that was removed from the target cell is put back on undo. The chunks of the neighbors are not recut, as with removal.
- The re-bake is a port written without a C# compiler or Unity: see the notes in the changelog on what was and was not checked.
- Not compiled and not run when it was written (there was no Unity editor); `VoxelObjectModel.cs` does not use the engine, so its logic can be read and tested on its own.

## The code

| File | What it is |
| --- | --- |
| `VoxelObjectModel.cs` | The voxels, joints, selection, labels and hinges, the edits (also moving voxels), undo and redo, the voxels inside a box or a sphere, the search for the shortest and the most protected chain of joints, the ray traversal that finds the voxel under the mouse and the joint nearest a ray. No engine code. |
| `VoxelObjectFile.cs` | Reads and writes the voxel JSON. |
| `SmoothChunkBaker.cs` | Bakes the smooth-surface chunks of a mesh into a set of voxels (a port of `smooth_chunks.py`; removed voxels give their mesh to the nearest voxel that is present). No engine code. |
| `MeshFileReader.cs` | Reads the triangles of an STL (binary or ASCII) or OBJ file, with the scale and the z-up to y-up turn of the voxelizer. No engine code. |
| `VoxelObjectEditorDemo.cs` | The component: camera, tools, the panel, and the drawing with the package's instanced box shader (one draw call for the voxels, the joints and the highlights, from a buffer of poses of its own). Input is read through IMGUI events, so it works with the Input Manager and with the Input System package. |
