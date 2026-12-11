# JSON Mesh Import Demo

Spawns the objects of every voxel file in a folder on the GPU solver. A voxel file is the JSON that `Tools/Voxelize/voxelize_stl.py` writes from an STL mesh (see `Tools/Voxelize/README.md` for the script and the file format). Every voxel becomes a box body and every joint of the file becomes a ball-socket joint with a hard angle lock between two neighboring boxes, at the middle between their centers. The joints fracture like those of the *GPU Fracture Wall Demo*, which this demo is based on: shoot boxes at the objects, or blow them up.

The objects stand on the ground in a row along x, **5 m apart** (center to center), the row centered on x = 0. Each object is placed so that the middle of its bounding box is on its spot in x and z and its lowest voxel rests on the ground.

With **Smooth surface** on (the default) the blocks on the surface of an object are drawn as the pieces of its smooth surface that `voxelize_stl.py --smooth` baked into the file, so an intact object looks like the original mesh instead of a pile of cubes. The blocks stay individual: each piece is bound rigidly to its block, so a block that breaks off takes its piece with it (a curved outside and flat faces where it was cut), and blocks inside the object are plain cubes. See *Smooth surface* in `Tools/Voxelize/README.md`.

With **Spheres instead of boxes** on (the `sphereVoxels` field, applied on Reset) every voxel is a sphere body (`BodyDescriptor.Sphere`) whose diameter is the edge of the box it replaces (the voxel size less the gap), so face neighbors are almost touching. A sphere has the mass *Voxel mass*, the same as a box, so it is denser (the volume is about 52% of the box's). The joints are the same: a ball-socket joint with an angle lock at the middle between the two voxel centers, so an object is as stiff as the lattice of joints makes it, but its voxels touch at single points: it collides and piles up differently from the box object (a sphere rolls where a box slides). A sphere pair has one contact point. The objects are drawn exactly as the box objects are, so only the physics differs: the smooth surface is drawn the same way (each piece moves with its sphere's pose), and every other voxel is drawn as a cube of the box's edge, not as a sphere (the inner ones, and all of them for a file without chunks). The ground and the shots stay boxes. The rays of the explosion, of the selection for a throw and of the grab hit the cube that is drawn around a sphere (`AvbdRaycaster.SpheresAsBoxes`, on with this option), not the sphere: spheres do not fill their cube, and a ray that went through the gaps between them would hit something far behind the surface on the screen (an explosion placed too deep). The ray therefore finds the surface that you see, as it does for boxes.

The demo uses only the package's public API (`AvbdBodyBuffers`, `AvbdConstraintBuffers`, `AvbdSolver.Step()`), and draws every box with one instanced draw call, as the fracture wall demo does, plus one draw call for all the smooth pieces. It contains no collision or fracture code. `VoxelMeshData.cs` reads and checks the JSON.

## Run it

1. Open **Window > Package Manager**, select **McKrill AVBD**, open the **Samples** tab and press **Import** next to *JSON Mesh Import Demo*.
2. Open the imported scene `JsonMeshImport` and press **Play**, or add the *JSON Mesh Import Demo* component to any scene (**GameObject > McKrill AVBD > JSON Mesh Import Demo**).

The project needs a render pipeline that draws a `Universal Render Pipeline/Lit` or `Standard` material, and compute shader support.

## The files

There is no list of files. The demo spawns **every file in the `Resources/JsonMeshImportDemo` folder**, one object each, in the order of the file names (ordinal, so `Cube`, `Sphere`, `Torus`). In the imported sample that is `Assets/Samples/McKrill AVBD/<version>/JSON Mesh Import Demo/Resources/JsonMeshImportDemo`; any `Resources/JsonMeshImportDemo` folder in the project counts, and all of them are read together. The folder ships with three files made with `--smooth`: a sphere, a torus lying flat and a cube. The cube was made from an STL that is hollow (a surface for the outside and another, facing inward, for a cavity), to show that the script fills the inside.

To use your own mesh, run the script and put its output (a `.json` file) in that folder:

```
python3 Tools/Voxelize/voxelize_stl.py engine.stl -o engine.voxels.json --voxel-size 0.25 --zup-to-yup
```

To leave an object out, remove its file from the folder (or move it out of any `Resources` folder). There is nothing to edit in the code.

Every text asset in the folder is read as a voxel file, so keep other text files out of it. A file that cannot be read (not a voxel file, wrong version, inconsistent arrays) is reported in the console and in the panel and is left out; the other files are still spawned. If the folder has no files, the console says so and the scene has only the ground. **Reset** reads the folder again, so a file you changed or added while playing is picked up with `R` (in the editor the asset must be imported first, which happens when the editor window regains focus). Objects are placed 5 m apart along x, centered on x = 0.

An object wider than 5 m in x or z overlaps its neighbor: the demo warns in the console, and the two objects then collide.

## Controls

The same as in the *GPU Fracture Wall Demo*, except for the volley (there is no wall to aim it at).

| Input | Action |
| --- | --- |
| Left click (outside the panels) | Shoot a box in the direction the camera looks; in explosion mode, set off an explosion where the camera ray hits (the ray cast on the GPU answers a few frames later, so the explosion is placed relative to the block that was hit and goes off at that point of the block, where it is when the step applies it); in throw mode, click to select a voxel and every voxel joined to it, click again to throw them; in grab mode, **hold** to grab the blocks around the point the ray hits and move them (the point stays at the center of the screen at the distance where it was grabbed) |
| Right drag | Look around |
| `W` `A` `S` `D`, `Q` `E` | Move, and down and up relative to the view (like `W` `A` `S` `D`, so when you look up, `E` also moves you forward). `Shift` is three times faster |
| Mouse wheel | Camera speed: up is faster (the panel shows it) |
| `Space`, `N` | Pause / play, single step |
| `R` | Read the files again, rebuild the objects with the panel's settings and remove the shots |

## The panel

The click mode buttons (Shot, Explosion, Throw and Grab) and their shot, explosion, throw and grab settings, the joint settings are as in the fracture wall demo (the solver's settings are in the panel at the right). The object and joint settings take effect on **Reset**, because the package cannot change a joint after it was added.

**The panels fold by category.** Every group of controls has a header with `[-]` (open) or `[+]` (folded away); a click on it folds or unfolds the group, and the panel gets shorter. Left panel: the options of the click mode, Blocks, Joints and fracture, Plastic yield (bending), Linear fracture and yield (stretching), Controls. Right panel: Objects, Time step and iterations, Stabilization and penalties, Gravity and forces. At the start the options of the click mode, Blocks, Controls, Objects and Time step and iterations are open and the rest is folded away. The values of a folded group keep working (a fold only hides the controls), the click mode buttons, Play, Pause, Step, Clear shots, Reset and the button back to the default solver settings are always there, and the state of the folds is not saved (it is the same at every start).

| Control | What it does |
| --- | --- |
| Objects (a panel of its own, top right of the screen) | One line for each file of the `Resources/JsonMeshImportDemo` folder: the number of voxels and joints, the size of the object and whether the file has a smooth surface, or why it was not loaded |
| AVBD solver settings (the same panel, below the objects) | All the constants of `AvbdSolverSettings`: time step (steps per second), iterations, gravity (x, y, z), alpha, beta linear, beta angular, gamma, lowest and highest penalty, plus the most steps run in a frame, a toggle for the dual update of the joints inside the primal sweeps (`AvbdSolver.FuseDualUpdate`: the same result with fewer dispatches; switch it to compare frame times) and a button back to the defaults (the lowest penalty defaults to the demo's 2000). They take effect at the next step, **no Reset needed**. The same values are serialized fields of the component |
| Shot, Explosion, Throw, Grab | The click mode. Grab has Radius (blocks around the hit point), the **Direct** toggle (place each block every frame at its own spot relative to the held point, with that point's velocity, so it can be thrown; no force, mass and inertia untouched) and, without Direct, Force (spring stiffness), Damping ratio and Offset gain, as in the fracture wall demo |
| Sphere rolling damping | `AvbdSolverSettings.sphereContactAngularDamping`, 0 to 20 per second, default 5 (0 is off): the spin of a sphere that touches something decays at this rate, so a ball comes to rest instead of rolling for a long time (a rolling ball slows down at about a third of the rate). Only a sphere that is not joined to anything is damped, so with `Spheres instead of boxes` the voxels of an object are not, until their joints break and they roll off alone; boxes are never damped. |
| Air drag on the voxels, Drag k, Shield voxels inside a chunk | A drag force on every voxel, against its velocity and growing with the square of the speed: `F = -k \|v\| v` (k in N s^2/m^2, 0.0005 to 1, default 0.024: half the density of air times a drag coefficient of 1 times the area of a 0.2 m voxel; the panel shows the terminal speed of a voxel in free fall). It is a `ForceFieldDescriptor.Drag` field on the demo's voxels and takes effect at the next step, without a Reset. With **Shield voxels** (on) the drag of a voxel falls with its joints, from all of it at 13 joints (a voxel on a flat face) to none at 18 (inside a chunk), so only the surface of a chunk feels the air, and a voxel that breaks off feels all of it. The joints are counted at the last build of the constraint lists. It is a rough drag, not aerodynamics: no shape, no lift, no wake |
| Smooth surface | Draw the surface blocks as their baked smooth pieces (takes effect on **Reset**). A file made without `--smooth` has no pieces and is drawn as cubes, which the objects list says ("no smooth surface in the file"). Only the drawing changes: the bodies, joints and collisions are the boxes either way |
| Voxel mass | 0.01 to 10 kg (log scale), default 0.25 kg like a block of the fracture wall. The mass of every voxel; the density of an object follows from it and the size of its voxels |
| Rigid joints, Joint stiffness, Fracture threshold | As in the fracture wall demo (defaults: stiffness 5e3, threshold 40). **They are the wall's numbers, not tuned for voxels**: the multiplier a joint sees depends on the voxel size and mass, so if nothing breaks lower the threshold or shoot harder, and if an object falls apart by itself raise it |
| Plastic yield, Yield threshold, Bend break, Bend limit | As in the fracture wall demo |
| Linear fracture, Linear yield, Stretch break (and their thresholds) | As in the fracture wall demo. They need **Rigid joints**: only a rigid linear row has a multiplier to test, so they are greyed out and ignored while the joints are springs |

## Voxels and joints

- A voxel is a box of the file's `voxelSize` less a gap of 1 cm (at most 5% of the voxel size): neighbors start a little apart, so that voxels that touch only along an edge or at a corner (they are not joined at the default connectivity) do not start inside each other. Joint anchors are the middle between the two voxel centers, as in the file format.
- A joint holds two voxels together: while it holds they do not collide with each other. Voxels that are not joined collide like any other pair. At the default connectivity of 6 only face neighbors are joined, so an object is as stiff as a lattice of ball-socket joints with an angle lock can make it; `--connectivity 18` or `26` in the script gives it more joints per voxel. A file can also join two voxels that are **not neighbors** (the *Voxel Object Editor Demo* makes such joints): the demo spawns them like any other, a ball-socket joint with an angle lock at the middle between the two voxel centers, so the two are held at their distance like the ends of a rigid rod, they do not collide with each other, and the joint breaks or yields with the same thresholds. The list of objects counts them. A voxel with more joints counts as more buried for the air drag shielding (*Shield buried voxels*), which counts the joints of a voxel. A joint from a voxel to itself is an error in the file.
- The scene is y-up. A mesh from a z-up tool needs `--zup-to-yup` in the script, or it lies on its side.

## Limits

- Every voxel is a body: the files that ship have 500 to 900 voxels each, and a finer grid grows with the cube of the resolution. The package's limits on bodies, joints and contact manifolds apply (the demo sizes its buffers from the files).
- The shot size slider goes up to 2 m and shots are cubes.
- Drawing is instanced, as in the fracture wall demo. In URP the voxels and the smooth surface cast and receive the shadows of the scene's main light (the *Shadows (URP)* toggle, and the `shadows` field); the built-in pipeline draws none. With shadows on, the final dual update and the velocity update of every step run on the GPU's async compute queue (`AvbdSolver.OverlapTailWithRendering`) while the shadow pass draws, where the GPU supports it; with shadows off they run inline. The *Physics on the async compute queue* toggle (`asyncPhysics`) goes further: the whole step runs on the async compute queue (`AvbdSolver.OverlapStepWithRendering`) while the graphics queue draws a copy of the poses from before that step (`AvbdBodyBuffers.RenderState`), so the picture is one frame behind the physics. Where the GPU has no async compute queue, or for a step that has to wait for the GPU (the one after a rebuild of the joints), the step runs as usual. With this option on, the demo switches the camera's own rendering off and renders it by hand (`Camera.Render()`) from `AvbdSolver.RenderStateReady`, which `Step` calls right after the copy of the poses and the uploads and before it records the step's dispatches: the GPU starts on the shadow pass and the drawing while the CPU records the step, which runs on the compute queue beside them. A frame without a step is rendered at the end of `Update`.
- Each object has its own hue, and a block is darker the deeper it is inside the object (it replaces the alternating brightness of neighboring blocks): the depth of a block is the number of blocks between it and the nearest empty cell, counted with the 26 neighbors, so a block with an empty cell next to it, also across an edge or a corner, is on the surface and has the brightest shade. The shade falls in a line to the darkest at the deepest block of that object (`SurfaceBrightness` and `CoreBrightness` in `JsonMeshImportDemo.cs`). It is computed when the scene is built; the color stays when a block breaks off. A thin object, a wing or the shell of a torus, is nearly all surface, so it stays light.
- The smooth pieces are drawn at the size of the cell, the boxes are 1 cm smaller (at most 5%): neighbors of a broken-off block can overlap it visually by half a centimeter. The cube of a block that is drawn as a piece is still in the cube draw call with size 0 (it draws nothing; Throw's selection works on it and turns its piece green). A block's color is the same with and without the smooth surface, so the depth shade of the voxels also shows on the smooth skin. The pieces cost triangles (about 40 to 50 per surface block in the shipped files; it follows the STL's resolution) and one more draw call; the file is larger (see `Tools/Voxelize/README.md`).
- Written without a Unity editor: not compiled, not run, not measured.

## Throw

In throw mode the first left click casts a ray from the center of the camera on the GPU and selects the voxel it hits and every voxel joined to it by joints that have not fractured: a whole object while it is intact, one piece of it after it has broken. The selection is drawn in green. The next click throws it: the voxels are put in front of the camera, keeping their arrangement and rotation, and get the velocity of the *Speed* slider (5 to 200 m/s) along the line of sight. It works as in the fracture wall demo (see its README); the objects here are not joined to the ground, so any object can be thrown. Grab (below the other modes) is the fracture wall demo's, with its Direct style.
