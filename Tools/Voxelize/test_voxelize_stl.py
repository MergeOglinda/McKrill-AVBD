#!/usr/bin/env python3
"""Tests of voxelize_stl.py: python3 -m unittest Tools/Voxelize/test_voxelize_stl.py   (or run this file). Needs numpy."""
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import voxelize_stl as vox  # noqa: E402
import smooth_chunks as chunks_module  # noqa: E402
import mesh_edit  # noqa: E402
import make_sample_meshes as samples  # noqa: E402


# ---- meshes ----------------------------------------------------------------------------------------------------------

def box_mesh(lo, hi, inward=False):
    """The 12 triangles of an axis-aligned box, facing outward (or inward, for the wall of a cavity)."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    corners = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    # the corners are numbered x + 2 y + 4 z; each face is two triangles, counter-clockwise seen from outside
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    triangles = []
    for a, b, c, d in faces:
        triangles += [(corners[a], corners[b], corners[c]), (corners[a], corners[c], corners[d])]
    triangles = np.array(triangles)
    return triangles[:, ::-1] if inward else triangles


def slotted_box(width, depth_y, height, slot, depth):
    """A closed box from the origin with a slot between x = slot[0] and slot[1], cut from the top down by `depth` and running through along y."""
    left, right = slot
    outline = [(0, 0), (width, 0), (width, height), (right, height), (right, height - depth), (left, height - depth), (left, height), (0, height)]
    ends = [(0, 5, 6), (0, 6, 7), (0, 1, 4), (0, 4, 5), (1, 2, 3), (1, 3, 4)]   # counterclockwise in (x, z), so facing -y
    def point(i, y):
        return (outline[i][0], y, outline[i][1])
    triangles = []
    for a, b, c in ends:
        triangles += [(point(a, 0), point(b, 0), point(c, 0)), (point(a, depth_y), point(c, depth_y), point(b, depth_y))]
    for i in range(len(outline)):
        j = (i + 1) % len(outline)
        triangles += [(point(i, 0), point(i, depth_y), point(j, depth_y)), (point(i, 0), point(j, depth_y), point(j, 0))]
    return np.array(triangles, float)


def subdivided(mesh, times):
    """Every triangle split into four at the middles of its sides, `times` times over."""
    for _ in range(times):
        a, b, c = mesh[:, 0], mesh[:, 1], mesh[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        mesh = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    return mesh


def icosphere(radius, subdivisions):
    t = (1 + 5 ** 0.5) / 2
    vertices = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    vertices = [np.array(v, float) / np.linalg.norm(v) for v in vertices]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    triangles = [(vertices[a], vertices[b], vertices[c]) for a, b, c in faces]
    for _ in range(subdivisions):
        refined = []
        for a, b, c in triangles:
            ab, bc, ca = (a + b), (b + c), (c + a)
            ab, bc, ca = ab / np.linalg.norm(ab), bc / np.linalg.norm(bc), ca / np.linalg.norm(ca)
            refined += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        triangles = refined
    return np.array(triangles) * radius


def write_binary(path, triangles):
    with open(path, "wb") as f:
        f.write(b"solid test".ljust(80, b" "))  # a binary STL may well start with 'solid'
        f.write(struct.pack("<I", len(triangles)))
        for t in triangles:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            f.write(struct.pack("<12fH", *n, *t.reshape(-1), 0))


def write_ascii(path, triangles):
    with open(path, "w") as f:
        f.write("solid test\n")
        for t in triangles:
            f.write("facet normal 0 0 0\n outer loop\n")
            for v in t:
                f.write("  vertex %.9g %.9g %.9g\n" % tuple(v))
            f.write(" endloop\nendfacet\n")
        f.write("endsolid test\n")


def write_obj(path, triangles):
    with open(path, "w") as f:
        f.write("# test\n")
        for t in triangles:
            for v in t:
                f.write("v %.17g %.17g %.17g\n" % tuple(v))
        for n in range(len(triangles)):
            f.write("f %d %d %d\n" % (3 * n + 1, 3 * n + 2, 3 * n + 3))


class VoxelizerTests(unittest.TestCase):
    def test_reads_binary_and_ascii_alike(self):
        mesh = icosphere(1.0, 1).astype(np.float32).astype(np.float64)
        with tempfile.TemporaryDirectory() as d:
            write_binary(os.path.join(d, "b.stl"), mesh)
            write_ascii(os.path.join(d, "a.stl"), mesh)
            np.testing.assert_allclose(vox.read_stl(os.path.join(d, "b.stl")), mesh, atol=1e-6)
            np.testing.assert_allclose(vox.read_stl(os.path.join(d, "a.stl")), mesh, atol=1e-6)

    def test_rejects_a_file_that_is_not_an_stl(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.stl")
            with open(path, "w") as f:
                f.write("hello")
            with self.assertRaises(ValueError):
                vox.read_stl(path)

    def test_a_cube_fills_the_grid_and_every_neighbor_pair_is_joined_once(self):
        solid, origin, size = vox.voxelize(box_mesh((0, 0, 0), (1, 1, 1)), voxel_size=0.25)
        self.assertEqual(solid.shape, (4, 4, 4))
        self.assertTrue(solid.all())
        np.testing.assert_allclose(origin, 0.0)
        voxels, joints = vox.build_joints(solid, 6)
        self.assertEqual(len(voxels), 64)
        self.assertEqual(len(joints), 3 * 4 * 4 * 3)  # 3 directions, 4 x 4 lines of 3 pairs
        self.assertEqual(len({tuple(sorted(j)) for j in joints.tolist()}), len(joints), "a pair appears once")
        d = np.abs(voxels[joints[:, 0]] - voxels[joints[:, 1]])
        self.assertTrue(np.all(d.sum(axis=1) == 1), "6-neighborhood: the two voxels share a face")

    def test_connectivity_18_and_26_add_the_edge_and_corner_neighbors(self):
        solid = np.ones((2, 2, 2), bool)
        self.assertEqual(len(vox.build_joints(solid, 6)[1]), 12)
        self.assertEqual(len(vox.build_joints(solid, 18)[1]), 12 + 12)  # + the 12 face diagonals (2 on each of the 6 faces)
        self.assertEqual(len(vox.build_joints(solid, 26)[1]), 12 + 12 + 4)  # + the 4 space diagonals

    def test_voxels_are_numbered_in_the_order_i_j_k(self):
        solid = np.zeros((3, 2, 2), bool)
        solid[0, 0, 1] = solid[0, 1, 0] = solid[2, 0, 0] = True
        voxels, _ = vox.build_joints(solid, 6)
        self.assertEqual(voxels.tolist(), [[0, 0, 1], [0, 1, 0], [2, 0, 0]])

    def test_a_hollow_cube_with_a_cavity_is_filled(self):
        # an outer box and a reversed box inside it (a closed cavity): the voxelized solid has no hole
        mesh = np.concatenate([box_mesh((0, 0, 0), (3, 3, 3)), box_mesh((1, 1, 1), (2, 2, 2), inward=True)])
        for surface in ("center", "touch"):
            solid, _, _ = vox.voxelize(mesh, voxel_size=0.5, surface=surface)
            self.assertEqual(solid.shape, (6, 6, 6))
            self.assertTrue(solid.all(), surface)

    def test_a_surface_only_sphere_is_solid_and_has_about_the_volume_of_the_sphere(self):
        mesh = icosphere(1.0, 3)
        volume = vox.mesh_volume(mesh)
        center, _, size = vox.voxelize(mesh, voxel_size=0.05, surface="center")
        touch, _, _ = vox.voxelize(mesh, voxel_size=0.05, surface="touch")
        center_volume = center.sum() * size ** 3
        self.assertAlmostEqual(center_volume / volume, 1.0, delta=0.03)
        self.assertGreater(touch.sum() * size ** 3, volume, "touch is conservative")
        self.assertGreater(touch.sum(), center.sum())
        # solid: the middle is filled, and the line through the middle has no gap
        c = np.array(center.shape) // 2
        self.assertTrue(center[c[0], c[1], :].all() or center[c[0], c[1], 1:-1].all())
        # every voxel of center is also in touch
        self.assertTrue(np.all(touch[center]))

    def test_a_tilted_closed_mesh_does_not_depend_on_the_winding(self):
        mesh = icosphere(1.0, 2)
        a, _, _ = vox.voxelize(mesh, voxel_size=0.1)
        b, _, _ = vox.voxelize(mesh[:, ::-1], voxel_size=0.1)
        np.testing.assert_array_equal(a, b)

    # ---- a mesh of several pieces that overlap -------------------------------------------------------------------

    @staticmethod
    def union_of_boxes(boxes, origin, size, shape):
        """The cells whose centers are inside at least one of the boxes (lo, hi)."""
        centers = origin + (np.indices(shape).reshape(3, -1).T + 0.5) * size
        inside = np.zeros(len(centers), dtype=bool)
        for lo, hi in boxes:
            inside |= np.all((centers > lo) & (centers < hi), axis=1)
        return inside.reshape(shape)

    def test_the_shells_are_the_pieces_that_share_no_vertex(self):
        a = box_mesh((0, 0, 0), (3, 3, 3))
        b = box_mesh((1.5, 1.5, 1.5), (4.5, 4.5, 4.5))
        labels, count = vox.shell_labels(np.concatenate([a, b]))
        self.assertEqual(count, 2)
        self.assertEqual(labels.tolist(), [0] * len(a) + [1] * len(b))
        self.assertEqual(vox.shell_labels(icosphere(1.0, 2))[1], 1)
        # triangles that are listed in another order are still one shell, and a chain of triangles is one
        sphere = icosphere(1.0, 2)
        shuffled = sphere[np.random.default_rng(1).permutation(len(sphere))]
        self.assertEqual(vox.shell_labels(shuffled)[1], 1)

    def test_overlapping_pieces_make_up_their_union(self):
        # a box that is partly inside another: counted over the whole mesh, the crossings in the overlap cancel, and the cells there (next to the outside, where
        # the center test runs) would be taken out of the solid
        # (the numbers are not on the 0.1 grid, so that no center is on a face)
        boxes = [((0.173, 0.493, 1.604), (1.591, 1.213, 2.812)), ((0.962, 0.321, 1.473), (1.724, 1.468, 2.791))]
        mesh = np.concatenate([box_mesh(lo, hi) for lo, hi in boxes])
        solid, origin, size = vox.voxelize(mesh, voxel_size=0.1)
        expected = self.union_of_boxes(boxes, origin, size, solid.shape)
        np.testing.assert_array_equal(solid, expected)

        # the same test on the whole mesh at once (what the center test was before) misses cells
        tris_u = (mesh - origin) / size + vox.ALIGNMENT_SHIFT
        dims = solid.shape
        i, j, k = (a.reshape(-1) for a in np.indices(dims))
        whole = vox.RayParity(tris_u, dims[0], dims[1]).inside(i, j, k).reshape(dims)
        self.assertTrue(np.any(expected & ~whole), "the case is one that a single parity count gets wrong")

    def test_overlapping_pieces_give_the_union_in_random_cases_and_do_not_depend_on_the_winding(self):
        rng = np.random.default_rng(3)
        for trial in range(6):
            boxes = []
            for _ in range(3):
                lo = rng.uniform(0, 2, 3)
                boxes.append((tuple(lo), tuple(lo + rng.uniform(0.6, 2, 3))))
            parts = [box_mesh(lo, hi, inward=(n == 1)) for n, (lo, hi) in enumerate(boxes)]  # the middle one is turned inside out
            solid, origin, size = vox.voxelize(np.concatenate(parts), voxel_size=0.1)
            np.testing.assert_array_equal(solid, self.union_of_boxes(boxes, origin, size, solid.shape), "trial %d" % trial)

    def test_a_piece_on_its_own_and_a_sphere_with_a_cube_inside_are_as_before(self):
        sphere = icosphere(1.0, 2)
        before = vox.voxelize(sphere, voxel_size=0.1)[0]
        np.testing.assert_array_equal(before, vox.voxelize(sphere[::-1], voxel_size=0.1)[0])
        # a cube that lies wholly inside a sphere: the union is the sphere, so the voxels are those of the sphere alone
        both = np.concatenate([sphere, box_mesh((-0.3, -0.3, -0.3), (0.3, 0.3, 0.3))])
        np.testing.assert_array_equal(vox.voxelize(both, voxel_size=0.1)[0], before)

    def test_resolution_sets_the_number_of_voxels_along_the_longest_side(self):
        mesh = box_mesh((0, 0, 0), (4, 2, 1))
        solid, _, size = vox.voxelize(mesh, resolution=16)
        self.assertEqual(solid.shape, (16, 8, 4))
        self.assertAlmostEqual(size, 0.25)

    def test_voxel_size_and_resolution_are_exclusive_and_one_is_needed(self):
        mesh = box_mesh((0, 0, 0), (1, 1, 1))
        with self.assertRaises(ValueError):
            vox.voxelize(mesh)
        with self.assertRaises(ValueError):
            vox.voxelize(mesh, voxel_size=0.1, resolution=10)
        with self.assertRaises(ValueError):
            vox.voxelize(mesh, voxel_size=-1.0)

    def test_refuses_a_grid_over_the_limit(self):
        with self.assertRaises(ValueError):
            vox.voxelize(box_mesh((0, 0, 0), (1, 1, 1)), voxel_size=0.01, max_cells=1000)

    def test_an_open_mesh_is_reported(self):
        closed = box_mesh((0, 0, 0), (1, 1, 1))
        self.assertEqual(vox.open_edge_count(closed), 0)
        self.assertGreater(vox.open_edge_count(closed[:-2]), 0)  # a face missing

    def test_a_hole_and_edges_shared_by_three_triangles_are_told_apart(self):
        closed = box_mesh((0, 0, 0), (1, 1, 1))
        boundary, non_manifold = vox.edge_defects(closed)
        self.assertEqual((len(boundary), len(non_manifold)), (0, 0))
        self.assertEqual(vox.closedness_messages(closed), [])
        boundary, non_manifold = vox.edge_defects(closed[:-2])            # a face missing: the border of a hole
        self.assertEqual((len(boundary), len(non_manifold)), (4, 0))
        self.assertEqual([kind for kind, _ in vox.closedness_messages(closed[:-2])], ["warning"])
        # two boxes that touch along one edge (x = 1, y = 1): that edge has four triangles, and it is no hole
        touching = np.concatenate([box_mesh((0, 0, 0), (1, 1, 1)), box_mesh((1, 1, 0), (2, 2, 1))])
        boundary, non_manifold = vox.edge_defects(touching)
        self.assertEqual(len(boundary), 0)
        self.assertEqual(len(non_manifold), 1)
        messages = vox.closedness_messages(touching)
        self.assertEqual([kind for kind, _ in messages], ["note"])
        self.assertIn("1 edges are shared by more than two triangles", messages[0][1])
        # and the fill is not hollow for it: the two boxes of 4 x 4 x 4 voxels each
        solid, _, _ = vox.voxelize(touching, voxel_size=0.25)
        self.assertEqual(int(solid.sum()), 2 * 64)

    def test_the_command_line_notes_edges_shared_by_three_triangles_and_warns_about_holes_only(self):
        with tempfile.TemporaryDirectory() as d:
            stl = os.path.join(d, "touching.stl")
            write_binary(stl, np.concatenate([box_mesh((0, 0, 0), (1, 1, 1)), box_mesh((1, 1, 0), (2, 2, 1))]))
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(vox.main([stl, "-o", os.path.join(d, "o.json"), "--voxel-size", "0.25"]), 0)
            self.assertIn("note: 1 edges are shared by more than two triangles", err.getvalue())
            self.assertNotIn("warning", err.getvalue())
            self.assertNotIn("not closed", err.getvalue())

    def test_the_fill_is_not_a_bounding_box(self):
        # a bar and a post that do not touch (two closed meshes): the empty corner beside the post stays empty, in both modes
        mesh = np.concatenate([box_mesh((0, 0, 0), (3, 1, 1)), box_mesh((0, 1.5, 0), (1, 3, 1))])
        solid, _, _ = vox.voxelize(mesh, voxel_size=0.5, surface="center")
        self.assertFalse(solid[2, 5, 0])
        self.assertFalse(solid[4, 4, 0])
        self.assertFalse(solid[0, 2, 0], "the gap between the bar and the post")
        self.assertTrue(solid[0, 0, 0] and solid[0, 5, 1] and solid[5, 0, 0])
        # not aligned with the grid, so that no face grazes a neighboring voxel: touch leaves the corner empty too
        solid, _, _ = vox.voxelize(mesh, voxel_size=0.4, surface="touch")
        self.assertFalse(solid[5, 6, 0])
        self.assertTrue(solid[0, 0, 0] and solid[0, 6, 1])

    def test_z_up_to_y_up_turns_the_mesh(self):
        mesh = box_mesh((0, 0, 0), (4, 2, 1))          # x 4, y 2, z 1 (z is the height in a z-up tool)
        turned = vox.transform(mesh, 1.0, True)
        extent = np.ptp(turned.reshape(-1, 3), axis=0)
        np.testing.assert_allclose(extent, [4, 1, 2])  # the height is now y
        self.assertAlmostEqual(vox.mesh_volume(turned), 8.0)
        v0 = np.einsum("ij,ij->i", turned[:, 0], np.cross(turned[:, 1], turned[:, 2])).sum()
        v1 = np.einsum("ij,ij->i", mesh[:, 0], np.cross(mesh[:, 1], mesh[:, 2])).sum()
        self.assertAlmostEqual(v0, v1, msg="a rotation keeps the orientation")

    def test_scale_changes_the_units(self):
        solid, origin, size = vox.voxelize(vox.transform(box_mesh((0, 0, 0), (1000, 1000, 1000)), 0.001, False), voxel_size=0.25)
        self.assertEqual(solid.shape, (4, 4, 4))

    def test_the_command_line_writes_a_file_that_agrees_with_itself(self):
        mesh = icosphere(1.0, 2).astype(np.float32).astype(np.float64)
        with tempfile.TemporaryDirectory() as d:
            stl = os.path.join(d, "ball.stl")
            out = os.path.join(d, "ball.json")
            write_binary(stl, mesh)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(vox.main([stl, "-o", out, "--voxel-size", "0.2", "--connectivity", "6"]), 0)
            with open(out) as f:
                data = json.load(f)
            self.assertEqual(data["format"], vox.FORMAT_NAME)
            self.assertEqual(data["version"], vox.FORMAT_VERSION)
            n, m = data["voxelCount"], data["jointCount"]
            self.assertEqual(len(data["voxels"]), 3 * n)
            self.assertEqual(len(data["joints"]), 2 * m)
            voxels = np.array(data["voxels"]).reshape(-1, 3)
            joints = np.array(data["joints"]).reshape(-1, 2)
            self.assertTrue(np.all((joints >= 0) & (joints < n)))
            self.assertTrue(np.all(np.abs(voxels[joints[:, 0]] - voxels[joints[:, 1]]).sum(axis=1) == 1))
            dims = np.array(data["gridDimensions"])
            self.assertTrue(np.all(voxels >= 0) and np.all(voxels < dims))
            self.assertAlmostEqual(data["voxelSize"], 0.2)
            np.testing.assert_allclose(data["origin"], mesh.reshape(-1, 3).min(axis=0), atol=1e-6)

    def test_the_command_line_warns_about_an_open_mesh_and_fails_cleanly_on_bad_input(self):
        with tempfile.TemporaryDirectory() as d:
            stl = os.path.join(d, "open.stl")
            write_ascii(stl, box_mesh((0, 0, 0), (1, 1, 1))[:-2])
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(vox.main([stl, "-o", os.path.join(d, "o.json"), "--resolution", "8"]), 0)
            self.assertIn("not closed", err.getvalue())
            missing = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(missing):
                self.assertEqual(vox.main([os.path.join(d, "nothing.stl"), "--resolution", "8"]), 1)
            self.assertIn("error", missing.getvalue())

    # ---- OBJ input ----

    def test_reads_an_obj_with_the_face_forms_comments_quads_and_negative_indices(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.obj")
            with open(path, "w") as f:
                f.write("# a comment\nmtllib m.mtl\no thing\nv 0 0 0\nv 1 0 0 1.0\nv 1 1 0\nv 0 1 0 # trailing comment\nvt 0 0\nvn 0 0 1\ng part\ns off\n"
                        "f 1/1/1 2/1/1 3/1/1 4/1/1\n"   # a quad: two triangles
                        "f -4//1 -3//1 \\\n -2//1\n"    # negative indices, v//vn, a line that goes on
                        "l 1 2\np 3\nusemtl x\n")
            tris = vox.read_obj(path)
            self.assertEqual(tris.shape, (3, 3, 3))
            np.testing.assert_array_equal(tris[0], [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
            np.testing.assert_array_equal(tris[1], [[0, 0, 0], [1, 1, 0], [0, 1, 0]])
            np.testing.assert_array_equal(tris[2], [[0, 0, 0], [1, 0, 0], [1, 1, 0]])

    def test_an_obj_is_read_when_the_name_ends_with_obj_in_any_case_and_an_stl_otherwise(self):
        mesh = box_mesh((0, 0, 0), (1, 2, 3))
        with tempfile.TemporaryDirectory() as d:
            for name in ("a.obj", "b.OBJ"):
                write_obj(os.path.join(d, name), mesh)
                np.testing.assert_allclose(vox.read_mesh(os.path.join(d, name)), mesh, atol=1e-9)
            write_binary(os.path.join(d, "c.stl"), mesh)
            np.testing.assert_allclose(vox.read_mesh(os.path.join(d, "c.stl")), mesh, atol=1e-6)

    def test_an_obj_and_an_stl_of_the_same_mesh_give_the_same_voxels(self):
        mesh = icosphere(1.0, 2).astype(np.float32).astype(np.float64)
        with tempfile.TemporaryDirectory() as d:
            write_obj(os.path.join(d, "ball.obj"), mesh)
            write_binary(os.path.join(d, "ball.stl"), mesh)
            from_obj = vox.voxelize(vox.read_mesh(os.path.join(d, "ball.obj")), voxel_size=0.2)
            from_stl = vox.voxelize(vox.read_mesh(os.path.join(d, "ball.stl")), voxel_size=0.2)
            np.testing.assert_array_equal(from_obj[0], from_stl[0])
            np.testing.assert_allclose(from_obj[1], from_stl[1], atol=1e-6)

    def test_a_bad_obj_is_refused_with_the_line_number(self):
        with tempfile.TemporaryDirectory() as d:
            for text, expected in (("v 0 0 0\nv 1 0 0\nf 1 2 3\n", "line 3"),          # vertex 3 does not exist
                                   ("v 0 0 0\nv 1 0\n", "line 2"),                      # a vertex with two numbers
                                   ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 x\n", "line 4"),  # not an index
                                   ("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n", "line 4"),    # two corners
                                   ("v 0 0 0\nv 1 0 0\nv 0 1 0\n", "no faces")):
                path = os.path.join(d, "bad.obj")
                with open(path, "w") as f:
                    f.write(text)
                with self.assertRaises(ValueError) as caught:
                    vox.read_obj(path)
                self.assertIn(expected, str(caught.exception))

    def test_the_command_line_voxelizes_an_obj(self):
        mesh = box_mesh((0, 0, 0), (1, 1, 1))
        with tempfile.TemporaryDirectory() as d:
            obj = os.path.join(d, "box.obj")
            write_obj(obj, mesh)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(vox.main([obj, "--voxel-size", "0.25"]), 0)
            with open(os.path.join(d, "box.voxels.json")) as f:
                data = json.load(f)
            self.assertEqual(data["voxelCount"], 64)
            self.assertEqual(data["gridDimensions"], [4, 4, 4])
            self.assertEqual(data["source"], "box.obj")


# ---- the smooth surface: chunks --------------------------------------------------------------------------------------

class MinFillTests(unittest.TestCase):
    """--min-fill: a voxel is solid when at least a share of its volume is inside the mesh."""

    SIDES = (2.5, 2.25, 2.75)  # with voxels of size 1 the last voxel along x, y and z is full to 0.5, 0.25 and 0.75

    def box_shares(self):
        x, y, z = (np.minimum(side - np.arange(3), 1.0) for side in self.SIDES)
        return x[:, None, None] * y[None, :, None] * z[None, None, :]

    def shares(self, mesh, voxel_size):
        """fill_fractions of all cells of the grid of a mesh, as voxelize() calls it."""
        origin, size, dims = vox.grid_for(mesh, voxel_size=voxel_size)
        i, j, k = np.indices(tuple(dims)).reshape(3, -1)
        return vox.fill_fractions((mesh - origin) / size + vox.ALIGNMENT_SHIFT, dims, i, j, k).reshape(tuple(dims)), size

    def test_the_share_of_each_voxel_of_a_box(self):
        share, _ = self.shares(box_mesh((0, 0, 0), self.SIDES), 1.0)
        np.testing.assert_allclose(share, self.box_shares(), atol=vox.FILL_TOLERANCE)

    def test_a_voxel_of_a_box_is_solid_when_its_share_reaches_the_threshold(self):
        mesh = box_mesh((0, 0, 0), self.SIDES)
        for threshold in (0.05, 0.25, 0.375, 0.5, 0.75, 1.0):  # several are exactly the share of some voxel: that voxel is solid
            solid, _, _ = vox.voxelize(mesh, voxel_size=1.0, min_fill=threshold)
            np.testing.assert_array_equal(solid, self.box_shares() >= threshold, str(threshold))

    def test_a_voxel_with_nothing_inside_is_never_solid(self):
        # two boxes whose faces are on the grid: the voxels that only graze them have nothing inside, however low the threshold is
        mesh = np.concatenate([box_mesh((0, 0, 0), (1, 1, 1)), box_mesh((2, 0, 0), (3, 1, 1))])
        solid, _, _ = vox.voxelize(mesh, voxel_size=0.5, min_fill=1e-6)
        self.assertEqual(solid[:, 0, 0].tolist(), [True, True, False, False, True, True])

    def test_overlapping_pieces_count_once_and_a_cavity_counts_as_inside(self):
        overlap = np.concatenate([box_mesh((0, 0, 0), (3, 3, 3)), box_mesh((1.5, 1.5, 1.5), (4.5, 4.5, 4.5))])
        share, _ = self.shares(overlap, 1.0)
        self.assertLessEqual(share.max(), 1.0)
        self.assertAlmostEqual(share.sum(), 27 + 27 - 1.5 ** 3, delta=0.05)
        cavity = np.concatenate([box_mesh((0, 0, 0), (3, 3, 3)), box_mesh((1, 1, 1), (2, 2, 2), inward=True)])
        solid, _, _ = vox.voxelize(cavity, voxel_size=0.5, min_fill=1.0)
        self.assertTrue(solid.all())

    def test_a_higher_threshold_gives_a_subset_and_the_shares_add_up_to_the_volume(self):
        mesh = icosphere(1.0, 3)
        volume = vox.mesh_volume(mesh)
        share, size = self.shares(mesh, 0.1)
        self.assertAlmostEqual(share.sum() * size ** 3 / volume, 1.0, delta=2e-3)
        low, half, high = (vox.voxelize(mesh, voxel_size=0.1, min_fill=f)[0] for f in (0.1, 0.5, 0.9))
        self.assertTrue(np.all(low[half]) and np.all(half[high]))
        self.assertLess(high.sum(), half.sum())
        self.assertLess(half.sum(), low.sum())
        self.assertAlmostEqual(half.sum() * size ** 3 / volume, 1.0, delta=0.03)

    def test_the_slabs_of_the_grid_do_not_change_the_result(self):
        mesh = icosphere(1.0, 2)
        whole, _ = self.shares(mesh, 0.2)
        saved = vox.FILL_COLUMNS
        vox.FILL_COLUMNS = 1  # one column of voxels along x per slab
        try:
            slabs, _ = self.shares(mesh, 0.2)
        finally:
            vox.FILL_COLUMNS = saved
        np.testing.assert_allclose(slabs, whole, atol=1e-9)

    def test_the_chunks_with_a_threshold_are_closed_and_make_up_the_mesh(self):
        mesh = icosphere(1.0, 2)
        solid, origin, size = vox.voxelize(mesh, voxel_size=0.25, min_fill=0.5)
        voxels, _ = vox.build_joints(solid, 6)
        chunks = chunks_module.bake(mesh, origin, size, solid, voxels, 50.0)
        self.assertEqual(chunks.stats["pieces_lost"], 0)
        total = (len(voxels) - chunks.count) * size ** 3
        for i in range(chunks.count):
            volume, area_vector = volume_and_area_vector(chunks, i)
            self.assertLess(np.linalg.norm(area_vector), 1e-3 * size ** 2)
            total += volume
        self.assertAlmostEqual(total / vox.mesh_volume(mesh), 1.0, delta=2e-3)

    def test_it_is_refused_out_of_range_and_together_with_surface(self):
        mesh = box_mesh((0, 0, 0), (1, 1, 1))
        for bad in (0.0, -0.5, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                vox.voxelize(mesh, voxel_size=0.5, min_fill=bad)
        with self.assertRaises(ValueError):
            vox.voxelize(mesh, voxel_size=0.5, surface="touch", min_fill=0.5)
        with tempfile.TemporaryDirectory() as d:
            stl = os.path.join(d, "b.stl")
            write_binary(stl, mesh)
            for surface in ("center", "touch"):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    vox.main([stl, "--voxel-size", "0.5", "--surface", surface, "--min-fill", "0.5"])
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(vox.main([stl, "--voxel-size", "0.5", "--min-fill", "2"]), 1)

    def test_the_command_line_writes_the_threshold_into_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            stl, out = os.path.join(d, "b.stl"), os.path.join(d, "o.json")
            write_binary(stl, box_mesh((0, 0, 0), self.SIDES))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(vox.main([stl, "-o", out, "--voxel-size", "1", "--min-fill", "0.5"]), 0)
            with open(out) as f:
                data = json.load(f)
            self.assertEqual((data["surface"], data["minFill"]), ("fill", 0.5))
            self.assertEqual(data["voxelCount"], int((self.box_shares() >= 0.5).sum()))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(vox.main([stl, "-o", out, "--voxel-size", "1"]), 0)
            with open(out) as f:
                data = json.load(f)
            self.assertEqual(data["surface"], "center")
            self.assertNotIn("minFill", data)


SAMPLE_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Packages", "com.mckrill.avbd", "Samples~", "JsonMeshImportDemo", "Resources", "JsonMeshImportDemo")


def bake(mesh, voxel_size, surface="center", crease=50.0):
    solid, origin, size = vox.voxelize(mesh, voxel_size=voxel_size, surface=surface)
    voxels, _ = vox.build_joints(solid, 6)
    return chunks_module.bake(mesh, origin, size, solid, voxels, crease), voxels, size


def chunk_arrays(chunks, i):
    p = chunks.positions[chunks.vertex_start[i]:chunks.vertex_start[i + 1]]
    n = chunks.normals[chunks.vertex_start[i]:chunks.vertex_start[i + 1]]
    t = chunks.triangles[chunks.triangle_start[i]:chunks.triangle_start[i + 1]]
    return p, n, t


def volume_and_area_vector(chunks, i):
    """The volume of the closed surface of chunk i (a sum of tetrahedra to the origin, the center of the voxel) and its area vector, which is zero for a closed surface."""
    p, _, t = chunk_arrays(chunks, i)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0), np.cross(b - a, c - a).sum(axis=0) / 2.0


class SmoothChunkTests(unittest.TestCase):
    def assert_closed_and_adds_up(self, mesh, voxel_size, surface="center", relative=2e-3, expected_volume=None, open_by=1e-3):
        chunks, voxels, size = bake(mesh, voxel_size, surface)
        self.assertGreater(chunks.count, 0)
        total = 0.0
        for i in range(chunks.count):
            volume, area_vector = volume_and_area_vector(chunks, i)
            self.assertGreater(volume, 0.0, "chunk %d faces outward" % i)
            # the cap is cut a hair (1e-4 of a cell) inside the cell, so the area vector is not exactly zero; a missing face would be about a tenth of a cell face
            self.assertLess(np.linalg.norm(area_vector), open_by * size ** 2, "chunk %d is closed (the area vector of a closed surface is zero)" % i)
            total += volume
        total += (len(voxels) - chunks.count) * size ** 3     # the voxels without a chunk are whole boxes
        expected = vox.mesh_volume(mesh) if expected_volume is None else expected_volume
        self.assertAlmostEqual(total / expected, 1.0, delta=relative, msg="the chunks and the boxes of the inside make up the mesh")
        return chunks, voxels, size

    def test_the_chunks_of_a_sphere_are_closed_and_make_up_the_mesh(self):
        chunks, _, _ = self.assert_closed_and_adds_up(icosphere(1.0, 2), 0.25)
        self.assertGreater(chunks.stats["outside_cells_given_to_a_voxel"], 0, "the mesh passes through cells whose center is outside")
        self.assertEqual(chunks.stats["pieces_lost"], 0)
        self.assertEqual(chunks.stats["cavity_triangles_left_out"], 0)

    def test_it_also_works_when_every_cell_the_mesh_touches_is_a_voxel(self):
        chunks, _, _ = self.assert_closed_and_adds_up(icosphere(1.0, 2), 0.25, surface="touch")
        self.assertEqual(chunks.stats["outside_cells_given_to_a_voxel"], 0)

    def test_a_box_of_whole_voxels_has_cubes_as_chunks(self):
        chunks, voxels, size = self.assert_closed_and_adds_up(box_mesh((0, 0, 0), (1, 1, 1)), 0.25)
        self.assertEqual(chunks.count, 64 - 8, "the 8 voxels in the middle have no surface")
        for i in range(chunks.count):
            self.assertAlmostEqual(volume_and_area_vector(chunks, i)[0] / size ** 3, 1.0, delta=2e-3)
            p, _, _ = chunk_arrays(chunks, i)
            self.assertLessEqual(np.abs(p).max(), 0.5 * size * (1 + 1e-3), "the chunk of a cell of the box does not leave its cell")

    def test_a_cavity_is_not_a_hole_and_its_triangles_are_left_out(self):
        mesh = np.concatenate([box_mesh((0, 0, 0), (3, 3, 3)), box_mesh((1, 1, 1), (2, 2, 2), inward=True)])
        chunks, _, _ = self.assert_closed_and_adds_up(mesh, 0.5, expected_volume=27.0)   # the object is solid: the volume without the cavity
        self.assertEqual(chunks.stats["cavity_triangles_left_out"], 12)

    def test_the_sides_of_a_narrow_groove_are_not_taken_for_the_wall_of_a_cavity(self):
        # A block with a slot narrower than a voxel: with --surface touch the cells of the slot are voxels, and so are all the cells around its sides.
        # (the triangles are split, so that some of them lie wholly in such cells)
        mesh = subdivided(slotted_box(3.0, 2.0, 2.0, slot=(1.3, 1.7), depth=1.5), 3)
        chunks, voxels, size = self.assert_closed_and_adds_up(mesh, 0.25, surface="touch")
        origin = vox.voxelize(mesh, voxel_size=0.25, surface="touch")[1]
        self.assertEqual(chunks.stats["cavity_triangles_left_out"], 0)
        for x, inward in ((1.3, 1.0), (1.7, -1.0)):   # the two sides of the slot, facing each other: all of their area is drawn
            area = 0.0
            for i in range(chunks.count):
                p, n, t = chunk_arrays(chunks, i)
                if len(t) == 0:
                    continue
                corners = p[t] + origin + (voxels[chunks.voxel_numbers[i]] + 0.5) * size
                on_side = np.all(np.abs(corners[:, :, 0] - x) < 1e-3, axis=1) & np.all(n[t][:, :, 0] * inward > 0.9, axis=1)
                c = corners[on_side]
                area += 0.5 * np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1).sum()
            self.assertAlmostEqual(area, 1.5 * 2.0, delta=0.02)

    def test_a_consistent_winding_is_turned_as_a_whole(self):
        import smooth_chunks
        mesh = slotted_box(3.0, 2.0, 2.0, slot=(1.3, 1.3005), depth=1.5)   # narrower than the step of the ray test (in cells of size 1)
        labels = np.zeros(len(mesh), dtype=np.int64)
        for given in (mesh, mesh[:, [0, 2, 1]]):
            turned, _ = smooth_chunks.orient_outward(given, labels)
            np.testing.assert_array_equal(turned, mesh)

    # ---- a mesh of several shells that overlap: the object is their union (the rule of the voxelizer, ShellParity) -------------------------------------

    def test_overlapping_shells_make_up_their_union_with_closed_chunks(self):
        # Boxes on the planes of the cells, one partly inside the other. Counted over the whole mesh, the crossings of the two in the overlap cancel: the chunks
        # there were open and the volume was a seventh short (0.86 of the union). The faces of each box that are inside the other are not part of the surface.
        mesh = np.concatenate([box_mesh((0, 0, 0), (3, 3, 3)), box_mesh((1.5, 1, 1), (4.5, 2.5, 2.5))])
        union = 27.0 + 6.75 - 3.375
        chunks, _, _ = self.assert_closed_and_adds_up(mesh, 0.5, expected_volume=union)
        self.assertGreater(chunks.stats["pieces_inside_other_shells"], 0)

    def test_overlapping_shells_in_general_position_make_up_their_union(self):
        # Faces that cut the cells anywhere: a piece that a surface of the other shell crosses is split and judged in parts, so the chunks along the line in which
        # the boxes meet are open by a sliver (at most a few percent of a cell face), and the volumes add up all the same.
        rng = np.random.default_rng(5)
        for _ in range(3):
            lo = rng.uniform(0.01, 0.45, 3)
            hi = lo + rng.uniform(2.2, 3.2, 3)
            lo2 = lo + rng.uniform(0.7, 1.6, 3) * rng.choice([-1, 1], 3) * 0.5 + 0.6
            hi2 = lo2 + rng.uniform(1.5, 3.0, 3)
            overlap = np.prod(np.maximum(np.minimum(hi, hi2) - np.maximum(lo, lo2), 0.0))
            union = np.prod(hi - lo) + np.prod(hi2 - lo2) - overlap
            mesh = np.concatenate([box_mesh(tuple(lo), tuple(hi)), box_mesh(tuple(lo2), tuple(hi2))])
            self.assert_closed_and_adds_up(mesh, 0.5, expected_volume=union, open_by=0.06)

    def test_a_wedge_that_tapers_to_a_thin_edge_has_closed_chunks(self):
        # A wing, a stabilizer: it tapers to an edge much thinner than a voxel, so most of the surface is in cells that have no voxel around them. Such cells
        # are not clipped, but the surface in them is still there for the inside test of the caps (a ray that misses it turns the inside out), and a cell next
        # to them still needs its cap where the object goes on. The chunks were open (a cap on the wrong side or missing, up to a face of a cell).
        for thickness in (0.47, 0.53, 0.71):
            for voxel_size in (0.25, 0.2):
                lo, hi = (0.1, 0.13, 0.07), (2.1, 1.13, 4.07)
                mesh = box_mesh(lo, hi).copy()
                taper = (mesh[..., 2] - lo[2]) / (hi[2] - lo[2])
                mesh[..., 1] = np.where(mesh[..., 1] > 0.5, lo[1] + thickness * (1.0 - 0.93 * taper), mesh[..., 1])
                with self.subTest(thickness=thickness, voxel_size=voxel_size):
                    self.assert_closed_and_adds_up(mesh, voxel_size, relative=0.05)

    def test_a_thin_part_that_is_buried_in_another_shell_has_closed_chunks(self):
        # A stabilizer whose root is inside the fuselage: the inside test of the caps looks along +z, so for the stabilizer on the -z side of the fuselage the ray
        # leaves it through the root, a triangle that is inside the other shell. Left out (it has no piece outside), the inside of the part was turned out.
        for voxel_size in (0.25, 0.21):
            body = box_mesh((0.03, 0.02, 2.03), (3.0, 2.0, 4.5))
            part = box_mesh((0.61, 0.57, 0.07), (2.4, 0.57 + 0.31, 2.6))
            overlap = (2.4 - 0.61) * 0.31 * (2.6 - 2.03)
            union = (3.0 - 0.03) * 1.98 * 2.47 + (2.4 - 0.61) * 0.31 * (2.6 - 0.07) - overlap
            with self.subTest(voxel_size=voxel_size):
                self.assert_closed_and_adds_up(np.concatenate([body, part]), voxel_size, expected_volume=union, relative=0.03, open_by=0.06)

    def test_the_winding_of_each_shell_is_turned_on_its_own(self):
        a = box_mesh((0, 0, 0), (3, 3, 3))
        b = box_mesh((1.5, 1, 1), (4.5, 2.5, 2.5))
        union = 27.0 + 6.75 - 3.375
        for mesh in (np.concatenate([a, b[:, ::-1]]), np.concatenate([a[:, ::-1], b]), np.concatenate([a[:, ::-1], b[:, ::-1]])):
            self.assert_closed_and_adds_up(mesh, 0.5, expected_volume=union)

    def test_a_mesh_of_one_shell_has_no_piece_inside_another(self):
        chunks, _, _ = bake(icosphere(1.0, 2), 0.25)
        self.assertEqual(chunks.stats["pieces_inside_other_shells"], 0)

    def test_the_winding_and_the_normals_agree_and_face_outward(self):
        chunks, _, size = bake(icosphere(1.0, 2), 0.25)
        for i in range(chunks.count):
            p, n, t = chunk_arrays(chunks, i)
            self.assertLess(abs(np.linalg.norm(n, axis=1) - 1.0).max(), 2e-3, "unit normals")
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            mean_normal = n[t].sum(axis=1)
            self.assertTrue(np.all(np.einsum("ij,ij->i", face, mean_normal) > 0.0), "the winding agrees with the normals")

    def test_the_winding_of_the_mesh_does_not_matter(self):
        a, _, _ = bake(icosphere(1.0, 2), 0.25)
        b, _, _ = bake(icosphere(1.0, 2)[:, ::-1], 0.25)
        self.assertEqual(a.voxel_numbers, b.voxel_numbers)
        self.assertEqual(a.stats["triangles"], b.stats["triangles"])
        order_a = np.lexsort(np.round(a.positions * 1e5).T)
        order_b = np.lexsort(np.round(b.positions * 1e5).T)
        np.testing.assert_allclose(a.positions[order_a], b.positions[order_b], atol=2e-5)   # the same vertices, in another order

    def test_a_chunk_reaches_out_of_its_cell_by_less_than_a_cell(self):
        chunks, _, size = bake(icosphere(1.0, 2), 0.25)
        for i in range(chunks.count):
            self.assertLessEqual(np.abs(chunk_arrays(chunks, i)[0]).max(), 1.5 * size * (1 + 1e-3))

    def test_a_torus_with_a_hole_works_too(self):
        self.assert_closed_and_adds_up(samples.outward(samples.torus(1.2, 0.5, 24, 12)), 0.2, relative=5e-3)

    def test_normals_are_smooth_on_a_sphere_and_sharp_on_a_box(self):
        mesh = icosphere(1.0, 2)
        smooth = chunks_module.corner_normals(mesh, 50.0)
        corners = mesh.reshape(-1, 3)
        np.testing.assert_allclose(smooth.reshape(-1, 3), corners / np.linalg.norm(corners, axis=1)[:, None], atol=0.06)  # about the normals of a sphere
        sharp = chunks_module.corner_normals(box_mesh((0, 0, 0), (1, 1, 1)), 50.0)
        face = np.cross(box_mesh((0, 0, 0), (1, 1, 1))[:, 1] - box_mesh((0, 0, 0), (1, 1, 1))[:, 0], box_mesh((0, 0, 0), (1, 1, 1))[:, 2] - box_mesh((0, 0, 0), (1, 1, 1))[:, 0])
        face /= np.linalg.norm(face, axis=1)[:, None]
        np.testing.assert_allclose(sharp, np.repeat(face[:, None, :], 3, axis=1), atol=1e-9)   # the corners of a box keep the normal of their face

    def test_the_inside_test_for_points(self):
        mesh = chunks_module.to_cell_units(icosphere(1.0, 2), np.array([-1.0, -1.0, -1.0]), 0.25, (8, 8, 8))
        parity = chunks_module.PointParity(mesh)
        self.assertTrue(parity.inside([4.0, 4.0, 4.0]))
        self.assertTrue(parity.inside([4.0, 4.0, 6.5]))
        self.assertTrue(parity.inside([4.0, 4.0, 7.9]))    # the sphere has a radius of 4 cells
        self.assertFalse(parity.inside([4.0, 4.0, 8.3]))
        self.assertFalse(parity.inside([0.2, 0.2, 4.0]))

    def test_the_inside_test_for_many_points_agrees_with_the_one_for_a_point_also_in_small_batches(self):
        mesh = chunks_module.to_cell_units(icosphere(1.0, 2), np.array([-1.0, -1.0, -1.0]), 0.25, (8, 8, 8))
        parity = chunks_module.PointParity(mesh)
        points = np.random.RandomState(5).uniform(-0.5, 8.5, (300, 3))
        expected = np.array([parity.inside(point) for point in points])
        self.assertTrue(expected.any() and not expected.all())
        self.assertTrue(np.array_equal(parity.inside_many(points), expected))
        batch = chunks_module.PAIR_BATCH
        chunks_module.PAIR_BATCH = 50          # a batch much smaller than the list of one point: every point goes through alone, or with a few others
        try:
            self.assertTrue(np.array_equal(parity.inside_many(points), expected))
        finally:
            chunks_module.PAIR_BATCH = batch
        sphere = np.linalg.norm(points - 4.0, axis=1) < 3.7                    # well inside the sphere of radius 4 cells ...
        self.assertTrue(expected[sphere].all())
        self.assertFalse(expected[np.linalg.norm(points - 4.0, axis=1) > 4.3].any())   # ... and well outside

    def test_the_other_shell_tests_of_many_pieces_at_once_give_the_result_of_one_at_a_time(self):
        # a cube with a smaller cube that sticks out of it: the pieces of the small one that are inside the big one are left out, by the test for all pieces at once
        big = box_mesh((0, 0, 0), (2, 2, 2))
        small = box_mesh((1.2, 0.7, 0.7), (3.2, 1.7, 1.7))
        mesh = np.concatenate([big, small])
        points = np.random.RandomState(2).uniform(-0.5, 3.7, (400, 3))
        labels = vox.shell_labels(mesh)[0]
        shells = chunks_module.ShellPointParity(mesh, labels)
        skip = np.random.RandomState(3).randint(0, 2, len(points))
        many = shells.inside_many(points, skip)
        one = np.array([shells.inside(point, skip=int(k)) for point, k in zip(points, skip)])
        self.assertTrue(np.array_equal(many, one))
        self.assertTrue(np.array_equal(shells.inside_many(points), np.array([shells.inside(point) for point in points])))

    def test_caps(self):
        full = chunks_module.cap_polygons([], 0.0, 1.0, 0.0, 1.0, lambda u, v: True)
        self.assertAlmostEqual(sum(0.5 * ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0])) for t in full), 1.0)
        self.assertEqual(len(full), 2)
        self.assertEqual(chunks_module.cap_polygons([], 0.0, 1.0, 0.0, 1.0, lambda u, v: False), [])

        def area(triangles):
            return sum(0.5 * ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0])) for t in triangles)

        # a bent cut from the left edge to the top edge: the inside is below it, or above it
        cut = [((0.0, 0.5), (0.4, 0.6)), ((0.4, 0.6), (0.7, 1.0))]
        below = lambda u, v: v < (0.5 + 0.25 * u if u < 0.4 else 0.6 + (u - 0.4) / 0.3 * 0.4)
        lower = chunks_module.cap_polygons(cut, 0.0, 1.0, 0.0, 1.0, below)
        upper = chunks_module.cap_polygons(cut, 0.0, 1.0, 0.0, 1.0, lambda u, v: not below(u, v))
        self.assertAlmostEqual(area(lower) + area(upper), 1.0, places=9)
        self.assertAlmostEqual(area(upper), 0.5 * 0.7 * 0.5 + 0.5 * 0.4 * 0.1 * 0 + 0.0, delta=1.0)   # the two parts are not empty, and they are counterclockwise
        self.assertTrue(all(((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0])) > 0 for t in lower + upper))
        self.assertLess(len(lower) + len(upper), 12, "the polygons are cut into few triangles")
        # a square hole in the middle (a closed loop): the slabs; the inside is everything but the hole
        hole = [((0.4, 0.4), (0.6, 0.4)), ((0.6, 0.4), (0.6, 0.6)), ((0.6, 0.6), (0.4, 0.6)), ((0.4, 0.6), (0.4, 0.4))]
        outside_hole = chunks_module.cap_polygons(hole, 0.0, 1.0, 0.0, 1.0, lambda u, v: not (0.4 < u < 0.6 and 0.4 < v < 0.6))
        self.assertAlmostEqual(area(outside_hole), 1.0 - 0.04, places=9)
        island = chunks_module.cap_polygons(hole, 0.0, 1.0, 0.0, 1.0, lambda u, v: 0.4 < u < 0.6 and 0.4 < v < 0.6)
        self.assertAlmostEqual(area(island), 0.04, places=9)

    def test_ear_clipping_of_a_concave_polygon(self):
        points = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (1.0, 0.5), (0.0, 2.0)]   # an arrow head pointing down: concave at (1, 0.5)
        triangles = chunks_module.triangulate_polygon(points)
        self.assertEqual(len(triangles), 3)
        total = sum(0.5 * ((points[b][0] - points[a][0]) * (points[c][1] - points[a][1]) - (points[b][1] - points[a][1]) * (points[c][0] - points[a][0])) for a, b, c in triangles)
        self.assertAlmostEqual(total, 4.0 - 1.5, places=9)

    def test_the_command_line_with_smooth_writes_chunks_that_agree_with_the_voxels(self):
        mesh = icosphere(1.0, 2).astype(np.float32).astype(np.float64)
        with tempfile.TemporaryDirectory() as d:
            stl = os.path.join(d, "ball.stl")
            plain = os.path.join(d, "plain.json")
            smooth = os.path.join(d, "smooth.json")
            write_binary(stl, mesh)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(vox.main([stl, "-o", plain, "--voxel-size", "0.2"]), 0)
                self.assertEqual(vox.main([stl, "-o", smooth, "--voxel-size", "0.2", "--smooth"]), 0)
            with open(plain) as f:
                a = json.load(f)
            with open(smooth) as f:
                b = json.load(f)
            self.assertNotIn("chunkCount", a, "without --smooth the file is as before")
            for key in a:
                self.assertEqual(a[key], b[key], key + " is the same with and without --smooth")
            count = b["chunkCount"]
            self.assertGreater(count, 0)
            self.assertEqual(len(b["chunkVoxels"]), count)
            self.assertEqual(len(b["chunkVertexStart"]), count + 1)
            self.assertEqual(len(b["chunkTriangleStart"]), count + 1)
            vertex_start, triangle_start = np.array(b["chunkVertexStart"]), np.array(b["chunkTriangleStart"])
            self.assertEqual(vertex_start[0], 0)
            self.assertEqual(triangle_start[0], 0)
            self.assertTrue(np.all(np.diff(vertex_start) > 0) and np.all(np.diff(triangle_start) > 0))
            self.assertEqual(len(b["chunkPositions"]), 3 * vertex_start[-1])
            self.assertEqual(len(b["chunkNormals"]), 3 * vertex_start[-1])
            self.assertEqual(len(b["chunkTriangles"]), 3 * triangle_start[-1])
            voxel_numbers = np.array(b["chunkVoxels"])
            self.assertTrue(np.all(np.diff(voxel_numbers) > 0), "ascending and without repeats")
            self.assertTrue(voxel_numbers.min() >= 0 and voxel_numbers.max() < b["voxelCount"])
            triangles = np.array(b["chunkTriangles"]).reshape(-1, 3)
            for i in range(count):
                local = triangles[triangle_start[i]:triangle_start[i + 1]]
                self.assertTrue(local.min() >= 0 and local.max() < vertex_start[i + 1] - vertex_start[i], "the indices of a chunk count from its first vertex")

    def test_the_command_line_says_so_when_a_part_is_thinner_than_a_voxel(self):
        # a flat plate much thinner than a voxel, in a cell no voxel is next to: the voxelizer leaves it out and so does the baking, without failing
        plate = box_mesh((0, 0, 0), (1, 1, 0.01))
        with tempfile.TemporaryDirectory() as d:
            stl = os.path.join(d, "plate.stl")
            write_ascii(stl, np.concatenate([plate, box_mesh((5, 0, 0), (7, 2, 2))]))
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(vox.main([stl, "-o", os.path.join(d, "p.json"), "--voxel-size", "0.5", "--smooth"]), 0)

    def test_the_shipped_samples_are_what_the_generated_meshes_give(self):
        # the files of the JSON Mesh Import Demo were baked from make_sample_meshes.py: the voxels and joints are the ones the meshes give, and the chunks are in them
        for name, size, zup in (("Sphere", 0.25, True), ("Torus", 0.2, True), ("Cube", 0.25, False)):
            path = os.path.join(SAMPLE_FOLDER, name + ".json")
            if not os.path.exists(path):
                self.skipTest("the sample folder is not next to the tools")
            with open(path) as f:
                shipped = json.load(f)
            mesh = vox.transform(samples.sample_meshes()[name].astype(np.float32).astype(np.float64), 1.0, zup)
            solid, origin, voxel_size = vox.voxelize(mesh, voxel_size=size)
            voxels, joints = vox.build_joints(solid, 6)
            self.assertEqual(shipped["voxels"], voxels.reshape(-1).tolist(), name)
            self.assertEqual(shipped["joints"], joints.reshape(-1).tolist(), name)
            baked = chunks_module.bake(mesh, origin, voxel_size, solid, voxels)
            self.assertEqual(shipped.get("chunkCount"), baked.count, name + ": re-run the voxelizer with --smooth (see README.md)")
            self.assertEqual(shipped["chunkVoxels"], baked.voxel_numbers, name)
            self.assertEqual(len(shipped["chunkTriangles"]), 3 * baked.stats["triangles"], name)


# ---- cutting a box out of the mesh -----------------------------------------------------------------------------------

def signed_volume(mesh):
    return float(np.einsum("ij,ij->i", mesh[:, 0], np.cross(mesh[:, 1], mesh[:, 2])).sum() / 6.0)


class MeshEditTests(unittest.TestCase):
    cube = box_mesh((0, 0, 0), (4, 4, 4))

    def test_parse_box(self):
        low, high = mesh_edit.parse_box("1,2,3, 4.5,6,7")
        self.assertEqual((low.tolist(), high.tolist()), ([1.0, 2.0, 3.0], [4.5, 6.0, 7.0]))
        low, high = mesh_edit.parse_box("4,6,7,1,2,3")           # the corners in either order
        self.assertEqual((low.tolist(), high.tolist()), ([1.0, 2.0, 3.0], [4.0, 6.0, 7.0]))
        for bad in ("1,2,3", "1,2,3,4,5", "a,b,c,d,e,f", "1,1,1,1,2,2", "1,2,3,4,5,nan"):
            with self.assertRaises(ValueError, msg=bad):
                mesh_edit.parse_box(bad)

    def test_a_box_that_cuts_the_solid_leaves_the_rest_with_the_right_volume_and_faces_outward(self):
        cases = (
            ("half", (2, -1, -1), (5, 5, 5), 32.0),
            ("a notch in a face", (1, 1, 3), (3, 3, 5), 64.0 - 2 * 2 * 1),
            ("a corner", (2, 2, 2), (5, 5, 5), 64.0 - 8.0),
            ("an edge", (-1, -1, 1), (1, 5, 3), 64.0 - 1 * 4 * 2),
            ("everything", (-1, -1, -1), (5, 5, 5), 0.0),
        )
        for name, low, high, expected in cases:
            result, info = mesh_edit.remove_box(self.cube, low, high)
            self.assertAlmostEqual(signed_volume(result), expected, places=9, msg=name)   # positive: the cap faces outward like the rest
            if expected:
                self.assertAlmostEqual(vox.mesh_volume(result), expected, places=9, msg=name)
            self.assertEqual(info["shell"], 0)

    def test_the_cut_leaves_nothing_inside_the_box_and_the_rest_unchanged(self):
        low, high = np.array([2.0, -1.0, -1.0]), np.array([5.0, 5.0, 5.0])
        result, _ = mesh_edit.remove_box(self.cube, low, high)
        self.assertLessEqual(result[..., 0].max(), 2.0 + 1e-9)       # nothing of the solid is on the removed side
        self.assertEqual(result.min(axis=(0, 1)).tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(result.max(axis=(0, 1)).tolist(), [2.0, 4.0, 4.0])
        # a triangle that the box does not reach comes back as it was
        far = [t for t in self.cube if t.max() <= 0.0 or t[:, 0].max() <= 0.0]
        for triangle in far:
            self.assertTrue(any(np.allclose(triangle, r) for r in result))

    def test_a_curved_surface_is_cut_and_capped(self):
        sphere = icosphere(1.0, 3)
        half, info = mesh_edit.remove_box(sphere, (0, -2, -2), (2, 2, 2))
        self.assertAlmostEqual(vox.mesh_volume(half) / vox.mesh_volume(sphere), 0.5, delta=1e-9)   # the icosphere is symmetric: the plane x = 0 halves it
        self.assertGreater(info["cap_triangles"], 0)
        self.assertGreater(info["removed"], 0)
        # a corner bite: what is left plus what was cut is the sphere
        bite, _ = mesh_edit.remove_box(sphere, (0.3, 0.3, -2), (2, 2, 2))
        kept_box = mesh_edit.remove_box(sphere, (-2, -2, -2), (0.3, 2, 2))[0]
        self.assertLess(vox.mesh_volume(bite), vox.mesh_volume(sphere))
        self.assertGreater(vox.mesh_volume(bite), 0.5 * vox.mesh_volume(sphere))
        self.assertGreater(vox.mesh_volume(kept_box), 0.0)

    def test_the_cut_is_the_same_whatever_the_winding(self):
        flipped = self.cube[:, ::-1]
        a, _ = mesh_edit.remove_box(self.cube, (1, 1, 3), (3, 3, 5))
        b, _ = mesh_edit.remove_box(flipped, (1, 1, 3), (3, 3, 5))
        self.assertAlmostEqual(vox.mesh_volume(a), vox.mesh_volume(b), places=9)
        self.assertAlmostEqual(vox.mesh_volume(b), 60.0, places=9)
        self.assertAlmostEqual(signed_volume(a), 60.0, places=9)       # the caps follow the winding of the shell
        self.assertAlmostEqual(signed_volume(b), -60.0, places=9)

    def test_only_the_shell_with_most_triangles_in_the_box_is_cut(self):
        sphere = icosphere(1.0, 3)                                    # 1280 triangles, around the origin
        neighbor = box_mesh((1.2, -0.5, -0.5), (2.2, 0.5, 0.5))      # a separate cube beside it, 12 triangles
        mesh = np.concatenate([sphere, neighbor])
        result, info = mesh_edit.remove_box(mesh, (0.5, -2, -2), (1.6, 2, 2))   # reaches into both
        self.assertEqual(info["shell"], 0)
        cube_left = [t for t in result if t[:, 0].min() >= 1.2 - 1e-9 and t[:, 0].max() <= 2.2 + 1e-9]
        self.assertEqual(len(cube_left), 12, "the neighbor is a part of its own and is not cut")

    def test_a_block_that_is_a_shell_of_its_own_is_removed_whole(self):
        body = box_mesh((0, 0, 0), (4, 4, 4))
        block = box_mesh((4.5, 1, 1), (6, 3, 3))
        result, info = mesh_edit.remove_box(np.concatenate([body, block]), (4.2, 0.5, 0.5), (6.5, 3.5, 3.5))
        self.assertEqual(info["removed"], 12)
        self.assertEqual(info["cap_triangles"], 0)
        self.assertEqual(len(result), 12)
        self.assertAlmostEqual(vox.mesh_volume(result), 64.0)

    def test_a_box_that_reaches_nothing_is_an_error(self):
        with self.assertRaises(ValueError):
            mesh_edit.remove_box(self.cube, (10, 10, 10), (11, 11, 11))
        with self.assertRaises(ValueError):                           # inside the solid, touching no surface
            mesh_edit.remove_box(self.cube, (1, 1, 1), (3, 3, 3))

    def test_the_voxels_of_a_cut_mesh_are_the_voxels_of_what_is_left_and_it_is_not_hollow(self):
        result, _ = mesh_edit.remove_box(self.cube, (1, 1, 2), (5, 5, 5))      # leaves an L: the 4 x 4 x 4 cube without the part x, y > 1, z > 2
        solid, _, _ = vox.voxelize(result, voxel_size=0.5)
        expected = np.ones((8, 8, 8), dtype=bool)
        expected[2:, 2:, 4:] = False
        self.assertTrue(np.array_equal(solid, expected))

    def test_the_command_line_cuts_a_box_and_says_so_and_refuses_a_box_that_misses(self):
        with tempfile.TemporaryDirectory() as d:
            stl = os.path.join(d, "cube.stl")
            write_binary(stl, self.cube)
            out = os.path.join(d, "o.json")
            text = io.StringIO()
            with redirect_stdout(text), redirect_stderr(io.StringIO()):
                self.assertEqual(vox.main([stl, "-o", out, "--voxel-size", "1", "--remove-box", "2,-1,-1,5,5,5"]), 0)
            self.assertIn("--remove-box 2,-1,-1,5,5,5: cut ", text.getvalue())
            with open(out) as f:
                self.assertEqual(json.load(f)["voxelCount"], 32)          # half of the 4 x 4 x 4 voxels
            # the box is in the frame of the file, before --scale: the same cut with the mesh in millimeters
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(vox.main([stl, "-o", out, "--scale", "0.001", "--voxel-size", "0.001", "--remove-box", "2,-1,-1,5,5,5"]), 0)
            with open(out) as f:
                self.assertEqual(json.load(f)["voxelCount"], 32)
            # two boxes, one after the other
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(vox.main([stl, "-o", out, "--voxel-size", "1", "--remove-box", "2,-1,-1,5,5,5", "--remove-box=-1,2,-1,5,5,5"]), 0)
            with open(out) as f:
                self.assertEqual(json.load(f)["voxelCount"], 16)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(vox.main([stl, "-o", out, "--voxel-size", "1", "--remove-box", "20,20,20,30,30,30"]), 1)
            self.assertIn("no triangle of the mesh reaches into the box", err.getvalue())
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(vox.main([stl, "-o", out, "--voxel-size", "1", "--remove-box", "1,2,3"]), 1)
            self.assertIn("six numbers", err.getvalue())


if __name__ == "__main__":
    unittest.main()
