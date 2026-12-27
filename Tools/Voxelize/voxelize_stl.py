#!/usr/bin/env python3
"""Turns an STL or OBJ mesh into a solid set of voxels and writes them, with the joints between neighboring voxels, as JSON for Unity and the AVBD package.

    python3 Tools/Voxelize/voxelize_stl.py model.stl -o model.voxels.json --voxel-size 0.1
    python3 Tools/Voxelize/voxelize_stl.py model.stl -o model.voxels.json --resolution 64 --zup-to-yup
    python3 Tools/Voxelize/voxelize_stl.py model.obj -o model.voxels.json --voxel-size 0.1
    python3 Tools/Voxelize/voxelize_stl.py model.stl -o model.voxels.json --voxel-size 0.1 --min-fill 0.3

The input is a binary or ASCII STL, or a Wavefront OBJ; the file extension (.obj, otherwise STL) tells which.

The grid is given either by the edge length of a voxel (--voxel-size, in the units of the output, that is of the STL times --scale) or by the number of
voxels along the longest side of the mesh (--resolution). The grid starts at the minimum corner of the mesh.

The result is solid: the voxels fill the whole inside of the mesh, also if the STL is only a surface, and also the closed cavities inside it. A voxel
is solid when it is inside the outer surface:
  * --surface center (default): the voxel's center is inside the mesh. The size of the voxel object matches the mesh on average; a part thinner than a voxel
    can vanish.
  * --surface touch: the voxel touches the mesh or is inside it. The object is up to one voxel larger; nothing is lost.
  * --min-fill F (instead of --surface): at least the share F (above 0, at most 1) of the voxel's volume is inside the mesh. A low F keeps thin parts and
    makes the object larger, a high F makes it smaller. The share is measured with 16 x 16 rays through each voxel along z: exact along z, sampled across.
The fill needs a closed mesh: the outside is found by flooding the grid from its corner, so a hole in the surface bigger than a voxel lets the flood into the
inside and leaves the model hollow (the script warns when the mesh has a hole, an edge that belongs to only one triangle; an edge shared by three or more triangles is
only a note, it lets nothing through). The center test counts the crossings of a ray with the mesh, so it
does not depend on the direction of the triangles. It does so for every shell of the mesh on its own (the triangles that are connected through shared
vertices; a mesh made of several pieces has one per piece) and a center is inside if it is inside any of them, so pieces that are put partly inside each
other make up the union of the pieces and the overlap does not count as outside.

--remove-box x0,y0,z0,x1,y1,z1 (can be repeated) cuts a box out of the mesh first, in the frame and the units of the mesh file: a part that is welded to the rest
(so that it is not a shell of its own) is removed and the cut is closed (mesh_edit.py).

Each voxel is a box of voxel-size edges, and every voxel is linked to its immediate neighbors (--connectivity 6: the voxels that share a face; 18 adds
the ones that share an edge; 26 the ones that share a corner) by one ball-socket joint, once per pair. The joint's anchor is the middle between the two
voxel centers, which is where the faces meet for the 6-neighborhood.

With --smooth the script also bakes the smooth surface of the mesh into the blocks (see smooth_chunks.py): for every voxel on the surface, the piece of the mesh
that belongs to it, closed into a solid of its own with flat faces where it touches its neighbors. The demo draws these chunks instead of the boxes, so an object looks
like the mesh while it is whole, and a block that breaks off is still a block (with the curved outside of the mesh). It makes the file much larger.
A mesh of several shells is the union of them here too: the chunks are cut shell by shell, so overlapping pieces do not take each other's inside away.

Output (JSON, see README.md for the format): the grid (origin, voxel size, dimensions), the voxel indices as one flat list of (i, j, k) triples, and the
joints as one flat list of pairs of voxel numbers (positions in the voxel list). The center of voxel (i, j, k) is origin + (i + 0.5, j + 0.5, k + 0.5) * voxelSize.

Needs Python 3 and numpy. Reads binary and ASCII STL and Wavefront OBJ (vertices and faces only: polygons are split into triangles as a fan, which is right for
the usual triangles and convex quads; normals, texture coordinates, materials, groups and objects are ignored, so all objects of a file become one mesh).
"""
import argparse
import json
import math
import os
import re
import struct
import sys

import numpy as np

FORMAT_NAME = "mckrill-avbd-voxels"
FORMAT_VERSION = 1   # the chunk arrays of --smooth are optional additions: a reader that does not know them reads the file as before

PAD = 2          # empty cells around the grid for the flood fill
ALIGNMENT_SHIFT = np.array([1.0e-3, 7.07e-4, 5.77e-4])  # in voxels, see voxelize()
TOUCH_EPS = 1e-6  # in voxels: a triangle that only grazes a voxel counts as touching it
POSITION_DECIMALS = 5  # decimals of the positions of a chunk's vertices, in the units of the output
NORMAL_DECIMALS = 3
MAX_ELEMS = 300_000  # cells of a batch (triangles x cells of their boxes) in the vectorized loops
FILL_SAMPLES = 16  # --min-fill: rays through a voxel along x and along y (along z the length inside is exact)
FILL_TOLERANCE = 3.0e-3  # --min-fill: by this share of a voxel a voxel may miss the threshold; ALIGNMENT_SHIFT moves the faces by less than this
FILL_COLUMNS = 1_000_000  # --min-fill: rays of one slab of the grid, which bounds the memory


# ---- reading -------------------------------------------------------------------------------------------------------

def read_stl(path):
    """Returns the triangles of an STL file as a float64 array of shape (T, 3, 3): triangle, vertex, xyz."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * count:  # binary: an 80 byte header, a count, 50 bytes per triangle
            record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
            triangles = np.frombuffer(data, dtype=record, count=count, offset=84)["vertices"].astype(np.float64)
            return np.ascontiguousarray(triangles)
    text = data.decode("utf-8", errors="replace")
    numbers = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
    if not numbers:
        raise ValueError(path + ": not an STL file (neither a binary STL of the right size nor an ASCII STL with 'vertex' lines)")
    if len(numbers) % 3 != 0:
        raise ValueError(path + ": the number of vertices is not a multiple of 3")
    return np.array(numbers, dtype=np.float64).reshape(-1, 3, 3)


def read_obj(path):
    """Returns the triangles of a Wavefront OBJ file as a float64 array of shape (T, 3, 3): triangle, vertex, xyz.

    Only the vertices (v) and the faces (f; lines, points, normals, texture coordinates and the rest are skipped) are read. A face vertex is `v`, `v/vt`, `v//vn` or `v/vt/vn`; an
    index is 1-based, or negative to count back from the last vertex defined so far. A polygon with more than three corners is split into a fan.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    text = text.replace("\\\r\n", " ").replace("\\\n", " ")  # a line that ends with a backslash goes on in the next one

    vertices = []
    triangles = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].split()
        if not line:
            continue
        if line[0] == "v":
            if len(line) < 4:
                raise ValueError("%s, line %d: a vertex needs three numbers" % (path, number))
            try:
                vertices.append([float(line[1]), float(line[2]), float(line[3])])
            except ValueError:
                raise ValueError("%s, line %d: a vertex has a coordinate that is not a number" % (path, number))
        elif line[0] == "f":
            if len(line) < 4:
                raise ValueError("%s, line %d: a face needs at least three vertices" % (path, number))
            corners = []
            for token in line[1:]:
                try:
                    index = int(token.split("/", 1)[0])
                except ValueError:
                    raise ValueError("%s, line %d: '%s' is not a vertex index" % (path, number, token))
                index = index - 1 if index > 0 else len(vertices) + index
                if index < 0 or index >= len(vertices):
                    raise ValueError("%s, line %d: the face refers to vertex %s, which is not defined (yet)" % (path, number, token.split("/", 1)[0]))
                corners.append(index)
            for k in range(1, len(corners) - 1):
                triangles.append((corners[0], corners[k], corners[k + 1]))
    if not triangles:
        raise ValueError(path + ": no faces found (not an OBJ file, or one without faces)")
    return np.array(vertices, dtype=np.float64)[np.array(triangles, dtype=np.int64)]


def read_mesh(path):
    """Reads the triangles of a mesh file: a Wavefront OBJ if the name ends with .obj (any case), otherwise an STL (binary or ASCII)."""
    if os.path.splitext(path)[1].lower() == ".obj":
        return read_obj(path)
    return read_stl(path)


def transform(triangles, scale, zup_to_yup):
    """Scales the mesh and, for a mesh from a z-up tool, turns it into Unity's y-up frame: (x, y, z) -> (x, z, -y), a rotation (it keeps the winding)."""
    t = triangles * scale
    if zup_to_yup:
        t = np.stack([t[..., 0], t[..., 2], -t[..., 1]], axis=-1)
    return t


# ---- checks --------------------------------------------------------------------------------------------------------

def welded_vertex_ids(triangles):
    """The corners of the triangles as numbers of vertices, shape (T, 3), in which the corners at the same place (to a ten-millionth of the extent of the mesh)
    have the same number."""
    flat = triangles.reshape(-1, 3)
    extent = max(float(np.ptp(flat, axis=0).max()), 1e-12)
    quantized = np.round(flat / (extent * 1e-7)).astype(np.int64)
    _, ids = np.unique(quantized, axis=0, return_inverse=True)
    return ids.reshape(-1, 3)


def edge_defects(triangles):
    """The edges of the mesh that do not belong to exactly two triangles (after welding the vertices that coincide), in two kinds:
    (boundary, non_manifold): two arrays of edges, each of shape (E, 2, 3) (the two end points), for the edges that belong to one triangle only (the border of a
    hole) and for the edges that belong to three or more (pieces that touch along an edge, or a sliver). Both are empty for a closed mesh that is a manifold."""
    ids = welded_vertex_ids(triangles)
    flat = triangles.reshape(-1, 3)
    position = np.zeros((int(ids.max()) + 1, 3))
    position[ids.reshape(-1)] = flat
    edges = np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]])
    edges.sort(axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]  # an edge of a collapsed triangle
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return position[unique[counts == 1]], position[unique[counts > 2]]


def open_edge_count(triangles):
    """The number of edges that do not belong to exactly two triangles (after welding the vertices that coincide): 0 for a closed mesh."""
    boundary, non_manifold = edge_defects(triangles)
    return len(boundary) + len(non_manifold)


def _where(edges):
    """The box around a set of edges, as text for a message."""
    points = edges.reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    return "x %.5g to %.5g, y %.5g to %.5g, z %.5g to %.5g" % (low[0], high[0], low[1], high[1], low[2], high[2])


def closedness_messages(triangles):
    """What to tell about the edges of the mesh, as a list of (kind, text) with the kind 'warning' or 'note'.

    Only an edge that belongs to ONE triangle is the border of a hole, and only a hole lets the flood fill from outside into the inside. An edge that belongs to three or
    more triangles (two parts of the mesh that touch along an edge) closes nothing and opens nothing: the outside cannot get through it, so it is a note."""
    boundary, non_manifold = edge_defects(triangles)
    messages = []
    if len(boundary):
        messages.append(("warning", "the mesh is not closed (%d edges belong to only one triangle, around %s): the outside can leak into the inside through a hole "
                                    "and leave the model hollow" % (len(boundary), _where(boundary))))
    if len(non_manifold):
        messages.append(("note", "%d edges are shared by more than two triangles (around %s; parts of the mesh that touch along an edge): the outside cannot get "
                                 "through them, so the fill and --smooth are not affected" % (len(non_manifold), _where(non_manifold))))
    return messages


def mesh_volume(triangles):
    """The volume of a closed mesh (the sum of the signed tetrahedra to the origin; the absolute value, so the winding does not matter)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


# ---- shells --------------------------------------------------------------------------------------------------------

def shell_labels(triangles):
    """The shell of every triangle: the triangles that are connected through vertices at the same place (a vertex shared by two triangles joins them) have
    the same label. Returns (labels, count): an integer array of shape (T,) with the numbers 0 .. count - 1 in the order of the first triangle of each shell.
    A mesh that is made of several pieces has one shell per piece, also when the pieces overlap: they share no vertex."""
    ids = welded_vertex_ids(triangles)
    parent = np.arange(int(ids.max()) + 1, dtype=np.int64)
    ea = np.concatenate([ids[:, 0], ids[:, 1]])
    eb = np.concatenate([ids[:, 1], ids[:, 2]])
    while True:
        pa, pb = parent[ea], parent[eb]            # the roots (the parents are compressed below)
        low, high = np.minimum(pa, pb), np.maximum(pa, pb)
        apart = low != high
        if not apart.any():
            break
        np.minimum.at(parent, high[apart], low[apart])   # hang the root with the higher number below the lower one
        while True:                                       # point everything at its root
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
    _, labels = np.unique(parent[ids[:, 0]], return_inverse=True)
    labels = labels.reshape(-1)
    order = np.unique(labels, return_index=True)[1]        # renumber by the first triangle of the shell, so that the numbering is easy to follow
    renumber = np.empty(len(order), dtype=np.int64)
    renumber[np.argsort(order, kind="stable")] = np.arange(len(order))
    return renumber[labels], int(len(order))


# ---- batches -------------------------------------------------------------------------------------------------------

def _groups(lo, hi):
    """Groups triangles whose cell boxes (lo..hi, inclusive) have the same size, so that a group can be done with one array operation.
    Yields (indices, (nx, ny, nz)) with the group split so that a batch is at most MAX_ELEMS cells in all."""
    dims = hi - lo + 1
    unique, inverse = np.unique(dims, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.searchsorted(inverse[order], np.arange(len(unique) + 1))
    for g in range(len(unique)):
        indices = order[boundaries[g]:boundaries[g + 1]]
        cells = int(np.prod(unique[g]))
        step = max(1, MAX_ELEMS // cells)
        for s in range(0, len(indices), step):
            yield indices[s:s + step], tuple(int(x) for x in unique[g])


# ---- the surface: the voxels a triangle touches ------------------------------------------------------------------

def _overlap(v, centers, h):
    """Triangle against box (separating axis theorem, Akenine-Moller): v has shape (G, 3, 3), centers (G, C, 3), the half size of the boxes is h.
    Returns a boolean (G, C): the triangle and the box have a point in common."""
    d = [v[:, i, None, :] - centers for i in range(3)]          # the vertices relative to the box centers, (G, C, 3)
    separated = np.zeros(centers.shape[:2], dtype=bool)
    for axis in range(3):                                      # the faces of the box
        lo = np.minimum(np.minimum(d[0][..., axis], d[1][..., axis]), d[2][..., axis])
        hi = np.maximum(np.maximum(d[0][..., axis], d[1][..., axis]), d[2][..., axis])
        separated |= (lo > h) | (hi < -h)
    e = [v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]]   # the edges, (G, 3)
    n = np.cross(e[0], e[1])                                   # the plane of the triangle
    dist = np.einsum("gk,gck->gc", n, d[0])
    separated |= np.abs(dist) > h * np.abs(n).sum(axis=1)[:, None]
    for edge in e:                                             # the edges against the three axes of the box
        ex, ey, ez = edge[:, 0], edge[:, 1], edge[:, 2]
        zero = np.zeros_like(ex)
        for axis_vector in ((zero, ez, -ey), (-ez, zero, ex), (ey, -ex, zero)):
            a = np.stack(axis_vector, axis=1)                  # (G, 3)
            p = [np.einsum("gk,gck->gc", a, d[i]) for i in range(3)]
            r = h * np.abs(a).sum(axis=1)[:, None]
            separated |= (np.minimum(np.minimum(p[0], p[1]), p[2]) > r) | (np.maximum(np.maximum(p[0], p[1]), p[2]) < -r)
    return ~separated


def surface_voxels(tris_u, dims, pad=PAD):
    """The cells that the triangles touch. tris_u are the triangles in cell units (a cell c is [c, c + 1]); the result is a boolean array of the
    shape dims + 2 * pad, in which cell c is at index c + pad. Cells farther than pad outside the grid are not kept."""
    shape = tuple(int(d) + 2 * pad for d in dims)
    surface = np.zeros(shape, dtype=bool)
    lo = np.floor(tris_u.min(axis=1) - TOUCH_EPS).astype(np.int64)
    hi = np.floor(tris_u.max(axis=1) + TOUCH_EPS).astype(np.int64)
    lo = np.maximum(lo, -pad)
    hi = np.minimum(hi, np.array(dims) + pad - 1)
    keep = np.all(hi >= lo, axis=1)
    tris_u, lo, hi = tris_u[keep], lo[keep], hi[keep]
    for indices, (nx, ny, nz) in _groups(lo, hi):
        offsets = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), axis=-1).reshape(-1, 3)
        cells = lo[indices][:, None, :] + offsets[None, :, :]                  # (G, C, 3)
        hits = _overlap(tris_u[indices], cells + 0.5, 0.5 + TOUCH_EPS)
        touched = cells[hits] + pad
        surface[touched[:, 0], touched[:, 1], touched[:, 2]] = True
    return surface


# ---- the outside ---------------------------------------------------------------------------------------------------

def exterior(surface):
    """The cells that can be reached from the corner of the array without passing a surface cell (6-connected flood fill, by frontiers)."""
    free = ~surface
    if not free[0, 0, 0]:
        raise ValueError("the corner of the padded grid is a surface cell; the mesh reaches outside its own bounding box")
    visited = np.zeros_like(surface)
    visited[0, 0, 0] = True
    frontier = np.zeros((1, 3), dtype=np.int64)
    shape = np.array(surface.shape)
    directions = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)
    while len(frontier):
        candidates = (frontier[:, None, :] + directions[None, :, :]).reshape(-1, 3)
        inside = np.all((candidates >= 0) & (candidates < shape), axis=1)
        candidates = candidates[inside]
        fresh = free[candidates[:, 0], candidates[:, 1], candidates[:, 2]] & ~visited[candidates[:, 0], candidates[:, 1], candidates[:, 2]]
        candidates = candidates[fresh]
        visited[candidates[:, 0], candidates[:, 1], candidates[:, 2]] = True
        # a cell that was reached from two cells in this round is twice in the list: it only costs time, the next round sees it as visited
        frontier = np.unique(candidates, axis=0) if len(candidates) else candidates
    return visited


# ---- the center test: a ray against the mesh -------------------------------------------------------------------------

JITTER_X = 1.2345e-4  # in cells: the rays go through the cell centers shifted by this, so that they do not run along an edge of a mesh that is aligned with the grid
JITTER_Y = 7.6543e-5


def column_crossings(tris_u, nx, ny):
    """The crossings of the rays along +z through the (shifted) centers of the columns (i, j) with the triangles: (column numbers i * ny + j, z in cell units)."""
    a, b, c = tris_u[:, 0], tris_u[:, 1], tris_u[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo = np.ceil(tris_u[..., :2].min(axis=1) - 0.5 - np.array([JITTER_X, JITTER_Y])).astype(np.int64)
    hi = np.floor(tris_u[..., :2].max(axis=1) - 0.5 - np.array([JITTER_X, JITTER_Y])).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array([nx, ny]) - 1)
    keep = (np.abs(area2) > 1e-12) & np.all(hi >= lo, axis=1)  # a triangle seen edge-on has no crossings
    tris_u, lo, hi, area2 = tris_u[keep], lo[keep], hi[keep], area2[keep]
    columns, heights = [], []
    for indices, (gx, gy) in _groups(lo, hi):
        offsets = np.stack(np.meshgrid(np.arange(gx), np.arange(gy), indexing="ij"), axis=-1).reshape(-1, 2)
        cells = lo[indices][:, None, :] + offsets[None, :, :]                       # (G, C, 2)
        px = cells[..., 0] + 0.5 + JITTER_X
        py = cells[..., 1] + 0.5 + JITTER_Y
        t = tris_u[indices]                                                         # (G, 3, 3)
        ax, ay, bx, by, cx, cy = (t[:, 0, 0, None], t[:, 0, 1, None], t[:, 1, 0, None], t[:, 1, 1, None], t[:, 2, 0, None], t[:, 2, 1, None])
        s = area2[indices][:, None]
        la = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / s                    # barycentric coordinates of the ray in the projected triangle
        lb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / s
        lc = 1.0 - la - lb
        inside = (la >= 0) & (lb >= 0) & (lc >= 0)
        z = la * t[:, 0, 2, None] + lb * t[:, 1, 2, None] + lc * t[:, 2, 2, None]
        columns.append((cells[..., 0] * ny + cells[..., 1])[inside])
        heights.append(z[inside])
    if not columns:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    return np.concatenate(columns), np.concatenate(heights)


class RayParity:
    """Tells for points whether they are inside a closed mesh: the number of crossings of the ray up (+z) from the point is odd."""

    def __init__(self, tris_u, nx, ny):
        self.ny = ny
        columns, heights = column_crossings(tris_u, nx, ny)
        self.z0 = float(heights.min()) if len(heights) else 0.0
        self.span = (float(heights.max()) - self.z0 + 1.0) if len(heights) else 1.0
        keys = columns + (heights - self.z0) / self.span * 0.999999  # the column number plus the height as a fraction: sorts by column, then by height
        self.keys = np.sort(keys)

    def inside(self, i, j, k):
        """For the voxels (i, j, k) (integer arrays): is the center inside the mesh?"""
        column = i * self.ny + j
        frac = np.clip((k + 0.5 - self.z0) / self.span, 0.0, 0.999999)
        start = np.searchsorted(self.keys, column.astype(np.float64), side="left")
        end = np.searchsorted(self.keys, column + 1.0 - 1e-9, side="left")
        below = np.searchsorted(self.keys, column + frac, side="left") - start
        above = (end - start) - below
        return (above % 2) == 1


class ShellParity:
    """Tells for points whether they are inside the mesh, where inside means inside at least one of its shells (see shell_labels).

    A mesh that is built from several pieces, which are put partly inside each other, has crossings of the ray from every piece. Counted together, the ones
    in the overlap cancel each other and the overlap would count as outside. Counted shell by shell and combined with "or", the result is the union of the pieces,
    and it still does not depend on the direction of the triangles. A mesh of one shell is a plain RayParity."""

    def __init__(self, tris_u, nx, ny):
        labels, count = shell_labels(tris_u)
        self.shells = []
        for label in range(count):
            part = tris_u[labels == label]
            # the cells that can have a center inside the shell: its bounding box (a center is at c + 0.5, and the ray is shifted by less than a cell)
            lo = np.floor(part.reshape(-1, 3).min(axis=0) - 1.0).astype(np.int64)
            hi = np.ceil(part.reshape(-1, 3).max(axis=0) + 1.0).astype(np.int64)
            self.shells.append((lo, hi, RayParity(part, nx, ny)))

    def inside(self, i, j, k):
        """For the voxels (i, j, k) (integer arrays): is the center inside at least one shell?"""
        result = np.zeros(len(i), dtype=bool)
        for lo, hi, parity in self.shells:
            near = ((i >= lo[0]) & (i <= hi[0]) & (j >= lo[1]) & (j <= hi[1]) & (k >= lo[2]) & (k <= hi[2])) & ~result
            if near.any():
                result[near] = parity.inside(i[near], j[near], k[near])
        return result


# ---- the share of a voxel that is inside (--min-fill) -----------------------------------------------------------------

def _inside_segments(tris_u, labels, count, nx, ny):
    """The parts of the rays along +z through the columns that are inside at least one shell, not overlapping: (column numbers, z from, z to)."""
    columns, heights, steps = [], [], []
    for label in range(count):
        column, z = column_crossings(tris_u[labels == label], nx, ny)
        if not len(column):
            continue
        order = np.lexsort((z, column))
        column, z = column[order], z[order]
        # Inside is where the number of crossings above is odd (as in RayParity), so counted from the top of a ray the crossings are in turn the end and
        # the start of a part that is inside. A ray with an odd number of crossings (a mesh with a hole) starts inside: from the bottom of the grid.
        first = np.searchsorted(column, column, side="left")
        end = np.searchsorted(column, column, side="right")
        step = np.where((end - 1 - np.arange(len(column))) % 2 == 1, 1, -1)
        open_below = first[(np.arange(len(column)) == first) & (step < 0)]
        columns += [column, column[open_below]]
        heights += [z, np.zeros(len(open_below))]
        steps += [step, np.ones(len(open_below), dtype=step.dtype)]
    if not columns:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0)
    column, z, step = np.concatenate(columns), np.concatenate(heights), np.concatenate(steps)
    order = np.lexsort((z, column))
    column, z, step = column[order], z[order], step[order]
    depth = np.cumsum(step)                    # in how many shells the ray is after this crossing; back to 0 at the end of every column
    starts = np.nonzero(depth > 0)[0]
    return column[starts], z[starts], z[starts + 1]


def fill_fractions(tris_u, dims, i, j, k, samples=FILL_SAMPLES):
    """For the voxels (i, j, k) (integer arrays): the share of the volume that is inside the mesh, where inside means inside at least one shell.
    It is measured with samples x samples rays along z through each voxel: exact along z, sampled along x and y."""
    result = np.zeros(len(i))
    if not len(i):
        return result
    labels, count = shell_labels(tris_u)
    ny, nz = int(dims[1]), int(dims[2])
    width = max(1, FILL_COLUMNS // (ny * samples * samples))  # columns of voxels in a slab along x
    x_lo, x_hi = tris_u[..., 0].min(axis=1), tris_u[..., 0].max(axis=1)
    for slab in np.unique(i // width):
        i0 = int(slab) * width
        nx = min(width, int(dims[0]) - i0)
        near = (x_hi >= i0) & (x_lo <= i0 + nx)
        rays = (tris_u[near] - np.array([i0, 0.0, 0.0])) * np.array([samples, samples, 1.0])  # in this mesh every ray is a column of its own
        column, z0, z1 = _inside_segments(rays, labels[near], count, nx * samples, ny * samples)
        voxel_column = (column // (ny * samples) // samples) * ny + column % (ny * samples) // samples
        # A segment adds (z1 - k clipped to 0..1) - (z0 - k clipped to 0..1) to voxel k of its column. For one end at z in voxel c, that is 1 for every
        # voxel below c and z - c for voxel c, so each column is summed from the top once, however long the segments are.
        ends = np.clip(np.concatenate([z1, z0]), 0.0, nz)
        sign = np.concatenate([np.ones(len(z1)), -np.ones(len(z0))])
        cell = np.floor(ends).astype(np.int64)
        index = np.tile(voxel_column, 2) * (nz + 1) + cell
        shape = (nx * ny, nz + 1)
        whole = np.bincount(index, weights=sign, minlength=shape[0] * shape[1]).reshape(shape)
        part = np.bincount(index, weights=sign * (ends - cell), minlength=shape[0] * shape[1]).reshape(shape)
        above = np.cumsum(whole[:, ::-1], axis=1)[:, ::-1] - whole
        length = (above + part) / (samples * samples)
        here = i // width == slab
        result[here] = length[(i[here] - i0) * ny + j[here], k[here]]
    return np.clip(result, 0.0, 1.0)


# ---- the voxels ----------------------------------------------------------------------------------------------------

def grid_for(triangles, voxel_size=None, resolution=None):
    """The origin, the voxel size and the dimensions of the grid of a mesh."""
    lo = triangles.reshape(-1, 3).min(axis=0)
    hi = triangles.reshape(-1, 3).max(axis=0)
    extent = hi - lo
    if (voxel_size is None) == (resolution is None):
        raise ValueError("give exactly one of voxel_size and resolution")
    if resolution is not None:
        if resolution < 1:
            raise ValueError("the resolution must be at least 1")
        longest = float(extent.max())
        if longest <= 0.0:
            raise ValueError("the mesh has no extent")
        voxel_size = longest / resolution
    if not voxel_size > 0.0:
        raise ValueError("the voxel size must be positive")
    dims = np.maximum(1, np.ceil(extent / voxel_size - 1e-9)).astype(np.int64)
    return lo, float(voxel_size), dims


def voxelize(triangles, voxel_size=None, resolution=None, surface="center", max_cells=200_000_000, min_fill=None):
    """Returns (solid, origin, voxel_size): a boolean array of the shape dims (True where there is a voxel), the corner of the voxel (0, 0, 0) and the voxel size.
    With min_fill (above 0, at most 1) a voxel is solid when at least that share of its volume is inside the mesh, and surface must be left at 'center'."""
    if surface not in ("center", "touch"):
        raise ValueError("surface must be 'center' or 'touch'")
    if min_fill is not None:
        if not 0.0 < min_fill <= 1.0:
            raise ValueError("min_fill must be above 0 and at most 1")
        if surface == "touch":
            raise ValueError("give surface='touch' or min_fill, not both")
    if len(triangles) == 0:
        raise ValueError("the mesh has no triangles")
    origin, size, dims = grid_for(triangles, voxel_size, resolution)
    cells = int(np.prod(dims + 2 * PAD))
    if cells > max_cells:
        raise ValueError("the grid has %d cells (%d x %d x %d with the margin), above the limit of %d: use a larger voxel size or a lower resolution, "
                         "or raise --max-cells" % (cells, *(dims + 2 * PAD), max_cells))
    # In cell units, shifted by a thousandth of a voxel (a different amount on each axis): a mesh that is aligned with the grid (a box of whole voxels, say)
    # would otherwise graze the cells next to its faces and count as touching them, and two faces a voxel apart would close the gap between them.
    tris_u = (triangles - origin) / size + ALIGNMENT_SHIFT

    touched = surface_voxels(tris_u, dims)
    outside = exterior(touched)
    filled = ~outside                       # the surface and everything it encloses, closed cavities included
    inner = tuple(slice(PAD, PAD + int(d)) for d in dims)

    if surface == "center":          # or min_fill, which takes the place of the center test
        # Only the cells that a triangle touches can have their center outside the mesh (a cell that no triangle touches is wholly in or wholly out).
        # Starting from the cells next to the outside, test the center of each (a ray through the mesh counts the crossings: odd is inside) and take
        # out the ones that are outside; they become outside themselves, so the cells behind them (a part that is thinner than a few voxels) are
        # tested in the next round. The cells next to a cavity are never tested, so cavities stay filled. A cell stays if its center is inside at least one
        # shell of the mesh (ShellParity), so the pieces of a mesh that overlap do not take each other's inside away.
        # With min_fill the same peeling takes out the cells that have too little of their volume inside (fill_fractions) instead.
        parity = enough = None
        if min_fill is not None:
            ti, tj, tk = np.nonzero(touched[inner])
            share = fill_fractions(tris_u, dims, ti, tj, tk)
            enough = np.zeros(tuple(int(d) for d in dims), dtype=bool)
            enough[ti, tj, tk] = (share >= min_fill - FILL_TOLERANCE) & (share > FILL_TOLERANCE)
        checked = np.zeros_like(filled)
        while True:
            next_to_outside = np.zeros_like(filled)
            for axis in range(3):
                for shift in (1, -1):
                    next_to_outside |= np.roll(outside, shift, axis=axis)
            candidates = filled & touched & next_to_outside & ~checked
            candidates_inner = np.zeros_like(candidates)
            candidates_inner[inner] = candidates[inner]
            checked |= candidates
            ci, cj, ck = (idx - PAD for idx in np.nonzero(candidates_inner))
            if len(ci) == 0:
                break
            if enough is not None:
                removed = ~enough[ci, cj, ck]
            else:
                if parity is None:
                    parity = ShellParity(tris_u, int(dims[0]), int(dims[1]))
                removed = ~parity.inside(ci, cj, ck)
            if not removed.any():
                break
            gone = (ci[removed] + PAD, cj[removed] + PAD, ck[removed] + PAD)
            filled[gone] = False
            outside[gone] = True

    return filled[inner].copy(), origin, size


# ---- the joints ----------------------------------------------------------------------------------------------------

def neighbor_offsets(connectivity):
    """One of each pair of opposite neighbor offsets (the 'positive' half): 3 for connectivity 6, 9 for 18, 13 for 26."""
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18 or 26")
    limit = {6: 1, 18: 2, 26: 3}[connectivity]
    offsets = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                nonzero = abs(dx) + abs(dy) + abs(dz)
                if nonzero == 0 or nonzero > limit:
                    continue
                if (dx, dy, dz) > (0, 0, 0):  # the lexicographically positive one of the two opposite offsets
                    offsets.append((dx, dy, dz))
    return offsets


def build_joints(solid, connectivity=6):
    """Returns (voxels, joints): the (N, 3) integer indices of the solid cells in the order i, j, k, and the (M, 2) numbers of the pairs of neighbors (each pair once)."""
    voxels = np.argwhere(solid).astype(np.int64)
    number = np.full(solid.shape, -1, dtype=np.int64)
    number[solid] = np.arange(len(voxels))  # the order of argwhere is the order of a C-ordered boolean mask
    pairs = []
    nx, ny, nz = solid.shape
    for dx, dy, dz in neighbor_offsets(connectivity):
        # cells (i, j, k) and (i + dx, j + dy, k + dz) that are both in the grid
        a = number[max(0, -dx):nx - max(0, dx), max(0, -dy):ny - max(0, dy), max(0, -dz):nz - max(0, dz)]
        b = number[max(0, dx):nx - max(0, -dx), max(0, dy):ny - max(0, -dy), max(0, dz):nz - max(0, -dz)]
        both = (a >= 0) & (b >= 0)
        pairs.append(np.stack([a[both], b[both]], axis=1))
    joints = np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=np.int64)
    return voxels, joints


# ---- writing -------------------------------------------------------------------------------------------------------

def _flat(array):
    return "[" + ",".join(map(str, array.reshape(-1).tolist())) + "]"


def _flat_floats(array, decimals):
    """A flat JSON list of floats with at most `decimals` decimals (trailing zeros left out)."""
    text = []
    for x in np.round(array.reshape(-1), decimals).tolist():
        t = ("%.*f" % (decimals, x)).rstrip("0").rstrip(".")
        text.append("0" if t in ("", "-0") else t)
    return "[" + ",".join(text) + "]"


def write_json(path, source, origin, voxel_size, dims, voxels, joints, connectivity, surface, chunks=None, min_fill=None):
    header = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "source": os.path.basename(source),
        "voxelSize": voxel_size,
        "origin": [float(x) for x in origin],
        "gridDimensions": [int(x) for x in dims],
        "connectivity": connectivity,
        "surface": surface,
        "voxelCount": int(len(voxels)),
        "jointCount": int(len(joints)),
    }
    if min_fill is not None:
        header["minFill"] = min_fill  # optional, with "surface": "fill"
    with open(path, "w", encoding="utf-8") as f:
        f.write("{\n")
        for key, value in header.items():
            f.write("  %s: %s,\n" % (json.dumps(key), json.dumps(value)))
        f.write('  "voxels": ' + _flat(voxels) + ",\n")
        f.write('  "joints": ' + _flat(joints))
        if chunks is not None and chunks.count > 0:
            # Optional: the baked chunks. Chunk i belongs to voxel chunkVoxels[i]; its vertices are chunkPositions / chunkNormals [3 * chunkVertexStart[i] ...
            # 3 * chunkVertexStart[i + 1]) and its triangles chunkTriangles [3 * chunkTriangleStart[i] ... 3 * chunkTriangleStart[i + 1]), indices counted
            # from the first vertex of the chunk. Positions are relative to the center of the voxel, in the units of the output.
            f.write(",\n")
            f.write('  "chunkCount": %d,\n' % chunks.count)
            f.write('  "chunkVoxels": ' + _flat(np.array(chunks.voxel_numbers)) + ",\n")
            f.write('  "chunkVertexStart": ' + _flat(np.array(chunks.vertex_start)) + ",\n")
            f.write('  "chunkTriangleStart": ' + _flat(np.array(chunks.triangle_start)) + ",\n")
            f.write('  "chunkPositions": ' + _flat_floats(chunks.positions, POSITION_DECIMALS) + ",\n")
            f.write('  "chunkNormals": ' + _flat_floats(chunks.normals, NORMAL_DECIMALS) + ",\n")
            f.write('  "chunkTriangles": ' + _flat(chunks.triangles))
        f.write("\n}\n")


# ---- command line --------------------------------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n", 1)[1])
    p.add_argument("mesh", help="the mesh file: an STL (binary or ASCII) or a Wavefront OBJ (.obj)")
    p.add_argument("-o", "--output", help="the JSON file to write (default: the mesh file's name with .voxels.json)")
    size = p.add_mutually_exclusive_group(required=True)
    size.add_argument("--voxel-size", type=float, help="edge length of a voxel, in the output units")
    size.add_argument("--resolution", type=int, help="number of voxels along the longest side of the mesh")
    solidity = p.add_mutually_exclusive_group()
    solidity.add_argument("--surface", choices=("center", "touch"), help="solid voxels: center inside the mesh (default), or touching or inside it")
    solidity.add_argument("--min-fill", type=float, metavar="F", help="solid voxels: at least the share F (above 0, at most 1) of the volume is inside the mesh")
    p.add_argument("--connectivity", type=int, choices=(6, 18, 26), default=6, help="neighbors that are joined: 6 (faces, default), 18 (+ edges), 26 (+ corners)")
    p.add_argument("--scale", type=float, default=1.0, help="factor applied to the mesh first (for example 0.001 for a mesh in millimeters, to get meters)")
    p.add_argument("--zup-to-yup", action="store_true", help="rotate the mesh from a z-up tool's frame into Unity's y-up frame: (x, y, z) -> (x, z, -y)")
    p.add_argument("--smooth", action="store_true", help="also bake the smooth surface of the mesh into the blocks on the surface (a chunk each, see smooth_chunks.py); larger files")
    p.add_argument("--crease", type=float, default=50.0, help="with --smooth: the angle in degrees up to which the normals of neighboring triangles are smoothed (default 50)")
    p.add_argument("--remove-box", action="append", default=[], metavar="X0,Y0,Z0,X1,Y1,Z1",
                   help="cut a box out of the mesh before anything else (can be given more than once): the part of the model inside the box is removed and the cut is closed. "
                        "The numbers are in the frame and the units of the mesh file, before --scale and --zup-to-yup (see mesh_edit.py)")
    p.add_argument("--max-cells", type=int, default=200_000_000, help="refuse a grid with more cells than this (with a margin), default 200 million")
    args = p.parse_args(argv)

    output = args.output or os.path.splitext(args.mesh)[0] + ".voxels.json"
    surface = args.surface or "center"
    try:
        triangles = read_mesh(args.mesh)
        if not np.all(np.isfinite(triangles)):
            raise ValueError("the mesh has vertices that are not finite numbers")
        messages = closedness_messages(transform(triangles, args.scale, args.zup_to_yup))   # of the file as it is: the cuts below close their own
        removals = []
        if args.remove_box:
            import mesh_edit
            for text in args.remove_box:
                low, high = mesh_edit.parse_box(text)
                triangles, info = mesh_edit.remove_box(triangles, low, high)
                removals.append("--remove-box %s: cut %d triangles of shell %d, %d of them wholly inside; the cut is closed with %d triangles" % (
                    text, info["triangles_in_box"], info["shell"], info["removed"], info["cap_triangles"]))
        triangles = transform(triangles, args.scale, args.zup_to_yup)
        solid, origin, voxel_size = voxelize(triangles, args.voxel_size, args.resolution, surface, args.max_cells, args.min_fill)
        voxels, joints = build_joints(solid, args.connectivity)
        chunks = None
        if args.smooth and len(voxels):
            import smooth_chunks
            chunks = smooth_chunks.bake(triangles, origin, voxel_size, solid, voxels, args.crease)
    except (ValueError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1

    for kind, text in messages:
        print("%s: %s" % (kind, text), file=sys.stderr)
    if len(voxels) == 0:
        if args.min_fill is not None:
            print("warning: no voxel is solid: no voxel has the share %g of its volume inside the mesh (try a lower --min-fill or a smaller voxel)" % args.min_fill, file=sys.stderr)
        else:
            print("warning: no voxel is solid: the voxel size is too large for this mesh (try a smaller one, or --surface touch)", file=sys.stderr)

    write_json(output, args.mesh, origin, voxel_size, solid.shape, voxels, joints, args.connectivity, surface if args.min_fill is None else "fill", chunks,
               args.min_fill)

    mesh_vol = mesh_volume(triangles)
    voxel_vol = len(voxels) * voxel_size ** 3
    for text in removals:
        print(text)
    print("%s: %d triangles, grid %d x %d x %d, voxel size %.6g" % (os.path.basename(args.mesh), len(triangles), *solid.shape, voxel_size))
    print("%d voxels, %d joints (%d-neighborhood); voxel volume %.6g, mesh volume %.6g%s" % (
        len(voxels), len(joints), args.connectivity, voxel_vol, mesh_vol, " (%.1f%%)" % (100.0 * voxel_vol / mesh_vol) if mesh_vol > 0 else ""))
    if chunks is not None:
        st = chunks.stats
        print("smooth surface: %d chunks (the other %d voxels are plain boxes), %d vertices, %d triangles (%d of them caps, %.1f per chunk)" % (
            st["chunks"], len(voxels) - st["chunks"], st["vertices"], st["triangles"], st["cap_triangles"], st["triangles"] / max(st["chunks"], 1)))
        if st["outside_cells_given_to_a_voxel"]:
            print("  %d cells that are not voxels but have mesh in them were given to the nearest voxel" % st["outside_cells_given_to_a_voxel"])
        if st["pieces_lost"]:
            print("warning: the mesh has %d pieces in cells with no voxel around them (a part thinner than a voxel); they are not drawn" % st["pieces_lost"], file=sys.stderr)
        if st["cavity_triangles_left_out"]:
            print("  %d triangles of closed cavities were left out (the object is solid)" % st["cavity_triangles_left_out"])
    print("written to %s" % output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
