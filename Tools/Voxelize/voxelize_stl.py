#!/usr/bin/env python3
import argparse
import json
import math
import os
import re
import struct
import sys

import numpy as np

FORMAT_NAME = "mckrill-avbd-voxels"
FORMAT_VERSION = 1

PAD = 2
ALIGNMENT_SHIFT = np.array([1.0e-3, 7.07e-4, 5.77e-4])
TOUCH_EPS = 1e-6
POSITION_DECIMALS = 5
NORMAL_DECIMALS = 3
MAX_ELEMS = 300_000
FILL_SAMPLES = 16
FILL_TOLERANCE = 3.0e-3
FILL_COLUMNS = 1_000_000


def read_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * count:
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
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    text = text.replace("\\\r\n", " ").replace("\\\n", " ")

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
    if os.path.splitext(path)[1].lower() == ".obj":
        return read_obj(path)
    return read_stl(path)


def transform(triangles, scale, zup_to_yup):
    t = triangles * scale
    if zup_to_yup:
        t = np.stack([t[..., 0], t[..., 2], -t[..., 1]], axis=-1)
    return t


def welded_vertex_ids(triangles):
    flat = triangles.reshape(-1, 3)
    extent = max(float(np.ptp(flat, axis=0).max()), 1e-12)
    quantized = np.round(flat / (extent * 1e-7)).astype(np.int64)
    _, ids = np.unique(quantized, axis=0, return_inverse=True)
    return ids.reshape(-1, 3)


def edge_defects(triangles):
    ids = welded_vertex_ids(triangles)
    flat = triangles.reshape(-1, 3)
    position = np.zeros((int(ids.max()) + 1, 3))
    position[ids.reshape(-1)] = flat
    edges = np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]])
    edges.sort(axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return position[unique[counts == 1]], position[unique[counts > 2]]


def open_edge_count(triangles):
    boundary, non_manifold = edge_defects(triangles)
    return len(boundary) + len(non_manifold)


def _where(edges):
    points = edges.reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    return "x %.5g to %.5g, y %.5g to %.5g, z %.5g to %.5g" % (low[0], high[0], low[1], high[1], low[2], high[2])


def closedness_messages(triangles):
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
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def shell_labels(triangles):
    ids = welded_vertex_ids(triangles)
    parent = np.arange(int(ids.max()) + 1, dtype=np.int64)
    ea = np.concatenate([ids[:, 0], ids[:, 1]])
    eb = np.concatenate([ids[:, 1], ids[:, 2]])
    while True:
        pa, pb = parent[ea], parent[eb]
        low, high = np.minimum(pa, pb), np.maximum(pa, pb)
        apart = low != high
        if not apart.any():
            break
        np.minimum.at(parent, high[apart], low[apart])
        while True:
            grand = parent[parent]
            if np.array_equal(grand, parent):
                break
            parent = grand
    _, labels = np.unique(parent[ids[:, 0]], return_inverse=True)
    labels = labels.reshape(-1)
    order = np.unique(labels, return_index=True)[1]
    renumber = np.empty(len(order), dtype=np.int64)
    renumber[np.argsort(order, kind="stable")] = np.arange(len(order))
    return renumber[labels], int(len(order))


def _groups(lo, hi):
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


def _overlap(v, centers, h):
    d = [v[:, i, None, :] - centers for i in range(3)]
    separated = np.zeros(centers.shape[:2], dtype=bool)
    for axis in range(3):
        lo = np.minimum(np.minimum(d[0][..., axis], d[1][..., axis]), d[2][..., axis])
        hi = np.maximum(np.maximum(d[0][..., axis], d[1][..., axis]), d[2][..., axis])
        separated |= (lo > h) | (hi < -h)
    e = [v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]]
    n = np.cross(e[0], e[1])
    dist = np.einsum("gk,gck->gc", n, d[0])
    separated |= np.abs(dist) > h * np.abs(n).sum(axis=1)[:, None]
    for edge in e:
        ex, ey, ez = edge[:, 0], edge[:, 1], edge[:, 2]
        zero = np.zeros_like(ex)
        for axis_vector in ((zero, ez, -ey), (-ez, zero, ex), (ey, -ex, zero)):
            a = np.stack(axis_vector, axis=1)
            p = [np.einsum("gk,gck->gc", a, d[i]) for i in range(3)]
            r = h * np.abs(a).sum(axis=1)[:, None]
            separated |= (np.minimum(np.minimum(p[0], p[1]), p[2]) > r) | (np.maximum(np.maximum(p[0], p[1]), p[2]) < -r)
    return ~separated


def surface_voxels(tris_u, dims, pad=PAD):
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
        cells = lo[indices][:, None, :] + offsets[None, :, :]
        hits = _overlap(tris_u[indices], cells + 0.5, 0.5 + TOUCH_EPS)
        touched = cells[hits] + pad
        surface[touched[:, 0], touched[:, 1], touched[:, 2]] = True
    return surface


def exterior(surface):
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
        frontier = np.unique(candidates, axis=0) if len(candidates) else candidates
    return visited


JITTER_X = 1.2345e-4
JITTER_Y = 7.6543e-5


def column_crossings(tris_u, nx, ny):
    a, b, c = tris_u[:, 0], tris_u[:, 1], tris_u[:, 2]
    area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo = np.ceil(tris_u[..., :2].min(axis=1) - 0.5 - np.array([JITTER_X, JITTER_Y])).astype(np.int64)
    hi = np.floor(tris_u[..., :2].max(axis=1) - 0.5 - np.array([JITTER_X, JITTER_Y])).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.array([nx, ny]) - 1)
    keep = (np.abs(area2) > 1e-12) & np.all(hi >= lo, axis=1)
    tris_u, lo, hi, area2 = tris_u[keep], lo[keep], hi[keep], area2[keep]
    columns, heights = [], []
    for indices, (gx, gy) in _groups(lo, hi):
        offsets = np.stack(np.meshgrid(np.arange(gx), np.arange(gy), indexing="ij"), axis=-1).reshape(-1, 2)
        cells = lo[indices][:, None, :] + offsets[None, :, :]
        px = cells[..., 0] + 0.5 + JITTER_X
        py = cells[..., 1] + 0.5 + JITTER_Y
        t = tris_u[indices]
        ax, ay, bx, by, cx, cy = (t[:, 0, 0, None], t[:, 0, 1, None], t[:, 1, 0, None], t[:, 1, 1, None], t[:, 2, 0, None], t[:, 2, 1, None])
        s = area2[indices][:, None]
        la = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / s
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

    def __init__(self, tris_u, nx, ny):
        self.ny = ny
        columns, heights = column_crossings(tris_u, nx, ny)
        self.z0 = float(heights.min()) if len(heights) else 0.0
        self.span = (float(heights.max()) - self.z0 + 1.0) if len(heights) else 1.0
        keys = columns + (heights - self.z0) / self.span * 0.999999
        self.keys = np.sort(keys)

    def inside(self, i, j, k):
        column = i * self.ny + j
        frac = np.clip((k + 0.5 - self.z0) / self.span, 0.0, 0.999999)
        start = np.searchsorted(self.keys, column.astype(np.float64), side="left")
        end = np.searchsorted(self.keys, column + 1.0 - 1e-9, side="left")
        below = np.searchsorted(self.keys, column + frac, side="left") - start
        above = (end - start) - below
        return (above % 2) == 1


class ShellParity:

    def __init__(self, tris_u, nx, ny):
        labels, count = shell_labels(tris_u)
        self.shells = []
        for label in range(count):
            part = tris_u[labels == label]
            lo = np.floor(part.reshape(-1, 3).min(axis=0) - 1.0).astype(np.int64)
            hi = np.ceil(part.reshape(-1, 3).max(axis=0) + 1.0).astype(np.int64)
            self.shells.append((lo, hi, RayParity(part, nx, ny)))

    def inside(self, i, j, k):
        result = np.zeros(len(i), dtype=bool)
        for lo, hi, parity in self.shells:
            near = ((i >= lo[0]) & (i <= hi[0]) & (j >= lo[1]) & (j <= hi[1]) & (k >= lo[2]) & (k <= hi[2])) & ~result
            if near.any():
                result[near] = parity.inside(i[near], j[near], k[near])
        return result


def _inside_segments(tris_u, labels, count, nx, ny):
    columns, heights, steps = [], [], []
    for label in range(count):
        column, z = column_crossings(tris_u[labels == label], nx, ny)
        if not len(column):
            continue
        order = np.lexsort((z, column))
        column, z = column[order], z[order]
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
    depth = np.cumsum(step)
    starts = np.nonzero(depth > 0)[0]
    return column[starts], z[starts], z[starts + 1]


def fill_fractions(tris_u, dims, i, j, k, samples=FILL_SAMPLES):
    result = np.zeros(len(i))
    if not len(i):
        return result
    labels, count = shell_labels(tris_u)
    ny, nz = int(dims[1]), int(dims[2])
    width = max(1, FILL_COLUMNS // (ny * samples * samples))
    x_lo, x_hi = tris_u[..., 0].min(axis=1), tris_u[..., 0].max(axis=1)
    for slab in np.unique(i // width):
        i0 = int(slab) * width
        nx = min(width, int(dims[0]) - i0)
        near = (x_hi >= i0) & (x_lo <= i0 + nx)
        rays = (tris_u[near] - np.array([i0, 0.0, 0.0])) * np.array([samples, samples, 1.0])
        column, z0, z1 = _inside_segments(rays, labels[near], count, nx * samples, ny * samples)
        voxel_column = (column // (ny * samples) // samples) * ny + column % (ny * samples) // samples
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


def grid_for(triangles, voxel_size=None, resolution=None):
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
    tris_u = (triangles - origin) / size + ALIGNMENT_SHIFT

    touched = surface_voxels(tris_u, dims)
    outside = exterior(touched)
    filled = ~outside
    inner = tuple(slice(PAD, PAD + int(d)) for d in dims)

    if surface == "center":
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


def neighbor_offsets(connectivity):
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
                if (dx, dy, dz) > (0, 0, 0):
                    offsets.append((dx, dy, dz))
    return offsets


def build_joints(solid, connectivity=6):
    voxels = np.argwhere(solid).astype(np.int64)
    number = np.full(solid.shape, -1, dtype=np.int64)
    number[solid] = np.arange(len(voxels))
    pairs = []
    nx, ny, nz = solid.shape
    for dx, dy, dz in neighbor_offsets(connectivity):
        a = number[max(0, -dx):nx - max(0, dx), max(0, -dy):ny - max(0, dy), max(0, -dz):nz - max(0, dz)]
        b = number[max(0, dx):nx - max(0, -dx), max(0, dy):ny - max(0, -dy), max(0, dz):nz - max(0, -dz)]
        both = (a >= 0) & (b >= 0)
        pairs.append(np.stack([a[both], b[both]], axis=1))
    joints = np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=np.int64)
    return voxels, joints


def _flat(array):
    return "[" + ",".join(map(str, array.reshape(-1).tolist())) + "]"


def _flat_floats(array, decimals):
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
        header["minFill"] = min_fill
    with open(path, "w", encoding="utf-8") as f:
        f.write("{\n")
        for key, value in header.items():
            f.write("  %s: %s,\n" % (json.dumps(key), json.dumps(value)))
        f.write('  "voxels": ' + _flat(voxels) + ",\n")
        f.write('  "joints": ' + _flat(joints))
        if chunks is not None and chunks.count > 0:
            f.write(",\n")
            f.write('  "chunkCount": %d,\n' % chunks.count)
            f.write('  "chunkVoxels": ' + _flat(np.array(chunks.voxel_numbers)) + ",\n")
            f.write('  "chunkVertexStart": ' + _flat(np.array(chunks.vertex_start)) + ",\n")
            f.write('  "chunkTriangleStart": ' + _flat(np.array(chunks.triangle_start)) + ",\n")
            f.write('  "chunkPositions": ' + _flat_floats(chunks.positions, POSITION_DECIMALS) + ",\n")
            f.write('  "chunkNormals": ' + _flat_floats(chunks.normals, NORMAL_DECIMALS) + ",\n")
            f.write('  "chunkTriangles": ' + _flat(chunks.triangles))
        f.write("\n}\n")


def main(argv=None):
    p = argparse.ArgumentParser()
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
        messages = closedness_messages(transform(triangles, args.scale, args.zup_to_yup))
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
