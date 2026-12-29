import math
from collections import defaultdict

import numpy as np

GUARD = 3.0e-4
GUARD_OFFSET = np.array([1.1e-5, 7.3e-6, 5.1e-6])
CAP_SLICE = 1.0e-4
MIN_AREA = 1.0e-12
ORIENT_STEP = 1.0e-3
QUERY_JITTER = np.array([3.1e-7, 1.7e-7])
WELD_POSITION = 1.0e5
WELD_NORMAL = 1.0e3

NEIGHBORS_26 = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
FACES = [(axis, side) for axis in range(3) for side in (-1, 1)]


MAX_BIN_SIZE = 0.25
MIN_BIN_SIZE = 0.002
MAX_BINS = 20_000_000
PAIR_BATCH = 4_000_000


class PointParity:

    def __init__(self, tris):
        self.tris = tris
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        self.area2 = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        usable = np.nonzero(np.abs(self.area2) > 1e-14)[0]
        self.empty = len(usable) == 0
        if self.empty:
            return
        box_low = tris[usable][..., :2].min(axis=1)
        box_high = tris[usable][..., :2].max(axis=1)
        usual = float(np.median((box_high - box_low).max(axis=1)))
        self.bin = min(MAX_BIN_SIZE, max(MIN_BIN_SIZE, 4.0 * usual))
        span = box_high.max(axis=0) - box_low.min(axis=0)
        self.bin = max(self.bin, float(np.sqrt(span[0] * span[1] / MAX_BINS)))
        low = np.floor(box_low / self.bin).astype(np.int64)
        high = np.floor(box_high / self.bin).astype(np.int64)
        self.origin = low.min(axis=0)
        low -= self.origin
        high -= self.origin
        self.shape = high.max(axis=0) + 1
        width = high - low + 1
        counts = width[:, 0] * width[:, 1]
        owner = np.repeat(np.arange(len(usable)), counts)
        within = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
        bin_x = low[owner, 0] + within % width[owner, 0]
        bin_y = low[owner, 1] + within // width[owner, 0]
        keys = bin_x * self.shape[1] + bin_y
        order = np.argsort(keys, kind="stable")
        self.bin_triangles = usable[owner[order]]
        self.bin_start = np.searchsorted(keys[order], np.arange(int(self.shape[0]) * int(self.shape[1]) + 1))

    def inside_many(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.zeros(len(points), dtype=bool)
        if self.empty or len(points) == 0:
            return result
        x = points[:, 0] + QUERY_JITTER[0]
        y = points[:, 1] + QUERY_JITTER[1]
        bx = np.floor(x / self.bin).astype(np.int64) - self.origin[0]
        by = np.floor(y / self.bin).astype(np.int64) - self.origin[1]
        valid = (bx >= 0) & (bx < self.shape[0]) & (by >= 0) & (by < self.shape[1])
        index = np.nonzero(valid)[0]
        key = bx[index] * self.shape[1] + by[index]
        begin = self.bin_start[key]
        length = self.bin_start[key + 1] - begin
        keep = length > 0
        index, begin, length = index[keep], begin[keep], length[keep]
        cumulative = np.cumsum(length)
        first = 0
        while first < len(index):
            base = cumulative[first - 1] if first else 0
            last = int(np.searchsorted(cumulative, base + PAIR_BATCH, side="right"))
            last = max(last, first + 1)
            sel = slice(first, last)
            counts = length[sel]
            owner = np.repeat(np.arange(first, last), counts)
            within = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
            t = self.bin_triangles[begin[owner] + within]
            point = index[owner]
            tri = self.tris[t]
            s = self.area2[t]
            px, py, pz = x[point], y[point], points[point, 2]
            ax, ay, az = tri[:, 0, 0], tri[:, 0, 1], tri[:, 0, 2]
            bx_, by_, bz = tri[:, 1, 0], tri[:, 1, 1], tri[:, 1, 2]
            cx, cy, cz = tri[:, 2, 0], tri[:, 2, 1], tri[:, 2, 2]
            la = ((bx_ - px) * (cy - py) - (by_ - py) * (cx - px)) / s
            lb = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / s
            lc = 1.0 - la - lb
            hit = (la >= 0) & (lb >= 0) & (lc >= 0) & ((la * az + lb * bz + lc * cz) > pz)
            odd = np.bincount(point[hit], minlength=len(points)) % 2 == 1
            result |= odd
            first = last
        return result

    def inside(self, point):
        return bool(self.inside_many(np.asarray(point, dtype=np.float64).reshape(1, 3))[0])


class ShellPointParity:

    def __init__(self, tris, labels):
        self.shells = []
        for label in np.unique(labels):
            part = tris[labels == label]
            corners = part.reshape(-1, 3)
            self.shells.append((int(label), corners.min(axis=0) - 1e-5, corners.max(axis=0) + 1e-5, PointParity(part)))

    def inside(self, point, skip=None):
        for label, low, high, parity in self.shells:
            if label == skip:
                continue
            if np.all(point >= low) and np.all(point <= high) and parity.inside(point):
                return True
        return False

    def inside_many(self, points, skip=None):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        result = np.zeros(len(points), dtype=bool)
        for label, low, high, parity in self.shells:
            near = np.all((points >= low) & (points <= high), axis=1) & ~result
            if skip is not None:
                near &= skip != label
            if near.any():
                result[near] = parity.inside_many(points[near])
        return result


SPLIT_DEPTH = 4


def _midpoint(a, b):
    return tuple(0.5 * (a[k] + b[k]) for k in range(6))


def polygon_probes(polygon):
    return [np.array(v[:3]) for v in polygon] + [np.mean([v[:3] for v in polygon], axis=0)]


def outside_of_other_shells(polygon, skip, shells, depth=SPLIT_DEPTH, inside=None):
    if inside is None:
        inside = [shells.inside(q, skip=skip) for q in polygon_probes(polygon)]
    if not any(inside):
        return [polygon], 0
    if all(inside):
        return [], 1
    if depth == 0:
        return ([], 1) if inside[-1] else ([polygon], 0)
    kept, left_out = [], 0
    for i in range(1, len(polygon) - 1):
        a, b, c = polygon[0], polygon[i], polygon[i + 1]
        ab, bc, ca = _midpoint(a, b), _midpoint(b, c), _midpoint(c, a)
        for part in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
            more, count = outside_of_other_shells(list(part), skip, shells, depth - 1)
            kept.extend(more)
            left_out += count
    return kept, left_out


def to_cell_units(triangles, origin, size, dims):
    u = (np.asarray(triangles, dtype=np.float64) - origin) / size
    n = np.asarray(dims, dtype=np.float64)
    center = n / 2.0
    return center + (u - center) * (1.0 - 2.0 * GUARD / n) + GUARD_OFFSET


def consistent_shells(tris, labels):
    from voxelize_stl import welded_vertex_ids
    ids = welded_vertex_ids(tris)
    a = ids.reshape(-1)
    b = ids[:, [1, 2, 0]].reshape(-1)
    shell = np.repeat(labels, 3)
    edge = a != b
    a, b, shell = a[edge], b[edge], shell[edge]
    keys = np.stack([shell, np.minimum(a, b), np.maximum(a, b)], axis=1)
    edges, number = np.unique(keys, axis=0, return_inverse=True)
    balance = np.bincount(number.reshape(-1), weights=np.where(a < b, 1.0, -1.0), minlength=len(edges))
    return set(int(v) for v in np.unique(labels)) - set(int(v) for v in np.unique(edges[balance != 0, 0]))


def orient_outward(tris, labels):
    consistent = consistent_shells(tris, labels)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-12
    tris, normal, length, labels = tris[keep], normal[keep], length[keep], labels[keep]
    unit = normal / length[:, None]
    probes = tris.mean(axis=1) + unit * ORIENT_STEP
    flip = np.zeros(len(tris), dtype=bool)
    for label in np.unique(labels):
        mine = np.nonzero(labels == label)[0]
        if int(label) in consistent:
            corners = tris[mine] - tris[mine[0], 0]
            flip[mine] = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() < 0
        else:
            flip[mine] = PointParity(tris[mine]).inside_many(probes[mine])
    tris = tris.copy()
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris, labels


def corner_normals(tris, crease_degrees):
    count = len(tris)
    face = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    face /= np.linalg.norm(face, axis=1)[:, None]
    angles = np.zeros((count, 3))
    for i in range(3):
        u = tris[:, (i + 1) % 3] - tris[:, i]
        v = tris[:, (i + 2) % 3] - tris[:, i]
        cosine = np.einsum("ij,ij->i", u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        angles[:, i] = np.arccos(np.clip(cosine, -1.0, 1.0))
    keys = np.round(tris.reshape(-1, 3) / 1e-6).astype(np.int64)
    _, ids = np.unique(keys, axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    order = np.argsort(ids, kind="stable")
    boundaries = np.concatenate([[0], np.nonzero(np.diff(ids[order]))[0] + 1, [len(ids)]])
    result = np.zeros((count * 3, 3))
    cosine_limit = math.cos(math.radians(crease_degrees))
    flat_angles = angles.reshape(-1)
    for g in range(len(boundaries) - 1):
        corners = order[boundaries[g]:boundaries[g + 1]]
        normals = face[corners // 3]
        weights = flat_angles[corners]
        close = (normals @ normals.T) >= cosine_limit
        summed = (close * weights[None, :]) @ normals
        length = np.linalg.norm(summed, axis=1)
        length[length < 1e-12] = 1.0
        result[corners] = summed / length[:, None]
    return result.reshape(count, 3, 3)


def _clip_axis(polygon, axis, value, keep_above):
    out = []
    count = len(polygon)
    for i in range(count):
        a = polygon[i]
        b = polygon[(i + 1) % count]
        da = (a[axis] - value) if keep_above else (value - a[axis])
        db = (b[axis] - value) if keep_above else (value - b[axis])
        if da >= 0.0:
            out.append(a)
        if (da >= 0.0) != (db >= 0.0):
            t = da / (da - db)
            out.append(tuple(a[k] + (b[k] - a[k]) * t for k in range(6)))
    return out


def clip_to_cell(polygon, cell):
    for axis in range(3):
        polygon = _clip_axis(polygon, axis, float(cell[axis]), True)
        if len(polygon) < 3:
            return None
        polygon = _clip_axis(polygon, axis, float(cell[axis] + 1), False)
        if len(polygon) < 3:
            return None
    return polygon if polygon_area(polygon) > MIN_AREA else None


def polygon_area(polygon):
    p0 = np.array(polygon[0][:3])
    total = np.zeros(3)
    for i in range(1, len(polygon) - 1):
        total += np.cross(np.array(polygon[i][:3]) - p0, np.array(polygon[i + 1][:3]) - p0)
    return 0.5 * float(np.linalg.norm(total))


def slice_segments(polygons, axis, plane):
    u, v = (axis + 1) % 3, (axis + 2) % 3
    segments = []
    for polygon in polygons:
        points = []
        count = len(polygon)
        for i in range(count):
            a = polygon[i]
            b = polygon[(i + 1) % count]
            da = a[axis] - plane
            db = b[axis] - plane
            if (da >= 0.0) != (db >= 0.0):
                t = da / (da - db)
                points.append((a[u] + (b[u] - a[u]) * t, a[v] + (b[v] - a[v]) * t))
        if len(points) == 2 and (abs(points[0][0] - points[1][0]) > 1e-12 or abs(points[0][1] - points[1][1]) > 1e-12):
            segments.append((points[0], points[1]))
    return segments


def _chain(segments):
    nodes = []

    def node(p):
        for i, q in enumerate(nodes):
            if abs(p[0] - q[0]) < 1e-9 and abs(p[1] - q[1]) < 1e-9:
                return i
        nodes.append(p)
        return len(nodes) - 1

    adjacent = defaultdict(list)
    for a, b in segments:
        ia, ib = node(a), node(b)
        if ia != ib:
            adjacent[ia].append(ib)
            adjacent[ib].append(ia)
    ends = [i for i in adjacent if len(adjacent[i]) == 1]
    if len(ends) != 2 or any(len(v) > 2 for v in adjacent.values()):
        return None
    chain, previous, current = [ends[0]], None, ends[0]
    while True:
        following = [n for n in adjacent[current] if n != previous]
        if not following or following[0] in chain:
            break
        previous, current = current, following[0]
        chain.append(current)
    return [nodes[i] for i in chain] if len(chain) == len(adjacent) else None


def _perimeter(p, u0, u1, v0, v1):
    eps = 1e-7
    du, dv = u1 - u0, v1 - v0
    if abs(p[1] - v0) < eps:
        return (p[0] - u0) / du % 4.0
    if abs(p[0] - u1) < eps:
        return 1.0 + (p[1] - v0) / dv
    if abs(p[1] - v1) < eps:
        return 2.0 + (u1 - p[0]) / du
    if abs(p[0] - u0) < eps:
        return (3.0 + (v1 - p[1]) / dv) % 4.0
    return None


def triangulate_polygon(points):
    count = len(points)
    if count < 3:
        return None
    index = list(range(count))
    triangles = []

    def cross(a, b, c):
        return (points[b][0] - points[a][0]) * (points[c][1] - points[a][1]) - (points[b][1] - points[a][1]) * (points[c][0] - points[a][0])

    def strictly_inside(p, a, b, c):
        d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
        return d1 > 1e-14 and d2 > 1e-14 and d3 > 1e-14

    while len(index) > 3:
        for i in range(len(index)):
            a, b, c = index[i - 1], index[i], index[(i + 1) % len(index)]
            if cross(a, b, c) <= 1e-14:
                continue
            if any(strictly_inside(j, a, b, c) for j in index if j not in (a, b, c)):
                continue
            triangles.append((a, b, c))
            del index[i]
            break
        else:
            straight = [i for i in range(len(index)) if abs(cross(index[i - 1], index[i], index[(i + 1) % len(index)])) <= 1e-14]
            if not straight:
                return None
            del index[straight[0]]
    if cross(*index) > 1e-14:
        triangles.append(tuple(index))
    return triangles


def _cap_from_one_chain(chain, u0, u1, v0, v1, is_inside):
    ta = _perimeter(chain[0], u0, u1, v0, v1)
    tb = _perimeter(chain[-1], u0, u1, v0, v1)
    if ta is None or tb is None or abs(ta - tb) < 1e-9 or abs(abs(ta - tb) - 4.0) < 1e-9:
        return None
    corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]

    parts = []
    for first, ta_, tb_ in ((chain, ta, tb), (chain[::-1], tb, ta)):
        polygon = list(first)
        ordered = sorted([k for k in range(4) if 1e-9 < (k - tb_) % 4.0 < (ta_ - tb_) % 4.0 - 1e-9], key=lambda k: (k - tb_) % 4.0)
        polygon += [corners[k] for k in ordered]
        twice_area = sum(polygon[i][0] * polygon[(i + 1) % len(polygon)][1] - polygon[(i + 1) % len(polygon)][0] * polygon[i][1] for i in range(len(polygon)))
        if twice_area < 0.0:
            return None
        triangles = triangulate_polygon(polygon)
        if triangles is None:
            return None
        parts.append((polygon, triangles))
    total = 0.0
    for polygon, triangles in parts:
        for a, b, c in triangles:
            total += 0.5 * ((polygon[b][0] - polygon[a][0]) * (polygon[c][1] - polygon[a][1]) - (polygon[b][1] - polygon[a][1]) * (polygon[c][0] - polygon[a][0]))
    if abs(total - (u1 - u0) * (v1 - v0)) > 1e-6 * (u1 - u0) * (v1 - v0):
        return None
    polygon, triangles = parts[0]

    def triangle_area(t):
        a, b, c = (polygon[i] for i in t)
        return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    best = max(triangles, key=triangle_area)
    middle = tuple(sum(polygon[i][k] for i in best) / 3.0 for k in range(2))
    polygon, triangles = parts[0] if is_inside(middle[0], middle[1]) else parts[1]
    return [tuple(polygon[i] for i in t) for t in triangles]


def cap_polygons(segments, u0, u1, v0, v1, is_inside):
    if segments:
        chain = _chain(segments)
        if chain is not None:
            done = _cap_from_one_chain(chain, u0, u1, v0, v1, is_inside)
            if done is not None:
                return done
    cuts = sorted({u0, u1} | {p[0] for s in segments for p in s if u0 < p[0] < u1})
    lines = []
    for (ua, va), (ub, vb) in segments:
        if ua > ub:
            ua, va, ub, vb = ub, vb, ua, va
        if ub - ua > 1e-12:
            lines.append((ua, va, ub, vb))
    triangles = []
    for k in range(len(cuts) - 1):
        left, right = cuts[k], cuts[k + 1]
        if right - left < 1e-9:
            continue
        middle = 0.5 * (left + right)
        spanning = []
        for ua, va, ub, vb in lines:
            if ua <= left + 1e-9 and ub >= right - 1e-9:
                slope = (vb - va) / (ub - ua)
                at_left = va + slope * (left - ua)
                at_right = va + slope * (right - ua)
                spanning.append((0.5 * (at_left + at_right), min(max(at_left, v0), v1), min(max(at_right, v0), v1)))
        spanning.sort()
        borders = [(v0, v0)] + [(a, b) for _, a, b in spanning] + [(v1, v1)]
        middles = [0.5 * (a + b) for a, b in borders]
        thickest = max(range(len(borders) - 1), key=lambda i: middles[i + 1] - middles[i])
        if middles[thickest + 1] - middles[thickest] < 1e-9:
            continue
        thickest_is_inside = is_inside(middle, 0.5 * (middles[thickest] + middles[thickest + 1]))
        for i in range(len(borders) - 1):
            inside = thickest_is_inside if (i - thickest) % 2 == 0 else not thickest_is_inside
            if not inside:
                continue
            (la, lb), (ha, hb) = borders[i], borders[i + 1]
            quad = [(left, la), (right, lb), (right, hb), (left, ha)]
            for tri in ((quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])):
                twice_area = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1]) - (tri[1][1] - tri[0][1]) * (tri[2][0] - tri[0][0])
                if twice_area > 1e-12:
                    triangles.append(tri)
    return triangles


class ChunkSet:

    def __init__(self):
        self.voxel_numbers = []
        self.vertex_start = [0]
        self.triangle_start = [0]
        self.positions = np.zeros((0, 3))
        self.normals = np.zeros((0, 3))
        self.triangles = np.zeros((0, 3), dtype=np.int64)
        self.stats = {}

    @property
    def count(self):
        return len(self.voxel_numbers)


def bake(triangles, origin, size, solid, voxels, crease_degrees=50.0):
    dims = solid.shape
    solid_cells = {tuple(int(x) for x in v): n for n, v in enumerate(voxels)}
    from voxelize_stl import shell_labels
    cell_tris = to_cell_units(triangles, origin, size, dims)
    labels, shell_count = shell_labels(cell_tris)
    tris, labels = orient_outward(cell_tris, labels)
    normals = corner_normals(tris, crease_degrees)

    relevant = set(solid_cells)
    for cell in solid_cells:
        for d in NEIGHBORS_26:
            relevant.add((cell[0] + d[0], cell[1] + d[1], cell[2] + d[2]))

    pieces = defaultdict(list)
    lows = np.floor(tris.min(axis=1)).astype(np.int64)
    highs = np.floor(tris.max(axis=1)).astype(np.int64)
    for t in range(len(tris)):
        base = [tuple(tris[t, i]) + tuple(normals[t, i]) for i in range(3)]
        for cx in range(lows[t, 0], highs[t, 0] + 1):
            for cy in range(lows[t, 1], highs[t, 1] + 1):
                for cz in range(lows[t, 2], highs[t, 2] + 1):
                    cell = (cx, cy, cz)
                    if cell not in relevant:
                        continue
                    polygon = clip_to_cell(base, cell)
                    if polygon is not None:
                        pieces[cell].append((t, polygon))

    def on_the_outside(cell):
        if cell not in solid_cells:
            return True
        return any((cell[0] + d[0], cell[1] + d[1], cell[2] + d[2]) not in solid_cells for d in NEIGHBORS_26)

    shells = ShellPointParity(tris, labels) if shell_count > 1 else None
    cavity_triangles = 0
    if shells is not None:
        in_a_cell = set()
        touches_outside = set()
        for cell, cell_pieces in pieces.items():
            numbers = [t for t, _ in cell_pieces]
            in_a_cell.update(numbers)
            if on_the_outside(cell):
                touches_outside.update(numbers)
        outer_shells = {int(labels[t]) for t in touches_outside}
        enclosed = np.array(sorted(t for t in in_a_cell if int(labels[t]) not in outer_shells), dtype=np.int64)
        if len(enclosed):
            cavity_triangles = int(shells.inside_many(tris[enclosed].mean(axis=1), labels[enclosed]).sum())

    inside_other_shells = 0
    if shells is not None:
        probe_points, probe_skip, probe_count = [], [], []
        for cell in pieces:
            for t, polygon in pieces[cell]:
                probes = polygon_probes(polygon)
                probe_points.extend(probes)
                probe_skip.extend([int(labels[t])] * len(probes))
                probe_count.append(len(probes))
        probe_inside = shells.inside_many(np.array(probe_points).reshape(-1, 3), np.array(probe_skip, dtype=np.int64)) if probe_points else np.zeros(0, dtype=bool)
        at = 0
        piece_number = 0
        for cell in list(pieces):
            kept = []
            for t, polygon in pieces[cell]:
                count = probe_count[piece_number]
                piece_number += 1
                first_test = [bool(x) for x in probe_inside[at:at + count]]
                at += count
                parts, left_out = outside_of_other_shells(polygon, int(labels[t]), shells, inside=first_test)
                inside_other_shells += left_out
                kept.extend((t, part) for part in parts)
            if kept:
                pieces[cell] = kept
            else:
                del pieces[cell]

    owner = {}
    dropped = 0
    reassigned = 0
    for cell in pieces:
        if cell in solid_cells:
            owner[cell] = cell
            continue
        centroid = np.zeros(3)
        weight = 0.0
        for _, polygon in pieces[cell]:
            area = polygon_area(polygon)
            centroid += area * np.mean([v[:3] for v in polygon], axis=0)
            weight += area
        centroid /= weight
        best = None
        for d in NEIGHBORS_26:
            neighbor = (cell[0] + d[0], cell[1] + d[1], cell[2] + d[2])
            if neighbor not in solid_cells:
                continue
            nearest = np.clip(centroid, np.array(neighbor), np.array(neighbor) + 1.0)
            rank = (float(np.sum((centroid - nearest) ** 2)), sum(abs(x) for x in d), neighbor)
            if best is None or rank < best[0]:
                best = (rank, neighbor)
        if best is None:
            dropped += 1
        else:
            owner[cell] = best[1]
            reassigned += 1
    chunk_of = {cell: cell for cell in solid_cells}
    chunk_of.update(owner)

    parity = ShellPointParity(tris, labels)
    chunks = defaultdict(lambda: {"vertices": [], "triangles": []})
    cap_count = 0

    def add_triangle(chunk, corners):
        base = len(chunk["vertices"])
        chunk["vertices"].extend(corners)
        chunk["triangles"].append((base, base + 1, base + 2))

    for cell, cell_pieces in pieces.items():
        if cell not in owner:
            continue
        chunk = chunks[owner[cell]]
        for _, polygon in cell_pieces:
            for i in range(1, len(polygon) - 1):
                add_triangle(chunk, [(polygon[0][:3], polygon[0][3:]), (polygon[i][:3], polygon[i][3:]), (polygon[i + 1][:3], polygon[i + 1][3:])])
        polygons = [polygon for _, polygon in cell_pieces]
        for axis, side in FACES:
            step = [0, 0, 0]
            step[axis] = side
            across = (cell[0] + step[0], cell[1] + step[1], cell[2] + step[2])
            if chunk_of.get(across) == owner[cell]:
                continue
            if across not in solid_cells and across not in pieces and across in relevant:
                continue
            plane = cell[axis] + (1.0 if side > 0 else 0.0)
            u, v = (axis + 1) % 3, (axis + 2) % 3
            segments = slice_segments(polygons, axis, plane - side * CAP_SLICE)

            def is_inside(pu, pv, axis=axis, u=u, v=v, plane=plane, side=side):
                point = [0.0, 0.0, 0.0]
                point[axis] = plane - side * CAP_SLICE
                point[u] = pu
                point[v] = pv
                return parity.inside(point)

            for tri in cap_polygons(segments, cell[u], cell[u] + 1.0, cell[v], cell[v] + 1.0, is_inside):
                corners = []
                for pu, pv in (tri if side > 0 else (tri[0], tri[2], tri[1])):
                    point = [0.0, 0.0, 0.0]
                    point[axis] = plane
                    point[u] = pu
                    point[v] = pv
                    corners.append((tuple(point), tuple(float(side) if a == axis else 0.0 for a in range(3))))
                add_triangle(chunk, corners)
                cap_count += 1

    for cell in sorted(set(owner.values()) - set(pieces)):
        chunk = chunks[cell]
        for axis, side in FACES:
            step = [0, 0, 0]
            step[axis] = side
            across = (cell[0] + step[0], cell[1] + step[1], cell[2] + step[2])
            if chunk_of.get(across) == cell:
                continue
            if across not in solid_cells and across not in pieces:
                continue
            plane = cell[axis] + (1.0 if side > 0 else 0.0)
            u, v = (axis + 1) % 3, (axis + 2) % 3
            u0, v0 = cell[u], cell[v]
            square = [(u0, v0), (u0 + 1.0, v0), (u0 + 1.0, v0 + 1.0), (u0, v0 + 1.0)]
            for tri in ((square[0], square[1], square[2]), (square[0], square[2], square[3])):
                corners = []
                for pu, pv in (tri if side > 0 else (tri[0], tri[2], tri[1])):
                    point = [0.0, 0.0, 0.0]
                    point[axis] = plane
                    point[u] = pu
                    point[v] = pv
                    corners.append((tuple(point), tuple(float(side) if a == axis else 0.0 for a in range(3))))
                add_triangle(chunk, corners)
                cap_count += 1

    result = ChunkSet()
    positions, normals_out, triangles_out = [], [], []
    for voxel_cell in sorted(chunks, key=lambda c: solid_cells[c]):
        chunk = chunks[voxel_cell]
        center = np.array(voxel_cell, dtype=np.float64) + 0.5
        welded = {}
        local_positions, local_normals, local_triangles = [], [], []
        remap = []
        for position, normal in chunk["vertices"]:
            p = (np.array(position) - center) * size
            n = np.array(normal)
            length = np.linalg.norm(n)
            n = n / length if length > 1e-12 else n
            key = (tuple(np.round(p * WELD_POSITION).astype(np.int64)), tuple(np.round(n * WELD_NORMAL).astype(np.int64)))
            if key not in welded:
                welded[key] = len(local_positions)
                local_positions.append(p)
                local_normals.append(n)
            remap.append(welded[key])
        for a, b, c in chunk["triangles"]:
            a, b, c = remap[a], remap[b], remap[c]
            if a != b and b != c and a != c:
                local_triangles.append((a, b, c))
        if not local_triangles:
            continue
        result.voxel_numbers.append(solid_cells[voxel_cell])
        positions.extend(local_positions)
        normals_out.extend(local_normals)
        triangles_out.extend(local_triangles)
        result.vertex_start.append(result.vertex_start[-1] + len(local_positions))
        result.triangle_start.append(result.triangle_start[-1] + len(local_triangles))
    result.positions = np.array(positions, dtype=np.float64).reshape(-1, 3)
    result.normals = np.array(normals_out, dtype=np.float64).reshape(-1, 3)
    result.triangles = np.array(triangles_out, dtype=np.int64).reshape(-1, 3)
    result.stats = {
        "chunks": result.count,
        "vertices": len(result.positions),
        "triangles": len(result.triangles),
        "cap_triangles": cap_count,
        "outside_cells_given_to_a_voxel": reassigned,
        "pieces_lost": dropped,
        "cavity_triangles_left_out": cavity_triangles,
        "pieces_inside_other_shells": inside_other_shells,
    }
    return result
