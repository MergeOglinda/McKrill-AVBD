"""Edits of a triangle mesh before it is voxelized: cutting an axis-aligned box out of it (voxelize_stl.py --remove-box).

A model that was welded together from parts (a robot with a missile pod on its torso, say) has no seam between the pod and the rest: the pod's triangles share
vertices with the torso's, so the pod is not a shell of its own that could be dropped. What can be done is to subtract a box from the solid: the mesh outside the
box stays, and the cut is closed with the cross-section of the solid with the faces of the box, so the result is still a closed surface (the fill of the voxelizer
needs one: a hole would let the outside into the inside).

remove_box() does that for one shell of the mesh (the triangles connected through shared vertices, see voxelize_stl.shell_labels): the one that has most triangles
in the box. Another shell that happens to touch the box (the sleeve next to the pod) is a separate part and is left alone.

How the cut is made, in the frame of the mesh and in its units:
 1. Every triangle of the shell that reaches into the box is split by the six planes of the box. The pieces outside stay (the normals are not part of the mesh, so
    nothing else needs to be kept); the pieces inside are thrown away, but they are what the cap is made from.
 2. Each of the six faces of the box gets a cap: the cross-section of the solid (the shell, by the ray test of smooth_chunks.PointParity, so the winding of the
    triangles does not matter) with the face, within the face's rectangle. It is cut out of the slice of the pieces inside the box just under the face, the same way
    smooth_chunks makes the caps of the cells of a chunk (cap_polygons). A face that is in the air has no cross-section and gets no cap; a face that is inside the
    solid is covered by the whole rectangle. The cap faces into the box, that is out of the solid that is left.
Needs numpy.
"""
import numpy as np

import smooth_chunks

MIN_AREA = 1.0e-12          # smaller polygons are dropped (in the units of the mesh squared)
FLAT = 1.0e-9               # relative to the size of the box: a triangle within this of a plane of the box lies on it
CAP_SLICE = 1.0e-8          # relative to the size of the box: the cross-section for a cap is taken this far inside the box


def parse_box(text):
    """Reads 'x0,y0,z0,x1,y1,z1' (numbers separated by commas, any order of the corners) into (low, high), two float arrays of 3."""
    try:
        numbers = [float(part) for part in text.replace(";", ",").split(",")]
    except ValueError:
        raise ValueError("a box is six numbers x0,y0,z0,x1,y1,z1 separated by commas, not '%s'" % text)
    if len(numbers) != 6 or not all(np.isfinite(numbers)):
        raise ValueError("a box is six numbers x0,y0,z0,x1,y1,z1 separated by commas, not '%s'" % text)
    a, b = np.array(numbers[:3]), np.array(numbers[3:])
    low, high = np.minimum(a, b), np.maximum(a, b)
    if np.any(high - low <= 0.0):
        raise ValueError("the box '%s' has no volume (two of its corners share a coordinate)" % text)
    return low, high


def _vertex(point):
    return (float(point[0]), float(point[1]), float(point[2]), 0.0, 0.0, 0.0)   # smooth_chunks clips vertices of six numbers (position and normal)


def _split(polygon, low, high, tolerance):
    """Cuts a convex polygon with the six planes of the box: returns (outside, inside), the pieces outside as a list of polygons and the piece inside as a polygon or
    None. A polygon that lies on a plane of the box, or beyond it, is wholly outside."""
    outside = []
    rest = polygon
    for axis in range(3):
        values = [v[axis] for v in rest]
        if max(values) <= low[axis] + tolerance or min(values) >= high[axis] - tolerance:
            return outside + [rest], None
        for value, keep_above in ((low[axis], False), (high[axis], True)):
            part = smooth_chunks._clip_axis(rest, axis, float(value), keep_above)
            if len(part) >= 3 and smooth_chunks.polygon_area(part) > MIN_AREA:
                outside.append(part)
            rest = smooth_chunks._clip_axis(rest, axis, float(value), not keep_above)
            if len(rest) < 3:
                return outside, None
    if smooth_chunks.polygon_area(rest) <= MIN_AREA:
        return outside, None
    return outside, rest


def signed_volume(triangles):
    """The sum of the signed tetrahedra to the origin: positive for a closed mesh whose triangles face outward, negative if they face inward."""
    return float(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6.0)


def remove_box(triangles, low, high):
    """Subtracts the box low..high from the mesh and returns (triangles, info).

    triangles: (T, 3, 3). The shell with most triangles reaching into the box is cut (see the docstring of the module), the others are returned as they were. info is
    a dictionary: 'shell' (the number of the shell that was cut), 'triangles_in_box' (how many triangles of it reached into the box), 'removed' (how many were
    wholly inside), 'cap_triangles' (how many triangles close the cut). Raises ValueError if no triangle reaches into the box."""
    from voxelize_stl import shell_labels   # here and not at the top: voxelize_stl.py imports this module
    triangles = np.asarray(triangles, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    reaches = np.all((triangles.max(axis=1) >= low) & (triangles.min(axis=1) <= high), axis=1)   # the bounding box of the triangle meets the box
    if not reaches.any():
        raise ValueError("no triangle of the mesh reaches into the box: check its numbers (they are in the units and the frame of the mesh file, before --scale and --zup-to-yup)")
    labels, shell_count = shell_labels(triangles)
    in_box = np.bincount(labels[reaches], minlength=shell_count)
    shell = int(np.argmax(in_box))
    mine = labels == shell
    size = float((high - low).max())
    tolerance = FLAT * size

    kept = [triangles[~(mine & reaches)]]
    outside_pieces = []
    inside_pieces = []
    wholly_inside = 0
    for t in np.nonzero(mine & reaches)[0]:
        polygon = [_vertex(v) for v in triangles[t]]
        outside, inside = _split(polygon, low, high, tolerance)
        for part in outside:
            for i in range(1, len(part) - 1):
                outside_pieces.append((part[0][:3], part[i][:3], part[i + 1][:3]))
        if inside is not None:
            inside_pieces.append(inside)
            if not outside:
                wholly_inside += 1
    if outside_pieces:
        kept.append(np.array(outside_pieces, dtype=np.float64))

    # the caps: the cross-section of the solid with each face of the box
    parity = smooth_chunks.PointParity(triangles[mine])
    cap_triangles = []
    nudge = CAP_SLICE * size
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (-1, 1):
            plane = float(high[axis] if side > 0 else low[axis])
            inner = plane - side * nudge

            def is_inside(pu, pv, axis=axis, u=u, v=v, inner=inner):
                point = [0.0, 0.0, 0.0]
                point[axis], point[u], point[v] = inner, pu, pv
                return parity.inside(point)

            segments = smooth_chunks.slice_segments(inside_pieces, axis, inner)
            for tri in smooth_chunks.cap_polygons(segments, float(low[u]), float(high[u]), float(low[v]), float(high[v]), is_inside):
                # counterclockwise in (u, v) is the normal +axis; the cap faces into the box, away from the solid that is left
                corners = tri if side < 0 else (tri[0], tri[2], tri[1])
                cap = []
                for pu, pv in corners:
                    point = [0.0, 0.0, 0.0]
                    point[axis], point[u], point[v] = plane, pu, pv
                    cap.append(point)
                cap_triangles.append(cap)
    if cap_triangles:
        caps = np.array(cap_triangles, dtype=np.float64)
        if signed_volume(triangles[mine]) < 0.0:   # a shell that faces inward as a whole: the caps follow it, so that the winding is the same all over
            caps = caps[:, ::-1]
        kept.append(caps)

    result = np.concatenate(kept)
    area = 0.5 * np.linalg.norm(np.cross(result[:, 1] - result[:, 0], result[:, 2] - result[:, 0]), axis=1)
    result = result[area > MIN_AREA]
    info = {
        "shell": shell,
        "triangles_in_box": int(in_box[shell]),
        "removed": wholly_inside,
        "cap_triangles": len(cap_triangles),
    }
    return result, info
