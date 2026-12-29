#!/usr/bin/env python3
import os
import struct
import sys

import numpy as np


def uv_sphere(radius, segments, rings):
    def vertex(ring, segment):
        theta = np.pi * ring / rings
        phi = 2.0 * np.pi * (segment % segments) / segments
        return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]) * radius

    triangles = []
    for ring in range(rings):
        for segment in range(segments):
            a, b, c, d = vertex(ring, segment), vertex(ring, segment + 1), vertex(ring + 1, segment + 1), vertex(ring + 1, segment)
            if ring > 0:
                triangles.append((a, d, b))
            if ring < rings - 1:
                triangles.append((b, d, c))
    return np.array(triangles)


def torus(major_radius, minor_radius, major_segments, minor_segments):
    def point(i, j):
        u = 2.0 * np.pi * (i % major_segments) / major_segments
        w = 2.0 * np.pi * (j % minor_segments) / minor_segments
        ring = major_radius + minor_radius * np.cos(w)
        return np.array([ring * np.cos(u), ring * np.sin(u), minor_radius * np.sin(w)])

    triangles = []
    for i in range(major_segments):
        for j in range(minor_segments):
            a, b, c, d = point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)
            triangles += [(a, b, c), (a, c, d)]
    return np.array(triangles)


def box(lo, hi, inward=False):
    lo, hi = np.array(lo, float), np.array(hi, float)
    corners = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    triangles = []
    for a, b, c, d in faces:
        triangles += [(corners[a], corners[b], corners[c]), (corners[a], corners[c], corners[d])]
    triangles = np.array(triangles)
    return triangles[:, ::-1] if inward else triangles


def outward(triangles):
    volume = np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6.0
    return triangles if volume > 0 else triangles[:, ::-1]


def write_binary_stl(path, triangles, name):
    with open(path, "wb") as f:
        f.write(name.encode("ascii").ljust(80, b" "))
        f.write(struct.pack("<I", len(triangles)))
        for t in triangles:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            length = np.linalg.norm(n)
            n = n / length if length > 0 else n
            f.write(struct.pack("<12fH", *n, *t.reshape(-1), 0))


def sample_meshes():
    return {
        "Sphere": outward(uv_sphere(1.5, 32, 16)),
        "Torus": outward(torus(1.2, 0.5, 48, 16)),
        "Cube": np.concatenate([box((0, 0, 0), (2, 2, 2)), box((0.5, 0.5, 0.5), (1.5, 1.5, 1.5), inward=True)]),
    }


def main(argv):
    if len(argv) != 2:
        print("usage: make_sample_meshes.py <output folder>")
        return 1
    os.makedirs(argv[1], exist_ok=True)
    for name, triangles in sample_meshes().items():
        path = os.path.join(argv[1], name + ".stl")
        write_binary_stl(path, triangles, "solid " + name)
        print("%s: %d triangles" % (path, len(triangles)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
