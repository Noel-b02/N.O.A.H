"""Mesh tool for models the user brings to Noah (STL, OBJ, 3MF, GLB, PLY).

One script, a few sub-commands, each printing one line of JSON on stdout:

  import  <source> <work.ply> <view.glb>
  inspect <work.ply>
  op      <in.ply> <out.ply> <view.glb> <operation> [key=value ...]
  view    <work.ply> <view.glb>
  picture <work.ply> <out.png>   (a plain picture of the model, for something that looks at it)
  export  <work.ply> <out.stl|obj|3mf|ply|glb> [scale=<factor>]
  explode <work.ply> <view.glb> [amount=<0.1-2>]   (an exploded view: each separate piece pulled out from the middle)

The "work" mesh is the source of truth: a PLY in the model's own coordinates,
treated as millimetres with Z up (what STL files and slicers use). The .glb is
only for the viewer, so it is turned Y-up and scaled to metres.

Nothing here overwrites its input. A failed step leaves the old files alone.
"""
import json
import os
import sys

import numpy as np
import trimesh

import mesh_parts

AXES = {"x": 0, "y": 1, "z": 2}
REBUILD_RESOLUTION = 200   # voxels along the longest side when rebuilding a solid


class ToolError(Exception):
    pass


def load_any(path):
    """Loads a mesh file as one Trimesh, however the file is organised."""
    loaded = trimesh.load(path)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ToolError("That file doesn't contain a 3D mesh I can read.")
    return loaded


def clean(mesh):
    """Merges duplicate vertices and drops empty triangles, the usual STL clean-up."""
    mesh = mesh.copy()
    before = len(mesh.faces)
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        raise ToolError("That mesh has no usable triangles.")
    return mesh, before - len(mesh.faces)


def describe(mesh):
    lo, hi = mesh.bounds
    watertight = bool(mesh.is_watertight)
    info = {
        "extents": [round(float(v), 3) for v in (hi - lo)],
        "min": [round(float(v), 3) for v in lo],
        "max": [round(float(v), 3) for v in hi],
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": watertight,
        "pieces": int(mesh.body_count),
        "volume_cm3": round(abs(float(mesh.volume)) / 1000.0, 3) if watertight else None,
    }
    return info


def write_plain_view(mesh, glb_path):
    """One plain mesh, Z-up millimetres -> Y-up metres."""
    view = mesh.copy()
    view.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    view.apply_scale(0.001)
    view.export(glb_path)


EXPLODE_COLOURS = [
    (88, 166, 255), (255, 159, 67), (72, 207, 173), (237, 85, 101), (160, 137, 255),
    (255, 206, 84), (79, 193, 233), (236, 135, 192), (160, 212, 104), (172, 146, 236),
]
EXPLODE_MAX_PIECES = 300   # past this the smallest bits are left out of the exploded view only


def write_exploded(mesh, glb_path, amount=0.6):
    """An exploded view for the viewer: every separate piece moved straight out from the middle of the
    whole model by `amount` times its own distance from the middle, each in its own colour. The model
    itself is untouched; this only writes a picture-file for looking at."""
    pieces = mesh.split(only_watertight=False)
    if len(pieces) < 2:
        raise ToolError("This model is one single piece, so there is nothing to pull apart.")
    pieces = sorted(pieces, key=lambda p: -len(p.faces))[:EXPLODE_MAX_PIECES]
    lo, hi = mesh.bounds
    centre = (lo + hi) / 2.0
    size = float(np.linalg.norm(hi - lo)) or 1.0
    moved = []
    for i, piece in enumerate(pieces):
        piece = piece.copy()
        middle = piece.bounds.mean(axis=0)
        direction = middle - centre
        if np.linalg.norm(direction) < size * 1e-4:
            direction = np.array([0.0, 0.0, size * 0.25])      # a piece right in the middle lifts straight up
        piece.apply_translation(direction * amount)
        piece.visual.face_colors = np.tile(np.array(EXPLODE_COLOURS[i % len(EXPLODE_COLOURS)] + (255,), dtype=np.uint8), (len(piece.faces), 1))
        moved.append(piece)
    os.makedirs(os.path.dirname(os.path.abspath(glb_path)), exist_ok=True)
    write_plain_view(trimesh.util.concatenate(moved), glb_path)
    return {"pieces": len(pieces)}


def write_view(work_path, glb_path):
    """The viewer copy of a saved work mesh, with one material per part (see mesh_parts.py) so the
    page can light a part up on hover, and the list of parts beside it. Worked out from the file,
    not the mesh in memory, so the part ids match what a later edit finds when it loads the same file.
    If splitting into parts ever fails, the plain mesh is written instead: opening and editing a model
    must not depend on it."""
    os.makedirs(os.path.dirname(os.path.abspath(glb_path)), exist_ok=True)
    mesh = trimesh.load(work_path)
    parts_file = glb_path + ".parts.json"
    try:
        mesh_parts.write_parts_view(mesh, glb_path, parts_file)
    except Exception:
        if os.path.exists(parts_file):
            os.remove(parts_file)
        write_plain_view(mesh, glb_path)


def _render_panel(mesh, az, el, size, samples=700000):
    """One shaded picture of a mesh as a size x size greyscale array.

    No GPU or window needed: points are scattered over the surface, shaded by
    which way they face, and the nearest one wins each pixel.
    """
    points, face_index = trimesh.sample.sample_surface(mesh, samples)
    normals = mesh.face_normals[face_index]
    points = points - mesh.bounds.mean(axis=0)
    a, e = np.radians(az), np.radians(el)
    toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    up = np.array([0.0, 1.0, 0.0]) if abs(toward[2]) > 0.98 else np.array([0.0, 0.0, 1.0])
    right = np.cross(up, toward)
    right /= np.linalg.norm(right)
    above = np.cross(toward, right)
    x, y, depth = points @ right, points @ above, points @ toward
    light = toward + 0.6 * right + 0.8 * above
    light /= np.linalg.norm(light)
    shade = np.abs(normals @ light)                  # two-sided: scans often have flipped faces
    grey = (70 + 170 * shade).clip(0, 255).astype(np.uint8)
    scale = size * 0.45 / max(float(np.abs(x).max()), float(np.abs(y).max()), 1e-6)
    col = (x * scale + size / 2).astype(int)
    row = (size / 2 - y * scale).astype(int)
    # Each point covers a 2x2 patch so the surface has no gaps; far points first so near ones overwrite them.
    cols = np.concatenate([col + dx for dx in (0, 1) for _ in (0, 1)])
    rows = np.concatenate([row + dy for _ in (0, 1) for dy in (0, 1)])
    depths = np.tile(depth, 4)
    greys = np.tile(grey, 4)
    keep = (cols >= 0) & (cols < size) & (rows >= 0) & (rows < size)
    cols, rows, depths, greys = cols[keep], rows[keep], depths[keep], greys[keep]
    order = np.argsort(depths)
    image = np.full((size, size), 255, dtype=np.uint8)
    image[rows[order], cols[order]] = greys[order]
    return image


def write_picture(mesh, png_path, size=448):
    """Two views side by side: the whole file, then its biggest single part close up.

    A file from a model site is often a whole print plate with the parts laid out
    apart, so the whole-file view alone can make the real subject tiny.
    """
    from PIL import Image
    panels = [_render_panel(mesh, 40, 28, size)]
    pieces = mesh.split(only_watertight=False)
    if len(pieces) > 1:
        biggest = max(pieces, key=lambda p: len(p.faces))
        panels.append(_render_panel(biggest, 40, 28, size))
    else:
        panels.append(_render_panel(mesh, 0, 90, size))   # from straight above
    image = Image.fromarray(np.hstack(panels), mode="L")
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    image.save(png_path)
    return {"panels": len(panels), "pieces": len(pieces)}


def save_work(mesh, ply_path):
    os.makedirs(os.path.dirname(os.path.abspath(ply_path)), exist_ok=True)
    mesh.export(ply_path)


def about(mesh, axis_index, where):
    """A point on the bounding box to scale/rotate about: 'min' or 'center' per axis."""
    lo, hi = mesh.bounds
    return lo[axis_index] if where == "min" else (lo[axis_index] + hi[axis_index]) / 2.0


def pick_axis(mesh, name):
    """'long' means whichever of X/Y is the longer one."""
    if name == "long":
        ext = mesh.extents
        return 0 if ext[0] >= ext[1] else 1
    if name not in AXES:
        raise ToolError(f"Unknown direction '{name}'.")
    return AXES[name]


def scale_about(mesh, factors, origin):
    m = np.eye(4)
    for i in range(3):
        m[i, i] = factors[i]
        m[i, 3] = origin[i] * (1 - factors[i])
    mesh.apply_transform(m)
    return mesh


def op_scale_axis(mesh, p):
    i = pick_axis(mesh, p["axis"])
    value = float(p["value"])
    mode = p.get("mode", "set")
    current = float(mesh.extents[i])
    if current <= 0:
        raise ToolError("The model has no size in that direction.")
    if mode == "set":
        factor = value / current
    elif mode == "add":
        factor = (current + value) / current
    elif mode == "percent":
        factor = (100.0 + value) / 100.0
    else:
        raise ToolError(f"Unknown scale mode '{mode}'.")
    if factor <= 0.01 or factor > 100:
        raise ToolError("That would make the model less than 1% or more than 100 times its size in that direction.")
    factors = [1.0, 1.0, 1.0]
    factors[i] = factor
    # Height grows upward from the bed; the other two grow around the middle.
    origin = [about(mesh, k, "min" if (k == 2) else "center") for k in range(3)]
    scale_about(mesh, factors, origin)
    return f"{'xyz'[i].upper()} is now {mesh.extents[i]:.1f} mm"


def op_scale_factor(mesh, p):
    factor = float(p["factor"])
    if factor <= 0.01 or factor > 100:
        raise ToolError("That scale is out of range.")
    origin = [about(mesh, k, "min" if (k == 2) else "center") for k in range(3)]
    scale_about(mesh, [factor] * 3, origin)
    return f"scaled to {factor:g}x"


def op_scale_largest(mesh, p):
    target = float(p["mm"])
    largest = float(max(mesh.extents))
    if largest <= 0 or target <= 0:
        raise ToolError("That size doesn't work.")
    return op_scale_factor(mesh, {"factor": target / largest})


def op_scale_diameter(mesh, p):
    """Sets the diameter of a round part (a spacer, a ring, a tube) and keeps its length.

    The round cross-section is the two sides closest in size, so it works whichever
    way the part lies. A part that isn't round has no one diameter, so that is refused.
    """
    target = float(p["mm"])
    if target <= 0:
        raise ToolError("That size doesn't work.")
    parts = int(mesh.body_count)
    if parts > 1:
        raise ToolError(f"This file is made of {parts} separate pieces, so there's no single diameter. Cut or split it down to the one part first, or say which size you mean, like \"make it 10mm wide\".")
    ex = [float(v) for v in mesh.extents]
    pairs = [(abs(ex[a] - ex[b]), a, b) for a, b in ((0, 1), (0, 2), (1, 2))]
    gap, a, b = min(pairs)
    widest = max(ex[a], ex[b])
    if widest <= 0 or gap > 0.3 * widest:
        raise ToolError("It isn't round, so it has no single diameter. Say which size you mean, like \"make the width 10mm\".")
    factor = target / widest
    if factor <= 0.01 or factor > 100:
        raise ToolError("That scale is out of range.")
    origin = [about(mesh, k, "min" if (k == 2) else "center") for k in range(3)]
    scale_about(mesh, [factor if k in (a, b) else 1.0 for k in range(3)], origin)
    return f"set its diameter to {target:g} mm (was {widest:.1f}), keeping the {'XYZ'[3 - a - b]} length the same"


def op_mirror(mesh, p):
    i = pick_axis(mesh, p["axis"])
    normal = [0, 0, 0]
    normal[i] = 1
    mesh.apply_transform(trimesh.transformations.reflection_matrix(mesh.bounding_box.centroid, normal))
    return f"mirrored along {'xyz'[i].upper()}"


def op_rotate(mesh, p):
    i = pick_axis(mesh, p["axis"])
    degrees = float(p["degrees"])
    axis = [0, 0, 0]
    axis[i] = 1
    lo, _ = mesh.bounds
    centre = mesh.bounding_box.centroid
    old_floor = float(lo[2])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(degrees), axis, centre))
    # Rotating should not lift or sink the model: keep it where it stood.
    new_lo, new_hi = mesh.bounds
    mesh.apply_translation([0, 0, old_floor - float(new_lo[2])])
    return f"rotated {degrees:g} degrees around {'xyz'[i].upper()}"


def op_bed(mesh, p):
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    return "placed on the bed, centred"


def op_simplify(mesh, p):
    percent = float(p["percent"])
    target = max(4, int(len(mesh.faces) * percent / 100.0))
    if target >= len(mesh.faces):
        raise ToolError("It doesn't have that many triangles to remove.")
    return mesh.simplify_quadric_decimation(face_count=target), f"simplified to {target:,} triangles"


def lossless_repair(mesh):
    """Fixes what can be fixed without changing the shape or dropping anything.

    Unlike the print pipeline's repair script (made for generated figures, and
    happy to throw away pieces that are not joined to the main body), this
    keeps every piece: a downloaded model may well be several parts.
    """
    fixed = mesh.copy()
    fixed.merge_vertices()
    fixed.update_faces(fixed.nondegenerate_faces())
    fixed.update_faces(fixed.unique_faces())
    fixed.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(fixed)
    trimesh.repair.fix_inversion(fixed)
    trimesh.repair.fix_normals(fixed)
    trimesh.repair.fill_holes(fixed)
    return fixed


def rebuild_solid(mesh):
    """Last resort: voxelise and rebuild the surface. Always closed, but fine detail is lost."""
    largest = float(max(mesh.extents))
    if largest <= 0:
        raise ToolError("That mesh has no size.")
    solid = mesh.voxelized(pitch=largest / REBUILD_RESOLUTION).fill()
    rebuilt = solid.marching_cubes
    # marching_cubes hands back voxel-grid units; put it back where the model was, in its own units.
    if float(max(rebuilt.extents)) < largest * 0.5 or float(max(rebuilt.extents)) > largest * 2:
        rebuilt.apply_transform(solid.transform)
    if len(rebuilt.faces) == 0:
        raise ToolError("I couldn't rebuild that mesh.")
    trimesh.repair.fix_normals(rebuilt)
    return rebuilt


def op_repair(mesh, p):
    before = describe(mesh)
    fixed = lossless_repair(mesh)
    if fixed.is_watertight:
        parts = f", {before['pieces']} pieces kept" if before["pieces"] > 1 else ""
        return fixed, ("it was already solid; tidied it up" if before["watertight"] else "closed the holes, fixed the surface direction") + parts
    return fixed, ("closed what I could without changing the shape, but it still isn't a closed solid. "
                   "Say \"rebuild it as a solid\" if you need that; it fixes it but loses fine detail")


def op_rebuild(mesh, p):
    return rebuild_solid(mesh), "rebuilt the surface as a solid (fine detail is slightly softened)"


def manifold_of(mesh):
    import manifold3d
    m = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
        tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
    ))
    if m.status() != manifold3d.Error.NoError or m.is_empty():
        return None
    return m


def from_manifold(m):
    out = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(out.vert_properties)[:, :3], faces=np.asarray(out.tri_verts), process=False)


def solid_for_cutting(mesh):
    """Cutting needs a closed, solid mesh. Try a lossless repair if it isn't one."""
    m = manifold_of(mesh)
    if m is not None:
        return mesh, m, ""
    fixed = lossless_repair(mesh)
    m = manifold_of(fixed)
    if m is not None:
        return fixed, m, " (I closed the holes first so it could be cut)"
    raise ToolError("I can't cut this one because it isn't a closed solid and closing the holes didn't fix it. "
                    "Say \"rebuild it as a solid\" first (it loses a little fine detail), then ask again.")


def cut_position(mesh, i, p):
    lo, hi = mesh.bounds
    size = float(hi[i] - lo[i])
    if "fraction" in p:
        return float(lo[i]) + size * float(p["fraction"])
    distance = float(p["distance"])
    return float(lo[i]) + distance if p.get("from", "min") == "min" else float(hi[i]) - distance


def op_cut(mesh, p):
    i = pick_axis(mesh, p["axis"])
    at = cut_position(mesh, i, p)
    lo, hi = mesh.bounds
    if not (lo[i] + 0.01 < at < hi[i] - 0.01):
        raise ToolError("That cut would be outside the model.")
    keep = p.get("keep", "below")
    mesh, m, note = solid_for_cutting(mesh)
    normal = [0.0, 0.0, 0.0]
    normal[i] = 1.0 if keep == "above" else -1.0
    # trim_by_plane keeps what lies in the direction of the normal.
    offset = at if keep == "above" else -at
    cut = m.trim_by_plane(normal, offset)
    if cut.is_empty():
        raise ToolError("Nothing would be left after that cut.")
    return from_manifold(cut), f"kept the {keep} part, cut at {'xyz'[i].upper()} = {at:.1f} mm{note}"


def op_flatten_bottom(mesh, p):
    """Slices a sliver off the bottom so the model has a flat face to sit on."""
    lo, hi = mesh.bounds
    floor = float(lo[2])
    depth = max(0.4, 0.015 * float(hi[2] - lo[2]))
    cut, note = op_cut(mesh, {"axis": "z", "distance": depth, "from": "min", "keep": "above"})
    cut.apply_translation([0, 0, floor - float(cut.bounds[0][2])])
    return cut, f"took {depth:.1f} mm off the bottom to make it flat"


def op_split(mesh, p):
    """Cuts in two and lays the halves out side by side, cut faces down, ready to print."""
    i = pick_axis(mesh, p["axis"])
    at = cut_position(mesh, i, {"fraction": p.get("fraction", 0.5)})
    mesh, m, note = solid_for_cutting(mesh)
    normal = [0.0, 0.0, 0.0]
    normal[i] = 1.0
    top = m.trim_by_plane(normal, at)
    normal[i] = -1.0
    bottom = m.trim_by_plane(normal, -at)
    if top.is_empty() or bottom.is_empty():
        raise ToolError("That cut would leave nothing on one side.")
    a, b = from_manifold(bottom), from_manifold(top)
    gap = 10.0
    if i == 2:
        # The top half goes upside down so its flat cut face sits on the bed.
        b.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0], b.bounding_box.centroid))
        for half in (a, b):
            half.apply_translation([0, 0, -float(half.bounds[0][2])])
        b.apply_translation([float(a.bounds[1][0] - b.bounds[0][0]) + gap, 0, 0])
    else:
        j = 0 if i != 0 else 1
        step = [0.0, 0.0, 0.0]
        step[i] = float(a.bounds[1][i] - b.bounds[0][i]) + gap
        b.apply_translation(step)
    both = trimesh.util.concatenate([a, b])
    return both, f"split into two halves, laid out side by side{note}"


def _rotation_to(d):
    z = np.array([0.0, 0.0, 1.0])
    d = np.asarray(d, dtype=float)
    if np.allclose(d, z):
        return np.eye(4)
    if np.allclose(d, -z):
        return trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    return trimesh.geometry.align_vectors(z, d)


def cylinder_cutter(radius, length, start, direction):
    """A solid cylinder starting at `start` and running `length` along `direction`, ready to cut with."""
    cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=64)
    cyl.apply_transform(_rotation_to(direction))
    cyl.apply_translation(np.asarray(start, dtype=float) + np.asarray(direction, dtype=float) * length / 2.0)
    return manifold_of(cyl)


def op_hole(mesh, p):
    """Drills a round hole in the middle of the model, or of each picked face, section or piece."""
    mm = float(p["mm"])
    if mm < 0.2:
        raise ToolError("That hole is under 0.2 mm across, which is too small to cut or print.")
    depth = float(p["depth"]) if "depth" in p else None
    if depth is not None and depth <= 0:
        raise ToolError("A hole needs a depth above 0.")
    try:
        specs = mesh_parts.hole_specs(mesh, p)              # worked out on the model as it is now
    except mesh_parts.PartError as e:
        raise ToolError(str(e))
    mesh, m, note = solid_for_cutting(mesh)
    notes = []
    for s in specs:
        if mm >= 0.98 * s["width"]:
            raise ToolError(f"A {mm:g} mm hole is as wide as {s['label']} ({s['width']:.1f} mm across), so nothing would be left around it.")
        through = depth is None or depth >= s["extent"] - 0.05
        length = s["extent"] + 1.0 if through else depth + 0.5
        cutter = cylinder_cutter(mm / 2.0, length, s["point"] - s["dir"] * 0.5, s["dir"])
        if cutter is None:
            raise ToolError("I couldn't build that hole.")
        before = m.volume()
        m = m - cutter
        if m.is_empty():
            raise ToolError("That hole would leave nothing of the model.")
        if before - m.volume() < 0.05 * np.pi * (mm / 2.0) ** 2:
            raise ToolError(f"There's nothing to cut at {s['label']}: it's already open there, or the hole would miss the model. "
                            "To widen an opening that's already there, pick it and say its diameter.")
        how = "right through" if through else f"{depth:g} mm deep into"
        notes.append(f"cut a {mm:g} mm hole {how} {s['label']}")
    return from_manifold(m), "; ".join(notes) + note


def _basis_for(d):
    """Two unit vectors across a direction, lined up with the model's axes when the direction is one."""
    d = np.asarray(d, dtype=float)
    k = int(np.argmax(np.abs(d)))
    if abs(d[k]) > 0.999:
        a = np.array([[0, 1, 0], [1, 0, 0], [1, 0, 0]][k], dtype=float)
        b = np.array([[0, 0, 1], [0, 0, 1], [0, 1, 0]][k], dtype=float)
        return a, b
    a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    return a, np.cross(d, a)


def _side_word(out):
    k = int(np.argmax(np.abs(out)))
    if abs(out[k]) < 0.999:
        return "that face"
    return {(0, 1): "the right", (0, -1): "the left", (1, 1): "the back", (1, -1): "the front", (2, 1): "the top", (2, -1): "the bottom"}[(k, 1 if out[k] > 0 else -1)]


def op_add(mesh, p):
    """Joins a simple solid (block, cylinder or ball) onto the middle of a side, or of each picked face, section or piece."""
    import manifold3d
    shape = p["shape"]
    try:
        specs = mesh_parts.hole_specs(mesh, p)              # the same "middle of ..." spots a hole goes
    except mesh_parts.PartError as e:
        raise ToolError(str(e))

    def num(key):
        v = float(p[key])
        if not (0.1 <= v <= 5000):
            raise ToolError("Sizes have to be between 0.1 mm and 5000 mm.")
        return v
    if shape == "box":
        A, B, C = num("a"), num("b"), num("c")
        desc = f"{A:g} × {B:g} mm block sticking out {C:g} mm"
    elif shape == "cylinder":
        D, H = num("d"), num("h")
        desc = f"{D:g} mm wide, {H:g} mm tall cylinder"
    elif shape == "sphere":
        D = num("d")
        desc = f"{D:g} mm ball"
    else:
        raise ToolError(f"I can add a block, a cylinder or a ball, not a {shape}.")

    mesh, m, note = solid_for_cutting(mesh)
    before = len(m.decompose())
    notes = []
    for s in specs:
        out = -np.asarray(s["dir"], dtype=float)
        point = np.asarray(s["point"], dtype=float)
        if shape == "box":
            a, b = _basis_for(out)
            embed = min(0.5, C / 2.0)
            R = np.stack([a, b, out], axis=1)
            t = point + out * ((C - embed) / 2.0)             # C sticks out past the face; the embed is extra, buried in the model
            piece = manifold3d.Manifold.cube([A, B, C + embed], True).transform(np.hstack([R, t[:, None]]))
        elif shape == "cylinder":
            embed = min(0.5, H / 2.0)
            piece = cylinder_cutter(D / 2.0, H + embed, point - out * embed, out)
        else:
            embed = min(1.0, D * 0.15)
            piece = manifold3d.Manifold.sphere(D / 2.0, 48).translate((point + out * (D / 2.0 - embed)).tolist())
        if piece is None:
            raise ToolError("I couldn't build that shape.")
        m = m + piece
        notes.append(f"added a {desc} centred on {_side_word(out)} of {s['label'].replace('the middle of ', '')}")
    if len(m.decompose()) > before:
        raise ToolError("That would float free of the model: there's nothing at the middle of that side to attach it to (for example an open ring). "
                        "Pick the flat face or piece you want it on, then say it again.")
    return from_manifold(m), "; ".join(notes) + note


MAX_ROUND_FACES = 12000


def drop_slivers(m):
    """Growing a shape back can leave specks with no volume; take them out so they don't show up as pieces."""
    import manifold3d
    parts = m.decompose()
    keep = [c for c in parts if c.volume() > 1e-3]
    if len(keep) == len(parts) or not keep:
        return m
    return manifold3d.Manifold.compose(keep)


def _rounded_solid(mesh, r, label):
    """Rounds the outside edges and corners of one closed solid by radius r: shrink it by a ball of that
    radius, then grow it back, which leaves flat faces exactly flat. Inside corners stay sharp."""
    import manifold3d
    if len(mesh.faces) > MAX_ROUND_FACES:
        raise ToolError(f"{label.capitalize()} has {len(mesh.faces):,} faces, which is too detailed to round in a sensible time (the limit is {MAX_ROUND_FACES:,}). "
                        "Say \"simplify it\" first, then ask again.")
    mesh, m, note = solid_for_cutting(mesh)
    segs = 16 if len(mesh.faces) <= 6000 else 12
    ball = manifold3d.Manifold.sphere(r, segs)
    lo, hi = mesh.bounds
    thinnest = float(min(hi - lo))
    eroded = m.minkowski_difference(ball)
    if eroded.is_empty():
        raise ToolError(f"A {r:g} mm radius is too big for {label}: it's only {thinnest:.1f} mm across at its thinnest. Try {max(thinnest / 2.0 * 0.8, 0.2):.1f} mm or less.")
    if len(eroded.decompose()) != len(m.decompose()):
        raise ToolError(f"A {r:g} mm radius would eat thin parts of {label} away (anything under {2 * r:g} mm thick). Try a smaller radius.")
    # Growing it back leaves thousands of slivers; merging the ones within a hair of each other keeps the
    # surface closed through the clean-up every edit gets (which would otherwise tear it open) and cuts the face count.
    out = drop_slivers(eroded.minkowski_sum(ball)).simplify(max(0.002, r * 0.002))
    lost = 1.0 - out.volume() / max(m.volume(), 1e-9)
    if lost > 0.4:
        raise ToolError(f"A {r:g} mm radius would remove {lost * 100:.0f}% of {label}. Try a smaller radius.")
    return out, note


def op_round(mesh, p):
    """Rounds the outside edges of the whole model, or of each picked piece."""
    r = float(p["mm"])
    if not (0.1 <= r <= 500):
        raise ToolError("The rounding radius has to be between 0.1 mm and 500 mm.")
    try:
        targets = mesh_parts.piece_targets(mesh, p)
    except mesh_parts.PartError as e:
        raise ToolError(str(e))
    if targets is None:
        out, note = _rounded_solid(mesh, r, "the model")
        return from_manifold(out), f"rounded the outside edges and corners with a {r:g} mm radius (inside corners stay sharp){note}"
    keep = np.ones(len(mesh.faces), dtype=bool)
    parts = []
    for label, idx in targets:
        sub, _ = mesh_parts.submesh(mesh, idx)
        out, _ = _rounded_solid(sub, r, label)
        parts.append(from_manifold(out))
        keep[idx] = False
    rest = []
    if keep.any():
        rest_mesh = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces[keep], process=False)
        rest_mesh.remove_unreferenced_vertices()
        rest = [rest_mesh]
    names = "; ".join(sorted({t[0] for t in targets}))
    return trimesh.util.concatenate(rest + parts), f"rounded the outside edges of {names} with a {r:g} mm radius (inside corners stay sharp)"


# What a picked part can be given: the same operations, run on that part alone (see mesh_parts.apply_part_op).
PART_OPS = {"scale-axis": op_scale_axis, "scale-factor": op_scale_factor, "scale-largest": op_scale_largest, "scale-diameter": op_scale_diameter}


def apply_op(mesh, name, p):
    note = None
    if name == "part-op":
        try:
            note = mesh_parts.apply_part_op(mesh, p, PART_OPS)
        except mesh_parts.PartError as e:
            raise ToolError(str(e))
    elif name in ("match-diameter", "gap"):
        try:
            note = mesh_parts.apply_relation(mesh, {"kind": name, **p})
        except mesh_parts.PartError as e:
            raise ToolError(str(e))
    elif name == "scale-axis":
        note = op_scale_axis(mesh, p)
    elif name == "scale-factor":
        note = op_scale_factor(mesh, p)
    elif name == "scale-largest":
        note = op_scale_largest(mesh, p)
    elif name == "scale-diameter":
        note = op_scale_diameter(mesh, p)
    elif name == "mirror":
        note = op_mirror(mesh, p)
    elif name == "rotate":
        note = op_rotate(mesh, p)
    elif name == "bed":
        note = op_bed(mesh, p)
    elif name == "simplify":
        mesh, note = op_simplify(mesh, p)
    elif name == "repair":
        mesh, note = op_repair(mesh, p)
    elif name == "rebuild":
        mesh, note = op_rebuild(mesh, p)
    elif name == "cut":
        mesh, note = op_cut(mesh, p)
    elif name == "hole":
        mesh, note = op_hole(mesh, p)
    elif name == "add":
        mesh, note = op_add(mesh, p)
    elif name == "round":
        mesh, note = op_round(mesh, p)
    elif name == "split":
        mesh, note = op_split(mesh, p)
    elif name == "flatten-bottom":
        mesh, note = op_flatten_bottom(mesh, p)
    else:
        raise ToolError(f"Unknown operation '{name}'.")
    return mesh, note


def parse_pairs(items):
    out = {}
    for item in items:
        if "=" not in item:
            raise ToolError(f"Bad option '{item}'.")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def main(argv):
    cmd = argv[1]

    if cmd == "import":
        src, work, view = argv[2:5]
        mesh = load_any(src)
        mesh, dropped = clean(mesh)
        # The file may have had faces that were not triangles, or loose vertices; this is the state we keep.
        save_work(mesh, work)
        write_view(work, view)
        info = describe(mesh)
        info["degenerate_removed"] = int(dropped)
        return {"ok": True, "info": info}

    if cmd == "inspect":
        mesh = trimesh.load(argv[2])
        return {"ok": True, "info": describe(mesh)}

    if cmd == "view":
        write_view(argv[2], argv[3])
        return {"ok": True}

    if cmd == "explode":
        params = parse_pairs(argv[4:])
        amount = max(0.1, min(2.0, float(params.get("amount", 0.6))))
        return {"ok": True, **write_exploded(trimesh.load(argv[2]), argv[3], amount)}

    if cmd == "picture":
        mesh = load_any(argv[2])
        return {"ok": True, **write_picture(mesh, argv[3])}

    if cmd == "op":
        src, dst, view, name = argv[2:6]
        params = parse_pairs(argv[6:])
        mesh = trimesh.load(src)
        mesh, note = apply_op(mesh, name, params)
        mesh, _ = clean(mesh)
        save_work(mesh, dst)
        if view != "-":                      # "-": the caller only wants the mesh, not a viewer copy
            write_view(dst, view)
        return {"ok": True, "note": note, "info": describe(mesh)}

    if cmd == "export":
        src, dst = argv[2:4]
        params = parse_pairs(argv[4:])
        mesh = trimesh.load(src)
        if "scale" in params:
            mesh.apply_scale(float(params["scale"]))
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        mesh.export(dst)
        return {"ok": True}

    raise ToolError(f"Unknown command '{cmd}'.")


if __name__ == "__main__":
    try:
        result = main(sys.argv)
        print(json.dumps(result))
    except ToolError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        sys.exit(1)
    except Exception as e:  # anything unexpected: still one line of JSON for the caller
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        sys.exit(1)
