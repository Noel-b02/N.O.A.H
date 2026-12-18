"""Splits a mesh into parts a person can point at, and edits one part at a time.

A "part" is one of two things, and the viewer lets you pick either:

  * a separate PIECE of the file (a print plate holds many), or
  * a smooth PATCH of one piece: a flat wall, a round section, a bore, an end cap.
    Patches are cut wherever the surface turns sharply (SHARP_DEGREES).

Every part gets its own material in the viewer file, so the page can light one up
on hover without asking the server anything. The same split is worked out again
here when an edit names a part, from the same mesh file, so the ids line up.

A model with no sharp edges (a scan, an organic shape) has no meaningful patches,
so it is offered as whole pieces only.
"""
import heapq
import json
import math
from collections import defaultdict

import numpy as np
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components

SHARP_DEGREES = 35.0     # a crease sharper than this separates two patches
MAX_PARTS = 250          # each part costs a material in the viewer
SMALL_PATCH = 0.004      # a patch under this share of its piece is folded into its neighbour
MAX_PATCHES = 60000      # more than this and the surface is too noisy to split: pieces only


class PartError(Exception):
    pass


def _components(count, pairs):
    if len(pairs) == 0:
        return np.arange(count)
    graph = sparse.coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    return connected_components(graph, directed=False)[1]


class Parts:
    """The result of splitting one mesh."""

    def __init__(self, labels, piece_of_face, parts, pieces):
        self.labels = labels                  # part id of every face
        self.piece_of_face = piece_of_face    # piece id of every face (-1: not in any one piece)
        self.parts = parts                    # list of dicts, by id
        self.pieces = pieces                  # list of dicts, by id

    def faces_of_part(self, part_id):
        return np.nonzero(self.labels == part_id)[0]

    def faces_of_piece(self, piece_id):
        return np.nonzero(self.piece_of_face == piece_id)[0]

    def to_json(self, face_count):
        return {"version": 1, "faces": int(face_count), "parts": self.parts, "pieces": self.pieces}


def _merge_small(patch, adjacency, area, count, piece_area_of_patch, first_face):
    """Folds small patches into the neighbour they share the most edge with, smallest first."""
    limit = np.maximum(SMALL_PATCH * piece_area_of_patch, 1e-12)
    cross = adjacency[patch[adjacency[:, 0]] != patch[adjacency[:, 1]]]
    nbr = [defaultdict(int) for _ in range(count)]
    for a, b in zip(patch[cross[:, 0]].tolist(), patch[cross[:, 1]].tolist()):
        nbr[a][b] += 1
        nbr[b][a] += 1

    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cur = area.astype(float).copy()
    heap = [(cur[i] / limit[i], int(first_face[i]), i) for i in range(count)]
    heapq.heapify(heap)
    while heap:
        ratio, _, i = heapq.heappop(heap)
        if parent[i] != i or abs(cur[i] / limit[i] - ratio) > 1e-9:
            continue                                    # out of date
        if ratio >= 1.0:
            break
        if not nbr[i]:
            continue                                    # alone in its piece: nothing to fold into
        j = max(nbr[i], key=lambda k: (nbr[i][k], cur[k], -k))
        for k, c in nbr[i].items():
            if k == j:
                continue
            nbr[j][k] += c
            nbr[k][j] += c
            del nbr[k][i]
        del nbr[j][i]
        nbr[i] = defaultdict(int)
        parent[i] = j
        cur[j] += cur[i]
        heapq.heappush(heap, (cur[j] / limit[j], int(first_face[j]), j))
    return np.array([find(i) for i in range(count)]), cur


def find_parts(mesh):
    n = len(mesh.faces)
    adjacency = np.asarray(mesh.face_adjacency)
    piece_raw = _components(n, adjacency)
    smooth = adjacency[np.asarray(mesh.face_adjacency_angles) < math.radians(SHARP_DEGREES)] if len(adjacency) else adjacency
    patch = _components(n, smooth)
    count = int(patch.max()) + 1
    if count > MAX_PATCHES:
        patch, count = piece_raw.copy(), int(piece_raw.max()) + 1     # organic surface: pieces only

    area = np.asarray(mesh.area_faces, dtype=float)
    patch_area = np.bincount(patch, weights=area, minlength=count)
    piece_area = np.bincount(piece_raw, weights=area)
    first_face = np.full(count, n)
    np.minimum.at(first_face, patch, np.arange(n))
    piece_of_patch = piece_raw[first_face]

    root_of, merged_area = _merge_small(patch, adjacency, patch_area, count, piece_area[piece_of_patch], first_face)
    roots = sorted(set(root_of.tolist()), key=lambda r: (-merged_area[r], int(first_face[r])))

    # Too many for the viewer (a plate of small separate pieces): the smallest whole pieces become one
    # "small parts" group first, so the big pieces keep their patches; only then are patches given up.
    small_group = None
    if len(roots) > MAX_PARTS:
        piece_of_root = {r: int(piece_raw[first_face[r]]) for r in roots}
        per_piece = defaultdict(int)
        for r in roots:
            per_piece[piece_of_root[r]] += 1
        ascending = list(reversed(roots))
        singles = [r for r in ascending if per_piece[piece_of_root[r]] == 1]
        # Patches of a bigger piece go last, smallest-compared-to-their-own-piece first, so each keeps its main surfaces.
        others = sorted((r for r in ascending if per_piece[piece_of_root[r]] > 1), key=lambda r: merged_area[r] / max(float(piece_area[piece_of_root[r]]), 1e-12))
        candidates = singles + others
        small_group = set(candidates[:len(roots) - MAX_PARTS + 1])
        roots = [r for r in roots if r not in small_group]
    new_id = {r: k for k, r in enumerate(roots)}
    if small_group:
        for r in small_group:
            new_id[r] = len(roots)

    labels = np.array([new_id[r] for r in root_of.tolist()], dtype=np.int64)[patch]
    part_count = len(roots) + (1 if small_group else 0)

    # Pieces: ranked biggest first. The "small parts" group spans pieces, so it belongs to none.
    piece_rank_order = sorted(range(len(piece_area)), key=lambda p: -piece_area[p])
    piece_id = {p: k for k, p in enumerate(piece_rank_order)}
    piece_of_face = np.array([piece_id[p] for p in range(len(piece_area))], dtype=np.int64)[piece_raw]
    if small_group:
        piece_of_face[labels == part_count - 1] = -1

    order = np.argsort(labels, kind="stable")
    starts = np.searchsorted(labels[order], np.arange(part_count + 1))
    parts = []
    for k in range(part_count):
        idx = order[starts[k]:starts[k + 1]]
        meta = _describe_part(mesh, idx, area)
        meta["id"] = k
        meta["piece"] = int(piece_of_face[idx[0]]) if len(idx) else -1
        if small_group and k == part_count - 1:
            meta["kind"], meta["piece"] = "small", -1
            meta["label"] = "the small parts"
        parts.append(meta)

    pieces = []
    for p in range(len(piece_rank_order)):
        ids = sorted({pt["id"] for pt in parts if pt["piece"] == p})
        if not ids:
            continue
        fidx = np.nonzero(piece_of_face == p)[0]
        lo, hi = _bounds_of(mesh, fidx)
        dims = [round(float(v), 1) for v in (hi - lo)]
        pieces.append({"id": p, "parts": ids, "faces": int(len(fidx)), "dims": dims,
                       "label": f"this piece ({dims[0]:g} × {dims[1]:g} × {dims[2]:g} mm)"})
    return Parts(labels, piece_of_face, parts, pieces)


def _bounds_of(mesh, face_idx):
    v = mesh.vertices[np.unique(mesh.faces[face_idx].ravel())]
    return v.min(axis=0), v.max(axis=0)


def _describe_part(mesh, idx, area):
    lo, hi = _bounds_of(mesh, idx)
    dims = [round(float(v), 1) for v in (hi - lo)]
    meta = {"faces": int(len(idx)), "min": [round(float(v), 2) for v in lo], "max": [round(float(v), 2) for v in hi], "dims": dims}
    kind, extra = _classify(mesh, idx, area[idx])
    meta["kind"] = kind
    meta.update(extra)
    meta["label"] = _label(kind, dims, extra)
    return meta


def _classify(mesh, idx, areas):
    normals = mesh.face_normals[idx]
    total = float(areas.sum())
    if total <= 0 or len(idx) < 2:
        return "curved", {}
    mean = (normals * areas[:, None]).sum(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm > 0.9 * total:                                    # nearly all faces point the same way
        unit = mean / norm
        if float(((normals @ unit) > math.cos(math.radians(12))).astype(float) @ areas) > 0.95 * total:
            return "flat", {"normal": [round(float(v), 3) for v in unit]}

    cov = (normals * areas[:, None]).T @ normals / total
    values, vectors = np.linalg.eigh(cov)                     # ascending
    if values[0] < 0.03 and values[1] > 0.08:                 # normals all lie in one plane: a cylinder or arc
        axis = vectors[:, 0]
        verts = mesh.vertices[np.unique(mesh.faces[idx].ravel())]
        u = vectors[:, 1]
        v = np.cross(axis, u)
        xy = np.column_stack([verts @ u, verts @ v])
        A = np.column_stack([xy, np.ones(len(xy))])
        rhs = -(xy ** 2).sum(axis=1)
        try:
            (D, E, F), *_ = np.linalg.lstsq(A, rhs, rcond=None)
        except np.linalg.LinAlgError:
            return "curved", {}
        cx, cy = -D / 2.0, -E / 2.0
        r2 = cx * cx + cy * cy - F
        if r2 > 0:
            r = math.sqrt(r2)
            spread = float(np.std(np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)))
            if r > 0 and spread / r < 0.06:
                t = verts @ axis
                centre = cx * u + cy * v + float(t.mean()) * axis
                centres = mesh.triangles_center[idx]
                outward = float(np.mean(np.einsum("ij,ij->i", normals, centres - (centres @ axis)[:, None] * axis - (cx * u + cy * v))))
                return "round", {
                    "axis": [round(float(x), 4) for x in axis],
                    "centre": [round(float(x), 4) for x in centre],
                    "radius": round(r, 4),
                    "length": round(float(t.max() - t.min()), 2),
                    "hole": bool(outward < 0),
                }
    return "curved", {}


def _label(kind, dims, extra):
    if kind == "round":
        what = "round hole" if extra.get("hole") else "round section"
        return f"{what}, {2 * extra['radius']:.1f} mm across, {extra['length']:.1f} mm long"
    if kind == "flat":
        nz = abs(extra["normal"][2])
        if nz > 0.9:
            facing = "flat top" if extra["normal"][2] > 0 else "flat underside"
            return f"{facing}, {max(dims[0], dims[1]):.1f} × {min(dims[0], dims[1]):.1f} mm"
        if nz < 0.35:
            return f"flat wall, {max(dims[0], dims[1]):.1f} mm wide, {dims[2]:.1f} mm tall"
        return f"sloped face, {max(dims):.1f} mm"
    return f"curved surface, {dims[0]:g} × {dims[1]:g} × {dims[2]:g} mm"


# ---------- the viewer file ----------

def _add_anchors(mesh, found):
    """Gives every part (and piece) a spot on its own surface to hang a number badge on, in the viewer's
    coordinates (Y-up metres): the face nearest the middle of the part, and which way it faces."""
    centres, normals, areas = mesh.triangles_center, mesh.face_normals, mesh.area_faces

    def viewer(v):
        return [float(v[0]), float(v[2]), float(-v[1])]

    for part in found.parts:
        idx = found.faces_of_part(part["id"])
        if len(idx) == 0:
            continue
        w = areas[idx]
        mid = (centres[idx] * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-12)
        best = idx[int(np.argmin(np.linalg.norm(centres[idx] - mid, axis=1)))]
        part["anchor"] = [c / 1000.0 for c in viewer(centres[best])]
        part["anchorNormal"] = viewer(normals[best])
    by_id = {p["id"]: p for p in found.parts}
    for piece in found.pieces:
        biggest = max((by_id[i] for i in piece["parts"] if i in by_id and "anchor" in by_id[i]), key=lambda p: p["faces"], default=None)
        if biggest is not None:
            piece["anchor"], piece["anchorNormal"] = biggest["anchor"], biggest["anchorNormal"]


def write_parts_view(mesh, glb_path, json_path):
    """Writes the viewer .glb with one material per part, and the parts list beside it."""
    from trimesh.visual.material import PBRMaterial
    found = find_parts(mesh)
    rotate = trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])      # Z-up mm -> Y-up
    scene = trimesh.Scene()
    for part in found.parts:
        sub, _ = submesh(mesh, found.faces_of_part(part["id"]))
        sub.apply_transform(rotate)
        sub.apply_scale(0.001)
        # Each material differs a hair so the exporter keeps them apart.
        sub.visual = trimesh.visual.TextureVisuals(material=PBRMaterial(
            name=f"part-{part['id']}", baseColorFactor=[0.78, 0.8, 0.86 - part["id"] * 1e-4, 1.0],
            metallicFactor=0.0, roughnessFactor=0.7))
        scene.add_geometry(sub, node_name=f"part-{part['id']}", geom_name=f"part-{part['id']}")
    scene.export(glb_path, file_type="glb")
    _add_anchors(mesh, found)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(found.to_json(len(mesh.faces)), f)
    return found


def submesh(mesh, face_idx):
    """The given faces as a mesh of their own, and which original vertex each of its vertices is."""
    faces = mesh.faces[face_idx]
    verts, inverse = np.unique(faces.ravel(), return_inverse=True)
    sub = trimesh.Trimesh(vertices=mesh.vertices[verts].copy(), faces=inverse.reshape(-1, 3), process=False)
    return sub, verts


def _write_back(mesh, sub, verts):
    v = np.array(mesh.vertices, dtype=float)
    v[verts] = sub.vertices
    mesh.vertices = v


# ---------- editing picked parts ----------

def _resolve(found, scope, ident):
    """One pick as faces to work on: (scope, id, face indices, what to call it, kind)."""
    # A piece that is a single part (a ring on a print plate): picking it is picking the piece.
    if scope == "part" and 0 <= ident < len(found.parts) and found.parts[ident]["piece"] >= 0:
        only = next((pc for pc in found.pieces if pc["id"] == found.parts[ident]["piece"]), None)
        if only is not None and len(only["parts"]) == 1:
            scope, ident = "piece", only["id"]
    if scope == "piece":
        if ident not in {pc["id"] for pc in found.pieces}:
            raise PartError("That piece isn't there any more. Pick it again.")
        return scope, ident, found.faces_of_piece(ident), "that piece", "piece"
    if ident < 0 or ident >= len(found.parts):
        raise PartError("That part isn't there any more. Pick it again.")
    part = found.parts[ident]
    return scope, ident, found.faces_of_part(ident), "that " + part["label"].split(",")[0], part["kind"]


def _edit_one(mesh, found, scope, ident, idx, what, kind, inner, params, ops):
    if scope == "piece":
        if inner not in ops:
            raise PartError("I can't do that to a single piece yet.")
        sub, verts = submesh(mesh, idx)
        note = ops[inner](sub, params)
        _write_back(mesh, sub, verts)
        return f"{what}: {note}"

    part = found.parts[ident]
    if inner == "scale-largest":                       # "make this hole 20mm across": a round part's size is its diameter
        if kind != "round":
            raise PartError("Say what you want to change on it: its width, its height, or (for a round section or hole) its diameter.")
        inner, params = "scale-diameter", {"mm": params["mm"]}
    if inner in ("scale-diameter", "scale-factor"):
        if kind != "round":
            raise PartError("That isn't a round section, so it has no diameter. "
                            "Pick a round section or a hole, or Shift+click to pick the whole piece.")
        if inner == "scale-diameter":
            factor = float(params["mm"]) / (2.0 * part["radius"])
        else:
            factor = float(params["factor"])
        if factor <= 0.01 or factor > 100:
            raise PartError("That would change the diameter by more than 100 times.")
        _radial_scale(mesh, idx, part, factor)
        return f"{what}: set its diameter to {2 * part['radius'] * factor:.1f} mm (was {2 * part['radius']:.1f}); the surfaces beside it stretch to follow"

    if inner == "scale-axis":
        if kind != "flat":
            raise PartError("Only a flat wall can be made taller or wider on its own. Pick a flat wall, or Shift+click to pick the whole piece.")
        sub, verts = submesh(mesh, idx)
        note = ops["scale-axis"](sub, params)
        _write_back(mesh, sub, verts)
        return f"{what}: {note}; the surfaces beside it stretch to follow"

    raise PartError("I can't do that to a single part. Double-click the model to pick all of it, or Shift+click to pick a whole piece.")


def parse_targets(text):
    """"part:3:1,piece:2:2" -> [{scope, part, n}, ...] (the tool's options are plain text)."""
    if not text:
        return []
    out = []
    for item in str(text).split(","):
        bits = item.strip().split(":")
        if len(bits) < 2 or bits[0] not in ("part", "piece") or not bits[1].lstrip("-").isdigit():
            raise PartError(f"Bad pick '{item}'.")
        out.append({"scope": bits[0], "part": int(bits[1]), "n": int(bits[2]) if len(bits) > 2 and bits[2].isdigit() else None})
    return out


def apply_part_op(mesh, p, ops):
    """Runs an operation on the picked parts. `p` names them and the operation:
    targets="part:<id>:<badge number>,piece:<id>:<badge number>,..." (or one scope/part),
    inner=<operation>, plus that operation's own options. Every pick is worked out on the model as it is
    now, so numbers stay right however many are edited. `ops` maps operation names to the whole-mesh
    functions in model_tool.py. All or nothing: one pick that can't take the edit fails the lot."""
    inner = p["inner"]
    targets = parse_targets(p.get("targets")) or [{"scope": p["scope"], "part": p["part"]}]
    found = find_parts(mesh)

    picks, seen = [], set()
    for t in targets:
        n = t.get("n")
        try:
            scope, ident, idx, what, kind = _resolve(found, t["scope"], int(t["part"]))
        except PartError as e:
            raise PartError(f"Part {n}: {e}" if n and len(targets) > 1 else str(e))
        if len(idx) == 0:
            raise PartError(f"Part {n} has nothing in it." if n and len(targets) > 1 else "There's nothing in that part.")
        if (scope, ident) in seen:
            continue
        seen.add((scope, ident))
        picks.append((scope, ident, idx, what, kind, n))
    # A piece picked together with one of its own parts is just the piece.
    whole_pieces = {ident for scope, ident, *_ in picks if scope == "piece"}
    picks = [pk for pk in picks if not (pk[0] == "part" and found.parts[pk[1]]["piece"] in whole_pieces)]
    many = len(picks) > 1

    if inner == "delete-part":
        keep = np.ones(len(mesh.faces), dtype=bool)
        for _, _, idx, *_ in picks:
            keep[idx] = False
        if not keep.any():
            raise PartError("That would remove the whole model. Nothing was changed.")
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
        if many:
            opening = any(scope == "part" for scope, *_ in picks)
            return f"removed {len(picks)} parts" + ("; the model now has openings where they were" if opening else "")
        scope, _, _, what, _, _ = picks[0]
        return f"removed {what}" + ("" if scope == "piece" else "; the model now has an opening where it was")

    params = {k: v for k, v in p.items() if k not in ("scope", "part", "inner", "targets")}
    notes = []
    for scope, ident, idx, what, kind, n in picks:
        label = f"part {n}" if many and n else what
        try:
            notes.append(_edit_one(mesh, found, scope, ident, idx, label, kind, inner, params, ops))
        except PartError as e:
            raise PartError(f"Part {n}: {e}" if many and n else str(e))
    return "; ".join(notes)


# ---------- where a drilled hole goes ----------

_AXIS = {"x": 0, "y": 1, "z": 2}


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _hole_spec(vertices, face_point, direction_in, label):
    """A hole starting at `face_point` and going `direction_in` (a unit vector pointing into the material):
    how far the material goes that way, and how wide the piece is across it."""
    d = _unit(direction_in)
    extent = float((vertices @ d).max() - float(face_point @ d))
    a = _unit(np.cross(d, [1.0, 0.0, 0.0] if abs(d[0]) < 0.9 else [0.0, 1.0, 0.0]))
    b = np.cross(d, a)
    width = float(min(np.ptp(vertices @ a), np.ptp(vertices @ b)))
    return {"label": label, "point": np.asarray(face_point, dtype=float), "dir": d, "extent": max(extent, 0.0), "width": width}


def _middle_spec(vertices, axis, side, label):
    """The middle of a box-shaped region, drilled along X, Y or Z from the min or max side."""
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    i = _AXIS[axis]
    point = (lo + hi) / 2.0
    d = np.zeros(3)
    if side == "min":
        point[i], d[i] = lo[i], 1.0
    else:
        point[i], d[i] = hi[i], -1.0
    return _hole_spec(vertices, point, d, label)


def hole_specs(mesh, p):
    """Where to drill: [(spec)] for the whole model (its middle) or for each picked part/piece."""
    axis = p.get("axis", "z")
    if axis not in _AXIS:
        raise PartError(f"I don't know which way '{axis}' is.")
    side = p.get("side", "max")
    targets = parse_targets(p.get("targets"))
    if not targets:
        return [_middle_spec(np.asarray(mesh.vertices), axis, side, "the middle of the model")]

    found = find_parts(mesh)
    out, seen = [], set()
    many = len(targets) > 1
    for t in targets:
        n = t.get("n")
        name = f"part {n}" if many and n else None
        try:
            scope, ident, idx, what, kind = _resolve(found, t["scope"], int(t["part"]))
        except PartError as e:
            raise PartError(f"Part {n}: {e}" if name else str(e))
        if (scope, ident) in seen or len(idx) == 0:
            continue
        seen.add((scope, ident))
        label = (name or what) if scope == "part" else (name or "that piece")
        if scope == "piece":
            out.append(_middle_spec(mesh.vertices[np.unique(mesh.faces[idx].ravel())], axis, side, f"the middle of {label}"))
            continue
        part = found.parts[ident]
        pid = part["piece"]
        piece_faces = found.faces_of_piece(pid) if pid >= 0 else np.arange(len(mesh.faces))
        V = mesh.vertices[np.unique(mesh.faces[piece_faces].ravel())]
        if kind == "flat":
            tri = mesh.triangles_center[idx]
            area = mesh.area_faces[idx]
            c = (tri * area[:, None]).sum(axis=0) / max(float(area.sum()), 1e-9)
            # Into the material is against the face's own outward normal. (Not "towards the middle of the piece":
            # the inside face of a wall in a tray points that way, and the hole would miss the wall entirely.)
            n_vec = _unit((mesh.face_normals[idx] * area[:, None]).sum(axis=0))
            if mesh.volume < 0:                              # a mesh wound inside out has every normal reversed
                n_vec = -n_vec
            out.append(_hole_spec(V, c, -n_vec, f"the middle of {label}"))
        elif kind == "round" and not part.get("hole"):
            ax = _unit(part["axis"])
            if ax[2] < -1e-6 or (abs(ax[2]) <= 1e-6 and ax[0] < 0):
                ax = -ax                                   # drill from the end that faces up (or right)
            c = np.array(part["centre"], dtype=float)
            top = float((V @ ax).max())
            out.append(_hole_spec(V, c + ax * (top - float(c @ ax)), -ax, f"the middle of {label}"))
        else:
            raise PartError(f"{label.capitalize() if name else 'That'} isn't a flat face or a round section, so I can't tell where its middle is. "
                            "Pick a flat face, a round section, or a whole piece.")
    return out


def piece_targets(mesh, p):
    """For edits that work on whole pieces (rounding edges): None for the whole model, else
    [(label, face indices)] for each picked piece (or part that is a piece on its own)."""
    targets = parse_targets(p.get("targets"))
    if not targets:
        return None
    found = find_parts(mesh)
    out, seen = [], set()
    many = len(targets) > 1
    for t in targets:
        n = t.get("n")
        name = f"part {n}" if many and n else None
        try:
            scope, ident, idx, what, kind = _resolve(found, t["scope"], int(t["part"]))
        except PartError as e:
            raise PartError(f"Part {n}: {e}" if name else str(e))
        if scope != "piece":
            raise PartError(f"{name.capitalize() if name else 'That'} is only part of a piece. Shift+click it to pick the whole piece, "
                            "or double-click to pick the whole model.")
        if ident in seen or len(idx) == 0:
            continue
        seen.add(ident)
        out.append((name or "that piece", idx))
    return out


# ---------- relating one part to another ----------

def _picked_parts(mesh, p, what):
    """The picks, in the order given, as (badge label, part dict, face indices). Only single parts (a piece that
    is one part counts as that part)."""
    targets = parse_targets(p.get("targets"))
    if not targets:
        raise PartError(f"Pick the parts first: {what}.")
    found = find_parts(mesh)
    out, seen = [], set()
    for t in targets:
        n = t.get("n")
        label = f"part {n}" if n else "that part"
        try:
            scope, ident, idx, _, kind = _resolve(found, t["scope"], int(t["part"]))
        except PartError as e:
            raise PartError(f"{label.capitalize()}: {e}")
        if scope == "piece":
            only = next((pc for pc in found.pieces if pc["id"] == ident), None)
            if only is None or len(only["parts"]) != 1:
                raise PartError(f"{label.capitalize()} is a whole piece, not a single part. Pick the section or wall itself.")
            ident = only["parts"][0]
            idx = found.faces_of_part(ident)
        if ident in seen:
            raise PartError(f"{label.capitalize()} is picked twice.")
        seen.add(ident)
        out.append((label, found.parts[ident], idx))
    return out, found


def _outward_frame(mesh, idx):
    """A flat part's outward normal and its middle (area-weighted), from its real faces."""
    area = mesh.area_faces[idx]
    n = _unit((mesh.face_normals[idx] * area[:, None]).sum(axis=0))
    if mesh.volume < 0:
        n = -n
    c = (mesh.triangles_center[idx] * area[:, None]).sum(axis=0) / max(float(area.sum()), 1e-9)
    return n, c


def apply_relation(mesh, p):
    """Edits that relate picked parts to each other. kind=match-diameter: the first pick is the model, every
    other pick gets its diameter. kind=gap: two facing flat walls; the second moves along its normal until the
    gap between them is the size asked for (mode=set, or mode=add with a signed value)."""
    kind = p["kind"]
    if kind == "match-diameter":
        picks, _ = _picked_parts(mesh, p, "the part to copy the diameter from, then the parts to change")
        if len(picks) < 2:
            raise PartError("Pick at least two round parts: the one to copy the diameter from first, then the ones to change.")
        for label, part, _ in picks:
            if part["kind"] != "round":
                raise PartError(f"{label.capitalize()} isn't a round section or hole, so it has no diameter.")
        ref_label, ref, _ = picks[0]
        want = 2.0 * ref["radius"]
        notes = []
        for label, part, idx in picks[1:]:
            have = 2.0 * part["radius"]
            if abs(have - want) < 0.05:
                notes.append(f"{label} was already {have:.1f} mm")
                continue
            _radial_scale(mesh, idx, part, want / have)
            notes.append(f"{label}: set its diameter to {want:.1f} mm to match {ref_label} (was {have:.1f})")
        return "; ".join(notes) + "; the surfaces beside them stretch to follow"

    if kind == "gap":
        picks, found = _picked_parts(mesh, p, "the two walls the gap is between")
        if len(picks) != 2:
            raise PartError("A gap needs exactly two picks: the two walls it is between.")
        (la, pa, ia), (lb, pb, ib) = picks
        for label, part, _ in picks:
            if part["kind"] != "flat":
                raise PartError(f"{label.capitalize()} isn't a flat wall, so I can't measure a gap to it.")
        na, ca = _outward_frame(mesh, ia)
        nb, cb = _outward_frame(mesh, ib)
        dot = float(na @ nb)
        if dot > 0.98:
            raise PartError(f"{la.capitalize()} and {lb} face the same way, so there's no gap between them. Pick two walls that face each other (or away from each other).")
        if dot > -0.98:
            raise PartError(f"{la.capitalize()} and {lb} aren't parallel, so they don't have one gap. Pick two parallel walls.")
        along = float((cb - ca) @ na)
        if abs(along) < 1e-6:
            raise PartError(f"{la.capitalize()} and {lb} are in the same plane, so there's no gap to change.")
        u = na if along > 0 else -na                        # from the first wall towards the second
        have = abs(along)
        mode = p.get("mode", "set")
        want = float(p["value"]) + (have if mode == "add" else 0.0)
        if want < 0.1:
            raise PartError(f"That would make the gap {want:.1f} mm, which is less than 0.1 mm.")
        if want > 10000:
            raise PartError("That gap is too big.")
        delta = (want - have) * u
        # Everything on the far side of the second wall moves with it (the wall itself, anything attached beyond it);
        # the surfaces that join the two sides stretch. Only the wall's own piece moves.
        pid = pb["piece"]
        piece_faces = found.faces_of_piece(pid) if pid >= 0 else np.arange(len(mesh.faces))
        verts = np.unique(mesh.faces[piece_faces].ravel())
        plane = float(cb @ u)
        beyond = verts[(mesh.vertices[verts] @ u) >= plane - 1e-3]
        new = np.array(mesh.vertices, dtype=float)
        new[beyond] += delta
        # A move that pushes a face through the material behind it turns triangles inside out. Refuse that.
        after = trimesh.Trimesh(vertices=new, faces=mesh.faces, process=False)
        both = (mesh.area_faces > 1e-9) & (after.area_faces > 1e-9)
        if both.any() and (np.einsum("ij,ij->i", mesh.face_normals[both], after.face_normals[both]) < -0.2).any():
            raise PartError(f"Moving {lb} that far would push it through the solid behind it and turn the model inside out. "
                            f"Pick the wall on the other side of that solid, or ask for a smaller change.")
        mesh.vertices = new
        way = "away from" if want > have else "towards"
        return (f"moved {lb} {abs(want - have):.1f} mm {way} {la}, with everything beyond it: the gap between them is now {want:.1f} mm (was {have:.1f}); "
                f"{la} stays put and the surfaces joining them stretch")
    raise PartError(f"I don't know how to relate parts by '{kind}'.")


def _radial_scale(mesh, idx, part, factor):
    axis = np.array(part["axis"], dtype=float)
    centre = np.array(part["centre"], dtype=float)
    verts = np.unique(mesh.faces[idx].ravel())
    rel = mesh.vertices[verts] - centre
    along = (rel @ axis)[:, None] * axis
    new = np.array(mesh.vertices, dtype=float)
    new[verts] = centre + along + (rel - along) * factor
    mesh.vertices = new
