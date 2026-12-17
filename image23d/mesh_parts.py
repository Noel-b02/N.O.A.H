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


# ---------- editing one part ----------

def apply_part_op(mesh, p, ops):
    """Runs an operation on one picked part. `p` names the part and the operation:
    scope=piece|part, part=<id>, inner=<operation>, plus that operation's own options.
    `ops` maps operation names to the whole-mesh functions in model_tool.py."""
    scope, ident, inner = p["scope"], int(p["part"]), p["inner"]
    found = find_parts(mesh)
    # A piece that is a single part (a ring on a print plate): picking it is picking the piece.
    if scope == "part" and 0 <= ident < len(found.parts) and found.parts[ident]["piece"] >= 0:
        only = next((pc for pc in found.pieces if pc["id"] == found.parts[ident]["piece"]), None)
        if only is not None and len(only["parts"]) == 1:
            scope, ident = "piece", only["id"]
    if scope == "piece":
        piece_ids = {pc["id"] for pc in found.pieces}
        if ident not in piece_ids:
            raise PartError("That piece isn't there any more. Pick it again.")
        idx = found.faces_of_piece(ident)
        what = "that piece"
    else:
        if ident < 0 or ident >= len(found.parts):
            raise PartError("That part isn't there any more. Pick it again.")
        idx = found.faces_of_part(ident)
        what = found.parts[ident]["label"].split(",")[0]
        what = "that " + what

    kind = "piece" if scope == "piece" else found.parts[ident]["kind"]
    if len(idx) == 0:
        raise PartError("There's nothing in that part.")

    if inner == "delete-part":
        keep = np.ones(len(mesh.faces), dtype=bool)
        keep[idx] = False
        if not keep.any():
            raise PartError("That would remove the whole model. Nothing was changed.")
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
        return f"removed {what}" + ("" if scope == "piece" else "; the model now has an opening where it was")

    params = {k: v for k, v in p.items() if k not in ("scope", "part", "inner")}

    if scope == "piece":
        if inner not in ops:
            raise PartError("I can't do that to a single piece yet.")
        sub, verts = submesh(mesh, idx)
        note = ops[inner](sub, params)
        _write_back(mesh, sub, verts)
        return f"{what}: {note}"

    part = found.parts[ident]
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


def _radial_scale(mesh, idx, part, factor):
    axis = np.array(part["axis"], dtype=float)
    centre = np.array(part["centre"], dtype=float)
    verts = np.unique(mesh.faces[idx].ravel())
    rel = mesh.vertices[verts] - centre
    along = (rel @ axis)[:, None] * axis
    new = np.array(mesh.vertices, dtype=float)
    new[verts] = centre + along + (rel - along) * factor
    mesh.vertices = new
