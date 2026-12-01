"""Helper functions for the LaserCut DXF analysis (corrected version of helpers_original.py).

Fixes compared to the provided code (validated in 1-Data_Prep.ipynb):
1. get_dxf_bounds: arcs were treated as full circles, and POINT markers were included.
2. get_cutting_length: the arc angle was |end - start| (DXF arcs run counter-clockwise),
   and construction lines that are not cut were counted.
3. get_number_of_holes: holes were only searched in CIRCLEs and closed polylines, but the files
   contain no polylines; round outer contours were counted as holes.
4. plot_dxf: arcs were not drawn.

All lengths are in mm.
"""
import math
import os
from functools import lru_cache, reduce

import ezdxf
import matplotlib.pyplot as plt
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize_full, unary_union

DXF_DIR = "data/raw/dxf"
SAGITTA = 0.01    # max. deviation (mm) when arcs are approximated by straight segments
GRID = 0.001      # tolerance (mm) for removing collinear points before corner detection
SNAP_TOL = 0.01   # line endpoints closer than this (mm) are merged
GAP_TOL = 1.0     # open gaps smaller than this (mm) are closed
CUT_TYPES = ("LINE", "ARC", "CIRCLE", "LWPOLYLINE", "POLYLINE")


def dxf_path(n):
    """Path of drawing number n, e.g. dxf_path(12) -> data/raw/dxf/Geo (12).DXF"""
    return os.path.join(DXF_DIR, f"Geo ({n}).DXF")


# --- Reading geometry ---

def _entity_points(e):
    """2D vertices of a cut entity (arcs and circles approximated by short segments)."""
    etype = e.dxftype()
    if etype == "LINE":
        return [(e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)]
    if etype in ("ARC", "CIRCLE"):
        return [(v.x, v.y) for v in e.flattening(SAGITTA)]
    if etype == "LWPOLYLINE":
        pts = [(float(p[0]), float(p[1])) for p in e.get_points()]
        return pts + pts[:1] if e.closed else pts
    if etype == "POLYLINE":
        pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in e.vertices]
        return pts + pts[:1] if e.is_closed else pts
    return []


@lru_cache(maxsize=None)
def load_cut_lines(path):
    """All cut geometry of a drawing as shapely LineStrings (POINT markers are not cut)."""
    lines = []
    for e in ezdxf.readfile(path).modelspace():
        if e.dxftype() in CUT_TYPES:
            pts = _entity_points(e)
            if len(pts) >= 2:
                lines.append(LineString(pts))
    return tuple(lines)


# --- Reference values, only used to validate the features ---

def get_header_extents(path):
    """Width and height stored by the CAD system in the DXF header ($EXTMIN/$EXTMAX)."""
    header = ezdxf.readfile(path).header
    (x0, y0, _), (x1, y1, _) = header["$EXTMIN"], header["$EXTMAX"]
    return x1 - x0, y1 - y0


def get_drawn_length(path):
    """Exact length of all drawn entities, construction lines included."""
    total = 0.0
    for e in ezdxf.readfile(path).modelspace():
        etype = e.dxftype()
        if etype == "LINE":
            s, t = e.dxf.start, e.dxf.end
            total += math.dist((s.x, s.y), (t.x, t.y))
        elif etype == "CIRCLE":
            total += 2 * math.pi * e.dxf.radius
        elif etype == "ARC":
            sweep = (e.dxf.end_angle - e.dxf.start_angle) % 360   # arcs run counter-clockwise
            total += e.dxf.radius * math.radians(sweep)
        elif etype in ("LWPOLYLINE", "POLYLINE"):
            total += LineString(_entity_points(e)).length
    return total


def get_provided_bbox(path):
    """Bounding box (x0, y0, x1, y1) the way the provided code computed it: every arc as a full circle."""
    xs, ys = [], []
    for e in ezdxf.readfile(path).modelspace():
        if e.dxftype() in ("ARC", "CIRCLE"):
            c, r = e.dxf.center, e.dxf.radius
            xs += [c.x - r, c.x + r]
            ys += [c.y - r, c.y + r]
        elif e.dxftype() == "LINE":
            xs += [e.dxf.start.x, e.dxf.end.x]
            ys += [e.dxf.start.y, e.dxf.end.y]
    return min(xs), min(ys), max(xs), max(ys)


# --- Contours ---

def _snap_endpoints(lines):
    """Merge line endpoints closer than SNAP_TOL (floating point noise in the CAD export)."""
    ends = np.array([c for line in lines for c in (line.coords[0], line.coords[-1])])
    label = np.arange(len(ends))
    dist = np.linalg.norm(ends[:, None] - ends[None], axis=2)
    for i, j in zip(*np.nonzero(np.triu(dist < SNAP_TOL, k=1))):
        label[label == label[j]] = label[i]
    merged = {lab: tuple(ends[label == lab].mean(axis=0)) for lab in np.unique(label)}
    snapped = []
    for k, line in enumerate(lines):
        coords = list(line.coords)
        coords[0], coords[-1] = merged[label[2 * k]], merged[label[2 * k + 1]]
        snapped.append(LineString(coords))
    return snapped


def _free_endpoints(lines):
    """Endpoints that are not connected to any other line."""
    free = []
    for line in lines:
        if line.is_closed:
            continue
        for c in (line.coords[0], line.coords[-1]):
            p = shapely.Point(c)
            if sum(other.distance(p) < SNAP_TOL for other in lines) == 1:
                free.append(c)
    return np.array(free)


def _close_gaps(lines):
    """Short bridges between open ends closer than GAP_TOL (shortest gap first, each end used once)."""
    free = _free_endpoints(lines)
    if len(free) < 2:
        return [], []
    dist = np.linalg.norm(free[:, None] - free[None], axis=2)
    pairs = sorted((dist[i, j], i, j) for i in range(len(free)) for j in range(i + 1, len(free))
                   if dist[i, j] < GAP_TOL)
    bridges, gaps, used = [], [], set()
    for d, i, j in pairs:
        if i not in used and j not in used:
            bridges.append(LineString([free[i], free[j]]))
            gaps.append(float(d))
            used.update((i, j))
    return bridges, gaps


@lru_cache(maxsize=None)
def get_contours(path):
    """Closed contours of a drawing (cached per file, do not modify the result).

    Closed rings are classified by how many other rings contain them:
    0 = outer contour, 1 = hole, 2 = a separate part inside a hole, ...

    Returns a dict with
        outer, inner : contours as Polygons, largest first
        open_length  : length (mm) of lines that are not part of a closed contour
        gaps_closed  : widths (mm) of the drawing gaps that were closed
    """
    lines = _snap_endpoints(load_cut_lines(path))
    bridges, gaps = _close_gaps(lines)
    faces, cuts, dangles, invalid = polygonize_full(unary_union(lines + bridges))
    rings = sorted((Polygon(f.exterior) for f in faces.geoms), key=lambda p: p.area, reverse=True)
    depth = [sum(bigger.contains(r) for bigger in rings[:i]) for i, r in enumerate(rings)]
    return {
        "outer": tuple(r for r, d in zip(rings, depth) if d % 2 == 0),
        "inner": tuple(r for r, d in zip(rings, depth) if d % 2 == 1),
        "open_length": cuts.length + dangles.length + invalid.length,
        "gaps_closed": tuple(gaps),
    }


def get_open_lines(path, tol=0.05):
    """Drawn lines that are not part of a closed contour (e.g. slot centre lines); not cut by the laser."""
    c = get_contours(path)
    contour_lines = unary_union([p.exterior for p in c["outer"] + c["inner"]]).buffer(tol)
    return [line for line in load_cut_lines(path) if not contour_lines.contains(line)]


# --- Provided features (corrected) ---

def get_dxf_bounds(path):
    """Width and height (mm) of the axis-aligned bounding box of the cut geometry."""
    lines = load_cut_lines(path)
    if not lines:
        return None, None
    x0, y0, x1, y1 = unary_union(lines).bounds
    return x1 - x0, y1 - y0


def get_cutting_length(path):
    """Cutting length (mm) = perimeter of all closed contours (outer contour + holes)."""
    c = get_contours(path)
    return sum(p.exterior.length for p in c["outer"] + c["inner"])


def get_number_of_holes(path):
    """Number of inner contours (holes and cut-outs)."""
    return len(get_contours(path)["inner"])


# --- Additional features ---

def _turning_angles(ring):
    """Direction change (degrees) at every vertex of a closed ring."""
    pts = np.asarray(ring.coords)[:-1]
    if len(pts) < 3:
        return np.array([])
    v_in = pts - np.roll(pts, 1, axis=0)
    v_out = np.roll(pts, -1, axis=0) - pts
    a_in = np.arctan2(v_in[:, 1], v_in[:, 0])
    a_out = np.arctan2(v_out[:, 1], v_out[:, 0])
    diff = (a_out - a_in + np.pi) % (2 * np.pi) - np.pi
    return np.degrees(np.abs(diff))


def get_sharp_corners(polygons, min_angle=30.0):
    """Coordinates (n x 2) of the vertices where the contour turns by more than min_angle degrees.

    Arc segments turn by only a few degrees, so arcs and tangent line-arc transitions are not counted.
    """
    corners = []
    for p in polygons:
        ring = p.exterior.simplify(GRID)
        angles = _turning_angles(ring)
        if len(angles):
            corners.append(np.asarray(ring.coords)[:-1][angles > min_angle])
    return np.vstack(corners) if corners else np.empty((0, 2))


def count_sharp_corners(polygons, min_angle=30.0):
    return len(get_sharp_corners(polygons, min_angle))


def get_additional_features(path):
    """Additional complexity features of one drawing (definitions in 3-Additional_Features.ipynb)."""
    c = get_contours(path)
    outer, inner = c["outer"], c["inner"]
    contours = outer + inner
    if not outer:
        raise ValueError(f"{path}: no closed outer contour")

    # material = outer contours minus holes (plus parts lying inside holes)
    part = reduce(lambda a, b: a.symmetric_difference(b), contours)
    x0, y0, x1, y1 = part.bounds
    bbox_area = (x1 - x0) * (y1 - y0)
    outer_area = unary_union(outer)
    inner_length = sum(h.exterior.length for h in inner)
    outer_length = sum(o.exterior.length for o in outer)
    hole_diameters = [2 * math.sqrt(h.area / math.pi) for h in inner]   # equivalent circle diameter

    return {
        "n_edges": len(load_cut_lines(path)) - len(get_open_lines(path)),
        "n_outer_contours": len(outer),
        "n_contours": len(contours),                      # = number of piercings
        "n_sharp_corners": count_sharp_corners(contours),
        "part_area": part.area,
        "rectangularity": part.area / bbox_area,
        "convexity": outer_area.area / outer_area.convex_hull.area,
        "inner_cut_share": inner_length / (inner_length + outer_length),
        "min_inner_diameter": min(hole_diameters, default=np.nan),
        "open_length": c["open_length"],
        "n_gaps_closed": len(c["gaps_closed"]),
        "max_gap": max(c["gaps_closed"], default=0.0),
    }


# --- Plotting ---

def plot_dxf(path, ax=None, title=None, show_contours=False, show_points=False):
    """Draw a part. show_contours fills the outer contour blue and the holes red."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal", "datalim")
    for line in load_cut_lines(path):
        ax.plot(*line.xy, color="black", linewidth=0.8)
    if show_contours:
        c = get_contours(path)
        for p in c["outer"]:
            ax.fill(*p.exterior.xy, color="tab:blue", alpha=0.15)
        for p in c["inner"]:
            ax.fill(*p.exterior.xy, color="tab:red", alpha=0.5)
    if show_points:
        for e in ezdxf.readfile(path).modelspace().query("POINT"):
            ax.plot(e.dxf.location.x, e.dxf.location.y, "x", color="tab:orange")
    ax.set_title(os.path.basename(path) if title is None else title)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    return ax
