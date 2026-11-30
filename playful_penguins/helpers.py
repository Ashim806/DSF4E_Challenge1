"""
Helper functions for the LaserCut DXF analysis (final, corrected version).

The original module (see helpers_original.py) was checked against the drawings and
against the extents stored in the DXF headers. The following problems were found
and fixed here (details in 1-Data_Prep.ipynb):

1. get_dxf_bounds: ARCs were treated as full circles -> bounding boxes far too big
   for parts with large arcs (e.g. Geo (1): 2110 x 2110 mm instead of 1600 x 305 mm).
   POINT entities (marking points, not cut) were included.
2. get_cutting_length: the arc angle was computed as |end - start|. DXF arcs run
   counter-clockwise, so arcs crossing 0 deg got the wrong length (e.g. Geo (71)).
3. get_number_of_holes: only CIRCLE and *closed polylines* were considered. The files
   contain no polylines at all (only LINE/ARC/CIRCLE), so cut-outs made of lines and
   arcs were never counted, and a circle forming the *outer* contour (round blanks,
   rings) was counted as a hole.
4. load_dxf_geometry / plot_dxf ignored ARC entities, so plots were incomplete.

All coordinates are in millimetres ($INSUNITS = 4 in every file).
"""
import math

import ezdxf
import matplotlib.pyplot as plt
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize_full, unary_union

SAGITTA = 0.01      # mm, max. deviation when approximating arcs/circles by line segments
GRID = 0.001        # mm, coordinates are snapped to this grid before building contours
CUT_TYPES = ("LINE", "ARC", "CIRCLE", "LWPOLYLINE", "POLYLINE")


# ---------------------------------------------------------------------------
# Reading geometry
# ---------------------------------------------------------------------------
def _entity_points(e):
    """Return the 2D vertices of a cut entity (arcs/circles flattened)."""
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


def load_cut_lines(path):
    """Return all cut geometry of a DXF file as a list of shapely LineStrings.

    POINT entities are ignored: they mark positions (e.g. slot centres) but are not cut.
    """
    msp = ezdxf.readfile(path).modelspace()
    lines = []
    for e in msp:
        if e.dxftype() in CUT_TYPES:
            pts = _entity_points(e)
            if len(pts) >= 2:
                lines.append(LineString(pts))
    return lines


def get_header_extents(path):
    """Width and height from $EXTMIN/$EXTMAX in the DXF header (written by the CAD system).

    Used only as an independent reference to validate get_dxf_bounds.
    """
    h = ezdxf.readfile(path).header
    (x0, y0, _), (x1, y1, _) = h["$EXTMIN"], h["$EXTMAX"]
    return x1 - x0, y1 - y0


# ---------------------------------------------------------------------------
# Provided features (corrected)
# ---------------------------------------------------------------------------
def get_dxf_bounds(path):
    """Compute the axis-aligned bounding box (width, height) in mm of the cut geometry."""
    try:
        lines = load_cut_lines(path)
        if not lines:
            return None, None
        min_x, min_y, max_x, max_y = unary_union(lines).bounds
        return max_x - min_x, max_y - min_y
    except Exception as ex:
        print(f"Error reading {path}: {ex}")
        return None, None


def get_cutting_length(path):
    """Cutting length in mm = total perimeter of all closed contours (outer + inner).

    Construction lines that do not belong to a closed contour (e.g. slot centre lines
    marked with POINTs) are not cut by the laser and are therefore excluded.
    """
    try:
        c = get_contours(path)
        return sum(p.exterior.length for p in c["outer"] + c["inner"])
    except Exception as ex:
        print(f"Error reading {path}: {ex}")
        return None


def get_drawn_length(path):
    """Exact total length (mm) of ALL drawn LINE/ARC/CIRCLE entities.

    This is what the original get_cutting_length intended (with the arc bug fixed).
    Used to validate get_cutting_length: drawn length - cutting length = construction lines.
    """
    try:
        msp = ezdxf.readfile(path).modelspace()
    except ezdxf.DXFError:
        print(f"DXF read error: {path}")
        return None

    total_length = 0.0
    for e in msp:
        etype = e.dxftype()
        if etype == "LINE":
            s, t = e.dxf.start, e.dxf.end
            total_length += math.dist((s.x, s.y), (t.x, t.y))
        elif etype == "CIRCLE":
            total_length += 2 * math.pi * e.dxf.radius
        elif etype == "ARC":
            # DXF arcs always run counter-clockwise from start_angle to end_angle
            sweep = (e.dxf.end_angle - e.dxf.start_angle) % 360
            total_length += e.dxf.radius * math.radians(sweep)
        elif etype in ("LWPOLYLINE", "POLYLINE"):
            total_length += LineString(_entity_points(e)).length
    return total_length


def _snap_endpoints(lines, tol):
    """Merge line endpoints that lie closer than tol (floating point noise in the CAD export)."""
    ends = np.array([c for l in lines for c in (l.coords[0], l.coords[-1])])
    label = np.arange(len(ends))
    dist = np.linalg.norm(ends[:, None] - ends[None], axis=2)
    for i, j in zip(*np.nonzero(np.triu(dist < tol, k=1))):
        label[label == label[j]] = label[i]
    rep = {lab: ends[label == lab].mean(axis=0) for lab in np.unique(label)}
    snapped = []
    for k, l in enumerate(lines):
        coords = list(l.coords)
        coords[0], coords[-1] = tuple(rep[label[2 * k]]), tuple(rep[label[2 * k + 1]])
        snapped.append(LineString(coords))
    return snapped


def _free_endpoints(lines, tol):
    """Endpoints that are not connected to any other line (end of an open chain)."""
    ends = [(k, c) for k, l in enumerate(lines) for c in (l.coords[0], l.coords[-1])]
    free = []
    for k, c in ends:
        p = shapely.Point(c)
        if sum(l.distance(p) < tol for l in lines) == 1 and not lines[k].is_closed:
            free.append(c)
    return np.array(free)


def get_contours(path, snap_tol=0.01, gap_tol=1.0):
    """Build closed contours from LINE/ARC/CIRCLE entities.

    1. Endpoints closer than snap_tol (mm) are merged (numerical noise).
    2. Remaining open ends are connected to the nearest other open end if the gap is
       smaller than gap_tol (mm); such gaps are drawing errors and are reported.
    3. Closed rings are found with shapely.polygonize; nesting depth decides whether
       a ring is an outer contour (depth 0) or an inner contour (depth >= 1).

    Returns a dict with
        outer       : outer contours (Polygons), largest first
        inner       : inner contours (holes / internal cut-outs)
        open_length : length of geometry not belonging to a closed contour
                      (construction lines such as slot centre lines)
        gaps_closed : list of gap widths (mm) that were closed in step 2
    """
    lines = _snap_endpoints(load_cut_lines(path), snap_tol)
    free = _free_endpoints(lines, snap_tol)
    gaps = []
    if len(free) > 1:
        dist = np.linalg.norm(free[:, None] - free[None], axis=2)
        np.fill_diagonal(dist, np.inf)
        used = set()
        for i in np.argsort(dist.min(axis=1)):
            j = int(np.argmin(dist[i]))
            if i in used or j in used or dist[i, j] >= gap_tol:
                continue
            lines.append(LineString([free[i], free[j]]))
            gaps.append(float(dist[i, j]))
            used.update((i, j))
    faces, cuts, dangles, invalid = polygonize_full(unary_union(lines))
    # every closed contour is the exterior ring of exactly one face
    rings = sorted((Polygon(f.exterior) for f in faces.geoms), key=lambda p: p.area, reverse=True)
    depth = [sum(other.contains(r) for other in rings[:i]) for i, r in enumerate(rings)]
    outer = [r for r, d in zip(rings, depth) if d == 0]
    inner = [r for r, d in zip(rings, depth) if d >= 1]
    open_length = sum(g.length for g in (cuts, dangles, invalid))
    return {"outer": outer, "inner": inner, "depth": depth,
            "open_length": open_length, "gaps_closed": gaps}


def get_number_of_holes(path):
    """Number of inner contours (holes and internal cut-outs) of the part."""
    try:
        return len(get_contours(path)["inner"])
    except Exception as ex:
        print(f"Error reading {path}: {ex}")
        return None


# ---------------------------------------------------------------------------
# Additional complexity-related features
# ---------------------------------------------------------------------------
def _turning_angles(ring):
    """Absolute direction change (deg) at each vertex of a closed ring."""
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
    """Coordinates (n x 2 array) of vertices where the contour direction changes by more than min_angle degrees.

    Arcs are flattened with a small sagitta, so their segments turn by only a few
    degrees and tangent line-arc transitions turn by ~0 deg; only real corners count.
    """
    corners = []
    for p in polygons:
        ring = p.exterior.simplify(GRID)
        angles = _turning_angles(ring)
        if len(angles):
            corners.append(np.asarray(ring.coords)[:-1][angles > min_angle])
    return np.vstack(corners) if corners else np.empty((0, 2))


def count_sharp_corners(polygons, min_angle=30.0):
    """Number of sharp corners (see get_sharp_corners)."""
    return len(get_sharp_corners(polygons, min_angle))


def get_additional_features(path):
    """Compute additional complexity-related features for one DXF file (units: mm, mm^2)."""
    msp = ezdxf.readfile(path).modelspace()
    c = get_contours(path)
    outer, inner = c["outer"], c["inner"]
    # edges = drawn entities that belong to a cut contour (construction lines excluded)
    n_edges = sum(1 for e in msp if e.dxftype() in CUT_TYPES) - _n_open_entities(path)
    part = unary_union(outer).difference(unary_union(inner)) if outer else Polygon()
    hull = unary_union(outer).convex_hull if outer else Polygon()
    min_x, min_y, max_x, max_y = part.bounds if not part.is_empty else (0, 0, 0, 0)
    bbox_area = (max_x - min_x) * (max_y - min_y)
    inner_len = sum(h.exterior.length for h in inner)
    outer_len = sum(o.exterior.length for o in outer)
    # smallest inner contour, expressed as equivalent circle diameter
    min_inner_d = min((2 * math.sqrt(h.area / math.pi) for h in inner), default=np.nan)
    return {
        "n_edges": n_edges,
        "n_outer_contours": len(outer),
        "n_contours": len(outer) + len(inner),           # = number of piercings
        "n_sharp_corners": count_sharp_corners(outer + inner),
        "part_area": part.area,
        "rectangularity": part.area / bbox_area if bbox_area else np.nan,
        "convexity": unary_union(outer).area / hull.area if hull.area else np.nan,
        "inner_cut_share": inner_len / (inner_len + outer_len) if outer_len else np.nan,
        "min_inner_diameter": min_inner_d,
        "open_length": c["open_length"],
        "n_gaps_closed": len(c["gaps_closed"]),
        "max_gap": max(c["gaps_closed"], default=0.0),
    }


def _n_open_entities(path):
    """Number of drawn entities that are not part of any closed contour."""
    c = get_contours(path)
    boundary = unary_union([p.exterior for p in c["outer"] + c["inner"]]).buffer(0.05)
    return sum(1 for l in load_cut_lines(path) if not boundary.contains(l))


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def load_dxf_geometry(file_path):
    """Extract 2D geometry from a DXF file: (closed contours as Polygons, open LineStrings)."""
    c = get_contours(file_path)
    polygons = c["outer"] + c["inner"]
    lines = load_cut_lines(file_path)
    return polygons, lines


def plot_dxf(file_path, ax=None, title=None, show_contours=False, show_points=False):
    """Plot all cut geometry (incl. arcs) of a DXF file.

    show_contours colours the detected outer contour(s) blue and inner contours red,
    which is useful to validate the hole detection visually.
    """
    own_fig = ax is None
    if own_fig:
        plt.figure(figsize=(8, 8))
        ax = plt.gca()
    ax.set_aspect("equal", "datalim")
    for line in load_cut_lines(file_path):
        x, y = line.xy
        ax.plot(x, y, color="black", linewidth=0.8)
    if show_contours:
        c = get_contours(file_path)
        for p in c["outer"]:
            ax.fill(*p.exterior.xy, color="tab:blue", alpha=0.15)
        for p in c["inner"]:
            ax.fill(*p.exterior.xy, color="tab:red", alpha=0.5)
    if show_points:
        for e in ezdxf.readfile(file_path).modelspace().query("POINT"):
            ax.plot(e.dxf.location.x, e.dxf.location.y, "x", color="tab:orange")
    ax.set_title(title or f"DXF Shape: {file_path}")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    if own_fig:
        plt.show()
    return ax
