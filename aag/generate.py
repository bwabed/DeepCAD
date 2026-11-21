"""Synthetic dataset generator.

Two kinds of parts are generated (see :func:`make_part`):

* **Panels** (:data:`PANEL_FRACTION`, the target domain): flat plates
  100-2000 mm long/wide, 6-50 mm thick (standard board thicknesses, mean
  ~19 mm). The outer contour gets milled-in notches and rounded/bevelled
  corners in plan view (all labeled *stock*), horizontal outline edges get
  chamfers or roundings (*chamfer*), then holes, pockets, cutouts, grooves and
  rebates are machined from the top/bottom (blind holes also into the narrow
  sides).
* **Blocks** (the rest, the original MFCAD-style generator): a random box with
  1-5 features of the original classes on any of its six sides.

Labeling works geometrically, not via the modelling history: for every face of
the final B-Rep we pick a point that is guaranteed to lie on that face and ask
"does this point lie on one of the tool bodies?". If yes, the face was created
by that feature; otherwise it is an untouched stock face. Contour operations
are deliberately *not* added to the tool list, so their faces count as stock.
For edge roundings (built with OCC's fillet, not a boolean) the tool body is
reconstructed as ``part_before - part_after``.

Notes
-----
The parts are fully determined by the seed. Changing the order or number of
``rng`` calls changes the whole dataset, so keep that in mind when editing
this file.
"""

import math
import random

from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCP.Bnd import Bnd_Box
from OCP.GC import GC_MakeArcOfCircle, GC_MakeSegment
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf

# OCP 8 has no TopTools_IndexedMapOfShape; this is the equivalent template instance.
from OCP.OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedMapOfShape,
)
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_VERTEX
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape
from OCP.gp import (
    gp_Ax1,
    gp_Ax2,
    gp_Ax3,
    gp_Circ,
    gp_Dir,
    gp_Elips,
    gp_Pnt,
    gp_Trsf,
    gp_Vec,
)

Vec3 = tuple[float, float, float]
Pt2 = tuple[float, float]
#: Local frame of a stock side: (origin, normal, xdir, U, V, depth), see :func:`_face_frames`.
Frame = tuple[Vec3, Vec3, Vec3, float, float, float]
#: A feature's class index together with its tool body.
Tool = tuple[int, TopoDS_Shape]

# Class index = position in this list. Index 0 ("stock") means "not part of any feature".
# New classes are appended so that the original indices 0-5 keep their meaning.
CLASSES: list[str] = [
    "stock",
    "through_hole",
    "blind_hole",
    "pocket",
    "through_slot",
    "step",
    "cutout",  # non-round through opening (same shapes as pockets, but through)
    "chamfer",  # angled face or rounding on a horizontal outline edge
]
CLS = {name: i for i, name in enumerate(CLASSES)}

# Tessellation settings used everywhere (labeling, prediction, rendering, GUI).
MESH_LINEAR_DEFLECTION = 0.2  # max. distance mesh <-> surface [model units, here mm]
MESH_ANGULAR_DEFLECTION = 0.3  # max. angle between adjacent mesh normals [rad]

# A point counts as "on a tool body" if it is closer than this [mm].
ON_TOOL_TOLERANCE = 1e-3

# Minimum distance of hole/pocket tools from the edge of the stock side [mm].
EDGE_MARGIN = 3.0

# ---------------------------------------------------------------- Panel parameters

#: Share of panels among all generated parts (the rest are MFCAD-style blocks).
PANEL_FRACTION = 0.85
#: Panel length and width range [mm], drawn uniformly.
PANEL_SIZE_RANGE = (100.0, 2000.0)
#: Standard board thicknesses [mm] and their relative frequency (mean ~19 mm,
#: weight concentrated on 16/18/19 mm).
PANEL_THICKNESSES: list[float] = [6, 8, 10, 12, 13, 15, 16, 18, 19, 22, 25, 28, 30, 38, 40, 50]
PANEL_THICKNESS_WEIGHTS: list[float] = [3, 3, 5, 5, 2, 4, 10, 12, 14, 8, 7, 4, 4, 1, 2, 1]
#: Relative frequency of the machining features on a panel (chamfers are
#: placed separately on the outline, see :func:`_add_edge_chamfers`).
PANEL_FEATURE_WEIGHTS: dict[str, float] = {
    "through_hole": 2.0,
    "blind_hole": 3.0,
    "pocket": 2.0,
    "cutout": 1.5,
    "through_slot": 1.0,
    "step": 1.0,
}
#: Share of blind holes drilled into a narrow side (dowel/fitting holes).
EDGE_HOLE_FRACTION = 0.25
#: Chamfer angle range, measured from the vertical [deg].
CHAMFER_ANGLE_RANGE = (10.0, 60.0)
#: 2D outline shapes for pockets and cutouts.
PROFILE_SHAPES = ["rect", "circle", "obround", "ellipse", "polygon", "l_shape", "u_shape", "free"]


# ---------------------------------------------------------------- Primitive helpers


def make_box(
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float
) -> TopoDS_Shape:
    """Create an axis-aligned box.

    Parameters
    ----------
    x0, y0, z0 : float
        First corner point.
    x1, y1, z1 : float
        Opposite corner point.

    Returns
    -------
    TopoDS_Shape
        Solid box spanning both corners.
    """
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def make_cylinder(x: float, y: float, r: float, z0: float, z1: float) -> TopoDS_Shape:
    """Create a cylinder along the z axis.

    Parameters
    ----------
    x, y : float
        Position of the axis.
    r : float
        Radius.
    z0, z1 : float
        Bottom and top height, ``z1 > z0``.

    Returns
    -------
    TopoDS_Shape
        Solid cylinder.
    """
    axis = gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeCylinder(axis, r, z1 - z0).Shape()


def make_polygon_face(points: list[gp_Pnt]) -> TopoDS_Face:
    """Create a planar face from a closed polygon.

    Parameters
    ----------
    points : list of gp_Pnt
        Corner points in order (the polygon is closed automatically).

    Returns
    -------
    TopoDS_Face
        Planar face bounded by the polygon.
    """
    poly = BRepBuilderAPI_MakePolygon()
    for p in points:
        poly.Add(p)
    poly.Close()
    return BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()


def extrude(face: TopoDS_Shape, vec: gp_Vec) -> TopoDS_Shape:
    """Sweep a face along a vector into a solid (prism)."""
    return BRepPrimAPI_MakePrism(face, vec).Shape()


def transformed(shape: TopoDS_Shape, trsf: gp_Trsf) -> TopoDS_Shape:
    """Return a transformed copy of ``shape``."""
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def translation(dx: float, dy: float, dz: float) -> gp_Trsf:
    """Translation as :class:`gp_Trsf`."""
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(dx, dy, dz))
    return t


def rotation_z(angle: float) -> gp_Trsf:
    """Rotation about the world z axis by ``angle`` [rad]."""
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), angle)
    return t


def bounding_box(shape: TopoDS_Shape) -> tuple[float, float, float, float, float, float]:
    """Tight axis-aligned bounding box ``(xmin, ymin, zmin, xmax, ymax, zmax)``."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    lo, hi = box.CornerMin(), box.CornerMax()  # Get() is not wrapped in OCP 8
    return lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()


def count_solids(shape: TopoDS_Shape) -> int:
    """Number of solids in a shape."""
    n, explorer = 0, TopExp_Explorer(shape, TopAbs_SOLID)
    while explorer.More():
        n += 1
        explorer.Next()
    return n


def unique_edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
    """All edges of a shape, each once."""
    edge_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, edge_map)
    return [TopoDS.Edge(edge_map.FindKey(i)) for i in range(1, edge_map.Extent() + 1)]


def edge_points(edge: TopoDS_Edge) -> tuple[gp_Pnt, gp_Pnt, gp_Pnt]:
    """Start, middle and end point of an edge."""
    curve = BRepAdaptor_Curve(edge)
    t0, t1 = curve.FirstParameter(), curve.LastParameter()
    return curve.Value(t0), curve.Value(0.5 * (t0 + t1)), curve.Value(t1)


def fillet_vertical_edges(shape: TopoDS_Shape, r: float) -> TopoDS_Shape:
    """Round all edges parallel to the z axis.

    Used to give pocket tools rounded corners, like a milling cutter would
    leave them.

    Parameters
    ----------
    shape : TopoDS_Shape
        Solid whose vertical edges are filleted.
    r : float
        Fillet radius.

    Returns
    -------
    TopoDS_Shape
        Filleted solid, or the unmodified ``shape`` if OCC fails to build the fillet.
    """
    fillet = BRepFilletAPI_MakeFillet(shape)
    explorer = TopExp_Explorer(shape, TopAbs_EDGE)
    seen = (
        TopTools_IndexedMapOfShape()
    )  # the explorer visits shared edges once per face
    while explorer.More():
        edge = TopoDS.Edge(explorer.Current())
        explorer.Next()
        if seen.Contains(edge):
            continue
        seen.Add(edge)
        # An edge is vertical if its two end vertices have the same (x, y).
        vertices = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(edge, TopAbs_VERTEX, vertices)
        p1 = BRep_Tool.Pnt_s(TopoDS.Vertex(vertices.FindKey(1)))
        p2 = BRep_Tool.Pnt_s(TopoDS.Vertex(vertices.FindKey(vertices.Extent())))
        if abs(p1.X() - p2.X()) < 1e-6 and abs(p1.Y() - p2.Y()) < 1e-6:
            fillet.Add(r, edge)
    try:
        fillet.Build()
    except Exception:  # noqa: BLE001 - OCC raises StdFail_NotDone on impossible fillets
        return shape
    return fillet.Shape() if fillet.IsDone() else shape


def fillet_edges(shape: TopoDS_Shape, edges: list[TopoDS_Edge], r: float) -> TopoDS_Shape | None:
    """Round the given edges, ``None`` if OCC cannot build the fillet."""
    fillet = BRepFilletAPI_MakeFillet(shape)
    for edge in edges:
        fillet.Add(r, edge)
    try:
        fillet.Build()
    except Exception:  # noqa: BLE001
        return None
    return fillet.Shape() if fillet.IsDone() else None


def try_cut(part: TopoDS_Shape, tool: TopoDS_Shape) -> TopoDS_Shape | None:
    """Boolean cut ``part - tool``.

    Returns ``None`` if the cut fails, gives an invalid shape or splits the
    part into several solids.
    """
    try:
        cut = BRepAlgoAPI_Cut(part, tool)
    except Exception:  # noqa: BLE001
        return None
    if not cut.IsDone():
        return None
    result = cut.Shape()
    if count_solids(result) != 1 or not BRepCheck_Analyzer(result).IsValid():
        return None
    return result


def mesh_shape(shape: TopoDS_Shape) -> None:
    """Tessellate a shape in place.

    The triangulation is stored on the faces and is needed for sample points
    (:func:`face_sample_point`) and rendering.

    Parameters
    ----------
    shape : TopoDS_Shape
        Shape to mesh with :data:`MESH_LINEAR_DEFLECTION` and :data:`MESH_ANGULAR_DEFLECTION`.
    """
    BRepMesh_IncrementalMesh(
        shape, MESH_LINEAR_DEFLECTION, False, MESH_ANGULAR_DEFLECTION, True
    )


# ---------------------------------------------------------------- Feature placement


def _face_frames(L: float, W: float, H: float) -> list[Frame]:
    """Local coordinate frames for the 6 sides of a box.

    The frames are chosen so that each side covers u in [0, U], v in [0, V]
    at local z = 0, and the material lies at z < 0.

    Parameters
    ----------
    L, W, H : float
        Box size along x, y and z.

    Returns
    -------
    list of Frame
        One ``(origin, normal, xdir, U, V, depth)`` per side (top, bottom,
        front, back, right, left) with

        * ``origin`` - a corner of the side, becomes the local origin,
        * ``normal`` - outward normal of the side, becomes the local +z axis,
        * ``xdir``   - becomes the local +x (u) axis,
        * ``U, V``   - extent of the side along local x and y,
        * ``depth``  - thickness of the stock below that side (along -normal).
    """
    return [
        ((0, 0, H), (0, 0, 1), (1, 0, 0), L, W, H),  # top
        ((0, W, 0), (0, 0, -1), (1, 0, 0), L, W, H),  # bottom
        ((0, 0, 0), (0, -1, 0), (1, 0, 0), L, H, W),  # front
        ((L, W, 0), (0, 1, 0), (-1, 0, 0), L, H, W),  # back
        ((L, 0, 0), (1, 0, 0), (0, 1, 0), W, H, L),  # right
        ((0, W, 0), (-1, 0, 0), (0, -1, 0), W, H, L),  # left
    ]


def _to_global(shape: TopoDS_Shape, frame: Frame) -> TopoDS_Shape:
    """Move a tool body from the local frame of a box side to world coordinates.

    Parameters
    ----------
    shape : TopoDS_Shape
        Tool body in local coordinates.
    frame : Frame
        Frame of the target side, see :func:`_face_frames`.

    Returns
    -------
    TopoDS_Shape
        Transformed copy of ``shape``.
    """
    origin, normal, xdir, *_ = frame
    trsf = gp_Trsf()
    # Maps the default axis system (world) onto the side's frame.
    trsf.SetTransformation(
        gp_Ax3(gp_Pnt(*origin), gp_Dir(*normal), gp_Dir(*xdir)), gp_Ax3()
    )
    return transformed(shape, trsf)


def _side_transform(side: int, L: float, W: float) -> tuple[gp_Trsf, float, float]:
    """Frame of one vertical outline side of a panel.

    In the returned frame the side lies in the plane y = 0 and runs along x
    from 0 to ``Ls``; the material is at y > 0 (y = inward distance) and
    0 < z < H, as for the front side of the panel.

    Parameters
    ----------
    side : int
        0 front (y = 0), 1 right (x = L), 2 back (y = W), 3 left (x = 0).
    L, W : float
        Panel size along x and y.

    Returns
    -------
    trsf : gp_Trsf
        Maps side-frame coordinates to world coordinates.
    Ls : float
        Length of the side.
    perp : float
        Panel extent perpendicular to the side (how far the material reaches inward).
    """
    angle, (tx, ty), Ls, perp = [
        (0.0, (0.0, 0.0), L, W),
        (0.5 * math.pi, (L, 0.0), W, L),
        (math.pi, (L, W), L, W),
        (1.5 * math.pi, (0.0, W), W, L),
    ][side]
    return translation(tx, ty, 0).Multiplied(rotation_z(angle)), Ls, perp


def _feature_tool(
    kind: str, U: float, V: float, D: float, rng: random.Random
) -> TopoDS_Shape:
    """Create a random tool body for one feature in the local frame of a box side.

    Used for the MFCAD-style block parts.

    Parameters
    ----------
    kind : str
        Feature class name, one of ``CLASSES[1:6]``.
    U, V : float
        Extent of the side: it is the rectangle u in [0, U], v in [0, V] at z = 0.
    D : float
        Thickness of the material below the side (material at -D < z < 0).
    rng : random.Random
        Random generator of the current part.

    Returns
    -------
    TopoDS_Shape
        Tool body to subtract from the stock.

    Raises
    ------
    ValueError
        If ``kind`` is unknown.

    Notes
    -----
    Every tool sticks out by 1 mm above z = 0 (and through features also
    below z = -D), so that the boolean cut produces clean faces instead of
    coincident ones.
    """
    m = EDGE_MARGIN
    if kind == "through_hole":
        r = rng.uniform(2, min(U, V) / 6)
        return make_cylinder(
            rng.uniform(r + m, U - r - m), rng.uniform(r + m, V - r - m), r, -D - 1, 1
        )
    if kind == "blind_hole":
        r = rng.uniform(2, min(U, V) / 6)
        depth = rng.uniform(0.2, 0.7) * D
        return make_cylinder(
            rng.uniform(r + m, U - r - m), rng.uniform(r + m, V - r - m), r, -depth, 1
        )
    if kind == "pocket":
        w, l = rng.uniform(0.15, 0.45) * U, rng.uniform(0.15, 0.45) * V
        x, y = rng.uniform(m, U - w - m), rng.uniform(m, V - l - m)
        depth = rng.uniform(0.2, 0.6) * D
        tool = make_box(x, y, -depth, x + w, y + l, 1)
        if rng.random() < 0.5:  # half of the pockets get rounded corners
            tool = fillet_vertical_edges(tool, rng.uniform(0.5, min(w, l) / 4))
        return tool
    if kind == "through_slot":
        # Runs across the whole side in u direction (open at both ends).
        w = rng.uniform(0.1, 0.3) * V
        y = rng.uniform(m, V - w - m)
        depth = rng.uniform(0.15, 0.5) * D
        return make_box(-1, y, -depth, U + 1, y + w, 1)
    if kind == "step":
        # Removes a strip along the u = 0 border of the side, open on three sides.
        a = rng.uniform(0.1, 0.3) * U
        depth = rng.uniform(0.15, 0.5) * D
        return make_box(-1, -1, -depth, a, V + 1, 1)
    raise ValueError(kind)


# ---------------------------------------------------------------- Panel: 2D profiles


def _profile_face(shape: str, a: float, b: float, rng: random.Random) -> TopoDS_Face:
    """Planar 2D outline at z = 0, centered at the origin.

    Parameters
    ----------
    shape : str
        One of :data:`PROFILE_SHAPES`.
    a, b : float
        Half extents along x and y, ``a >= b``.
    rng : random.Random
        Random generator of the current part (for shape details).

    Returns
    -------
    TopoDS_Face
        The outline as a face.
    """
    z_axis = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    if shape == "circle":
        edge = BRepBuilderAPI_MakeEdge(gp_Circ(z_axis, b)).Edge()
        return BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(edge).Wire(), True).Face()
    if shape == "ellipse":
        major, minor = a, min(b, 0.95 * a)  # gp_Elips needs major > minor
        edge = BRepBuilderAPI_MakeEdge(gp_Elips(z_axis, major, minor)).Edge()
        return BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(edge).Wire(), True).Face()
    if shape == "obround":  # slot outline: two half circles joined by straight lines
        c = max(a - b, 0.1 * b)
        p = lambda x, y: gp_Pnt(x, y, 0)  # noqa: E731
        wire = BRepBuilderAPI_MakeWire()
        for curve in (
            GC_MakeSegment(p(-c, -b), p(c, -b)).Value(),
            GC_MakeArcOfCircle(p(c, -b), p(c + b, 0), p(c, b)).Value(),
            GC_MakeSegment(p(c, b), p(-c, b)).Value(),
            GC_MakeArcOfCircle(p(-c, b), p(-c - b, 0), p(-c, -b)).Value(),
        ):
            wire.Add(BRepBuilderAPI_MakeEdge(curve).Edge())
        return BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()

    if shape == "rect":
        pts = [(-a, -b), (a, -b), (a, b), (-a, b)]
    elif shape == "polygon":  # regular n-gon
        n = rng.randint(3, 8)
        phase = rng.uniform(0, 2 * math.pi)
        pts = [
            (a * math.cos(phase + 2 * math.pi * k / n), a * math.sin(phase + 2 * math.pi * k / n))
            for k in range(n)
        ]
    elif shape == "l_shape":
        ta, tb = rng.uniform(0.3, 0.7) * 2 * a, rng.uniform(0.3, 0.7) * 2 * b
        pts = [(-a, -b), (a, -b), (a, -b + tb), (-a + ta, -b + tb), (-a + ta, b), (-a, b)]
    elif shape == "u_shape":
        ta, tb = rng.uniform(0.2, 0.4) * 2 * a, rng.uniform(0.25, 0.6) * 2 * b
        pts = [
            (-a, -b), (a, -b), (a, b), (a - ta, b),
            (a - ta, -b + tb), (-a + ta, -b + tb), (-a + ta, b), (-a, b),
        ]  # fmt: skip
    elif shape == "free":  # random star-shaped polygon
        n = rng.randint(5, 9)
        pts = []
        for k in range(n):
            phi = 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / n
            rho = rng.uniform(0.5, 1.0)
            pts.append((a * rho * math.cos(phi), b * rho * math.sin(phi)))
    else:
        raise ValueError(shape)
    return make_polygon_face([gp_Pnt(x, y, 0) for x, y in pts])


def _profile_tool(
    U: float, V: float, z0: float, z1: float, rng: random.Random
) -> TopoDS_Shape:
    """Random pocket/cutout tool in the local frame of the top or bottom side.

    The outline (one of :data:`PROFILE_SHAPES`) is rotated randomly, scaled
    down if necessary to fit into the side and extruded from ``z0`` to ``z1``.
    Polygonal outlines get rounded vertical edges like a milling cutter leaves
    them.
    """
    m = EDGE_MARGIN
    shape = rng.choice(PROFILE_SHAPES)
    a = rng.uniform(8, max(8.0, min(300.0, 0.35 * max(U, V))))
    b = rng.uniform(0.25, 1.0) * a
    face = _profile_face(shape, a, b, rng)
    # Half of the outlines stay axis-aligned (0/90 deg), the others get any angle.
    if rng.random() < 0.5:
        angle = rng.choice([0.0, 0.5 * math.pi])
    else:
        angle = rng.uniform(0, math.pi)
    face = transformed(face, rotation_z(angle))
    x0, y0, _, x1, y1, _ = bounding_box(face)
    scale = min(1.0, (U - 2 * m) / (x1 - x0), (V - 2 * m) / (y1 - y0))
    if scale < 1.0:
        s = gp_Trsf()
        s.SetScale(gp_Pnt(0, 0, 0), scale * 0.98)
        face = transformed(face, s)
        x0, y0, _, x1, y1, _ = bounding_box(face)
    # Random position with the bounding box inside the margins.
    dx = rng.uniform(m - x0, U - m - x1)
    dy = rng.uniform(m - y0, V - m - y1)
    face = transformed(face, translation(dx, dy, z0))
    tool = extrude(face, gp_Vec(0, 0, z1 - z0))
    if shape in ("rect", "polygon", "l_shape", "u_shape", "free"):
        r = rng.uniform(1.0, max(1.0, min(25.0, 0.15 * min(x1 - x0, y1 - y0))))
        filleted = fillet_vertical_edges(tool, r)
        if filleted is tool:  # too large for a short edge -> try a small cutter
            filleted = fillet_vertical_edges(tool, min(r, 1.5))
        tool = filleted
    return tool


# ---------------------------------------------------------------- Panel: features


def _slot_tool(U: float, V: float, D: float, rng: random.Random) -> TopoDS_Shape:
    """Groove across the whole top/bottom side (local frame).

    Most grooves have vertical flanks and run parallel to a panel edge. Some
    are tilted about their own axis (flanks stay parallel to each other) and/or
    run diagonally across the panel.
    """
    small = min(U, V)
    w = rng.uniform(3, max(3.0, min(40.0, 0.15 * small)))
    depth = rng.uniform(0.15, 0.5) * D
    tilt = 0.0
    if rng.random() < 0.2:  # tilted flanks
        tilt = math.radians(rng.uniform(15, 45)) * rng.choice([-1, 1])
        tilt_max = math.atan(0.1 * small / depth)
        tilt = max(-tilt_max, min(tilt_max, tilt))
    t = math.tan(tilt)
    ws = w / math.cos(tilt)  # opening width at the surface
    length = 2 * (U + V)
    # Cross section in the (y, z) plane: parallelogram, 1 mm above the surface.
    section = [(-ws / 2 + t, 1.0), (ws / 2 + t, 1.0), (ws / 2 - depth * t, -depth), (-ws / 2 - depth * t, -depth)]
    face = make_polygon_face([gp_Pnt(-length / 2, y, z) for y, z in section])
    tool = extrude(face, gp_Vec(length, 0, 0))
    angle = rng.choice([0.0, 0.5 * math.pi])
    if rng.random() < 0.25:  # diagonal groove
        angle += math.radians(rng.uniform(10, 60)) * rng.choice([-1, 1])
    tool = transformed(tool, rotation_z(angle))
    cx, cy = rng.uniform(0.25, 0.75) * U, rng.uniform(0.25, 0.75) * V
    return transformed(tool, translation(cx, cy, 0))


def _step_tool(U: float, V: float, D: float, rng: random.Random) -> TopoDS_Shape:
    """Rebate (step) along one of the four edges of the top/bottom side (local frame)."""
    side = rng.randrange(4)
    perp = U if side < 2 else V
    a = rng.uniform(5, max(5.0, min(60.0, 0.3 * perp)))
    depth = rng.uniform(0.2, 0.6) * D
    return [
        make_box(-1, -1, -depth, a, V + 1, 1),
        make_box(U - a, -1, -depth, U + 1, V + 1, 1),
        make_box(-1, -1, -depth, U + 1, a, 1),
        make_box(-1, V - a, -depth, U + 1, V + 1, 1),
    ][side]


def _panel_feature_tool(
    kind: str, part: TopoDS_Shape, L: float, W: float, H: float, rng: random.Random
) -> TopoDS_Shape | None:
    """Random tool body (world coordinates) for one machining feature on a panel.

    Returns ``None`` if no valid placement was found (edge holes only).
    """
    frames = _face_frames(L, W, H)
    m = EDGE_MARGIN
    if kind == "blind_hole" and rng.random() < EDGE_HOLE_FRACTION:
        # Hole into a narrow side, centered in the panel thickness.
        frame = rng.choice(frames[2:])
        U, _, D = frame[3:]
        r = rng.uniform(2.0, max(2.0, min(6.0, H / 2 - 1)))
        depth = rng.uniform(10, max(10.0, min(40.0, 0.4 * D)))
        for _ in range(5):  # the side may be notched -> the entry point must be on material
            u = rng.uniform(r + m, U - r - m)
            entry = _to_global(BRepBuilderAPI_MakeVertex(gp_Pnt(u, H / 2, 0)).Vertex(), frame)
            dist = BRepExtrema_DistShapeShape(entry, part)
            if dist.IsDone() and dist.Value() < 1e-3:
                return _to_global(make_cylinder(u, H / 2, r, -depth, 1), frame)
        return None

    frame = frames[rng.randrange(2)]  # top or bottom
    U, V, D = frame[3:]
    if kind == "through_hole":
        r = rng.uniform(2, max(2.0, min(40.0, min(U, V) / 6)))
        tool = make_cylinder(rng.uniform(r + m, U - r - m), rng.uniform(r + m, V - r - m), r, -D - 1, 1)
    elif kind == "blind_hole":
        r = rng.uniform(2, max(2.0, min(20.0, min(U, V) / 6)))
        depth = rng.uniform(0.2, 0.75) * D
        tool = make_cylinder(rng.uniform(r + m, U - r - m), rng.uniform(r + m, V - r - m), r, -depth, 1)
    elif kind == "pocket":
        tool = _profile_tool(U, V, -rng.uniform(0.2, 0.7) * D, 1, rng)
    elif kind == "cutout":
        tool = _profile_tool(U, V, -D - 1, 1, rng)
    elif kind == "through_slot":
        tool = _slot_tool(U, V, D, rng)
    elif kind == "step":
        tool = _step_tool(U, V, D, rng)
    else:
        raise ValueError(kind)
    return _to_global(tool, frame)


# ---------------------------------------------------------------- Panel: outline


def _shape_corners(part: TopoDS_Shape, L: float, W: float, H: float, rng: random.Random) -> TopoDS_Shape:
    """Round or bevel the four vertical panel corners (plan view, labeled stock)."""
    for cx, cy, sx, sy in ((0, 0, 1, 1), (L, 0, -1, 1), (L, W, -1, -1), (0, W, 1, -1)):
        p = rng.random()
        size_max = max(5.0, min(150.0, 0.3 * min(L, W)))
        if p < 0.5:
            continue  # sharp corner
        if p < 0.8:  # rounded corner
            r = rng.uniform(3, size_max)
            edges = [
                e for e in unique_edges(part)
                if all(abs(q.X() - cx) < 1e-6 and abs(q.Y() - cy) < 1e-6 for q in edge_points(e))
            ]  # fmt: skip
            result = fillet_edges(part, edges, r) if edges else None
        else:  # bevelled corner
            c1 = rng.uniform(5, size_max)
            c2 = c1 if rng.random() < 0.5 else rng.uniform(5, size_max)
            p1 = (cx + sx * c1, cy)
            p2 = (cx, cy + sy * c2)
            a = (p1[0] + 0.1 * (p1[0] - p2[0]), p1[1] + 0.1 * (p1[1] - p2[1]))
            b = (p2[0] + 0.1 * (p2[0] - p1[0]), p2[1] + 0.1 * (p2[1] - p1[1]))
            c = (cx - sx * c1, cy - sy * c2)
            face = make_polygon_face([gp_Pnt(x, y, -1) for x, y in (a, b, c)])
            result = try_cut(part, extrude(face, gp_Vec(0, 0, H + 2)))
        if result is not None and BRepCheck_Analyzer(result).IsValid():
            part = result
    return part


def _cut_notches(part: TopoDS_Shape, L: float, W: float, H: float, rng: random.Random) -> TopoDS_Shape:
    """Mill rectangular or circular notches into the outline (labeled stock)."""
    n = 0 if rng.random() < 0.45 else rng.randint(1, 3)
    for _ in range(n):
        trsf, Ls, perp = _side_transform(rng.randrange(4), L, W)
        if rng.random() < 0.6:  # rectangular notch with milled inner corners
            length = rng.uniform(20, max(20.0, min(500.0, 0.5 * Ls)))
            depth = rng.uniform(5, max(5.0, min(200.0, 0.35 * perp)))
            r = rng.uniform(3, max(3.0, min(20.0, 0.3 * min(length, depth))))
            out = r + 2  # rounded tool corners outside the material must not leave burrs
            corner = rng.random()
            if corner < 0.15:  # notch at the start of the side (corner notch)
                x0, x1 = -out, length
            elif corner < 0.3:  # at the end of the side
                x0, x1 = Ls - length, Ls + out
            else:
                x0 = rng.uniform(0, Ls - length)
                x1 = x0 + length
            tool = fillet_vertical_edges(make_box(x0, -out, -1, x1, depth, H + 1), r)
        else:  # circular bite
            R = rng.uniform(10, max(10.0, min(300.0, 0.3 * Ls)))
            depth = rng.uniform(0.2, 0.9) * min(R, 0.35 * perp)
            tool = make_cylinder(rng.uniform(0, Ls), depth - R, R, -1, H + 1)
        result = try_cut(part, transformed(tool, trsf))
        if result is not None:
            part = result
    return part


def _chamfer_wedge(L: float, W: float, H: float, rng: random.Random) -> TopoDS_Shape:
    """Wedge-shaped tool that chamfers (part of) a horizontal outline edge.

    The chamfer face is tilted by 10-60 deg against the vertical and either
    starts at the top or at the bottom face. Half of the chamfers cover the
    full panel height, the others only a part of it (the remaining vertical
    strip of the side stays stock). 60 % run along the whole side.
    """
    trsf, Ls, perp = _side_transform(rng.randrange(4), L, W)
    from_top = rng.random() < 0.5
    h = H if rng.random() < 0.5 else rng.uniform(0.2, 0.8) * H
    theta = math.radians(rng.uniform(*CHAMFER_ANGLE_RANGE))
    theta = min(theta, math.atan(0.3 * perp / h))  # do not eat up narrow strips
    t = math.tan(theta)
    z0 = H - h  # the chamfer runs from z0 (on the side face) up to the top face
    # Cross section (inward distance s, height z), extended outside the material.
    section = [(-1.0, z0 - 1.0 / t), (-1.0, H + 1.0), ((H + 1.0 - z0) * t, H + 1.0)]
    if not from_top:
        section = [(s, H - z) for s, z in section]
    if rng.random() < 0.6:
        x0, x1 = -1.0, Ls + 1.0
    else:
        length = rng.uniform(0.2, 0.8) * Ls
        x0 = rng.uniform(0, Ls - length)
        x1 = x0 + length
    face = make_polygon_face([gp_Pnt(x0, s, z) for s, z in section])
    return transformed(extrude(face, gp_Vec(x1 - x0, 0, 0)), trsf)


def _round_edges(part: TopoDS_Shape, L: float, W: float, H: float, rng: random.Random) -> TopoDS_Shape | None:
    """Round the top or bottom outline edges of one side (or of the whole outline)."""
    z = H if rng.random() < 0.5 else 0.0
    side = None if rng.random() < 0.3 else rng.randrange(4)
    on_side = [
        lambda q: abs(q.Y()) < 1e-6,
        lambda q: abs(q.X() - L) < 1e-6,
        lambda q: abs(q.Y() - W) < 1e-6,
        lambda q: abs(q.X()) < 1e-6,
    ]
    edges = []
    for e in unique_edges(part):
        pts = edge_points(e)
        if not all(abs(q.Z() - z) < 1e-6 for q in pts):
            continue
        if side is not None and not all(on_side[side](q) for q in pts):
            continue
        edges.append(e)
    if not edges:
        return None
    r = rng.uniform(1, max(1.0, min(12.0, 0.4 * H)))
    return fillet_edges(part, edges, r)


def _add_edge_chamfers(
    part: TopoDS_Shape, L: float, W: float, H: float, rng: random.Random
) -> tuple[TopoDS_Shape, list[Tool]]:
    """Chamfer or round horizontal outline edges (class ``chamfer``).

    Returns
    -------
    part : TopoDS_Shape
        Panel with the edge treatments.
    tools : list of Tool
        One tool body per successful operation (for labeling).
    """
    tools: list[Tool] = []
    n = 0 if rng.random() < 0.4 else rng.randint(1, 3)
    for _ in range(n):
        if rng.random() < 0.4:
            rounded = _round_edges(part, L, W, H, rng)
            if rounded is None or count_solids(rounded) != 1 or not BRepCheck_Analyzer(rounded).IsValid():
                continue
            # The fillet is no boolean -> reconstruct the removed material as tool.
            removed = BRepAlgoAPI_Cut(part, rounded)
            if not removed.IsDone() or count_solids(removed.Shape()) == 0:
                continue
            part = rounded
            tools.append((CLS["chamfer"], removed.Shape()))
        else:
            tool = _chamfer_wedge(L, W, H, rng)
            result = try_cut(part, tool)
            if result is not None:
                part = result
                tools.append((CLS["chamfer"], tool))
    return part, tools


# ---------------------------------------------------------------- Labeling


def faces_of(shape: TopoDS_Shape) -> list[TopoDS_Face]:
    """List all faces of a shape in OCC's canonical order.

    Parameters
    ----------
    shape : TopoDS_Shape
        Any shape.

    Returns
    -------
    list of TopoDS_Face
        Each face once. The order is the same as in :func:`aag.graph.build_aag`
        (both use ``TopExp.MapShapes``), so label ``i`` belongs to graph node ``i``.
    """
    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    return [
        TopoDS.Face(face_map.FindKey(i)) for i in range(1, face_map.Extent() + 1)
    ]  # OCC is 1-based


def face_sample_point(face: TopoDS_Face) -> gp_Pnt | None:
    """Find a point that lies on a face, inside its trimmed boundary.

    Parameters
    ----------
    face : TopoDS_Face
        Face that has already been meshed (see :func:`mesh_shape`).

    Returns
    -------
    gp_Pnt or None
        Point on the face, or ``None`` if the face has no triangulation.

    Notes
    -----
    We take the centroid of the largest mesh triangle: it lies inside the
    face's boundary, but on the flat triangle rather than on the surface. For
    curved faces it is therefore projected back onto the surface. Without
    this, points on concave fillets ended up outside the tool body and those
    faces got wrongly labeled as stock.
    """
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return None
    trsf = loc.Transformation()  # mesh nodes are stored in the face's local location
    best, best_area = None, -1.0
    for i in range(1, tri.NbTriangles() + 1):
        a, b, c = tri.Triangle(i).Get()
        pa, pb, pc = (tri.Node(k).Transformed(trsf) for k in (a, b, c))
        area = (
            gp_Vec(pa, pb).Crossed(gp_Vec(pa, pc)).Magnitude()
        )  # 2x area, fine for comparing
        if area > best_area:
            best_area = area
            best = gp_Pnt(
                (pa.X() + pb.X() + pc.X()) / 3,
                (pa.Y() + pb.Y() + pc.Y()) / 3,
                (pa.Z() + pb.Z() + pc.Z()) / 3,
            )
    # The centroid lies on the triangle chord; project it back onto the curved surface.
    proj = GeomAPI_ProjectPointOnSurf(best, BRep_Tool.Surface_s(face))
    return proj.NearestPoint() if proj.NbPoints() else best


def label_faces_and_instances(
    part: TopoDS_Shape, tools: list[Tool]
) -> tuple[list[int], list[int]]:
    """Assign a class and an instance to every face of a part.

    A face belongs to the *closest* tool body whose distance to the face's
    sample point is below :data:`ON_TOOL_TOLERANCE`; otherwise it is stock.
    On ties the first tool in the list wins. Every tool body is one instance
    (one machining operation), even if its faces are not connected.

    Parameters
    ----------
    part : TopoDS_Shape
        Finished part. It is meshed in place.
    tools : list of Tool
        ``(class_index, tool_shape)`` pairs. Pass them in *reverse* cutting
        order: a later feature that cuts through an earlier one then owns the
        shared faces.

    Returns
    -------
    labels : list of int
        Class index per face, 0 for stock, in the order of :func:`faces_of`.
    instances : list of int
        Instance id per face, -1 for stock. Ids are numbered 0, 1, ... in
        order of first appearance in the face list.
    """
    mesh_shape(part)
    labels, tool_ids = [], []
    for face in faces_of(part):
        point = face_sample_point(face)
        label, tool_id = 0, -1
        if point is not None:
            vertex = BRepBuilderAPI_MakeVertex(point).Vertex()
            best_dist = ON_TOOL_TOLERANCE
            for k, (class_idx, tool) in enumerate(tools):
                dist = BRepExtrema_DistShapeShape(vertex, tool)
                if dist.IsDone() and dist.Value() < best_dist:
                    best_dist, label, tool_id = dist.Value(), class_idx, k
        labels.append(label)
        tool_ids.append(tool_id)
    compact: dict[int, int] = {}
    instances = [
        -1 if t < 0 else compact.setdefault(t, len(compact)) for t in tool_ids
    ]
    return labels, instances


def label_faces(part: TopoDS_Shape, tools: list[Tool]) -> list[int]:
    """Class index per face, see :func:`label_faces_and_instances`."""
    return label_faces_and_instances(part, tools)[0]


# ---------------------------------------------------------------- Main entry point


def _make_block(rng: random.Random, max_features: int) -> tuple[TopoDS_Shape, list[Tool]]:
    """MFCAD-style block: random box, features of the original classes on all six sides."""
    L, W, H = rng.uniform(60, 120), rng.uniform(40, 100), rng.uniform(20, 50)
    part = make_box(0, 0, 0, L, W, H)
    frames = _face_frames(L, W, H)
    tools: list[Tool] = []
    for _ in range(rng.randint(1, max_features)):
        class_idx = rng.randint(1, 5)  # original classes only, no cutout/chamfer
        frame = rng.choice(frames)  # which side of the box
        U, V, depth = frame[3:]
        tool = _to_global(_feature_tool(CLASSES[class_idx], U, V, depth, rng), frame)
        new_part = try_cut(part, tool)
        if new_part is None:
            continue
        part = new_part
        tools.append((class_idx, tool))
    return part, tools


def _make_panel(rng: random.Random, max_features: int) -> tuple[TopoDS_Shape, list[Tool]]:
    """Flat panel: shaped outline, edge chamfers, then machining features."""
    L, W = rng.uniform(*PANEL_SIZE_RANGE), rng.uniform(*PANEL_SIZE_RANGE)
    H = float(rng.choices(PANEL_THICKNESSES, weights=PANEL_THICKNESS_WEIGHTS)[0])
    part = make_box(0, 0, 0, L, W, H)
    # Outline in plan view: stock, not in the tool list.
    part = _shape_corners(part, L, W, H, rng)
    part = _cut_notches(part, L, W, H, rng)
    # Edge treatment, then machining.
    part, tools = _add_edge_chamfers(part, L, W, H, rng)
    kinds, weights = zip(*PANEL_FEATURE_WEIGHTS.items())
    for _ in range(rng.randint(1, max_features)):
        kind = rng.choices(kinds, weights=weights)[0]
        tool = _panel_feature_tool(kind, part, L, W, H, rng)
        if tool is None:
            continue
        new_part = try_cut(part, tool)
        if new_part is None:
            continue
        part = new_part
        tools.append((CLS[kind], tool))
    return part, tools


def make_part(
    seed: int, max_features: int = 8
) -> tuple[TopoDS_Shape, list[int], list[int]]:
    """Generate one random part with per-face class and instance labels.

    Parameters
    ----------
    seed : int
        Seed for the random generator; the same seed gives the same part.
    max_features : int, default 8
        Upper bound for the number of machining features on a panel (drawn
        uniformly from 1..max). Blocks use at most 5.

    Returns
    -------
    part : TopoDS_Shape
        The machined solid.
    labels : list of int
        Class index (see :data:`CLASSES`) for every face, in the order of :func:`faces_of`.
    instances : list of int
        Instance id (machining operation) for every face, -1 for stock.

    Notes
    -----
    Operations whose boolean fails, yields an invalid solid or splits the part
    are silently skipped, so a part may end up with fewer features than drawn.
    """
    rng = random.Random(seed)
    if rng.random() < PANEL_FRACTION:
        part, tools = _make_panel(rng, max_features)
    else:
        part, tools = _make_block(rng, min(max_features, 5))
    # Later features overwrite earlier ones on shared faces -> check in reverse order.
    labels, instances = label_faces_and_instances(part, list(reversed(tools)))
    return part, labels, instances
