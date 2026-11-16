"""Synthetic dataset generator (MFCAD-style).

Every part starts as a random box ("stock"). Between 1 and ``max_features``
machining features are then cut into randomly chosen sides of the box by
boolean subtraction of a *tool body* (cylinder or box).

Labeling works geometrically, not via the modelling history: for every face of
the final B-Rep we pick a point that is guaranteed to lie on that face and ask
"does this point lie on one of the tool bodies?". If yes, the face was created
by that feature; otherwise it is an untouched stock face.

Pipeline of :func:`make_part`::

    random box  ->  for each feature: build tool in local frame
                                      -> move tool onto a stock side
                                      -> part = part - tool
                ->  label_faces(part, tools)  ->  (part, labels)

Notes
-----
The parts are fully determined by the seed. Changing the order or number of
``rng`` calls changes the whole dataset, so keep that in mind when editing
this file.
"""

import random

from OCP.BRep import BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf

# OCP 8 has no TopTools_IndexedMapOfShape; this is the equivalent template instance.
from OCP.OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedMapOfShape,
)
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

Vec3 = tuple[float, float, float]
#: Local frame of a stock side: (origin, normal, xdir, U, V, depth), see :func:`_face_frames`.
Frame = tuple[Vec3, Vec3, Vec3, float, float, float]
#: A feature's class index together with its tool body.
Tool = tuple[int, TopoDS_Shape]

# Class index = position in this list. Index 0 ("stock") means "not part of any feature".
CLASSES: list[str] = [
    "stock",
    "through_hole",
    "blind_hole",
    "pocket",
    "through_slot",
    "step",
]

# Tessellation settings used everywhere (labeling, prediction, rendering, GUI).
MESH_LINEAR_DEFLECTION = 0.2  # max. distance mesh <-> surface [model units, here mm]
MESH_ANGULAR_DEFLECTION = 0.3  # max. angle between adjacent mesh normals [rad]

# A point counts as "on a tool body" if it is closer than this [mm].
ON_TOOL_TOLERANCE = 1e-3

# Minimum distance of hole/pocket tools from the edge of the stock side [mm].
EDGE_MARGIN = 3.0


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
    fillet.Build()
    return fillet.Shape() if fillet.IsDone() else shape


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
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _feature_tool(
    kind: str, U: float, V: float, D: float, rng: random.Random
) -> TopoDS_Shape:
    """Create a random tool body for one feature in the local frame of a box side.

    Parameters
    ----------
    kind : str
        Feature class name, one of ``CLASSES[1:]``.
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


def label_faces(part: TopoDS_Shape, tools: list[Tool]) -> list[int]:
    """Assign a class index to every face of a part.

    A face gets the class of the *closest* tool body whose distance to the
    face's sample point is below :data:`ON_TOOL_TOLERANCE`, otherwise 0
    (stock). On ties the first tool in the list wins.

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
    list of int
        One class index per face, in the order of :func:`faces_of`.
    """
    mesh_shape(part)
    labels = []
    for face in faces_of(part):
        point = face_sample_point(face)
        label = 0
        if point is not None:
            vertex = BRepBuilderAPI_MakeVertex(point).Vertex()
            best_dist = ON_TOOL_TOLERANCE
            for class_idx, tool in tools:
                dist = BRepExtrema_DistShapeShape(vertex, tool)
                if dist.IsDone() and dist.Value() < best_dist:
                    best_dist, label = dist.Value(), class_idx
        labels.append(label)
    return labels


# ---------------------------------------------------------------- Main entry point


def make_part(seed: int, max_features: int = 5) -> tuple[TopoDS_Shape, list[int]]:
    """Generate one random part and its per-face labels.

    Parameters
    ----------
    seed : int
        Seed for the random generator; the same seed gives the same part.
    max_features : int, default 5
        Upper bound for the number of features (drawn uniformly from 1..max).

    Returns
    -------
    part : TopoDS_Shape
        The machined solid.
    labels : list of int
        Class index (see :data:`CLASSES`) for every face, in the order of :func:`faces_of`.

    Notes
    -----
    Features whose boolean cut fails or yields an invalid solid are silently
    skipped, so a part may end up with fewer features than drawn.
    """
    rng = random.Random(seed)
    L, W, H = rng.uniform(60, 120), rng.uniform(40, 100), rng.uniform(20, 50)
    part = make_box(0, 0, 0, L, W, H)
    frames = _face_frames(L, W, H)
    tools: list[Tool] = []
    for _ in range(rng.randint(1, max_features)):
        class_idx = rng.randint(1, len(CLASSES) - 1)  # any class except stock
        frame = rng.choice(frames)  # which side of the box
        U, V, depth = frame[3:]
        tool = _to_global(_feature_tool(CLASSES[class_idx], U, V, depth, rng), frame)
        cut = BRepAlgoAPI_Cut(part, tool)
        if not cut.IsDone():
            continue
        new_part = cut.Shape()
        if not BRepCheck_Analyzer(new_part).IsValid():
            continue
        part = new_part
        tools.append((class_idx, tool))
    # Later features overwrite earlier ones on shared faces -> check in reverse order.
    labels = label_faces(part, list(reversed(tools)))
    return part, labels
