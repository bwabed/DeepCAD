"""B-Rep -> Attributed Adjacency Graph (AAG).

* **Nodes** = faces of the B-Rep.
* **Edges** = B-Rep edges shared by exactly two faces. Each one is stored in
  both directions (a->b and b->a), as message passing expects directed edges.

All attributes are deliberately *pose-invariant* (no absolute positions or
directions), so the model does not care how a part is rotated or translated.
Sizes are normalized by the part's total surface area, so it is also largely
scale-invariant.

Node attributes (``NODE_DIM`` = 10)::

    [0:6]  surface type one-hot: plane, cylinder, cone, sphere, torus, other
    [6]    log(face area / total area)
    [7]    face area / total area
    [8]    number of inner loops (holes in the face)
    [9]    cylinder radius / sqrt(total area), 0 for non-cylinders

Edge attributes (``EDGE_DIM`` = 9)::

    [0:3]  convexity one-hot: convex, concave, smooth
    [3:6]  curve type one-hot: line, circle, other
    [6]    log(edge length / sqrt(total area))
    [7:9]  cos / sin of the angle between the two face normals

Convexity is the single most informative attribute: e.g. a pocket floor meets
its walls along concave edges, whereas the outside of a box is all convex.
"""

import math
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.GProp import GProp_GProps
from OCP.GeomAbs import (
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf

# OCP 8 replacements for TopTools_IndexedMapOfShape / TopTools_IndexedDataMapOfShapeListOfShape.
from OCP.OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as AncestorMap,
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap,
)
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Shape
from OCP.gp import gp_Pnt, gp_Vec

SURF_TYPES = [
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
]
CURVE_TYPES = [GeomAbs_Line, GeomAbs_Circle]
CONVEX, CONCAVE, SMOOTH = 0, 1, 2  # index into the convexity one-hot

NODE_DIM = (
    len(SURF_TYPES) + 1 + 4
)  # type one-hot (+other), log-area, area-frac, n_inner_loops, radius
EDGE_DIM = (
    3 + len(CURVE_TYPES) + 1 + 1 + 2
)  # convexity, curve type (+other), log-length, cos/sin angle

SMOOTH_TOL_DEG = 2.0  # face normals closer than this -> tangent ("smooth") transition


class AAG(TypedDict, total=False):
    """Attributed adjacency graph of one part, as numpy arrays.

    Produced by :func:`build_aag` (with ``faces``) or loaded from a dataset
    ``.npz`` file (with ``y``, without ``faces``).

    Attributes
    ----------
    x : ndarray of float32, shape (n_faces, NODE_DIM)
        Node attributes.
    edge_index : ndarray of int64, shape (2, n_edges)
        Source (row 0) and target (row 1) node of every directed edge.
    edge_attr : ndarray of float32, shape (n_edges, EDGE_DIM)
        Edge attributes.
    pos : ndarray of float32, shape (n_faces, 3)
        Face centroid divided by sqrt(total area). Not a node attribute (the
        absolute position is meaningless); only distances between faces are
        used, by the instance head.
    y : ndarray of int64, shape (n_faces,)
        Class index per face (only in the dataset).
    axis : ndarray of float32, shape (n_faces, 7)
        Orientation of the underlying surface, used only by the instance
        head: ``[kind, dx, dy, dz, ax, ay, az]`` with kind 1 = plane (d =
        normal, a = centroid), 2 = cylinder/cone (d = axis direction, a = a
        point on the axis), 0 = other (rest zero). ``a`` is divided by
        sqrt(total area) like ``pos``; the sign of ``d`` is arbitrary.
    inst : ndarray of int64, shape (n_faces,)
        Instance (machining operation) per face, -1 for stock (only in the dataset).
    faces : list of TopoDS_Face
        The B-Rep face of each node (only from :func:`build_aag`).
    """

    x: NDArray[np.float32]
    edge_index: NDArray[np.int64]
    edge_attr: NDArray[np.float32]
    pos: NDArray[np.float32]
    axis: NDArray[np.float32]
    y: NDArray[np.int64]
    inst: NDArray[np.int64]
    faces: list[TopoDS_Face]


def _one_hot(val: Any, options: list[Any]) -> list[float]:
    """Encode a value as one-hot vector with an extra "other" slot.

    Parameters
    ----------
    val : Any
        Value to encode.
    options : list
        Known values.

    Returns
    -------
    list of float
        Length ``len(options) + 1``; the last slot means "none of the options".
    """
    vec = [0.0] * (len(options) + 1)
    vec[options.index(val) if val in options else len(options)] = 1.0
    return vec


def _face_normal(face: TopoDS_Face, pnt: gp_Pnt) -> gp_Vec | None:
    """Compute the outward unit normal of a face near a point.

    Parameters
    ----------
    face : TopoDS_Face
        Face to evaluate.
    pnt : gp_Pnt
        Point on or near the face; it is projected onto the surface first.

    Returns
    -------
    gp_Vec or None
        Outward normal, or ``None`` where the normal is undefined (e.g. apex of a cone).

    Notes
    -----
    The surface normal from OCC refers to the underlying geometric surface. If
    the face uses that surface reversed, the material side is flipped, so the
    normal must be flipped too to point out of the solid.
    """
    surf = BRep_Tool.Surface_s(face)
    proj = GeomAPI_ProjectPointOnSurf(pnt, surf)
    u, v = proj.LowerDistanceParameters()
    props = BRepLProp_SLProps(BRepAdaptor_Surface(face), u, v, 1, 1e-6)
    if not props.IsNormalDefined():
        return None
    normal = gp_Vec(props.Normal())
    if face.Orientation() == TopAbs_REVERSED:
        normal.Reverse()
    return normal


def _edge_in_face(edge: TopoDS_Edge, face: TopoDS_Face) -> TopoDS_Edge:
    """Return the edge with the orientation it has inside the given face.

    A shared edge appears in both faces with opposite orientations. We need the
    instance belonging to ``face`` to know in which direction the face's
    boundary runs along it.

    Parameters
    ----------
    edge : TopoDS_Edge
        Edge in any orientation.
    face : TopoDS_Face
        Face that contains the edge.

    Returns
    -------
    TopoDS_Edge
        The face's own instance of the edge, or ``edge`` itself if not found.
    """
    explorer = TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        candidate = explorer.Current()
        if candidate.IsSame(edge):
            return TopoDS.Edge(candidate)
        explorer.Next()
    return edge


def edge_convexity(
    edge: TopoDS_Edge,
    f1: TopoDS_Face,
    f2: TopoDS_Face,
    smooth_tol_deg: float = SMOOTH_TOL_DEG,
) -> tuple[int, float]:
    """Classify the transition between two faces across their shared edge.

    Parameters
    ----------
    edge : TopoDS_Edge
        Edge shared by ``f1`` and ``f2``.
    f1, f2 : TopoDS_Face
        The two adjacent faces.
    smooth_tol_deg : float, default SMOOTH_TOL_DEG
        Normal angles below this (in degrees) count as smooth.

    Returns
    -------
    kind : int
        :data:`CONVEX`, :data:`CONCAVE` or :data:`SMOOTH`.
    angle : float
        Angle between the outward normals in radians, at the edge's parameter midpoint.

    Notes
    -----
    Let ``t`` be the edge tangent, oriented as the edge runs in the boundary
    of ``f1`` (material of f1 on the left when looking along the outward
    normal ``n1``). Then ``(n1 x n2) . t > 0`` means the surfaces bend away
    from the material -> convex (e.g. outer box edge); negative means concave
    (e.g. pocket floor meeting its wall).
    """
    edge_f1 = _edge_in_face(edge, f1)
    curve = BRepAdaptor_Curve(edge_f1)
    t_mid = 0.5 * (curve.FirstParameter() + curve.LastParameter())
    point, tangent = curve.Value(t_mid), gp_Vec()
    curve.D1(t_mid, point, tangent)  # point and first derivative at t_mid
    if (
        edge_f1.Orientation() == TopAbs_REVERSED
    ):  # curve parametrization runs against the face boundary
        tangent.Reverse()
    n1, n2 = _face_normal(f1, point), _face_normal(f2, point)
    if n1 is None or n2 is None or tangent.Magnitude() < 1e-12:
        return SMOOTH, 0.0
    angle = n1.Angle(n2)
    if math.degrees(angle) < smooth_tol_deg:
        return SMOOTH, angle
    side = n1.Crossed(n2).Dot(tangent)
    return (CONVEX if side > 0 else CONCAVE), angle


def _count_wires(face: TopoDS_Face) -> int:
    """Count the boundary loops (wires) of a face.

    Parameters
    ----------
    face : TopoDS_Face
        Face to inspect.

    Returns
    -------
    int
        1 outer loop + number of inner loops.
    """
    n_wires = 0
    explorer = TopExp_Explorer(face, TopAbs_WIRE)
    while explorer.More():
        n_wires += 1
        explorer.Next()
    return n_wires


def _node_features(face: TopoDS_Face, total_area: float) -> list[float]:
    """Compute the attribute vector of one face.

    Parameters
    ----------
    face : TopoDS_Face
        Face to describe.
    total_area : float
        Surface area of the whole part, used for normalization.

    Returns
    -------
    list of float
        ``NODE_DIM`` values, layout see module docstring.
    """
    surface = BRepAdaptor_Surface(face)
    surf_type = surface.GetType()
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area = props.Mass()  # "mass" of a surface property = its area
    radius = surface.Cylinder().Radius() if surf_type == GeomAbs_Cylinder else 0.0
    return _one_hot(surf_type, SURF_TYPES) + [
        math.log(area + 1e-9) - math.log(total_area),
        area / total_area,
        float(_count_wires(face) - 1),
        radius / math.sqrt(total_area),
    ]


def _centroid(face: TopoDS_Face) -> tuple[float, float, float]:
    """Area centroid of a face [model units]."""
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    c = props.CentreOfMass()
    return c.X(), c.Y(), c.Z()


def _surface_axis(
    face: TopoDS_Face, centroid: tuple[float, float, float]
) -> list[float]:
    """Orientation ``[kind, d, a]`` of a face's surface, see :class:`AAG` ``axis``."""
    surface = BRepAdaptor_Surface(face)
    surf_type = surface.GetType()
    if surf_type == GeomAbs_Plane:
        d = surface.Plane().Axis().Direction()
        return [1.0, d.X(), d.Y(), d.Z(), *centroid]
    if surf_type in (GeomAbs_Cylinder, GeomAbs_Cone):
        ax = (
            surface.Cylinder() if surf_type == GeomAbs_Cylinder else surface.Cone()
        ).Axis()
        d, p = ax.Direction(), ax.Location()
        return [2.0, d.X(), d.Y(), d.Z(), p.X(), p.Y(), p.Z()]
    return [0.0] * 7


def _edge_features(
    edge: TopoDS_Edge, f1: TopoDS_Face, f2: TopoDS_Face, total_area: float
) -> list[float]:
    """Compute the attribute vector of one shared edge.

    Parameters
    ----------
    edge : TopoDS_Edge
        Edge shared by ``f1`` and ``f2``.
    f1, f2 : TopoDS_Face
        The two adjacent faces.
    total_area : float
        Surface area of the whole part, used for normalization.

    Returns
    -------
    list of float
        ``EDGE_DIM`` values, layout see module docstring. Symmetric in ``f1``
        and ``f2``, so the same vector is used for both edge directions.
    """
    convexity, angle = edge_convexity(edge, f1, f2)
    curve_type = BRepAdaptor_Curve(edge).GetType()
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(edge, props)
    length = props.Mass()  # "mass" of a linear property = its length
    feat = [0.0] * 3
    feat[convexity] = 1.0
    feat += _one_hot(curve_type, CURVE_TYPES)
    feat += [
        math.log(length + 1e-9) - 0.5 * math.log(total_area),
        math.cos(angle),
        math.sin(angle),
    ]
    return feat


def build_aag(shape: TopoDS_Shape) -> AAG:
    """Build the attributed adjacency graph of a B-Rep solid.

    Parameters
    ----------
    shape : TopoDS_Shape
        The part.

    Returns
    -------
    AAG
        Dict with ``x``, ``edge_index``, ``edge_attr``, ``pos``, ``axis`` and ``faces``; node
        ``i`` is ``faces[i]``. Every edge is stored in both directions. Face
        order matches :func:`aag.generate.faces_of`.
    """
    face_map = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    faces = [
        TopoDS.Face(face_map.FindKey(i)) for i in range(1, face_map.Extent() + 1)
    ]  # OCC is 1-based

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    total_area = props.Mass()

    x = [_node_features(face, total_area) for face in faces]
    pos = [_centroid(face) for face in faces]
    axis = np.asarray(
        [_surface_axis(face, c) for face, c in zip(faces, pos)], dtype=np.float32
    ).reshape(-1, 7)
    axis[:, 4:] /= math.sqrt(total_area)

    # For every edge: the list of faces that contain it (its "ancestors").
    edge_to_faces = AncestorMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, edge_to_faces)
    src: list[int] = []
    dst: list[int] = []
    attr: list[list[float]] = []
    for i in range(1, edge_to_faces.Extent() + 1):
        edge = TopoDS.Edge(edge_to_faces.FindKey(i))
        # Node indices of the adjacent faces, without duplicates (a seam edge
        # is listed twice for the same face).
        nodes: list[int] = []
        for ancestor in edge_to_faces.FindFromIndex(i):
            j = face_map.FindIndex(TopoDS.Face(ancestor)) - 1
            if j not in nodes:
                nodes.append(j)
        if len(nodes) != 2:  # seam edges (cylinder) or free edges -> no graph edge
            continue
        a, b = nodes
        feat = _edge_features(edge, faces[a], faces[b], total_area)
        for s, d in ((a, b), (b, a)):  # store both directions with identical attributes
            src.append(s)
            dst.append(d)
            attr.append(feat)

    return AAG(
        x=np.asarray(x, dtype=np.float32),
        edge_index=np.asarray([src, dst], dtype=np.int64).reshape(2, -1),
        edge_attr=np.asarray(attr, dtype=np.float32).reshape(-1, EDGE_DIM),
        pos=np.asarray(pos, dtype=np.float32) / math.sqrt(total_area),
        axis=axis,
        faces=faces,
    )


def split_instances(inst: NDArray[np.int64], edge_index: NDArray[np.int64]) -> NDArray[np.int64]:
    """Split every instance into its connected parts in the AAG.

    One instance = one *connected* machining operation: a chamfer interrupted
    by a notch or a slot cut in two by a cutout becomes two instances.

    Parameters
    ----------
    inst : ndarray of int, shape (n_faces,)
        Instance id per face (-1 = stock), e.g. one id per tool body.
    edge_index : ndarray of int, shape (2, n_edges)
        AAG edges.

    Returns
    -------
    ndarray of int, shape (n_faces,)
        New compact instance ids (numbered by smallest face index), -1 for stock.
    """
    parent = np.arange(len(inst))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edge_index.T:
        if inst[a] >= 0 and inst[a] == inst[b]:
            parent[find(a)] = find(b)
    out = np.full(len(inst), -1, dtype=np.int64)
    ids: dict[int, int] = {}
    for f in range(len(inst)):
        if inst[f] >= 0:
            out[f] = ids.setdefault(find(f), len(ids))
    return out
