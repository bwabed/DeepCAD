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

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.GProp import GProp_GProps
from OCP.GeomAbs import (GeomAbs_Circle, GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane,
                         GeomAbs_Sphere, GeomAbs_Torus)
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
# OCP 8 replacements for TopTools_IndexedMapOfShape / TopTools_IndexedDataMapOfShapeListOfShape.
from OCP.OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as AncestorMap,
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap)
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_WIRE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Vec

SURF_TYPES = [GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus]
CURVE_TYPES = [GeomAbs_Line, GeomAbs_Circle]
CONVEX, CONCAVE, SMOOTH = 0, 1, 2   # index into the convexity one-hot

NODE_DIM = len(SURF_TYPES) + 1 + 4           # type one-hot (+other), log-area, area-frac, n_inner_loops, radius
EDGE_DIM = 3 + len(CURVE_TYPES) + 1 + 1 + 2  # convexity, curve type (+other), log-length, cos/sin angle

SMOOTH_TOL_DEG = 2.0   # face normals closer than this -> tangent ("smooth") transition


def _one_hot(val, options):
    """One-hot vector of length ``len(options) + 1``; the last slot means "none of the options"."""
    vec = [0.0] * (len(options) + 1)
    vec[options.index(val) if val in options else len(options)] = 1.0
    return vec


def _face_normal(face, pnt):
    """Outward unit normal of ``face`` at (the projection of) point ``pnt``, or None if undefined.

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


def _edge_in_face(edge, face):
    """The edge as oriented inside the given face (orientation matters for convexity).

    A shared edge appears in both faces with opposite orientations. We need the
    instance belonging to ``face`` to know in which direction the face's
    boundary runs along it.
    """
    explorer = TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        candidate = explorer.Current()
        if candidate.IsSame(edge):
            return TopoDS.Edge(candidate)
        explorer.Next()
    return edge


def edge_convexity(edge, f1, f2, smooth_tol_deg=SMOOTH_TOL_DEG):
    """Classify the transition between faces ``f1`` and ``f2`` across ``edge``.

    Returns ``(kind, angle)`` with kind in {CONVEX, CONCAVE, SMOOTH} and the
    angle between the outward normals in radians, evaluated at the edge's
    parameter midpoint.

    Geometry: let ``t`` be the edge tangent, oriented as the edge runs in the
    boundary of ``f1`` (material of f1 on the left when looking along the
    outward normal ``n1``). Then ``(n1 x n2) . t > 0`` means the surfaces bend
    away from the material -> convex (e.g. outer box edge); negative means
    concave (e.g. pocket floor meeting its wall).
    """
    edge_f1 = _edge_in_face(edge, f1)
    curve = BRepAdaptor_Curve(edge_f1)
    t_mid = 0.5 * (curve.FirstParameter() + curve.LastParameter())
    point, tangent = curve.Value(t_mid), gp_Vec()
    curve.D1(t_mid, point, tangent)              # point and first derivative at t_mid
    if edge_f1.Orientation() == TopAbs_REVERSED:  # curve parametrization runs against the face boundary
        tangent.Reverse()
    n1, n2 = _face_normal(f1, point), _face_normal(f2, point)
    if n1 is None or n2 is None or tangent.Magnitude() < 1e-12:
        return SMOOTH, 0.0
    angle = n1.Angle(n2)
    if math.degrees(angle) < smooth_tol_deg:
        return SMOOTH, angle
    side = n1.Crossed(n2).Dot(tangent)
    return (CONVEX if side > 0 else CONCAVE), angle


def _count_wires(face):
    """Number of boundary loops (wires) of a face: 1 outer + inner loops."""
    n_wires = 0
    explorer = TopExp_Explorer(face, TopAbs_WIRE)
    while explorer.More():
        n_wires += 1
        explorer.Next()
    return n_wires


def _node_features(face, total_area):
    """Attribute vector of one face (see module docstring for the layout)."""
    surface = BRepAdaptor_Surface(face)
    surf_type = surface.GetType()
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area = props.Mass()   # "mass" of a surface property = its area
    radius = surface.Cylinder().Radius() if surf_type == GeomAbs_Cylinder else 0.0
    return _one_hot(surf_type, SURF_TYPES) + [
        math.log(area + 1e-9) - math.log(total_area),
        area / total_area,
        float(_count_wires(face) - 1),
        radius / math.sqrt(total_area),
    ]


def _edge_features(edge, f1, f2, total_area):
    """Attribute vector of one shared edge (see module docstring for the layout)."""
    convexity, angle = edge_convexity(edge, f1, f2)
    curve_type = BRepAdaptor_Curve(edge).GetType()
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(edge, props)
    length = props.Mass()  # "mass" of a linear property = its length
    feat = [0.0] * 3
    feat[convexity] = 1.0
    feat += _one_hot(curve_type, CURVE_TYPES)
    feat += [math.log(length + 1e-9) - 0.5 * math.log(total_area), math.cos(angle), math.sin(angle)]
    return feat


def build_aag(shape):
    """Build the AAG of a B-Rep solid.

    Returns a dict with

    * ``x``          float32 [n_faces, NODE_DIM] node attributes,
    * ``edge_index`` int64 [2, n_edges] (source row, target row), both directions,
    * ``edge_attr``  float32 [n_edges, EDGE_DIM],
    * ``faces``      list of the TopoDS_Face objects; node i is ``faces[i]``.

    Face order matches :func:`aag.generate.faces_of`.
    """
    face_map = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    faces = [TopoDS.Face(face_map.FindKey(i)) for i in range(1, face_map.Extent() + 1)]  # OCC is 1-based

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    total_area = props.Mass()

    x = [_node_features(face, total_area) for face in faces]

    # For every edge: the list of faces that contain it (its "ancestors").
    edge_to_faces = AncestorMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, edge_to_faces)
    src, dst, attr = [], [], []
    for i in range(1, edge_to_faces.Extent() + 1):
        edge = TopoDS.Edge(edge_to_faces.FindKey(i))
        # Node indices of the adjacent faces, without duplicates (a seam edge
        # is listed twice for the same face).
        nodes = []
        for ancestor in edge_to_faces.FindFromIndex(i):
            j = face_map.FindIndex(TopoDS.Face(ancestor)) - 1
            if j not in nodes:
                nodes.append(j)
        if len(nodes) != 2:      # seam edges (cylinder) or free edges -> no graph edge
            continue
        a, b = nodes
        feat = _edge_features(edge, faces[a], faces[b], total_area)
        for s, d in ((a, b), (b, a)):   # store both directions with identical attributes
            src.append(s)
            dst.append(d)
            attr.append(feat)

    return dict(
        x=np.asarray(x, dtype=np.float32),
        edge_index=np.asarray([src, dst], dtype=np.int64).reshape(2, -1),
        edge_attr=np.asarray(attr, dtype=np.float32).reshape(-1, EDGE_DIM),
        faces=faces,
    )
