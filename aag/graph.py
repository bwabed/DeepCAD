"""B-Rep -> Attributed Adjacency Graph (AAG).

Nodes  = faces, with intrinsic (pose-invariant) attributes.
Edges  = B-Rep edges shared by two faces, with convexity as the key attribute.
"""
import math

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.GProp import GProp_GProps
from OCP.GeomAbs import (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere,
                         GeomAbs_Torus, GeomAbs_Line, GeomAbs_Circle)
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap,
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as AncestorMap)
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_WIRE, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Vec

SURF_TYPES = [GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus]
CURVE_TYPES = [GeomAbs_Line, GeomAbs_Circle]
CONVEX, CONCAVE, SMOOTH = 0, 1, 2

NODE_DIM = len(SURF_TYPES) + 1 + 4   # type one-hot (+other), log-area, area-frac, n_inner_loops, radius
EDGE_DIM = 3 + len(CURVE_TYPES) + 1 + 1 + 2  # convexity, curve type (+other), log-length, cos/sin angle


def _one_hot(val, options):
    v = [0.0] * (len(options) + 1)
    v[options.index(val) if val in options else len(options)] = 1.0
    return v


def _face_normal(face, pnt):
    surf = BRep_Tool.Surface_s(face)
    proj = GeomAPI_ProjectPointOnSurf(pnt, surf)
    u, v = proj.LowerDistanceParameters()
    props = BRepLProp_SLProps(BRepAdaptor_Surface(face), u, v, 1, 1e-6)
    if not props.IsNormalDefined():
        return None
    n = gp_Vec(props.Normal())
    if face.Orientation() == TopAbs_REVERSED:
        n.Reverse()
    return n


def _edge_in_face(edge, face):
    """The edge as oriented inside the given face (orientation matters for convexity)."""
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        e = exp.Current()
        if e.IsSame(edge):
            return TopoDS.Edge(e)
        exp.Next()
    return edge


def edge_convexity(edge, f1, f2, smooth_tol_deg=2.0):
    curve = BRepAdaptor_Curve(_edge_in_face(edge, f1))
    t = 0.5 * (curve.FirstParameter() + curve.LastParameter())
    p, d1 = curve.Value(t), gp_Vec()
    curve.D1(t, p, d1)
    if _edge_in_face(edge, f1).Orientation() == TopAbs_REVERSED:
        d1.Reverse()
    n1, n2 = _face_normal(f1, p), _face_normal(f2, p)
    if n1 is None or n2 is None or d1.Magnitude() < 1e-12:
        return SMOOTH, 0.0
    angle = n1.Angle(n2)
    if math.degrees(angle) < smooth_tol_deg:
        return SMOOTH, angle
    s = n1.Crossed(n2).Dot(d1)
    return (CONVEX if s > 0 else CONCAVE), angle


def build_aag(shape):
    """Returns dict(x, edge_index, edge_attr, faces). Edges are stored in both directions."""
    fmap = ShapeMap()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    faces = [TopoDS.Face(fmap.FindKey(i)) for i in range(1, fmap.Extent() + 1)]

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, props)
    total_area = props.Mass()

    x = []
    for f in faces:
        ad = BRepAdaptor_Surface(f)
        st = ad.GetType()
        fp = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, fp)
        n_wires = 0
        w = TopExp_Explorer(f, TopAbs_WIRE)
        while w.More():
            n_wires += 1
            w.Next()
        radius = ad.Cylinder().Radius() if st == GeomAbs_Cylinder else 0.0
        scale = math.sqrt(total_area)
        x.append(_one_hot(st, SURF_TYPES) + [
            math.log(fp.Mass() + 1e-9) - math.log(total_area),
            fp.Mass() / total_area,
            float(n_wires - 1),
            radius / scale,
        ])

    emap = AncestorMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    src, dst, attr = [], [], []
    for i in range(1, emap.Extent() + 1):
        edge = TopoDS.Edge(emap.FindKey(i))
        anc = [TopoDS.Face(a) for a in emap.FindFromIndex(i)]
        idx = []
        for a in anc:
            j = fmap.FindIndex(a) - 1
            if j not in idx:
                idx.append(j)
        if len(idx) != 2:      # seam edges (cylinder) or free edges
            continue
        a, b = idx
        conv, ang = edge_convexity(edge, faces[a], faces[b])
        ctype = BRepAdaptor_Curve(edge).GetType()
        ep = GProp_GProps()
        BRepGProp.LinearProperties_s(edge, ep)
        feat = [0.0] * 3
        feat[conv] = 1.0
        feat += _one_hot(ctype, CURVE_TYPES)
        feat += [math.log(ep.Mass() + 1e-9) - 0.5 * math.log(total_area), math.cos(ang), math.sin(ang)]
        for s_, d_ in ((a, b), (b, a)):
            src.append(s_)
            dst.append(d_)
            attr.append(feat)

    return dict(
        x=np.asarray(x, dtype=np.float32),
        edge_index=np.asarray([src, dst], dtype=np.int64).reshape(2, -1),
        edge_attr=np.asarray(attr, dtype=np.float32).reshape(-1, EDGE_DIM),
        faces=faces,
    )
