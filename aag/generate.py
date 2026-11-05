"""Synthetic dataset generator (MFCAD-style).

A random box stock gets 1..N machining features cut into random faces.
Each face of the resulting B-Rep is labeled with the feature whose tool body
it lies on (geometric containment test), otherwise as 'stock'.
"""
import random

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedMapOfShape
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt, gp_Dir, gp_Ax2, gp_Ax3, gp_Trsf, gp_Vec

CLASSES = ["stock", "through_hole", "blind_hole", "pocket", "through_slot", "step"]


def _box(x0, y0, z0, x1, y1, z1):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def _cyl(x, y, r, z0, z1):
    ax = gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1))
    return BRepPrimAPI_MakeCylinder(ax, r, z1 - z0).Shape()


def _fillet_vertical(shape, r):
    mk = BRepFilletAPI_MakeFillet(shape)
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    seen = TopTools_IndexedMapOfShape()
    while exp.More():
        e = TopoDS.Edge(exp.Current())
        exp.Next()
        if seen.Contains(e):
            continue
        seen.Add(e)
        v = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(e, TopAbs_VERTEX, v)
        p1 = BRep_Tool.Pnt_s(TopoDS.Vertex(v.FindKey(1)))
        p2 = BRep_Tool.Pnt_s(TopoDS.Vertex(v.FindKey(v.Extent())))
        if abs(p1.X() - p2.X()) < 1e-6 and abs(p1.Y() - p2.Y()) < 1e-6:
            mk.Add(r, e)
    mk.Build()
    return mk.Shape() if mk.IsDone() else shape


def _face_frames(L, W, H):
    """For each of the 6 stock faces: (origin, normal, xdir, U, V, depth)."""
    return [
        ((0, 0, H), (0, 0, 1), (1, 0, 0), L, W, H),          # top
        ((0, W, 0), (0, 0, -1), (1, 0, 0), L, W, H),         # bottom
        ((0, 0, 0), (0, -1, 0), (1, 0, 0), L, H, W),         # front
        ((L, W, 0), (0, 1, 0), (-1, 0, 0), L, H, W),         # back
        ((L, 0, 0), (1, 0, 0), (0, 1, 0), W, H, L),          # right
        ((0, W, 0), (-1, 0, 0), (0, -1, 0), W, H, L),        # left
    ]


def _to_global(shape, frame):
    o, n, x, *_ = frame
    t = gp_Trsf()
    t.SetTransformation(gp_Ax3(gp_Pnt(*o), gp_Dir(*n), gp_Dir(*x)), gp_Ax3())
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def _feature_tool(kind, U, V, D, rng):
    """Tool body in local frame: face at z=0, material at z<0, u in [0,U], v in [0,V]."""
    m = 3.0
    if kind == "through_hole":
        r = rng.uniform(2, min(U, V) / 6)
        return _cyl(rng.uniform(r + m, U - r - m), rng.uniform(r + m, V - r - m), r, -D - 1, 1)
    if kind == "blind_hole":
        r = rng.uniform(2, min(U, V) / 6)
        d = rng.uniform(0.2, 0.7) * D
        return _cyl(rng.uniform(r + m, U - r - m), rng.uniform(r + m, V - r - m), r, -d, 1)
    if kind == "pocket":
        w, l = rng.uniform(0.15, 0.45) * U, rng.uniform(0.15, 0.45) * V
        x, y = rng.uniform(m, U - w - m), rng.uniform(m, V - l - m)
        d = rng.uniform(0.2, 0.6) * D
        tool = _box(x, y, -d, x + w, y + l, 1)
        if rng.random() < 0.5:
            tool = _fillet_vertical(tool, rng.uniform(0.5, min(w, l) / 4))
        return tool
    if kind == "through_slot":
        w = rng.uniform(0.1, 0.3) * V
        y = rng.uniform(m, V - w - m)
        d = rng.uniform(0.15, 0.5) * D
        return _box(-1, y, -d, U + 1, y + w, 1)
    if kind == "step":
        a = rng.uniform(0.1, 0.3) * U
        d = rng.uniform(0.15, 0.5) * D
        return _box(-1, -1, -d, a, V + 1, 1)
    raise ValueError(kind)


def faces_of(shape):
    m = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, m)
    return [TopoDS.Face(m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def face_sample_point(face):
    """Centroid of the largest mesh triangle: guaranteed to lie inside the trimmed face."""
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return None
    tr = loc.Transformation()
    best, best_a = None, -1.0
    for i in range(1, tri.NbTriangles() + 1):
        a, b, c = tri.Triangle(i).Get()
        pa, pb, pc = (tri.Node(k).Transformed(tr) for k in (a, b, c))
        area = gp_Vec(pa, pb).Crossed(gp_Vec(pa, pc)).Magnitude()
        if area > best_a:
            best_a = area
            best = gp_Pnt((pa.X() + pb.X() + pc.X()) / 3, (pa.Y() + pb.Y() + pc.Y()) / 3,
                          (pa.Z() + pb.Z() + pc.Z()) / 3)
    # the centroid lies on the triangle chord; project it back onto the curved surface
    proj = GeomAPI_ProjectPointOnSurf(best, BRep_Tool.Surface_s(face))
    return proj.NearestPoint() if proj.NbPoints() else best


def label_faces(part, tools):
    BRepMesh_IncrementalMesh(part, 0.2, False, 0.3, True)
    labels = []
    for f in faces_of(part):
        p = face_sample_point(f)
        lab = 0
        if p is not None:
            v = BRepBuilderAPI_MakeVertex(p).Vertex()
            best = 1e-3
            for kind_id, tool in tools:
                d = BRepExtrema_DistShapeShape(v, tool)
                if d.IsDone() and d.Value() < best:
                    best, lab = d.Value(), kind_id
        labels.append(lab)
    return labels


def make_part(seed, max_features=5):
    rng = random.Random(seed)
    L, W, H = rng.uniform(60, 120), rng.uniform(40, 100), rng.uniform(20, 50)
    part = _box(0, 0, 0, L, W, H)
    frames = _face_frames(L, W, H)
    tools = []
    for _ in range(rng.randint(1, max_features)):
        kind_id = rng.randint(1, len(CLASSES) - 1)
        frame = rng.choice(frames)
        tool = _to_global(_feature_tool(CLASSES[kind_id], *frame[3:], rng), frame)
        cut = BRepAlgoAPI_Cut(part, tool)
        if not cut.IsDone():
            continue
        new = cut.Shape()
        if not BRepCheck_Analyzer(new).IsValid():
            continue
        part = new
        tools.append((kind_id, tool))
    # later features overwrite earlier ones on shared faces -> check in reverse order
    labels = label_faces(part, list(reversed(tools)))
    return part, labels
