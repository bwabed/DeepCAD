"""Edge-conditioned GNN for per-face classification, in plain PyTorch (no PyG/DGL needed).

Architecture of :class:`AAGNetLite`::

    node attrs --enc_n--> h (dim)          edge attrs --enc_e--> e (dim/2)
                          |
                          v  x `layers`
              EdgeConvLayer(h, edge_index, e)
                          |
              h_i  ++  mean_over_graph(h)   (global context appended to every face)
                          |
                        head --> class logits per face
                          |
          (optional) inst_emb --> z_i;  pair MLP([|z_i - z_j|, z_i * z_j, pair attrs])
                          --> logit "faces i and j belong to the same feature instance"

One message-passing step (:class:`EdgeConvLayer`), for target node i and its
neighbours j::

    m_ij = MLP_msg([h_i, h_j, e_ij])
    h_i <- LayerNorm(h_i + MLP_upd([h_i, mean_j m_ij, max_j m_ij]))

The edge attributes (convexity!) enter every message, so a face "knows" not
only who its neighbours are but also how it is connected to them.

Graphs are batched like in PyG: all graphs of a batch become one large
disconnected graph, and a ``batch`` vector maps each node to its graph.

Instance segmentation (like AAGNet): for every pair of faces of the same part
the model predicts whether both belong to the same machining operation.
Because the node attributes are position-invariant, two identical holes have
(almost) identical embeddings; the pair MLP therefore also gets invariant pair
attributes (:data:`PAIR_DIM`): centroid distance, hop distance in the AAG,
whether the two surfaces are parallel and coplanar (planes) or coaxial
(cylinders/cones) - pieces of one groove that a cutout cut in two lie in the
same planes - and the offset between their "floors" (:func:`floor_offset`):
two touching pockets of different depth cannot be one instance.
Instances are then formed with :func:`group_instances` (average linkage).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

if (
    TYPE_CHECKING
):  # only for type hints: keeps this module free of the OCP dependency at runtime
    from aag.graph import AAG


#: Pair attributes: centroid distance, log of it, hop distance / MAX_HOP, adjacent
#: flag, |d_i . d_j| (parallel surfaces), log of the plane/axis offset, a flag
#: whether that offset is defined (both planes or both cylinders/cones), log of
#: the "floor offset" and a flag whether it is defined (see pair_attributes).
PAIR_DIM = 9
INSTANCE_THRESHOLD = 0.7  # grouping threshold, see group_instances
#: Index of the "concave" entry in the edge convexity one-hot (aag.graph.CONCAVE).
CONCAVE_ATTR = 1
#: Normals with |n_i . n_j| above this count as parallel.
PARALLEL_TOL = 0.9999
#: Hop distances are capped at this value.
MAX_HOP = 8


def mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    """Build a two-layer MLP: Linear -> LayerNorm -> GELU -> Linear.

    Parameters
    ----------
    in_dim, hidden_dim, out_dim : int
        Input, hidden and output size.

    Returns
    -------
    nn.Sequential
        The MLP.
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


class EdgeConvLayer(nn.Module):
    """One round of edge-conditioned message passing with residual update.

    Parameters
    ----------
    dim : int
        Node feature size (input = output).
    edim : int
        Edge feature size.
    """

    def __init__(self, dim: int, edim: int) -> None:
        super().__init__()
        self.msg = mlp(
            2 * dim + edim, dim, dim
        )  # builds a message from (receiver, sender, edge)
        self.upd = mlp(3 * dim, dim, dim)  # combines own state with aggregated messages
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: Tensor, edge_index: Tensor, e: Tensor) -> Tensor:
        """Update all node features once.

        Parameters
        ----------
        h : Tensor, shape (n_nodes, dim)
            Node features.
        edge_index : Tensor of int64, shape (2, n_edges)
            Source (row 0) and target (row 1) node indices.
        e : Tensor, shape (n_edges, edim)
            Edge features.

        Returns
        -------
        Tensor, shape (n_nodes, dim)
            Updated node features.
        """
        src, dst = edge_index
        # One message per directed edge, delivered to the target node `dst`.
        m = self.msg(torch.cat([h[dst], h[src], e], dim=-1))
        n = h.size(0)

        # Mean aggregation: sum messages per target node, divide by in-degree.
        deg = (
            torch.zeros(n, 1, device=h.device)
            .index_add_(0, dst, torch.ones_like(m[:, :1]))
            .clamp(min=1)
        )
        mean = torch.zeros_like(h).index_add_(0, dst, m) / deg

        # Max aggregation. Start from a large negative value; nodes without
        # incoming edges keep it and are reset to 0 afterwards.
        mx = torch.full_like(h, -1e4).scatter_reduce(
            0, dst[:, None].expand_as(m), m, "amax"
        )
        mx = torch.where(mx < -1e3, torch.zeros_like(mx), mx)

        # Residual update + normalization keeps deep stacks stable.
        return self.norm(h + self.upd(torch.cat([h, mean, mx], dim=-1)))


class AAGNetLite(nn.Module):
    """Per-face classifier on an AAG.

    Parameters
    ----------
    node_dim : int
        Size of the input node attributes (``aag.graph.NODE_DIM``).
    edge_dim : int
        Size of the input edge attributes (``aag.graph.EDGE_DIM``).
    n_classes : int
        Number of output classes.
    dim : int, default 96
        Hidden size of the node embeddings; edges use ``dim // 2``.
    layers : int, default 5
        Number of message-passing layers (= receptive field in hops).
    use_graph : bool, default True
        If False, the graph is ignored and every face is classified from its
        own attributes only (ablation "MLP without graph").
    instance_head : bool, default False
        Add the pairwise instance head (see :meth:`pair_logits`).
    emb_dim : int, default 32
        Size of the instance embedding ``z``.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        n_classes: int,
        dim: int = 96,
        layers: int = 5,
        use_graph: bool = True,
        instance_head: bool = False,
        emb_dim: int = 32,
    ) -> None:
        super().__init__()
        self.use_graph = use_graph
        self.enc_n = mlp(node_dim, dim, dim)
        self.enc_e = mlp(edge_dim, dim // 2, dim // 2)
        self.layers = nn.ModuleList(
            [EdgeConvLayer(dim, dim // 2) for _ in range(layers)]
        )
        # With graph, the head sees [own embedding, graph mean embedding].
        feat_dim = 2 * dim if use_graph else dim
        self.head = mlp(feat_dim, dim, n_classes)
        self.instance_head = instance_head
        if instance_head:
            self.inst_emb = mlp(feat_dim, dim, emb_dim)
            self.pair = mlp(2 * emb_dim + PAIR_DIM, dim, 1)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        return_features: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Classify every node of a (batched) graph.

        Parameters
        ----------
        x : Tensor, shape (n_nodes, node_dim)
            Node attributes of all graphs in the batch.
        edge_index : Tensor of int64, shape (2, n_edges)
            Edges, as indices into ``x``.
        edge_attr : Tensor, shape (n_edges, edge_dim)
            Edge attributes.
        batch : Tensor of int64, shape (n_nodes,)
            Graph index (0..n_graphs-1) of every node.
        return_features : bool, default False
            Also return the per-node features fed to the heads (input for
            :meth:`pair_logits`).

        Returns
        -------
        logits : Tensor, shape (n_nodes, n_classes)
            Class logits; apply softmax for probabilities.
        features : Tensor, shape (n_nodes, feat_dim)
            Only if ``return_features``.
        """
        h = self.enc_n(x)
        if self.use_graph:
            e = self.enc_e(edge_attr)
            for layer in self.layers:
                h = layer(h, edge_index, e)
            # Global readout: mean embedding per graph, appended to each of its nodes.
            n_graphs = int(batch.max()) + 1
            count = torch.zeros(n_graphs, 1).index_add_(
                0, batch, torch.ones(len(batch), 1)
            )
            graph_mean = torch.zeros(n_graphs, h.size(1)).index_add_(0, batch, h) / count
            h = torch.cat([h, graph_mean[batch]], dim=-1)
        # else: ablation, faces classified in isolation
        logits = self.head(h)
        return (logits, h) if return_features else logits

    def pair_logits(
        self, features: Tensor, pair_index: Tensor, pair_attr: Tensor
    ) -> Tensor:
        """Logit "same instance" for pairs of faces.

        Parameters
        ----------
        features : Tensor, shape (n_nodes, feat_dim)
            From ``forward(..., return_features=True)``.
        pair_index : Tensor of int64, shape (2, n_pairs)
            Node pairs (both nodes of the same graph), see :func:`collate`.
        pair_attr : Tensor, shape (n_pairs, PAIR_DIM)
            Pair attributes, see :func:`pair_attributes`.

        Returns
        -------
        Tensor, shape (n_pairs,)
            Logits; sigmoid gives the probability of "same instance". The
            result is symmetric in the two faces.
        """
        z = self.inst_emb(features)
        zi, zj = z[pair_index[0]], z[pair_index[1]]
        return self.pair(torch.cat([(zi - zj).abs(), zi * zj, pair_attr], -1)).squeeze(-1)


def pair_attributes(g: AAG) -> tuple[np.ndarray, np.ndarray]:
    """All face pairs ``i < j`` of one graph with their pair attributes.

    The result is cached in ``g["_pairs"]``.

    Parameters
    ----------
    g : AAG
        Graph with ``edge_index``, ``pos`` and ``axis``.

    Returns
    -------
    pair_index : ndarray of int64, shape (2, n_pairs)
    pair_attr : ndarray of float32, shape (n_pairs, PAIR_DIM)
        Centroid distance (in units of sqrt(total area)), its log, hop
        distance in the AAG / MAX_HOP (capped at 1), "adjacent" flag,
        |d_i . d_j|, log(offset + 1e-3) and "offset defined" flag. The
        offset is the symmetrised distance of each face's anchor from the
        other face's plane (two planes) or axis (two cylinders/cones).
        Then log(floor offset + 1e-3) and "floor offset defined" flag, see
        :func:`floor_offset`.
    """
    if "_pairs" in g:
        return g["_pairs"]  # type: ignore[typeddict-item]
    n = len(g["x"])
    adj = np.zeros((n, n), dtype=np.float32)
    adj[g["edge_index"][0], g["edge_index"][1]] = 1.0
    # Hop distance by breadth-first expansion of the reachable set.
    hop = np.full((n, n), MAX_HOP, dtype=np.float32)
    reach = np.eye(n, dtype=bool)
    hop[reach] = 0
    for k in range(1, MAX_HOP):
        new = ((reach.astype(np.float32) @ adj) > 0) & ~reach
        hop[new] = k
        reach |= new
    i, j = np.triu_indices(n, k=1)
    dist = np.linalg.norm(g["pos"][i] - g["pos"][j], axis=1)
    kind, d, a = g["axis"][:, 0], g["axis"][:, 1:4], g["axis"][:, 4:]
    parallel = np.abs((d[i] * d[j]).sum(1))
    delta = a[j] - a[i]
    along_i, along_j = (delta * d[i]).sum(1), (delta * d[j]).sum(1)
    norm2 = (delta**2).sum(1)
    plane_off = 0.5 * (np.abs(along_i) + np.abs(along_j))
    axis_off = 0.5 * (
        np.sqrt(np.maximum(norm2 - along_i**2, 0))
        + np.sqrt(np.maximum(norm2 - along_j**2, 0))
    )
    defined = (kind[i] == kind[j]) & (kind[i] > 0)
    offset = np.where(kind[i] == 1, plane_off, axis_off)
    log_off = np.where(defined, np.log(offset + 1e-3), 0.0)
    floor = floor_offset(g)[i, j]
    floor_defined = np.isfinite(floor)
    log_floor = np.where(floor_defined, np.log(np.where(floor_defined, floor, 0) + 1e-3), 0.0)
    attr = np.stack(
        [
            dist,
            np.log(dist + 1e-3),
            hop[i, j] / MAX_HOP,
            adj[i, j],
            parallel,
            log_off,
            defined.astype(np.float32),
            log_floor,
            floor_defined.astype(np.float32),
        ],
        1,
    ).astype(np.float32)
    g["_pairs"] = (np.stack([i, j]).astype(np.int64), attr)  # type: ignore[typeddict-unknown-key]
    return g["_pairs"]  # type: ignore[typeddict-item]


def floor_offset(g: AAG) -> np.ndarray:
    """Offset between the "floors" of every pair of faces.

    Floor candidates of a face are the planar faces adjacent to it over a
    *concave* edge (for a pocket wall: the pocket floor), plus the face itself
    if it is planar. The floor offset of faces i and j is the smallest
    distance between a floor candidate of i and a parallel floor candidate of
    j. Walls of one pocket share their floor (offset 0); walls of two pockets
    of different depth do not. Position-invariant like all pair attributes.

    Parameters
    ----------
    g : AAG
        Graph with ``edge_index``, ``edge_attr`` and ``axis``.

    Returns
    -------
    ndarray, shape (n_faces, n_faces)
        Floor offset in units of sqrt(total area); ``inf`` if the two faces
        have no parallel floor candidates.
    """
    n = len(g["x"])
    kind, d, a = g["axis"][:, 0], g["axis"][:, 1:4], g["axis"][:, 4:]
    planar = kind == 1
    # cand[f, c]: c is a floor candidate of f
    cand = np.zeros((n, n), dtype=bool)
    src, dst = g["edge_index"]
    concave = g["edge_attr"][:, CONCAVE_ATTR] > 0.5
    cand[src[concave], dst[concave]] = True
    cand[np.arange(n), np.arange(n)] = True
    cand &= planar[None, :]
    # Plane offset between all pairs of parallel planar faces (inf otherwise).
    delta = a[None, :, :] - a[:, None, :]
    off = 0.5 * (np.abs((delta * d[:, None, :]).sum(-1)) + np.abs((delta * d[None, :, :]).sum(-1)))
    parallel = np.abs(d @ d.T) > PARALLEL_TOL
    off = np.where(parallel & planar[:, None] & planar[None, :], off, np.inf)
    # best[i, d] = min over candidates c of i of off[c, d]; result[i, j] = min over candidates d of j.
    best = np.where(cand[:, :, None], off[None, :, :], np.inf).min(1)
    return np.where(cand[None, :, :], best[:, None, :], np.inf).min(2)


def group_instances(
    pred: np.ndarray,
    pair_index: np.ndarray,
    pair_prob: np.ndarray,
    threshold: float = INSTANCE_THRESHOLD,
    edge_index: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Form the instances of one part from pairwise "same instance" probabilities.

    Faces predicted as stock (class 0) get no instance. All other faces are
    grouped by agglomerative clustering with *average linkage*: starting with
    one cluster per face, the two clusters with the highest mean pair
    probability are merged, as long as that mean exceeds ``threshold``. A
    single wrong pair therefore no longer merges two instances (as it did
    with union-find over all pairs above the threshold). With ``edge_index``
    every cluster is then split into its connected parts in the AAG, since
    an instance is one *connected* machining operation; this removes merges
    of instances that do not touch. Each instance gets the majority class of
    its faces.

    Parameters
    ----------
    pred : ndarray of int, shape (n_faces,)
        Predicted class per face.
    pair_index : ndarray of int, shape (2, n_pairs)
        Face pairs of this part (local indices).
    pair_prob : ndarray of float, shape (n_pairs,)
        Probability "same instance" per pair.
    threshold : float, default INSTANCE_THRESHOLD (0.7)
        Mean pair probability above which two clusters are merged. Above
        0.5 because pos_weight in training shifts the probabilities upward;
        a higher value keeps instances apart rather than merging them.
    edge_index : ndarray of int, shape (2, n_edges), optional
        AAG edges of this part; if given, clusters are split into connected parts.

    Returns
    -------
    inst : ndarray of int, shape (n_faces,)
        Instance id per face (0, 1, ...), -1 for stock.
    inst_cls : ndarray of int, shape (n_instances,)
        Class of every instance.
    """
    n = len(pred)
    inst = np.full(n, -1, dtype=np.int64)
    faces = np.nonzero(pred != 0)[0]
    if len(faces) == 0:
        return inst, np.zeros(0, dtype=np.int64)
    prob = np.zeros((n, n))
    prob[pair_index[0], pair_index[1]] = pair_prob
    prob = prob + prob.T
    # total[a, b] = sum of pair probabilities between clusters a and b
    total = prob[np.ix_(faces, faces)]
    size = np.ones(len(faces))
    members = [[int(f)] for f in faces]
    alive = np.ones(len(faces), dtype=bool)
    while alive.sum() > 1:
        mean = total / np.outer(size, size)
        mean[~alive, :] = -1.0
        mean[:, ~alive] = -1.0
        np.fill_diagonal(mean, -1.0)
        a, b = np.unravel_index(np.argmax(mean), mean.shape)
        if mean[a, b] <= threshold:
            break
        # merge b into a
        total[a, :] += total[b, :]
        total[:, a] += total[:, b]
        total[b, :] = total[:, b] = 0.0
        size[a] += size[b]
        members[a] += members[b]
        alive[b] = False
    clusters = [members[k] for k in np.nonzero(alive)[0]]
    if edge_index is not None:
        clusters = _connected_parts(clusters, edge_index, n)
    clusters = sorted(clusters, key=min)
    for k, c in enumerate(clusters):
        inst[c] = k
    inst_cls = np.array(
        [np.bincount(pred[c]).argmax() for c in clusters], dtype=np.int64
    )
    return inst, inst_cls


def _connected_parts(clusters: list[list[int]], edge_index: np.ndarray, n: int) -> list[list[int]]:
    """Split every face cluster into its connected components in the AAG."""
    label = np.full(n, -1, dtype=np.int64)
    for k, c in enumerate(clusters):
        label[c] = k
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in edge_index.T:
        if label[a] >= 0 and label[a] == label[b]:
            parent[find(a)] = find(b)
    parts: dict[int, list[int]] = {}
    for c in clusters:
        for f in c:
            parts.setdefault(find(f), []).append(f)
    return list(parts.values())


def collate(graphs: Sequence[AAG]) -> dict[str, Tensor]:
    """Batch several graphs into one disconnected graph (like PyG's ``Batch``).

    Node indices in ``edge_index`` are shifted by the number of nodes of all
    previous graphs.

    Parameters
    ----------
    graphs : sequence of AAG
        Graphs with numpy arrays ``x``, ``edge_index``, ``edge_attr`` and optionally ``y``.

    Returns
    -------
    dict of str to Tensor
        ``x``, ``edge_index``, ``edge_attr``, ``batch`` (graph index per node)
        and ``y`` if the graphs had labels. If all graphs have ``pos`` and ``axis``, also
        ``pair_index``/``pair_attr`` (all face pairs within each graph, see
        :func:`pair_attributes`); with instance labels ``inst`` additionally
        ``pair_same`` (1 = same instance), ``pair_mask`` (both faces belong
        to a feature, i.e. the pair takes part in the instance loss) and
        ``pair_hard`` (same class but different instance: hard negatives).
    """
    xs, edge_indices, edge_attrs, ys, batch_ids = [], [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        n = len(g["x"])
        xs.append(torch.from_numpy(g["x"]))
        edge_indices.append(torch.from_numpy(g["edge_index"]) + offset)
        edge_attrs.append(torch.from_numpy(g["edge_attr"]))
        if "y" in g:
            ys.append(torch.from_numpy(g["y"]))
        batch_ids.append(torch.full((n,), i, dtype=torch.long))
        offset += n
    out = dict(
        x=torch.cat(xs),
        edge_index=torch.cat(edge_indices, 1),
        edge_attr=torch.cat(edge_attrs),
        batch=torch.cat(batch_ids),
    )
    if ys:
        out["y"] = torch.cat(ys)
    if all("pos" in g and "axis" in g for g in graphs):
        pidx, pattr, same, mask, hard = [], [], [], [], []
        offset = 0
        for g in graphs:
            pi, pa = pair_attributes(g)
            pidx.append(torch.from_numpy(pi) + offset)
            pattr.append(torch.from_numpy(pa))
            if "inst" in g:
                a, b = g["inst"][pi[0]], g["inst"][pi[1]]
                same.append(torch.from_numpy((a == b) & (a >= 0)).float())
                mask.append(torch.from_numpy((a >= 0) & (b >= 0)))
                # hard negatives: same class, different instance
                hard.append(
                    torch.from_numpy(
                        (a >= 0) & (b >= 0) & (a != b) & (g["y"][pi[0]] == g["y"][pi[1]])
                    )
                )
            offset += len(g["x"])
        out["pair_index"] = torch.cat(pidx, 1)
        out["pair_attr"] = torch.cat(pattr)
        if len(same) == len(graphs):
            out["pair_same"] = torch.cat(same)
            out["pair_mask"] = torch.cat(mask)
            out["pair_hard"] = torch.cat(hard)
    return out
