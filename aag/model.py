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

One message-passing step (:class:`EdgeConvLayer`), for target node i and its
neighbours j::

    m_ij = MLP_msg([h_i, h_j, e_ij])
    h_i <- LayerNorm(h_i + MLP_upd([h_i, mean_j m_ij, max_j m_ij]))

The edge attributes (convexity!) enter every message, so a face "knows" not
only who its neighbours are but also how it is connected to them.

Graphs are batched like in PyG: all graphs of a batch become one large
disconnected graph, and a ``batch`` vector maps each node to its graph.
"""
import torch
import torch.nn as nn


def mlp(in_dim, hidden_dim, out_dim):
    """Two-layer MLP: Linear -> LayerNorm -> GELU -> Linear."""
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                         nn.Linear(hidden_dim, out_dim))


class EdgeConvLayer(nn.Module):
    """One round of edge-conditioned message passing with residual update.

    Args:
        dim:  node feature size (input = output).
        edim: edge feature size.
    """

    def __init__(self, dim, edim):
        super().__init__()
        self.msg = mlp(2 * dim + edim, dim, dim)   # builds a message from (receiver, sender, edge)
        self.upd = mlp(3 * dim, dim, dim)          # combines own state with aggregated messages
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index, e):
        """
        Args:
            h:          [n_nodes, dim] node features.
            edge_index: [2, n_edges] (source, target) node indices.
            e:          [n_edges, edim] edge features.
        Returns:
            [n_nodes, dim] updated node features.
        """
        src, dst = edge_index
        # One message per directed edge, delivered to the target node `dst`.
        m = self.msg(torch.cat([h[dst], h[src], e], dim=-1))
        n = h.size(0)

        # Mean aggregation: sum messages per target node, divide by in-degree.
        deg = torch.zeros(n, 1, device=h.device).index_add_(0, dst, torch.ones_like(m[:, :1])).clamp(min=1)
        mean = torch.zeros_like(h).index_add_(0, dst, m) / deg

        # Max aggregation. Start from a large negative value; nodes without
        # incoming edges keep it and are reset to 0 afterwards.
        mx = torch.full_like(h, -1e4).scatter_reduce(0, dst[:, None].expand_as(m), m, "amax")
        mx = torch.where(mx < -1e3, torch.zeros_like(mx), mx)

        # Residual update + normalization keeps deep stacks stable.
        return self.norm(h + self.upd(torch.cat([h, mean, mx], dim=-1)))


class AAGNetLite(nn.Module):
    """Per-face classifier on an AAG.

    Args:
        node_dim:  size of the input node attributes (``aag.graph.NODE_DIM``).
        edge_dim:  size of the input edge attributes (``aag.graph.EDGE_DIM``).
        n_classes: number of output classes.
        dim:       hidden size of the node embeddings (edges use ``dim // 2``).
        layers:    number of message-passing layers (= receptive field in hops).
        use_graph: if False, the graph is ignored and every face is classified
                   from its own attributes only (ablation "MLP without graph").
    """

    def __init__(self, node_dim, edge_dim, n_classes, dim=96, layers=5, use_graph=True):
        super().__init__()
        self.use_graph = use_graph
        self.enc_n = mlp(node_dim, dim, dim)
        self.enc_e = mlp(edge_dim, dim // 2, dim // 2)
        self.layers = nn.ModuleList([EdgeConvLayer(dim, dim // 2) for _ in range(layers)])
        # With graph, the head sees [own embedding, graph mean embedding].
        self.head = mlp(2 * dim if use_graph else dim, dim, n_classes)

    def forward(self, x, edge_index, edge_attr, batch):
        """
        Args:
            x:          [n_nodes, node_dim] node attributes of all graphs in the batch.
            edge_index: [2, n_edges] edges, indices into ``x``.
            edge_attr:  [n_edges, edge_dim].
            batch:      [n_nodes] graph index of every node (0..n_graphs-1).
        Returns:
            [n_nodes, n_classes] logits (apply softmax for probabilities).
        """
        h = self.enc_n(x)
        if not self.use_graph:          # ablation: faces classified in isolation
            return self.head(h)
        e = self.enc_e(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, e)
        # Global readout: mean embedding per graph, appended to each of its nodes.
        n_graphs = int(batch.max()) + 1
        count = torch.zeros(n_graphs, 1).index_add_(0, batch, torch.ones(len(batch), 1))
        graph_mean = torch.zeros(n_graphs, h.size(1)).index_add_(0, batch, h) / count
        return self.head(torch.cat([h, graph_mean[batch]], dim=-1))


def collate(graphs):
    """Batch several graphs into one disconnected graph (like PyG's ``Batch``).

    ``graphs`` are dicts as produced by :func:`aag.graph.build_aag` (numpy
    arrays, optional ``y``). Node indices in ``edge_index`` are shifted by the
    number of nodes of all previous graphs. Returns a dict of tensors
    ``x, edge_index, edge_attr, batch`` and ``y`` if labels were present.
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
    out = dict(x=torch.cat(xs), edge_index=torch.cat(edge_indices, 1), edge_attr=torch.cat(edge_attrs),
               batch=torch.cat(batch_ids))
    if ys:
        out["y"] = torch.cat(ys)
    return out
