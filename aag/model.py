"""Edge-conditioned GNN for per-face classification, in plain PyTorch (no PyG/DGL needed).

Message passing: m_ij = MLP([h_i, h_j, e_ij]);  h_i <- h_i + MLP([h_i, mean_j m_ij, max_j m_ij])
Edge attributes (convexity!) enter every message. A graph-level readout adds global context.
"""
import torch
import torch.nn as nn


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, o))


class EdgeConvLayer(nn.Module):
    def __init__(self, dim, edim):
        super().__init__()
        self.msg = mlp(2 * dim + edim, dim, dim)
        self.upd = mlp(3 * dim, dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index, e):
        src, dst = edge_index
        m = self.msg(torch.cat([h[dst], h[src], e], dim=-1))
        n = h.size(0)
        deg = torch.zeros(n, 1, device=h.device).index_add_(0, dst, torch.ones_like(m[:, :1])).clamp(min=1)
        mean = torch.zeros_like(h).index_add_(0, dst, m) / deg
        mx = torch.full_like(h, -1e4).scatter_reduce(0, dst[:, None].expand_as(m), m, "amax")
        mx = torch.where(mx < -1e3, torch.zeros_like(mx), mx)
        return self.norm(h + self.upd(torch.cat([h, mean, mx], dim=-1)))


class AAGNetLite(nn.Module):
    def __init__(self, node_dim, edge_dim, n_classes, dim=96, layers=5, use_graph=True):
        super().__init__()
        self.use_graph = use_graph
        self.enc_n = mlp(node_dim, dim, dim)
        self.enc_e = mlp(edge_dim, dim // 2, dim // 2)
        self.layers = nn.ModuleList([EdgeConvLayer(dim, dim // 2) for _ in range(layers)])
        self.head = mlp(2 * dim if use_graph else dim, dim, n_classes)

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.enc_n(x)
        if not self.use_graph:          # ablation: faces classified in isolation
            return self.head(h)
        e = self.enc_e(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, e)
        n_graphs = int(batch.max()) + 1
        cnt = torch.zeros(n_graphs, 1).index_add_(0, batch, torch.ones(len(batch), 1))
        g = torch.zeros(n_graphs, h.size(1)).index_add_(0, batch, h) / cnt
        return self.head(torch.cat([h, g[batch]], dim=-1))


def collate(graphs):
    """Batch several graphs into one disconnected graph (like PyG's Batch)."""
    xs, eis, eas, ys, bs, off = [], [], [], [], [], 0
    for i, g in enumerate(graphs):
        n = len(g["x"])
        xs.append(torch.from_numpy(g["x"]))
        eis.append(torch.from_numpy(g["edge_index"]) + off)
        eas.append(torch.from_numpy(g["edge_attr"]))
        if "y" in g:
            ys.append(torch.from_numpy(g["y"]))
        bs.append(torch.full((n,), i, dtype=torch.long))
        off += n
    out = dict(x=torch.cat(xs), edge_index=torch.cat(eis, 1), edge_attr=torch.cat(eas), batch=torch.cat(bs))
    if ys:
        out["y"] = torch.cat(ys)
    return out
