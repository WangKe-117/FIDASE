import numpy as np
import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
from torch import Tensor
from torch_geometric.nn import GCNConv, GATConv, GINConv, SAGEConv, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops, degree
from utils import (
    discretize_node_features,
    compute_all_distributions,
    compute_global_distribution,
    determine_adaptive_hops,
    extract_adaptive_subgraph,
    build_batch_graph,
    compute_dist_matrix,
)

class PREDICTOR(nn.Module):
    def __init__(self, G_train, hid_dim, n_class, batchnorm, num_diseases, num_mirnas, out_dim, dropout):
        super().__init__()
        self.G_train = G_train
        self.hid_dim = hid_dim
        self.n_class = n_class
        self.num_diseases = num_diseases
        self.num_mirnas = num_mirnas
        self.disease_nodes = G_train.filter_nodes(lambda nodes: nodes.data['d_sim'] == 1)
        self.mirna_nodes = G_train.filter_nodes(lambda nodes: nodes.data['m_sim'] == 0)
        self.m_fc = nn.Linear(G_train.ndata['m_sim'].shape[1], hid_dim, bias=False)
        self.d_fc = nn.Linear(G_train.ndata['d_sim'].shape[1], hid_dim, bias=False)
        self.m_fc1 = nn.Linear(out_dim + n_class, out_dim)
        self.d_fc1 = nn.Linear(out_dim + n_class, out_dim)
        self.mlp = MLP(hid_dim, out_dim, n_class, 0.0, 0.0, batchnorm)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout = dropout
        self.PROCESS = FIDASE()
        self.predict = nn.Linear(out_dim * 2, 1)
        self.fcs = nn.ModuleList()
        self.fcs.append(nn.Linear(64, 64))
        self.act_fn = nn.ReLU()

    def forward(self, diseases, mirnas, training):
        self.G_train.apply_nodes(lambda nodes: {self.dropout1(self.d_fc(nodes.data['d_sim']))}, self.disease_nodes)
        self.G_train.apply_nodes(lambda nodes: {self.dropout1(self.m_fc(nodes.data['m_sim']))}, self.mirna_nodes)
        feats = self.G_train.ndata.pop()
        x = feats

        diseases1 = diseases.unsqueeze(0)
        mirnas1 = mirnas.unsqueeze(0)
        edge_index = th.cat((diseases1, mirnas1), dim=0)

        x = self.PROCESS(x, edge_index)
        x = F.dropout(x, self.dropout, training=training)
        feat0 = th.log_softmax(self.mlp(x), dim=-1)

        h_d = th.cat((feat0[:self.num_diseases], feats[:self.num_diseases]), dim=1)
        h_m = th.cat((feat0[self.num_diseases:], feats[self.num_diseases:]), dim=1)
        h_m = self.dropout1(F.elu(self.m_fc1(h_m)))
        h_d = self.dropout1(F.elu(self.d_fc1(h_d)))
        h = th.cat((h_d, h_m), dim=0)

        h_diseases = h[diseases]

        h_mirnas = h[mirnas]
        h_concat = th.cat((h_diseases, h_mirnas), 1)
        predict_score = th.sigmoid(self.predict(h_concat))

        return predict_score


class MLP(nn.Module):
    def __init__(self, nfeat, nhid, nclass, input_droprate, hidden_droprate, use_bn=False):
        super(MLP, self).__init__()

        self.layer1 = nn.Linear(nfeat, nhid, bias=True)
        self.layer2 = nn.Linear(nhid, nclass, bias=True)

        self.input_dropout = nn.Dropout(input_droprate)
        self.hidden_dropout = nn.Dropout(hidden_droprate)
        self.bn1 = nn.BatchNorm1d(nfeat)
        self.bn2 = nn.BatchNorm1d(nhid)
        self.use_bn = use_bn

    def reset_parameters(self):
        self.layer1.reset_parameters()
        self.layer2.reset_parameters()

    def forward(self, x):
        if self.use_bn:
            x = self.bn1(x)
        x = self.input_dropout(x)
        x = F.relu(self.layer1(x))

        if self.use_bn:
            x = self.bn2(x)
        x = self.hidden_dropout(x)
        x = self.layer2(x)

        return x


class _ResGCNLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, p_drop: float = 0.1):
        super().__init__()
        self._Θ = GCNConv(d_in, d_out, add_self_loops=True, normalize=True)
        self._ln = nn.LayerNorm(d_out)
        self._dp = nn.Dropout(p_drop)
        self._proj = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()

    def forward(self, h: Tensor, ei: Tensor) -> Tensor:
        r = self._proj(h)
        h = F.elu(self._Θ(h, ei))
        h = self._ln(self._dp(h) + r)
        return h


class _ResGATLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, heads: int = 4, p_drop: float = 0.1):
        super().__init__()
        assert d_out % heads == 0
        dh = d_out // heads
        self._Θ = GATConv(d_in, dh, heads=heads, dropout=p_drop, add_self_loops=True)
        self._ln = nn.LayerNorm(d_out)
        self._dp = nn.Dropout(p_drop)
        self._proj = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()

    def forward(self, h: Tensor, ei: Tensor) -> Tensor:
        r = self._proj(h)
        h = F.elu(self._Θ(h, ei))
        h = self._ln(self._dp(h) + r)
        return h


class _ResSAGELayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, p_drop: float = 0.1):
        super().__init__()
        self._Θ = SAGEConv(d_in, d_out, normalize=True, root_weight=True)
        self._ln = nn.LayerNorm(d_out)
        self._dp = nn.Dropout(p_drop)
        self._proj = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()

    def forward(self, h: Tensor, ei: Tensor) -> Tensor:
        r = self._proj(h)
        h = F.elu(self._Θ(h, ei))
        h = self._ln(self._dp(h) + r)
        return h


class _ResGINLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, p_drop: float = 0.1):
        super().__init__()
        _mlp_gin = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU(),
            nn.Linear(d_out, d_out),
        )
        self._Θ = GINConv(_mlp_gin, train_eps=True)
        self._ln = nn.LayerNorm(d_out)
        self._dp = nn.Dropout(p_drop)
        self._proj = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else nn.Identity()

    def forward(self, h: Tensor, ei: Tensor) -> Tensor:
        r = self._proj(h)
        h = F.relu(self._Θ(h, ei))
        h = self._ln(self._dp(h) + r)
        return h


class SubgraphGNNEncoder(nn.Module):
    def __init__(self,
                 d_feat: int,
                 d_hid: int,
                 n_layers: int = 2,
                 backbone: str = 'gcn',
                 gat_heads: int = 4,
                 p_drop: float = 0.1):
        super().__init__()
        self._d_out = d_hid
        bld = self._make_layer
        layers: List[nn.Module] = []
        dims = [d_feat] + [d_hid] * n_layers
        for i in range(n_layers):
            layers.append(bld(dims[i], dims[i + 1], backbone, gat_heads, p_drop))
        self._layers = nn.ModuleList(layers)
        self._in_proj = nn.Linear(d_feat, d_hid)

    @staticmethod
    def _make_layer(d_i, d_o, bb, heads, p):
        if bb == 'gat':
            return _ResGATLayer(d_i, d_o, heads=heads, p_drop=p)
        if bb == 'sage':
            return _ResSAGELayer(d_i, d_o, p_drop=p)
        if bb == 'gin':
            return _ResGINLayer(d_i, d_o, p_drop=p)
        return _ResGCNLayer(d_i, d_o, p_drop=p)

    @property
    def out_dim(self) -> int:
        return self._d_out

    def forward(self, X_b: Tensor, ei_b: Tensor) -> Tensor:
        h = X_b
        for lyr in self._layers:
            h = lyr(h, ei_b)
        return h


class _AttentivePool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self._q = nn.Linear(d, 1, bias=False)

    def forward(self, H_sub: Tensor) -> Tensor:
        α = torch.softmax(self._q(H_sub), dim=0)
        return (α * H_sub).sum(dim=0)

    def batch_forward(self, H_b: Tensor, batch_idx: Tensor) -> Tensor:
        scores = self._q(H_b).squeeze(-1)
        scores_exp = torch.exp(scores - scores.max())
        denom = torch.zeros(batch_idx.max() + 1,
                            device=H_b.device).scatter_add_(0, batch_idx, scores_exp)
        α = (scores_exp / (denom[batch_idx] + 1e-12)).unsqueeze(-1)
        out = torch.zeros(denom.shape[0], H_b.shape[1],
                          device=H_b.device).scatter_add_(0,
                                                          batch_idx.unsqueeze(-1).expand_as(H_b),
                                                          α * H_b)
        return out


def _build_batch_idx(offsets: List[int], device: torch.device) -> Tensor:
    sizes = [offsets[i + 1] - offsets[i] for i in range(len(offsets) - 1)]
    return torch.repeat_interleave(
        torch.arange(len(sizes), device=device),
        torch.tensor(sizes, device=device))


class MultiLevelRepExtractor(nn.Module):
    def __init__(self, d: int, pool_type: str = 'attention'):
        super().__init__()
        if pool_type == 'attention':
            self._pool_ego = _AttentivePool(d)
            self._pool_global = _AttentivePool(d)
        elif pool_type == 'mean':
            self._pool_ego = None
            self._pool_global = None
        else:
            raise ValueError(f"Unknown pool_type: {pool_type}")
        self._pool_type = pool_type
        self._d = d

    def _pool_op(self, pooler: Optional[_AttentivePool],
                 H_b: Tensor, batch_idx: Tensor) -> Tensor:
        if self._pool_type == 'attention':
            return pooler.batch_forward(H_b, batch_idx)
        # mean fallback
        N_g = batch_idx.max().item() + 1
        out = torch.zeros(N_g, self._d, device=H_b.device)
        cnt = torch.zeros(N_g, 1, device=H_b.device)
        out.scatter_add_(0, batch_idx.unsqueeze(1).expand_as(H_b), H_b)
        cnt.scatter_add_(0, batch_idx.unsqueeze(1),
                         torch.ones(len(batch_idx), 1, device=H_b.device))
        return out / (cnt + 1e-12)

    def forward(self,
                H_batch: Tensor,
                offsets: List[int],
                root_globals: List[int],
                membership: List[List[int]]) -> Tuple[Tensor, Tensor, Tensor]:
        device = H_batch.device
        N = len(offsets) - 1

        b_idx_ego = _build_batch_idx(offsets, device)
        H_ego = self._pool_op(self._pool_ego, H_batch, b_idx_ego)

        r_idx = torch.tensor(root_globals, device=device)
        H_root = H_batch[r_idx]
        glob_rows_per_node: List[Tensor] = []
        for v_i in range(N):
            app = membership[v_i]
            if len(app) == 0:
                glob_rows_per_node.append(H_root[v_i].unsqueeze(0))
                continue
            row_ids = torch.tensor(
                [offsets[sg_j] + lp for (sg_j, lp) in app],
                device=device)
            glob_rows_per_node.append(H_batch[row_ids])
        H_global_list = []
        for v_i in range(N):
            rows = glob_rows_per_node[v_i]
            if self._pool_type == 'attention':
                α = torch.softmax(
                    self._pool_ego._q(rows), dim=0)
                H_global_list.append((α * rows).sum(0))
            else:
                H_global_list.append(rows.mean(0))
        H_global = torch.stack(H_global_list, dim=0)

        return H_ego, H_root, H_global


class GatedRepFusion(nn.Module):
    def __init__(self, d: int, mlp_ratio: int = 2, p_drop: float = 0.1):
        super().__init__()
        d3 = 3 * d
        self._W_gate = nn.Linear(d3, d3)
        self._mlp = nn.Sequential(
            nn.Linear(d, d * mlp_ratio),
            nn.GELU(),
            nn.Dropout(p_drop),
            nn.Linear(d * mlp_ratio, d),
            nn.LayerNorm(d),
        )
        self._d = d

    def forward(self,
                h_ego: Tensor,
                h_root: Tensor,
                h_global: Tensor) -> Tensor:
        h_cat = torch.cat([h_ego, h_root, h_global], dim=-1)
        g_vec = torch.sigmoid(self._W_gate(h_cat))
        g1, g2, g3 = g_vec.split(self._d, dim=-1)
        h_fused = g1 * h_ego + g2 * h_root + g3 * h_global
        return self._mlp(h_fused)


def _build_membership(sg_node_lists: List[np.ndarray],
                      N: int) -> List[List[Tuple[int, int]]]:
    mem: List[List[Tuple[int, int]]] = [[] for _ in range(N)]
    for j, nbrs in enumerate(sg_node_lists):
        for lp, u in enumerate(nbrs):
            mem[u].append((j, lp))
    return mem


def _adaptive_batch_data(X_l: torch.Tensor,
                         adj: np.ndarray,
                         D: torch.Tensor,
                         n_mirna: int,
                         lam: float,
                         m_range: Tuple[int, int],
                         k_max: int,
                         device: torch.device) -> dict:
    N = X_l.shape[0]

    Z_l, M_opt = discretize_node_features(X_l, n_mirna, m_range=m_range)
    P = compute_all_distributions(Z_l, D, M_opt, k_max, device)
    Q_glob = compute_global_distribution(Z_l, M_opt, device)

    k_opt = determine_adaptive_hops(P, Q_glob, D, lam, device)
    k_opt_np = k_opt.cpu().numpy()
    D_np = D.cpu().numpy()
    X_l_np = X_l.detach().cpu().numpy()
    sentinel = float(N + 1)
    sg_node_lists, sg_tuples = [], []
    for v_i in range(N):
        nbrs, sub_adj, sub_X, root_li = extract_adaptive_subgraph(
            v_i, int(k_opt_np[v_i]), D_np[v_i], adj, X_l_np, sentinel)
        sg_node_lists.append(nbrs)
        sg_tuples.append((sub_X, sub_adj, root_li))

    X_batch, ei_batch, offsets, root_globals = build_batch_graph(
        sg_tuples, feat_dim=X_l_np.shape[1])

    membership = _build_membership(sg_node_lists, N)

    return {
        'X_batch': X_batch,
        'ei_batch': ei_batch,
        'offsets': offsets,
        'root_globals': root_globals,
        'membership': membership,
    }


class FIDASE(nn.Module):
    def __init__(self,
                 d_feat: int,
                 d_hid: int,
                 n_layers: int,
                 adj: np.ndarray,
                 n_mirna: int,
                 backbone: str = 'gcn',
                 pool: str = 'attention',
                 lam: float = 0.5,
                 m_range: Tuple[int, int] = (2, 12),
                 k_max: int = 5,
                 gat_heads: int = 4,
                 p_drop: float = 0.1,
                 mlp_r: int = 2):
        super().__init__()
        self._n_layers = n_layers
        self._d_hid = d_hid
        self._adj = adj
        self._n_mirna = n_mirna
        self._lam = lam
        self._m_range = m_range
        self._k_max = k_max
        self._dist_mat = compute_dist_matrix(adj)

        d_in_seq = [d_feat] + [d_hid] * (n_layers - 1)
        self._encoders = nn.ModuleList([
            SubgraphGNNEncoder(d_in_seq[l], d_hid,
                               n_layers=2,
                               backbone=backbone,
                               gat_heads=gat_heads,
                               p_drop=p_drop)
            for l in range(n_layers)
        ])
        self._extractors = nn.ModuleList([
            MultiLevelRepExtractor(d_hid, pool_type=pool)
            for _ in range(n_layers)
        ])
        self._fusers = nn.ModuleList([
            GatedRepFusion(d_hid, mlp_ratio=mlp_r, p_drop=p_drop)
            for _ in range(n_layers)
        ])

    def _layer_forward(self, layer_idx: int, X_l: Tensor) -> Tensor:
        enc = self._encoders[layer_idx]
        ext = self._extractors[layer_idx]
        fuse = self._fusers[layer_idx]
        dev = X_l.device
        bd = _adaptive_batch_data(
            X_l, self._adj, self._dist_mat.to(dev),
            self._n_mirna, self._lam,
            self._m_range, self._k_max, dev)
        X_b = bd['X_batch'].to(dev)
        ei_b = bd['ei_batch'].to(dev)
        H_b = enc(X_b, ei_b)
        h_ego, h_root, h_global = ext(
            H_b,
            bd['offsets'],
            bd['root_globals'],
            bd['membership'])
        return fuse(h_ego, h_root, h_global)

    def forward(self, X_init: Tensor) -> Tensor:
        X = X_init
        for l in range(self._n_layers):
            X = self._layer_forward(l, X)
        return X
