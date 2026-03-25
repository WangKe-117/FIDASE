import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import interp
import torch.nn as nn
import dgl
import torch
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from scipy.sparse.csgraph import shortest_path
from typing import List, Tuple
from torch_geometric.utils.subgraph import _khop_node_set
import warnings

warnings.filterwarnings('ignore')


def load_data(directory, random_seed):
    D_SSM1 = np.loadtxt(directory + '/D_SSM1.txt')
    D_SSM2 = np.loadtxt(directory + '/D_SSM2.txt')
    D_GSM = np.loadtxt(directory + '/D_GSM.txt')
    M_FSM = np.loadtxt(directory + '/M_FSM.txt')
    M_GSM = np.loadtxt(directory + '/M_GSM.txt')
    all_associations = pd.read_csv(directory + '/all_mirna_disease_pairs.csv', names=['miRNA', 'disease', 'label'])

    D_SSM = (D_SSM1 + D_SSM2) / 2
    ID = D_SSM
    IM = M_FSM
    for i in range(D_SSM.shape[0]):
        for j in range(D_SSM.shape[1]):
            if ID[i][j] == 0:
                ID[i][j] = D_GSM[i][j]

    for i in range(M_FSM.shape[0]):
        for j in range(M_FSM.shape[1]):
            if IM[i][j] == 0:
                IM[i][j] = M_GSM[i][j]

    known_associations = all_associations.loc[all_associations['label'] == 1]
    unknown_associations = all_associations.loc[all_associations['label'] == 0]
    random_negative = unknown_associations.sample(n=known_associations.shape[0], random_state=random_seed, axis=0)

    sample_df = known_associations.append(random_negative)
    sample_df.reset_index(drop=True, inplace=True)

    samples = sample_df.values

    return ID, IM, samples


def build_graph(directory, random_seed):
    ID, IM, samples = load_data(directory, random_seed)
    g = dgl.DGLGraph()
    d_sim = torch.zeros(g.number_of_nodes(), ID.shape[1])
    d_sim[: ID.shape[0], :] = torch.from_numpy(ID.astype('float32'))
    m_sim = torch.zeros(g.number_of_nodes(), IM.shape[1])
    m_sim[ID.shape[0]: ID.shape[0] + IM.shape[0], :] = torch.from_numpy(
        IM.astype('float32'))
    disease_ids = list(range(1, ID.shape[0] + 1))
    mirna_ids = list(range(1, IM.shape[0] + 1))
    disease_ids_invmap = {id_: i for i, id_ in enumerate(disease_ids)}
    mirna_ids_invmap = {id_: i for i, id_ in enumerate(mirna_ids)}
    sample_disease_vertices = [disease_ids_invmap[id_] for id_ in samples[:, 1]]
    sample_mirna_vertices = [mirna_ids_invmap[id_] + ID.shape[0] for id_ in samples[:, 0]]
    g.add_edges(sample_disease_vertices, sample_mirna_vertices,
                data={'label': torch.from_numpy(
                    samples[:, 2].astype('float32'))})
    g.add_edges(sample_mirna_vertices, sample_disease_vertices,
                data={'label': torch.from_numpy(samples[:, 2].astype('float32'))})
    return g, sample_disease_vertices, sample_mirna_vertices, ID, IM, samples


def weight_reset(m):
    if isinstance(m, nn.Linear):
        m.reset_parameters()


def plot_auc_curves(fprs, tprs, auc, directory, name):
    mean_fpr = np.linspace(0, 1, 20000)
    tpr = []

    for i in range(len(fprs)):
        tpr.append(interp(mean_fpr, fprs[i], tprs[i]))
        tpr[-1][0] = 0.0
        plt.plot(fprs[i], tprs[i], alpha=0.4, linestyle='--', label='Fold %d AUC: %.4f' % (i + 1, auc[i]))

    mean_tpr = np.mean(tpr, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = np.mean(auc)
    auc_std = np.std(auc)
    plt.plot(mean_fpr, mean_tpr, color='BlueViolet', alpha=0.9, label='Mean AUC: %.4f $\pm$ %.4f' % (mean_auc, auc_std))

    plt.plot([0, 1], [0, 1], linestyle='--', color='black', alpha=0.4)

    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curves')
    plt.legend(loc='lower right')
    plt.savefig(directory + '/%s.jpg' % name, dpi=1200, bbox_inches='tight')
    plt.close()


def plot_prc_curves(precisions, recalls, prc, directory, name):
    mean_recall = np.linspace(0, 1, 20000)
    precision = []

    for i in range(len(recalls)):
        precision.append(interp(1 - mean_recall, 1 - recalls[i], precisions[i]))
        precision[-1][0] = 1.0
        plt.plot(recalls[i], precisions[i], alpha=0.4, linestyle='--', label='Fold %d AP: %.4f' % (i + 1, prc[i]))

    mean_precision = np.mean(precision, axis=0)
    mean_precision[-1] = 0
    mean_prc = np.mean(prc)
    prc_std = np.std(prc)
    plt.plot(mean_recall, mean_precision, color='BlueViolet', alpha=0.9,
             label='Mean AP: %.4f $\pm$ %.4f' % (mean_prc, prc_std))  # AP: Average Precision

    plt.plot([1, 0], [0, 1], linestyle='--', color='black', alpha=0.4)

    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('P-R curves')
    plt.legend(loc='lower left')
    plt.savefig(directory + '/%s.jpg' % name, dpi=1200, bbox_inches='tight')
    plt.close()


def adj_to_edge_index(adj: np.ndarray) -> torch.Tensor:
    src, dst = np.nonzero(adj)
    return torch.LongTensor(np.stack([src, dst], axis=0))


def compute_dist_matrix(adj: np.ndarray) -> torch.Tensor:
    N = adj.shape[0]
    D = shortest_path(sp.csr_matrix(adj), method='D',
                      directed=False, unweighted=True)
    D = np.nan_to_num(D, nan=N + 1, posinf=N + 1).astype(np.int32)
    return torch.from_numpy(D)

def discretize_node_features(
        X_l: torch.Tensor,
        n_mirna: int,
        m_range: Tuple[int, int] = (2, 12)) -> Tuple[torch.Tensor, int]:
    X_np = X_l.detach().cpu().numpy()
    sc_m, sc_d = StandardScaler(), StandardScaler()
    X_std = np.vstack([sc_m.fit_transform(X_np[:n_mirna]),
                       sc_d.fit_transform(X_np[n_mirna:])])

    best_aic, best_lbl, best_M = np.inf, None, m_range[0]
    for M in range(m_range[0], m_range[1] + 1):
        try:
            gm = GaussianMixture(n_components=M, covariance_type='full',
                                 n_init=3, random_state=42, reg_covar=1e-4)
            gm.fit(X_std)
            a = gm.aic(X_std)
            if a < best_aic:
                best_aic, best_lbl, best_M = a, gm.predict(X_std), M
        except Exception:
            continue

    Z_l = torch.from_numpy(best_lbl.astype(np.int64))
    return Z_l, best_M


def compute_all_distributions(
        Z_l: torch.Tensor,
        D: torch.Tensor,
        M: int,
        k_max: int,
        device: torch.device) -> torch.Tensor:
    Z_l = Z_l.to(device)
    D = D.to(device)
    N = Z_l.shape[0]
    O = torch.zeros(N, M, device=device)
    O.scatter_(1, Z_l.unsqueeze(1), 1.0)

    P_list = []
    for k in range(k_max + 1):
        mask_k = (D <= k).float()
        C_k = mask_k @ O
        row_sum = C_k.sum(dim=1, keepdim=True).clamp(min=1e-12)
        P_list.append(C_k / row_sum)

    return torch.stack(P_list, dim=0)


def compute_global_distribution(Z_l: torch.Tensor,
                                M: int,
                                device: torch.device) -> torch.Tensor:
    Z_l = Z_l.to(device)
    cnts = torch.bincount(Z_l, minlength=M).float()
    return cnts / cnts.sum()

def _js_divergence_batch(P: torch.Tensor,
                         Q: torch.Tensor,
                         eps: float = 1e-12) -> torch.Tensor:
    P = P.clamp(min=eps);
    P = P / P.sum(dim=-1, keepdim=True)
    Q = Q.clamp(min=eps);
    Q = Q / Q.sum(dim=-1, keepdim=True)
    M_mid = 0.5 * (P + Q)
    js = 0.5 * (P * (P.log() - M_mid.log())).sum(dim=-1) \
         + 0.5 * (Q * (Q.log() - M_mid.log())).sum(dim=-1)
    return js.clamp(min=0.0)


def determine_adaptive_hops(
        P: torch.Tensor,
        Q_glob: torch.Tensor,
        D: torch.Tensor,
        lam: float,
        device: torch.device) -> torch.Tensor:
    K_plus1, N, M = P.shape
    k_max_global = K_plus1 - 1
    D = D.to(device)

    sentinel = N + 1
    finite_mask = (D < sentinel)
    k_max_v = D.masked_fill(~finite_mask, 0).max(dim=1).values
    k_max_v = k_max_v.clamp(max=k_max_global)
    K_cand = k_max_global - 1
    if K_cand < 1:
        return torch.ones(N, dtype=torch.long, device=device)

    P_k = P[1:k_max_global, :, :]
    P_k1 = P[2:k_max_global + 1, :, :]
    D_step = _js_divergence_batch(P_k, P_k1)
    Q_exp = Q_glob.unsqueeze(0).unsqueeze(0).expand(K_cand, N, M)
    D_spec = _js_divergence_batch(P_k1, Q_exp)

    D_total = lam * D_step + (1.0 - lam) * D_spec
    k_idx_t = torch.arange(1, k_max_global,
                           device=device).unsqueeze(1)
    invalid = k_idx_t >= k_max_v.unsqueeze(0)
    D_total = D_total.masked_fill(invalid, -1e9)
    best_k_idx = D_total.argmax(dim=0)
    k_opt = best_k_idx + 1
    k_opt = torch.where(k_max_v < 2,
                        torch.ones(N, dtype=torch.long, device=device),
                        k_opt.long())
    return k_opt

def extract_adaptive_subgraph(
        v_i: int,
        k_opt_vi: int,
        dist_row: np.ndarray,
        adj: np.ndarray,
        X_l: np.ndarray,
        sentinel: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:

    nbrs = _khop_node_set(v_i, k_opt_vi, dist_row, sentinel)
    nbrs = np.array([v_i] + [u for u in nbrs if u != v_i])
    sub_adj = adj[np.ix_(nbrs, nbrs)]
    sub_X = X_l[nbrs]
    return nbrs, sub_adj, sub_X, 0


def build_batch_graph(
        subgraphs: List[Tuple[np.ndarray, np.ndarray, int]],
        feat_dim: int) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
    X_parts, ei_parts = [], []
    offsets = [0]
    root_globals: List[int] = []

    running = 0
    for (sub_X, sub_adj, root_li) in subgraphs:
        n_vi = sub_X.shape[0]
        X_parts.append(torch.FloatTensor(sub_X))

        src, dst = np.nonzero(sub_adj)
        if len(src) > 0:
            ei_local = np.stack([src + running, dst + running], axis=0)
            ei_parts.append(torch.LongTensor(ei_local))

        root_globals.append(running + root_li)
        running += n_vi
        offsets.append(running)

    X_batch = torch.cat(X_parts, dim=0)
    if ei_parts:
        edge_index_b = torch.cat(ei_parts, dim=1)
    else:
        edge_index_b = torch.zeros((2, 0), dtype=torch.long)

    return X_batch, edge_index_b, offsets, root_globals
