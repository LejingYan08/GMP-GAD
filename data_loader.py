import numpy as np
import scipy.sparse as sp
import torch
from scipy.io import loadmat

from config import DATASET_ROOT, EMB_DIM, PROJ_DIM, NO_SELF_LOOP_DATASETS
from feature import svd_reduce, maybe_project, feat_alignment
from graph_utils import normalize_adj


def _load_raw(dataset: str) -> dict:
    data = loadmat(f"{DATASET_ROOT}/{dataset}.mat")
    label = data.get("Label", data.get("gnd"))
    attr = data.get("Attributes", data.get("X"))
    adj = data.get("Network", data.get("A"))

    feat = np.asarray(attr.todense())
    feat = maybe_project(feat, EMB_DIM, PROJ_DIM)
    return {
        "Network": adj,
        "Label": label,
        "Attributes": svd_reduce(feat, EMB_DIM),
    }


def load_data(dataset: str):
    raw = _load_raw(dataset)
    labels = np.squeeze(np.array(raw["Label"]))
    adj = sp.csr_matrix(raw["Network"])
    feat = sp.lil_matrix(raw["Attributes"])

    if dataset in NO_SELF_LOOP_DATASETS:
        adj = normalize_adj(adj)
    else:
        adj = normalize_adj(adj + sp.eye(adj.shape[0]))

    row, col = adj.nonzero()
    edge_index = torch.tensor(np.array([row, col]), dtype=torch.long)

    feat_raw = torch.FloatTensor(feat.toarray())
    feat_aligned = feat_alignment(feat_raw, edge_index, EMB_DIM, PROJ_DIM)
    return adj, feat_aligned, labels, feat_raw