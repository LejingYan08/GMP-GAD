import torch
import torch.nn as nn
from graph_utils import sparse_to_torch
from scoring import structural_anomaly_score, attribute_direction_score
from pseudo_label import get_shot_mask_and_labels
from visualize import plot_5score_decision_boundary
from utils import standardize


class Model(nn.Module):
    def __init__(self, in_dim: int, h_dim: int):
        super().__init__()
        self.mlp_stru = nn.Linear(in_dim, h_dim)
        self.act = nn.ReLU()

    def forward(self, feat, adj):
        adj_t = sparse_to_torch(adj)
        feat_dense = feat.to_dense()

        attr_s, dir_s1, recon_err, _, dir_s2 = attribute_direction_score(feat_dense, adj_t)

        X = self.act(self.mlp_stru(feat_dense))
        degrees = torch.spmm(adj_t, torch.ones(adj_t.shape[1], 1, device=feat.device)).squeeze()
        D_inv = 1.0 / (degrees + 1e-8)
        nbr_mean = self.act(self.mlp_stru(torch.spmm(adj_t, feat_dense))) * D_inv.unsqueeze(1)

        A2 = torch.spmm(adj_t, adj_t)
        deg2 = torch.spmm(A2, torch.ones(A2.shape[1], 1, device=feat.device)).squeeze()
        nbr2_mean = self.act(self.mlp_stru(torch.spmm(A2, feat_dense))) * (1.0 / (deg2 + 1e-8)).unsqueeze(1)

        residual = ((nbr_mean - X).sum(1) + (nbr2_mean - X).sum(1)) / 2
        a = standardize(residual)
        b = standardize(dir_s1)
        c = standardize(recon_err)
        d, e = structural_anomaly_score(adj_t)

        shot_mask, pseudo = get_shot_mask_and_labels(a, b, c, d, e)
        clf, _, coef = plot_5score_decision_boundary(
            a[shot_mask], b[shot_mask], c[shot_mask], d[shot_mask], e[shot_mask],
            pseudo[shot_mask],
        )
        attr_score = coef[0] * a + coef[1] * b + coef[2] * c + coef[3] * d + coef[4] * e
        return attr_score, a