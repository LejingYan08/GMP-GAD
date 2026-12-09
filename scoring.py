import torch
import torch.nn.functional as F
from utils import standardize

def _clustering_coefficient(adj_dense: torch.Tensor) -> torch.Tensor:
    N = adj_dense.shape[0]
    device = adj_dense.device
    clustering = torch.zeros(N, device=device)
    for i in range(N):
        neighbors = adj_dense[i].nonzero().squeeze(1)
        k = len(neighbors)
        if k >= 2:
            sub = adj_dense[neighbors][:, neighbors]
            n_triangles = sub.sum() / 2
            clustering[i] = 2 * n_triangles / (k * (k - 1))
    return clustering
#
# def _clustering_coefficient_float64(adj_dense: torch.Tensor) -> torch.Tensor:
#
#     adj64 = adj_dense.double()
#     adj2 = torch.mm(adj64, adj64)
#     triangles = (adj2 * adj64).sum(dim=1) / 2.0
#     k = adj64.sum(dim=1)
#     denom = k * (k - 1)
#     clustering = torch.where(
#         denom > 0,
#         2.0 * triangles / denom,
#         torch.zeros_like(triangles),
#     )
#     return clustering.float()


def structural_anomaly_score(adj: torch.Tensor):
    adj_dense = adj.to_dense() if adj.is_sparse else adj
    N, device = adj_dense.shape[0], adj.device
    degrees = adj_dense.sum(dim=1)
    log_deg = torch.log(degrees + 1)
    deg_z = torch.abs((log_deg - log_deg.mean()) / (log_deg.std() + 1e-8))
    clustering = _clustering_coefficient(adj_dense)
    log2_deg = torch.log2(degrees + 1)
    min_bin = int(log2_deg.min().item())
    max_bin = int(log2_deg.max().item()) + 1
    n_bins = max(max_bin - min_bin, 3)
    bin_edges = torch.linspace(min_bin, max_bin, n_bins + 1, device=device)
    bin_ids = torch.bucketize(log2_deg, bin_edges) - 1
    bin_ids = torch.clamp(bin_ids, 0, n_bins - 1)
    clust_z = torch.zeros(N, device=device)
    for b in range(n_bins):
        mask = bin_ids == b
        n_in_bin = mask.sum().item()
        if n_in_bin >= 3:
            bin_clust = clustering[mask]
            bin_std = bin_clust.std()
            if bin_std > 1e-8:
                clust_z[mask] = torch.abs((bin_clust - bin_clust.mean()) / bin_std)
            else:
                clust_z[mask] = 0.0
        elif n_in_bin > 0:
            clust_z[mask] = torch.abs(
                (clustering[mask] - clustering.mean()) / (clustering.std() + 1e-8)
            )

    unassigned = (clust_z == 0) & (clustering > 0)
    if unassigned.any():
        clust_z[unassigned] = torch.abs(
            (clustering[unassigned] - clustering.mean()) / (clustering.std() + 1e-8)
        )

    d = torch.sigmoid(deg_z)
    e = torch.sigmoid(clust_z)
    return d, e

def attribute_direction_score(feat: torch.Tensor, adj: torch.Tensor):

    adj_dense = adj.to_dense()
    degrees = adj_dense.sum(dim=1).unsqueeze(1) + 1e-8
    adj_2hop = torch.mm(adj_dense, adj_dense)
    adj_2hop = adj_2hop - torch.diag(torch.diag(adj_2hop))
    adj_2hop = adj_2hop * (adj_dense == 0).float()
    degrees_2hop = adj_2hop.sum(dim=1).unsqueeze(1) + 1e-8

    recon_direction = feat
    neighbor_direction = torch.mm(adj_dense, recon_direction) / degrees
    neighbor_direction_2 = torch.mm(adj_2hop, recon_direction) / degrees_2hop

    recon_dir_norm = F.normalize(recon_direction, p=2, dim=1, eps=1e-8)
    neighbor_dir_norm = F.normalize(neighbor_direction, p=2, dim=1, eps=1e-8)
    neighbor_dir_norm_2 = F.normalize(neighbor_direction_2, p=2, dim=1, eps=1e-8)

    recon_error_raw_feat = torch.norm(recon_direction, dim=1, keepdim=True)
    direction_consistency = (recon_dir_norm * neighbor_dir_norm).sum(dim=1)
    direction_score = 1 - direction_consistency           # [N]
    recon_error_raw = torch.norm(recon_direction, dim=1)  # [N]

    direction_consistency_2 = (recon_dir_norm * neighbor_dir_norm_2).sum(dim=1)
    direction_score_2 = 1 - direction_consistency_2

    attr_score = standardize(direction_score)
    return attr_score, direction_score, recon_error_raw, recon_direction, direction_score_2