import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.random_projection import GaussianRandomProjection

def svd_reduce(data: np.ndarray, out_dim: int) -> np.ndarray:
    assert data.shape[-1] >= out_dim
    U, S, _ = np.linalg.svd(data, full_matrices=False)
    return U[:, :out_dim] * S[:out_dim]

def maybe_project(x: np.ndarray, dim: int, proj_dim: int) -> np.ndarray:
    if x.shape[1] < dim:
        transformer = GaussianRandomProjection(n_components=proj_dim, random_state=0)
        x = transformer.fit_transform(x)
    return x

def feat_alignment(x: torch.Tensor, edges: torch.Tensor, dims: int,
                   proj_dim: int = 256) -> torch.Tensor:
    if x.shape[1] < dims:
        x = torch.FloatTensor(
            maybe_project(x.cpu().numpy(), dims, proj_dim)
        )

    pca = PCA(n_components=dims, random_state=0)
    x_trans = torch.FloatTensor(pca.fit_transform(x.cpu().numpy()))

    x_min, _ = torch.min(x_trans, dim=0)
    x_max, _ = torch.max(x_trans, dim=0)
    x_s = (x_trans - x_min) / (x_max - x_min)

    edge_src, edge_dst = edges
    num_edges = len(edge_src)
    diff = x_s[edge_src] - x_s[edge_dst]
    smooth_coef = (diff ** 2).sum(dim=0) / num_edges

    order = torch.argsort(smooth_coef)
    return x_trans[:, order]