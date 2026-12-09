import torch
from config import PSEUDO_ANOMALY_RATIO, PSEUDO_NORMAL_RATIO, PSEUDO_SCORE_SELECTOR, PSEUDO_RATIO_BY_N

def select_pseudo_main_score(a, b, c, d, e, n: int) -> torch.Tensor:
    key = PSEUDO_SCORE_SELECTOR.get(n)
    return {"a": a, "b": b, "c": c, "d": d, "e": e}[key]

def _select_ratios(n: int):
    if n in PSEUDO_RATIO_BY_N:
        return PSEUDO_RATIO_BY_N[n]
    return PSEUDO_ANOMALY_RATIO, PSEUDO_NORMAL_RATIO

def get_shot_mask_and_labels(a, b, c, d, e):
    n = len(a)
    device = a.device
    anom_ratio, norm_ratio = _select_ratios(n)
    n_anom = int(n * anom_ratio)
    n_norm = int(n * norm_ratio)

    combined = select_pseudo_main_score(a, b, c, d, e, n)

    _, anom_idx = torch.topk(combined, n_anom)
    _, norm_idx = torch.topk(combined, n_norm, largest=False)
    shot_mask = torch.zeros(n, dtype=torch.bool, device=device)
    pseudo = torch.zeros(n, dtype=torch.long, device=device)
    shot_mask[anom_idx] = True
    pseudo[anom_idx] = 1
    shot_mask[norm_idx] = True
    pseudo[norm_idx] = 0
    return shot_mask, pseudo