import time
import torch
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from config import DATASETS, HIDDEN_DIM, EMB_DIM, SEEDS
from data_loader import load_data
from model import Model
from utils import set_seed

def evaluate(model, feat, adj, labels):
    model.eval()
    scores, _ = model(feat, adj)
    s = scores.detach().cpu().numpy()
    s = (s - s.min()) / (s.max() - s.min())
    y = labels.numpy()
    return roc_auc_score(y, s), average_precision_score(y, s, average="macro", pos_label=1)


def main():
    t0 = time.time()
    data = {}
    for name in DATASETS:
        adj, feat, labels, feat_raw = load_data(name)
        data[name] = (adj, feat, torch.FloatTensor(labels), feat_raw)

    for seed in SEEDS:
        set_seed(seed)
        model = Model(EMB_DIM, HIDDEN_DIM)
        for name, (adj, feat, labels, _) in data.items():
            auc, ap = evaluate(model, feat, adj, labels)
            print(f"[{name}] seed={seed} Test AUC={auc:.4f} AP={ap:.4f}")

    print(f"Total running time: {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()