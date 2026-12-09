import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def _to_np(x):
    return x.detach().cpu().numpy().flatten() if hasattr(x, "detach") else np.asarray(x).flatten()

def plot_5score_decision_boundary(scores1, scores2, scores3, scores4, scores5, labels,
                                  names=("a", "b", "c", "d", "e"), save_path=None):
    s = [_to_np(si) for si in (scores1, scores2, scores3, scores4, scores5)]
    y = _to_np(labels)
    X = np.column_stack(s)
    clf = LogisticRegression(max_iter=1000).fit(X, y)
    probs = clf.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, probs)

    normal_mask, anom_mask = y == 0, y == 1
    X_3d = PCA(n_components=3, random_state=0).fit_transform(X)

    fig = plt.figure(figsize=(24, 14))

    ax1 = fig.add_subplot(2, 4, 1, projection="3d")
    ax1.scatter(*X_3d[normal_mask].T, c="blue", alpha=.5, label="Normal", s=15)
    ax1.scatter(*X_3d[anom_mask].T, c="red", alpha=.7, label="Anomaly", s=30, marker="^")
    ax1.set_title(f"PCA 3D (AUC={auc:.3f})")
    ax1.legend()

    for idx, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
        ax = fig.add_subplot(2, 4, idx + 2)
        ax.scatter(X[normal_mask, i], X[normal_mask, j], c="blue", alpha=.3, s=10, label="Normal")
        ax.scatter(X[anom_mask, i], X[anom_mask, j], c="red", alpha=.5, s=20, marker="^", label="Anomaly")
        ax.set_xlabel(names[i]); ax.set_ylabel(names[j]); ax.legend(fontsize=8)

    ax4 = fig.add_subplot(2, 4, 4, projection="3d")
    sc = ax4.scatter(*X_3d.T, c=probs, cmap="RdBu", alpha=.6, s=20, vmin=0, vmax=1)
    ax4.set_title("Colored by Predicted Probability")
    plt.colorbar(sc, ax=ax4, shrink=.5, label="Anomaly Probability")

    coef = clf.coef_[0]
    w_norm = np.abs(coef) / np.abs(coef).sum()
    colors = ["steelblue", "darkorange", "forestgreen", "crimson", "purple"]
    ax5 = fig.add_subplot(2, 4, 5)
    bars = ax5.bar(names, w_norm, color=colors, alpha=.7, edgecolor="black")
    ax5.set_ylabel("Normalized Weight"); ax5.set_title("LR Weights"); ax5.set_ylim(0, 1)
    for bar, w in zip(bars, w_norm):
        ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + .02,
                 f"{w:.3f}", ha="center", va="bottom", fontsize=11)

    ax6 = fig.add_subplot(2, 4, 6)
    for si, name, c in zip(s, names, colors):
        ax6.hist(si[anom_mask], bins=50, alpha=.3, color=c, label=f"{name}(异常)")
        ax6.hist(si[normal_mask], bins=50, alpha=.15, color=c, label=f"{name}(正常)", linestyle="--")
    ax6.legend(fontsize=7); ax6.set_title("Score Distributions")

    ax7 = fig.add_subplot(2, 4, 7)
    corr = np.corrcoef(X.T)
    im = ax7.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax7.set_xticks(range(len(names))); ax7.set_yticks(range(len(names)))
    ax7.set_xticklabels(names, fontsize=8); ax7.set_yticklabels(names, fontsize=8)
    ax7.set_title("Score Correlation Matrix")
    for i in range(len(names)):
        for j in range(len(names)):
            ax7.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax7, shrink=.8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return clf, w_norm, coef