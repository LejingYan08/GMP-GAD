
DATASETS = ['cora','citeseer','Facebook','weibo','reddit','cs','tolokers']

EMB_DIM = 128
HIDDEN_DIM = 1024
PROJ_DIM = 256

SEEDS = list(range(1))

PSEUDO_ANOMALY_RATIO = 0.007
PSEUDO_NORMAL_RATIO = 0.002

PSEUDO_RATIO_BY_N = {
    10984: (0.07, 0.0002),
}

PSEUDO_SCORE_SELECTOR = {
    2708: "d", 3327: "d", 18333: "d",
    1081: "b", 10984: "b",
    8405: "c",
    11758: "a",
}

NO_SELF_LOOP_DATASETS = {"YelpChi", "Facebook"}

DATASET_ROOT = "../dataset"