import numpy as np


class Config:
    # ===================== 数据路径（适配你的实际目录） =====================
    # FakeNewsNet路径
    FAKE_NEWS_NET_PATH = "../data/FakeNewsNet-master/FakeNewsNet-master/Data/"
    # LFR路径
    LFR_PATH = "../data/lfr/binary_networks/"
    # Twitter15/16路径
    TWITTER15_16_PATH = "../data/Twitter15_16_dataset-main/Twitter15_16_dataset-main/"

    # ===================== 社区发现参数 =====================
    RESOLUTION_RANGE = np.arange(0.5, 2.1, 0.1)
    MIN_COMM_NUM = 10
    MAX_COMM_NUM = 200
    TARGET_MODULARITY = 0.4
    RANDOM_STATE = 42

    # ===================== 风险评分参数 =====================
    TRAIN_SAMPLE_SIZE = 5000
    REG_PENALTY = "l1"
    SOLVER = "liblinear"

    # ===================== 传播仿真参数 =====================
    INFECTION_RATE = 0.08
    RECOVER_RATE = 0.2
    SIMULATION_HOURS = 168
    SEED_RATIO = 0.01
    INTERVENTION_RATIO = 0.05
    COMM_FAKE_THRESHOLD = 0.4

    # ===================== 输出路径 =====================
    RESULTS_PATH = "../results/"
    COMMUNITY_RESULTS = RESULTS_PATH + "community_results/"
    RISK_RESULTS = RESULTS_PATH + "risk_results/"
    INTERVENTION_RESULTS = RESULTS_PATH + "intervention_results/"
    LFR_VALIDATION = RESULTS_PATH + "lfr_validation/"