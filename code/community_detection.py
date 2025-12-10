import community as community_louvain
import pandas as pd
import numpy as np
from config import Config


def louvain_community_detection(G):
    best_Q = -1
    best_partition = None
    best_gamma = None

    print(f"开始网格搜索分辨率（范围：{Config.RESOLUTION_RANGE[0]}~{Config.RESOLUTION_RANGE[-1]}）...")
    for gamma in Config.RESOLUTION_RANGE:
        partition = community_louvain.best_partition(
            G, resolution=gamma, random_state=Config.RANDOM_STATE
        )
        Q = community_louvain.modularity(partition, G)
        n_comm = len(set(partition.values()))

        if (Q >= Config.TARGET_MODULARITY and
                Config.MIN_COMM_NUM <= n_comm <= Config.MAX_COMM_NUM and
                Q > best_Q):
            best_Q = Q
            best_partition = partition
            best_gamma = gamma

    if best_partition is None:
        raise ValueError("未找到符合条件的社区划分，请调整分辨率范围或模块度阈值")

    comm_df = pd.DataFrame.from_dict(
        best_partition, orient="index", columns=["community_id"]
    ).reset_index().rename(columns={"index": "user_id"})

    print(f"社区发现完成：最优分辨率={best_gamma:.2f}, 模块度Q={best_Q:.4f}, 社区数={len(set(best_partition.values()))}")
    return best_partition, best_Q, best_gamma, comm_df


def calculate_community_stats(comm_df, user_label):
    comm_stats = comm_df.merge(user_label, on="user_id", how="left")
    comm_stats = comm_stats.groupby("community_id").agg(
        size=("user_id", "count"),
        fake_ratio=("label", "mean")
    ).reset_index()
    comm_stats["fake_ratio"] = comm_stats["fake_ratio"].fillna(0)
    return comm_stats