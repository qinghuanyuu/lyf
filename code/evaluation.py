import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from config import Config
import os

# 关键修复：导入缺失的评估函数
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# 修复中文显示问题
plt.rcParams["font.family"] = ["SimHei", "DejaVu Sans"]  # 优先黑体，兼容中文
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


def init_results_dir():
    """初始化结果保存目录"""
    dirs = [
        Config.RESULTS_PATH,
        Config.COMMUNITY_RESULTS,
        Config.RISK_RESULTS,
        Config.INTERVENTION_RESULTS,
        Config.LFR_VALIDATION
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def plot_community_fake_ratio(comm_stats):
    """绘制社区虚假率分布图"""
    plt.figure(figsize=(10, 6))
    plt.hist(comm_stats["fake_ratio"], bins=20, color="#1f77b4", alpha=0.7)
    plt.xlabel("社区虚假率")
    plt.ylabel("社区数量")
    plt.title("社区虚假率分布")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.savefig(Config.COMMUNITY_RESULTS + "community_fake_ratio.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_risk_model_metrics(y_true, y_prob, y_pred):
    """绘制风险模型评估指标（ROC曲线+混淆矩阵）- 适配单类样本"""
    # 修复1：处理单类样本的ROC曲线绘制
    unique_y = np.unique(y_true)
    if len(unique_y) == 1:
        print("警告：测试集仅含单类样本，跳过ROC曲线绘制")
        # 绘制空的ROC曲线（避免崩溃）
        plt.figure(figsize=(8, 6))
        plt.plot([0, 1], [0, 1], color="#d62728", lw=2, linestyle="--")
        plt.xlabel("假阳性率(FPR)")
        plt.ylabel("真阳性率(TPR)")
        plt.title("风险模型ROC曲线（单类样本）")
        plt.legend(["AUC = 0.50"], loc="lower right")
        plt.grid(alpha=0.3)
        plt.savefig(Config.RISK_RESULTS + "roc_curve.png", dpi=300, bbox_inches="tight")
        plt.close()
    else:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color="#ff7f0e", lw=2, label=f"AUC = {roc_auc_score(y_true, y_prob):.2f}")
        plt.plot([0, 1], [0, 1], color="#d62728", lw=2, linestyle="--")
        plt.xlabel("假阳性率(FPR)")
        plt.ylabel("真阳性率(TPR)")
        plt.title("风险模型ROC曲线")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.savefig(Config.RISK_RESULTS + "roc_curve.png", dpi=300, bbox_inches="tight")
        plt.close()

    # 绘制混淆矩阵（适配单类样本）
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("混淆矩阵")
    plt.colorbar()
    plt.xlabel("预测标签")
    plt.ylabel("真实标签")
    # 标注数值
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(Config.RISK_RESULTS + "confusion_matrix.png", dpi=300)
    plt.close()


def plot_propagation_curve(history_df):
    """绘制虚假信息传播曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(history_df["hour"], history_df["I"], color="#2ca02c", lw=2, label="感染节点数")
    plt.plot(history_df["hour"], history_df["S"], color="#1f77b4", lw=2, label="易感节点数")
    plt.plot(history_df["hour"], history_df["R"], color="#ff7f0e", lw=2, label="恢复节点数")
    plt.xlabel("时间（小时）")
    plt.ylabel("节点数量")
    plt.title("虚假信息传播SIR模型曲线")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(Config.INTERVENTION_RESULTS + "propagation_curve.png", dpi=300, bbox_inches="tight")
    plt.close()


def evaluate_community_detection(lfr_G, true_partition, pred_partition=None):
    """评估社区发现算法（NMI+模块度）- 修复节点ID类型不匹配"""
    from community import community_louvain
    from sklearn.metrics import normalized_mutual_info_score

    # 若未传入预测分区，重新运行Louvain
    if pred_partition is None:
        pred_partition = community_louvain.best_partition(lfr_G)

    # 核心修复：统一节点ID类型为Python整数
    lfr_nodes = [int(node) for node in lfr_G.nodes()]  # 转为原生整数
    # 提取真实/预测社区标签（容错：跳过无匹配的节点）
    true_labels = []
    pred_labels = []
    for node in lfr_nodes:
        if node in true_partition and node in pred_partition:
            true_labels.append(true_partition[node])
            pred_labels.append(pred_partition[node])

    # 处理空标签情况
    if len(true_labels) == 0 or len(pred_labels) == 0:
        print("警告：无匹配的节点标签，NMI设为0，模块度设为0")
        nmi = 0.0
        modularity = 0.0
    else:
        # 计算NMI
        nmi = normalized_mutual_info_score(true_labels, pred_labels)
        # 计算模块度（确保pred_partition的键为原生整数）
        pred_partition_int = {int(k): v for k, v in pred_partition.items()}
        modularity = community_louvain.modularity(pred_partition_int, lfr_G)

    # 保存评估结果
    eval_result = pd.DataFrame({
        "metric": ["NMI", "Modularity"],
        "value": [nmi, modularity]
    })
    eval_result.to_csv(Config.LFR_VALIDATION + "lfr_evaluation.csv", index=False)

    return nmi, modularity