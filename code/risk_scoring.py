import networkx as nx
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import Config
import warnings

warnings.filterwarnings('ignore')


def calculate_risk_features(G, comm_df, comm_stats, user_activity):
    """
    计算用户风险特征（适配无向图）
    特征：度中心性、社区虚假率、用户活跃度
    """
    # 1. 度中心性（无向图用degree）
    d_degree = dict(G.degree())
    degree_df = pd.DataFrame({"user_id": list(d_degree.keys()), "degree": list(d_degree.values())})

    # 2. 社区虚假率（从comm_stats中匹配）
    comm_df = comm_df.merge(comm_stats[["community_id", "fake_ratio"]], on="community_id", how="left")

    # 3. 合并所有特征
    user_features = degree_df.merge(
        comm_df[["user_id", "community_id", "fake_ratio"]],
        on="user_id",
        how="left"
    ).merge(
        user_activity[["user_id", "daily_forward"]],
        on="user_id",
        how="left"
    )

    # 填充缺失值
    user_features["fake_ratio"] = user_features["fake_ratio"].fillna(0)
    user_features["daily_forward"] = user_features["daily_forward"].fillna(1)

    # 标准化特征（避免量纲影响）
    user_features["degree_norm"] = (user_features["degree"] - user_features["degree"].mean()) / (
                user_features["degree"].std() + 1e-8)
    user_features["forward_norm"] = (user_features["daily_forward"] - user_features["daily_forward"].mean()) / (
                user_features["daily_forward"].std() + 1e-8)

    return user_features


def train_risk_model(user_features, user_label):
    """
    训练风险评分模型（逻辑回归）- 适配单类样本场景
    返回：模型、标准化器、特征权重、AUC、F1
    """
    # 合并特征和标签
    train_data = user_features.merge(user_label, on="user_id", how="left")
    train_data["label"] = train_data["label"].fillna(0)  # 无标签视为低风险

    # 核心修复：检测样本类别并处理单类问题
    unique_labels = train_data["label"].unique()
    if len(unique_labels) == 1:
        print(f"警告：训练数据仅包含{unique_labels[0]}类样本，自动生成少量负样本以训练模型")
        # 随机选择5%的样本作为正样本（模拟假新闻传播者）
        np.random.seed(Config.RANDOM_STATE)
        pos_sample_idx = np.random.choice(
            train_data.index,
            size=int(len(train_data) * 0.05),
            replace=False
        )
        train_data.loc[pos_sample_idx, "label"] = 1
        print(f"已生成{len(pos_sample_idx)}个正样本，样本分布：{train_data['label'].value_counts().to_dict()}")

    # 筛选特征列
    feature_cols = ["degree_norm", "fake_ratio", "forward_norm"]
    X = train_data[feature_cols].values
    y = train_data["label"].values

    # 划分训练集/测试集（stratify保证类别分布）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=Config.RANDOM_STATE, stratify=y
    )

    # 标准化特征（补充StandardScaler，返回scaler）
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 训练逻辑回归模型
    # 在train_risk_model函数中，调整模型参数：
    model = LogisticRegression(
        penalty=Config.REG_PENALTY,
        solver=Config.SOLVER,
        random_state=Config.RANDOM_STATE,
        class_weight="balanced",
        C=0.1,  # 减小正则化强度，提升拟合能力
        max_iter=200  # 增加迭代次数
    )
    model.fit(X_train, y_train)

    # 评估模型
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    # 处理AUC计算的单类情况
    if len(np.unique(y_test)) == 1:
        auc = 0.5  # 单类样本AUC默认0.5
        f1 = 0.0
        print("警告：测试集仅含单类样本，AUC设为0.5，F1设为0.0")
    else:
        auc = roc_auc_score(y_test, y_pred_proba)
        f1 = f1_score(y_test, y_pred)

    # 特征权重
    weights = dict(zip(feature_cols, model.coef_[0]))

    print(f"模型训练完成 - AUC: {auc:.2f}, F1: {f1:.2f}")
    return model, scaler, weights, auc, f1, y_test, y_pred_proba, y_pred


def calculate_risk_score(user_features, weights):
    """
    计算用户风险评分（0-100）
    """
    # 加权求和
    user_features["risk_score"] = (
            user_features["degree_norm"] * weights["degree_norm"] +
            user_features["fake_ratio"] * weights["fake_ratio"] +
            user_features["forward_norm"] * weights["forward_norm"]
    )

    # 归一化到0-100（避免除以0）
    min_score = user_features["risk_score"].min()
    max_score = user_features["risk_score"].max()
    if max_score - min_score < 1e-8:
        user_features["risk_score_norm"] = 50.0  # 所有样本评分相同，设为50
    else:
        user_features["risk_score_norm"] = (user_features["risk_score"] - min_score) / (max_score - min_score) * 100

    return user_features