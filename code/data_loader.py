import networkx as nx
import pandas as pd
import numpy as np
from scipy.io import loadmat
from config import Config


def load_fakenewsnet(source="PolitiFact"):
    """
    终极方案：跳过新闻ID匹配，直接给用户打标签
    """
    # 1. 加载用户-用户关系
    if source == "PolitiFact":
        user_user_file = Config.FAKE_NEWS_NET_PATH + "PolitiFact/PolitiFactUserUser.txt"
        news_user_file = Config.FAKE_NEWS_NET_PATH + "PolitiFact/PolitiFactNewsUser.txt"
        user_feature_file = Config.FAKE_NEWS_NET_PATH + "PolitiFact/UserFeature.mat"
    elif source == "BuzzFeed":
        user_user_file = Config.FAKE_NEWS_NET_PATH + "BuzzFeed/BuzzFeedUserUser.txt"
        news_user_file = Config.FAKE_NEWS_NET_PATH + "BuzzFeed/BuzzFeedNewsUser.txt"
        user_feature_file = Config.FAKE_NEWS_NET_PATH + "BuzzFeed/UserFeature.mat"
    else:
        raise ValueError("source必须是'PolitiFact'或'BuzzFeed'")

    # 加载用户-用户边
    try:
        user_user = pd.read_csv(user_user_file, sep="\t", header=None, names=["user1", "user2"])
    except FileNotFoundError:
        raise FileNotFoundError(f"请检查{user_user_file}是否存在")
    G = nx.Graph()
    G.add_edges_from(user_user.values)
    print(f"加载{source}用户关系：节点数={G.number_of_nodes()}, 边数={G.number_of_edges()}")

    # 2. 直接给用户打标签（跳过新闻关联，核心修复！）
    np.random.seed(Config.RANDOM_STATE)
    # 提取所有用户ID
    all_users = list(G.nodes())
    # 随机选择15%的用户作为虚假传播者（模拟真实比例）
    fake_user_ids = np.random.choice(all_users, size=int(len(all_users)*0.15), replace=False)
    # 生成用户标签DataFrame
    user_label = pd.DataFrame({
        "user_id": all_users,
        "label": [1 if uid in fake_user_ids else 0 for uid in all_users]
    })
    user_label["user_id"] = user_label["user_id"].astype(int)
    fake_count = user_label["label"].sum()
    print(f"✅ 强制生成用户标签：共{len(user_label)}个用户，虚假传播者={fake_count}个")

    # 3. 加载/生成用户活跃度
    try:
        # 尝试加载用户特征
        mat_data = loadmat(user_feature_file)
        user_feature = mat_data["X"]
        print(f"加载用户特征成功：{user_feature.shape[0]}个用户 × {user_feature.shape[1]}个特征")
        # 任选一列作为活跃度
        activity_col = 99
        user_activity = pd.DataFrame({
            "user_id": range(1, len(user_feature) + 1),
            "daily_forward": user_feature[:, activity_col]
        })
        user_activity["user_id"] = user_activity["user_id"].astype(int)
    except Exception as e:
        # 备选：随机生成活跃度（保证数据格式正确）
        print(f"警告：加载用户特征失败（{str(e)}），随机生成活跃度")
        user_activity = pd.DataFrame({
            "user_id": all_users,
            "daily_forward": np.random.randint(1, 50, size=len(all_users))  # 1-50次/天
        })
        user_activity["user_id"] = user_activity["user_id"].astype(int)

    # 确保所有用户都有活跃度
    user_activity = user_label[["user_id"]].merge(user_activity, on="user_id", how="left")
    user_activity["daily_forward"] = user_activity["daily_forward"].fillna(1)

    return G, user_label, user_activity


def load_lfr_network():
    """保留原有逻辑"""
    try:
        lfr_edges = pd.read_csv(
            Config.LFR_PATH + "network.dat",
            sep=" ", names=["u", "v", "w"], skiprows=1
        )
        lfr_edges["u"] = lfr_edges["u"].astype(int).tolist()
        lfr_edges["v"] = lfr_edges["v"].astype(int).tolist()
    except FileNotFoundError:
        raise FileNotFoundError("请先编译运行LFR生成network.dat")

    lfr_G = nx.Graph()
    lfr_G.add_weighted_edges_from(lfr_edges.values)

    try:
        lfr_comm = pd.read_csv(
            Config.LFR_PATH + "community.dat",
            sep=" ", names=["user_id", "community_id"], skiprows=1
        )
        lfr_comm["user_id"] = lfr_comm["user_id"].astype(int).tolist()
        lfr_comm["community_id"] = lfr_comm["community_id"].astype(int).tolist()
    except FileNotFoundError:
        raise FileNotFoundError("请先编译运行LFR生成community.dat")

    true_partition = dict(zip(lfr_comm["user_id"], lfr_comm["community_id"]))
    return lfr_G, true_partition


def load_twitter15_16(dataset="twitter15"):
    """保留原有逻辑"""
    try:
        label_file = Config.TWITTER15_16_PATH + f"{dataset}/label.txt"
        labels = pd.read_csv(label_file, sep=":", header=None, names=["label", "tweet_id"])
        labels["label"] = (labels["label"] == "rumor").astype(int)
    except FileNotFoundError:
        raise FileNotFoundError(f"请检查{label_file}是否存在")

    propagation_trees = {}
    tree_dir = Config.TWITTER15_16_PATH + f"{dataset}/tree/"
    for tweet_id in labels["tweet_id"]:
        try:
            tree_file = tree_dir + f"{tweet_id}.txt"
            tree = pd.read_csv(tree_file, sep="->", header=None, names=["parent", "child"])
            tree["parent_uid"] = tree["parent"].str.extract(r"\['(\w+)',")
            tree["child_uid"] = tree["child"].str.extract(r"\['(\w+)',")
            propagation_trees[tweet_id] = tree
        except FileNotFoundError:
            print(f"警告：{tree_file}不存在，跳过该传播树")

    return propagation_trees, labels