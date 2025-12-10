from config import Config
from data_loader import load_fakenewsnet, load_lfr_network
from community_detection import louvain_community_detection, calculate_community_stats
from risk_scoring import calculate_risk_features, train_risk_model, calculate_risk_score
from propagation_simulation import sir_propagation_simulation
from evaluation import init_results_dir, evaluate_community_detection, plot_risk_model_metrics, plot_propagation_curve, \
    plot_community_fake_ratio


def main():
    init_results_dir()
    print("=" * 50)
    print("开始全流程实验（基于PolitiFact数据集）")
    print("=" * 50)

    # 1. 加载FakeNewsNet（PolitiFact）
    print("\n[Step 1/6] 加载PolitiFact数据...")
    G, user_label, user_activity = load_fakenewsnet(source="PolitiFact")
    print(f"数据加载完成：节点数={G.number_of_nodes()}, 边数={G.number_of_edges()}")

    # 2. 社区发现
    print("\n[Step 2/6] 执行社区发现...")
    partition, Q, gamma, comm_df = louvain_community_detection(G)
    comm_stats = calculate_community_stats(comm_df, user_label)
    plot_community_fake_ratio(comm_stats)

    # 3. 风险特征计算
    print("\n[Step 3/6] 计算风险特征...")
    user_features = calculate_risk_features(G, comm_df, comm_stats, user_activity)

    # 4. 风险模型训练
    print("\n[Step 4/6] 训练风险评分模型...")
    model, scaler, weights, auc, f1, y_true, y_prob, y_pred = train_risk_model(user_features, user_label)
    user_features = calculate_risk_score(user_features, weights)
    plot_risk_model_metrics(y_true, y_prob, y_pred)

    # 5. 传播仿真
    print("\n[Step 5/6] 执行传播仿真与干预...")
    history_df = sir_propagation_simulation(G, user_features, comm_df, comm_stats)
    plot_propagation_curve(history_df)

    # 6. LFR验证
    print("\n[Step 6/6] LFR网络验证社区发现...")
    lfr_G, true_partition = load_lfr_network()
    nmi, lfr_Q = evaluate_community_detection(lfr_G, true_partition)

    # 实验完成
    print("=" * 50)
    print("全流程实验完成！结果已保存到 ../results/ 目录")
    print("=" * 50)
    print(f"核心结果：")
    print(f"- 社区模块度Q: {Q:.4f}")
    print(f"- 风险模型AUC: {auc:.2f}")
    print(f"- LFR社区NMI: {nmi:.4f}")
    print(f"- 传播峰值节点数: {history_df['I'].max()}")


if __name__ == "__main__":
    main()
