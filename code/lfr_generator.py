import networkx as nx
import numpy as np
import pandas as pd
import os


# 生成LFR网络的核心函数
def generate_lfr_network(
        N=10000, k=20, maxk=100, mu=0.3, minc=50, maxc=500, seed=42
):
    """
    生成LFR基准网络（修复社区规模生成逻辑，避免low >= high错误）
    参数说明：
    - N: 总节点数
    - k: 平均度
    - maxk: 最大度
    - mu: 混合系数（0-1，越大社区间边越多）
    - minc/maxc: 社区最小/最大规模
    """
    np.random.seed(seed)
    # 1. 生成度序列（幂律分布，指数t1=2）
    degrees = nx.utils.powerlaw_sequence(N, 2)
    degrees = [min(int(d), maxk) for d in degrees]
    degrees = [max(d, k - 5) for d in degrees]  # 保证平均度接近k

    # 2. 生成社区结构（修复核心：动态调整最后一个社区的最小规模）
    comm_sizes = []
    remaining_nodes = N
    while remaining_nodes > 0:
        # 动态计算当前可生成的社区规模范围
        current_min = minc if remaining_nodes > minc else 1  # 剩余节点不足时，最小规模设为1
        current_max = min(maxc, remaining_nodes)
        # 生成当前社区规模
        size = np.random.randint(current_min, current_max + 1)
        comm_sizes.append(size)
        remaining_nodes -= size
    # 分配节点到社区
    comm_assignment = []
    comm_id = 1
    for size in comm_sizes:
        comm_assignment.extend([comm_id] * size)
        comm_id += 1
    np.random.shuffle(comm_assignment)  # 打乱节点分配

    # 3. 构建无向图
    G = nx.Graph()
    G.add_nodes_from(range(1, N + 1))  # 节点ID从1开始（匹配原版LFR）

    # 4. 添加边（社区内边占比=1-mu，社区外边占比=mu）
    print("开始生成边...")
    for u in range(1, N + 1):
        target_degree = degrees[u - 1]
        current_degree = G.degree(u)
        if current_degree >= target_degree:
            continue

        # 计算需要的内部/外部边数量
        inner_ratio = 1 - mu
        inner_edges_needed = int(target_degree * inner_ratio) - current_degree
        outer_edges_needed = target_degree - (current_degree + inner_edges_needed)
        inner_edges_needed = max(inner_edges_needed, 0)
        outer_edges_needed = max(outer_edges_needed, 0)

        # 添加社区内边
        u_comm = comm_assignment[u - 1]
        inner_nodes = [v for v in G.nodes() if comm_assignment[v - 1] == u_comm and v != u and not G.has_edge(u, v)]
        if inner_nodes and inner_edges_needed > 0:
            select_inner = np.random.choice(inner_nodes, min(inner_edges_needed, len(inner_nodes)), replace=False)
            G.add_edges_from([(u, v) for v in select_inner])

        # 添加社区外边
        outer_nodes = [v for v in G.nodes() if comm_assignment[v - 1] != u_comm and v != u and not G.has_edge(u, v)]
        if outer_nodes and outer_edges_needed > 0:
            select_outer = np.random.choice(outer_nodes, min(outer_edges_needed, len(outer_nodes)), replace=False)
            G.add_edges_from([(u, v) for v in select_outer])

    # 5. 保存为原版LFR格式文件
    save_path = r"D:\Pycharm\Socialproject\data\lfr\binary_networks"  # 注意目录名修正：Socialproject
    os.makedirs(save_path, exist_ok=True)

    # 保存network.dat（边列表，每行 u v 1，双向边）
    edges = []
    for u, v in G.edges():
        edges.append(f"{u} {v} 1")
        edges.append(f"{v} {u} 1")  # 双向边（匹配原版LFR输出）
    with open(os.path.join(save_path, "network.dat"), "w", encoding="utf-8") as f:
        f.write("\n".join(edges))

    # 保存community.dat（节点-社区映射，每行 user_id community_id）
    comm_lines = [f"{i + 1} {comm_assignment[i]}" for i in range(N)]
    with open(os.path.join(save_path, "community.dat"), "w", encoding="utf-8") as f:
        f.write("\n".join(comm_lines))

    # 保存statistics.dat（简易统计信息）
    stats = [
        f"Total nodes: {N}",
        f"Total edges: {G.number_of_edges()}",
        f"Average degree: {np.mean(degrees):.2f}",
        f"Number of communities: {len(set(comm_assignment))}",
        f"Mixing parameter mu: {mu}"
    ]
    with open(os.path.join(save_path, "statistics.dat"), "w", encoding="utf-8") as f:
        f.write("\n".join(stats))

    print(f"LFR网络生成完成！")
    print(f"- 节点数：{G.number_of_nodes()}")
    print(f"- 边数：{G.number_of_edges()}")
    print(f"- 社区数：{len(set(comm_assignment))}")
    print(f"- 文件保存路径：{save_path}")
    return G, comm_assignment


# 执行生成（参数和你需要的一致：N=10000, k=20, maxk=100, mu=0.3, minc=50, maxc=500）
if __name__ == "__main__":
    generate_lfr_network(
        N=10000,
        k=20,
        maxk=100,
        mu=0.3,
        minc=50,
        maxc=500,
        seed=42
    )