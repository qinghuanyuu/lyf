import networkx as nx
import pandas as pd
import numpy as np
from tqdm import tqdm
from config import Config


def sir_propagation_simulation(G, user_features, comm_df, comm_stats):
    total_users = G.number_of_nodes()
    state = {u: "S" for u in G.nodes()}
    high_risk_users = user_features.nlargest(
        int(Config.SEED_RATIO * total_users), "risk_score"
    )["user_id"].values
    for u in high_risk_users:
        state[u] = "I"

    history = []
    history.append({s: list(state.values()).count(s) for s in ["S", "I", "R"]})
    intervention_applied = False

    print(f"开始传播仿真（{Config.SIMULATION_HOURS}小时）...")
    for hour in tqdm(range(1, Config.SIMULATION_HOURS + 1)):
        new_state = state.copy()
        for u in G.nodes():
            if state[u] != "I":
                continue
            for v in G.neighbors(u):
                if state[v] != "S":
                    continue
                edge_weight = G[u][v]["weight"] if "weight" in G[u][v] else 1.0
                p_inf = Config.INFECTION_RATE * edge_weight
                if hour >= 24 and not intervention_applied:
                    comm_id = comm_df[comm_df["user_id"] == u]["community_id"].iloc[0]
                    fake_ratio = comm_stats[comm_stats["community_id"] == comm_id]["fake_ratio"].iloc[0]
                    if fake_ratio > Config.COMM_FAKE_THRESHOLD:
                        p_inf *= 0.2
                if np.random.random() < p_inf:
                    new_state[v] = "I"
        if hour % 24 == 0:
            for u in G.nodes():
                if state[u] == "I" and np.random.random() < Config.RECOVER_RATE:
                    new_state[u] = "R"
        if hour == 1 and not intervention_applied:
            top5_risk = user_features.nlargest(
                int(Config.INTERVENTION_RATIO * total_users), "risk_score"
            )["user_id"].values
            for u in top5_risk:
                new_state[u] = "R"
            intervention_applied = True
        state = new_state
        history.append({s: list(state.values()).count(s) for s in ["S", "I", "R"]})

    history_df = pd.DataFrame(history)
    history_df["hour"] = range(len(history_df))
    history_df.to_csv(Config.INTERVENTION_RESULTS + "propagation_history.csv", index=False)
    return history_df