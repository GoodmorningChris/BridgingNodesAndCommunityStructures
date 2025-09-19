import numpy as np
import scipy
import networkx as nx
import pandas as pd
from typing import Dict, List
from sklearn.metrics import normalized_mutual_info_score, average_precision_score

def evaluate_with_custom_metrics(y_true, y_score, address_list, transaction_dfs: Dict[str, pd.DataFrame], threshold=0.5):
    """
    Custom metrics:
      - AUC-PR (Average Precision)
      - MCR: number of correctly detected laundering addresses
      - M: ratio of detected laundering amount over total laundering amount
    """
    auc_pr = average_precision_score(y_true, y_score)

    y_pred = [1 if s >= threshold else 0 for s in y_score]
    detected_addresses = set(addr for pred, label, addr in zip(y_pred, y_true, address_list) if pred == 1 and label == 1)
    mcr = len(detected_addresses)

    laundering_addrs = set(addr for label, addr in zip(y_true, address_list) if label == 1)

    total_laundering_amount = 0.0
    detected_amount = 0.0
    for addr, df in transaction_dfs.items():
        if df.empty:
            continue
        if addr in laundering_addrs:
            total_laundering_amount += float(df['value'].sum())
        if addr in detected_addresses:
            detected_amount += float(df['value'].sum())

    m = detected_amount / total_laundering_amount if total_laundering_amount > 0 else 0.0

    print(f"AUC-PR (Average Precision): {auc_pr:.4f}")
    print(f"MCR (Detected laundering addresses): {mcr}")
    print(f"M  (Detected laundering amount ratio): {m:.4%}")

    return {'auc_pr': auc_pr, 'mcr': mcr, 'm': m}

# -------- Graph similarity utilities --------
def subgraph_retention_rate(G1: nx.Graph, G2: nx.Graph):
    node_rate = len(set(G2.nodes()) & set(G1.nodes())) / max(1, len(G1.nodes()))
    edge_rate = len(set(G2.edges()) & set(G1.edges())) / max(1, len(G1.edges()))
    return node_rate, edge_rate

def largest_cc_ratio(G: nx.Graph) -> float:
    if isinstance(G, nx.DiGraph):
        components = nx.weakly_connected_components(G)
    else:
        components = nx.connected_components(G)
    largest = max(len(c) for c in components) if G.number_of_nodes() > 0 else 0
    return largest / max(1, G.number_of_nodes())

def avg_shortest_path_diff(G1: nx.Graph, G2: nx.Graph) -> float:
    def avg_path_length(G):
        try:
            return nx.average_shortest_path_length(G)
        except Exception:
            return float('inf')
    return abs(avg_path_length(G1) - avg_path_length(G2))

def clustering_diff(G1: nx.Graph, G2: nx.Graph) -> float:
    c1 = nx.average_clustering(G1.to_undirected()) if G1.number_of_nodes() > 0 else 0.0
    c2 = nx.average_clustering(G2.to_undirected()) if G2.number_of_nodes() > 0 else 0.0
    return abs(c1 - c2)

def compare_graphs(G1: nx.Graph, G2: nx.Graph):
    print("=== Graph Similarity Metrics ===")
    node_ret, edge_ret = subgraph_retention_rate(G1, G2)
    print(f"Subgraph Node Retention: {node_ret:.4f}, Edge Retention: {edge_ret:.4f}")

    cc_ratio = largest_cc_ratio(G2)
    print(f"Largest Connected Component Ratio (G2): {cc_ratio:.4f}")

    path_diff = avg_shortest_path_diff(G1, G2)
    print(f"Avg. Shortest Path Length Diff: {path_diff:.4f}")

    clust_diff = clustering_diff(G1, G2)
    print(f"Clustering Coefficient Diff: {clust_diff:.4f}")

    # Degree distribution KL divergence
    def degree_distribution_kl(Ga, Gb):
        deg_a = np.array([d for _, d in Ga.degree()]) if Ga.number_of_nodes() else np.array([0])
        deg_b = np.array([d for _, d in Gb.degree()]) if Gb.number_of_nodes() else np.array([0])
        bins = range(0, max(int(deg_a.max()), int(deg_b.max())) + 2)
        hist_a = np.histogram(deg_a, bins=bins, density=True)[0] + 1e-8
        hist_b = np.histogram(deg_b, bins=bins, density=True)[0] + 1e-8
        return scipy.stats.entropy(hist_a, hist_b)

    try:
        kl = degree_distribution_kl(G1, G2)
        print(f"Degree Distribution KL-Divergence: {kl:.4f}")
    except Exception as e:
        print(f"KL divergence failed: {e}")

    # Community structure NMI (Louvain)
    try:
        import community as community_louvain
        def get_partition(G):
            return community_louvain.best_partition(G.to_undirected()) if G.number_of_nodes() > 0 else {}
        part1 = get_partition(G1)
        part2 = get_partition(G2)
        common = list(set(part1.keys()) & set(part2.keys()))
        labels1 = [part1[n] for n in common]
        labels2 = [part2[n] for n in common]
        if not common:
            print("No common nodes to compute NMI.")
        else:
            nmi = normalized_mutual_info_score(labels1, labels2)
            print(f"Community Structure NMI: {nmi:.4f}")
    except Exception as e:
        print(f"NMI computation failed: {e}")
