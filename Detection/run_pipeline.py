import networkx as nx

from config import LABEL_FILE, NORMAL_FILE, TRANS_PATH, CALLBACKS, HIGH_RISK_CONTRACTS, IMPORTANT_FEATURE_INDICES
from data_loading import load_addresses, load_transactions_for_addresses
from graph_build import build_full_graph, build_graph_from_address_list, build_detected_graph_with_bridges
from features import (
    G, transaction_dfs, HIGH_RISK_CONTRACTS as HR_GLOBAL,
    compute_pagerank, PAGERANK_SCORES
)
from features import feature_functions  # optional: for names
from model_train import prepare_dataset, train_model, predict_ml_nodes
from evaluation import compare_graphs

def main():
    # 1) Load addresses and transactions
    labeled, normal, all_addresses = load_addresses(LABEL_FILE, NORMAL_FILE)
    tx_dfs = load_transactions_for_addresses(all_addresses, TRANS_PATH)

    # Wire globals for feature functions
    globals()['transaction_dfs'] = tx_dfs
    from features import transaction_dfs as feat_tx_dfs
    feat_tx_dfs.clear()
    feat_tx_dfs.update(tx_dfs)

    # 2) Build full graph
    full_G = build_full_graph(tx_dfs)
    from features import G as feat_G
    feat_G = full_G
    # Re-assign back to module global
    import features as F
    F.G = full_G

    # 3) Set high-risk contracts global
    F.HIGH_RISK_CONTRACTS = list(HIGH_RISK_CONTRACTS)

    # 4) Precompute PageRank and publish to feature module
    pr = compute_pagerank(alpha=0.9, max_iter=200)
    F.PAGERANK_SCORES = pr

    # 5) Prepare dataset, train model
    X, y, addr_list, scaler = prepare_dataset(labeled, normal, IMPORTANT_FEATURE_INDICES)
    pos_weight_scale = len(normal) / max(1, len(labeled))
    # Expose tx_dfs to model_train for metric M calculation
    import model_train as MT
    MT.transaction_dfs = tx_dfs

    model, y_scores, (X_test, y_test, addr_test) = train_model(
        X, y, addr_list, CALLBACKS, pos_weight_scale
    )

    # 6) Predict laundering nodes for ALL addresses (or you can choose a subset)
    ml_nodes, _ = predict_ml_nodes(
        model, all_addresses, scaler, IMPORTANT_FEATURE_INDICES, threshold=0.5
    )

    # 7) Build graphs for comparison
    G_label = build_graph_from_address_list(labeled, tx_dfs)
    G_detected = build_detected_graph_with_bridges(full_G, ml_nodes)

    # 8) Compare structures
    compare_graphs(G_label, G_detected)

if __name__ == "__main__":
    main()
