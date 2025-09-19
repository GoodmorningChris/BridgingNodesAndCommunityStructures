import pandas as pd
from tqdm import tqdm

from config import (
    LABEL_FILE, NORMAL_FILE, ADDRESS_STATS_OUT, COMMUNITY_STATS_OUT, SHARED_OUTFLOW_OUT, BRIDGING_NODES_OUT,
    SHARED_SENDERS_THRESHOLD,
)
from data_loading import load_addresses, load_transactions, collect_seen_addresses
from graph_build import build_edges_for_targets, build_igraph_from_edges
from Community.single_features.community_analysis import louvain_communities, group_addresses_by_community, community_stats_df
from Community.single_features.shared_outflow import find_shared_outflow_targets
from Community.single_features.bridge_analysis import detect_bridging_candidates, bridging_nodes_multi_community
from Community.utils.io_utils import write_address_stats, save_df

def main():
    # 1) Load addresses and transactions
    labeled, normal, all_addresses = load_addresses(LABEL_FILE, NORMAL_FILE)
    tx_dfs = load_transactions(all_addresses)

    # 2) Address statistics (initial / neighbor / total)
    all_seen = collect_seen_addresses(all_addresses, tx_dfs)
    neighbor_only = all_seen - set(all_addresses)
    print(f"Total unique addresses involved: {len(all_seen)}")
    print(f"Initial labeled addresses: {len(all_addresses)}")
    print(f"Neighbor-only addresses: {len(neighbor_only)}")
    print(f"Total addresses: {len(all_seen)}")
    write_address_stats(len(all_addresses), len(neighbor_only), len(all_seen), ADDRESS_STATS_OUT)

    # 3) Build edge list and igraph
    edges, tx_edges, neighbor_addrs = build_edges_for_targets(all_addresses, tx_dfs)
    nodes = list(neighbor_addrs)
    G = build_igraph_from_edges(edges, nodes)

    # 4) Load laundering nodes
    ml_nodes = pd.read_csv('ml_nodes.csv')['ml_address'].tolist()
    ml_set = set(ml_nodes)

    # 5) Bridge candidates
    bridge_candidates = detect_bridging_candidates(tx_edges, ml_set)
    print(f"Detected {len(bridge_candidates)} potential bridging nodes.")

    # 6) Build subgraph with laundering + bridging nodes
    keep_names = list(ml_set.union(bridge_candidates))
    sub_idx = [v.index for v in G.vs if v['name'] in keep_names]
    sub_g = G.subgraph(sub_idx)
    sub_g_u = sub_g.as_undirected()

    # 7) Community detection
    membership, num_comm = louvain_communities(sub_g_u)
    print(f"Detected {num_comm} communities among {len(sub_g_u.vs)} nodes.")

    # 8) Organize addresses by community & print per-community stats
    comm_dict = group_addresses_by_community(sub_g_u, membership)
    for cid, addrs in comm_dict.items():
        print(f"Community {cid}: size={len(addrs)}")
        # quick inline stats
        name_to_idx = {v['name']: v.index for v in sub_g_u.vs}
        idxs = [name_to_idx[n] for n in addrs if n in name_to_idx]
        if not idxs:
            print(f"    Warning: no valid nodes found for Community {cid}")
            continue
        sg = sub_g_u.subgraph(idxs)
        density = sg.density()
        avg_deg = sum(sg.degree()) / len(sg.vs)
        clust = sg.transitivity_avglocal_undirected()
        print(f"    Density: {density:.4f}, Avg Degree: {avg_deg:.2f}, Clustering: {clust:.4f}")

    # 9) Save community stats
    comm_stats = community_stats_df(sub_g_u, comm_dict)
    save_df(comm_stats, COMMUNITY_STATS_OUT, f"Community statistics saved to {COMMUNITY_STATS_OUT}")

    # 10) Analyze shared outflow targets (>= SHARED_SENDERS_THRESHOLD senders)
    shared_targets = find_shared_outflow_targets(ml_set, tx_edges, min_senders=SHARED_SENDERS_THRESHOLD)
    shared_out_df = pd.DataFrame(
        [{'shared_target': addr, 'num_senders': cnt} for addr, cnt in shared_targets.items()]
    )
    save_df(shared_out_df, SHARED_OUTFLOW_OUT, f"Shared outflow targets saved to {SHARED_OUTFLOW_OUT}")

    # 11) Bridging nodes that connect multiple communities
    multi_comm_bridges = bridging_nodes_multi_community(sub_g_u, membership, bridge_candidates)
    print(f"Bridging nodes connected to multiple communities: {len(multi_comm_bridges)}")

    bridge_df = pd.DataFrame([
        {'address': addr, 'multi_community': (addr in set(multi_comm_bridges))}
        for addr in tqdm(bridge_candidates, desc='Processing bridge candidates')
    ])
    save_df(bridge_df, BRIDGING_NODES_OUT, f"Bridging node information saved to {BRIDGING_NODES_OUT}")

if __name__ == "__main__":
    main()
