import csv
import warnings
import pandas as pd
import igraph as ig
import os
from tqdm import tqdm
from collections import defaultdict
warnings.filterwarnings('ignore')

from lightgbm import log_evaluation, early_stopping
callbacks = [log_evaluation(period=100), early_stopping(stopping_rounds=30)]

# ================== Configuration ==================
label_file = 'CryptopiaHacker/label.csv'
normal_file = 'CryptopiaHacker/benign.csv'
dataset_dir = "C_datasets"
trans_path = dataset_dir

# ================== Data Loading ==================
print("Loading addresses...")
labeled = pd.read_csv(label_file)['address'].tolist()
normal = pd.read_csv(normal_file)['address'].tolist()
all_addresses = labeled + normal
print("len:", len(labeled), len(normal))

print("\nLoading transaction data:")
transaction_dfs = {}
default_columns = ['timeStamp', 'value']

edges = []
tx_edges = []

all_seen_addrs = set(all_addresses)

for addr in tqdm(all_addresses):
    file_path = os.path.join(trans_path, f"{addr}.csv")
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df = df.astype({'timeStamp': 'int64', 'value': 'float64'})
        df['value'] = df['value'] / 1e18  # normalize to ETH
        if 'from' in df.columns and 'to' in df.columns:
            transaction_dfs[addr] = df
            # record all addresses appearing in this transaction
            all_seen_addrs.update(df['from'].dropna().unique())
            all_seen_addrs.update(df['to'].dropna().unique())
    else:
        transaction_dfs[addr] = pd.DataFrame(columns=default_columns)

print(f"Total unique addresses involved: {len(all_seen_addrs)}")
neighbor_only = all_seen_addrs - set(all_addresses)
print(f"Initial labeled addresses: {len(all_addresses)}")
print(f"Neighbor-only addresses: {len(neighbor_only)}")
print(f"Total addresses: {len(all_seen_addrs)}")

output_file = "c_address_stats.csv"

with open(output_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Type", "Count"])
    writer.writerow(["Initial address count", len(all_addresses)])
    writer.writerow(["Neighbor address count", len(neighbor_only)])
    writer.writerow(["Total address count", len(all_seen_addrs)])

print(f"Address statistics saved to {output_file}")

print("Building transaction graph...")
target_addrs = set(all_addresses)
neighbor_addrs = set()

for addr in tqdm(all_addresses):
    df = transaction_dfs[addr]
    if df.empty:
        continue
    for _, row in df.iterrows():
        src, dst, val = row['from'], row['to'], row['value']
        if src in target_addrs or dst in target_addrs:
            edges.append((src, dst))
            tx_edges.append((src, dst, val))
            neighbor_addrs.add(src)
            neighbor_addrs.add(dst)

final_nodes = list(neighbor_addrs)
addr2id = {addr: i for i, addr in enumerate(final_nodes)}
id2addr = {i: addr for addr, i in addr2id.items()}

G = ig.Graph(directed=True)
G.add_vertices(len(final_nodes))
G.vs['name'] = final_nodes
G.add_edges([(addr2id[u], addr2id[v]) for u, v in edges])

ml_nodes = pd.read_csv('ml_nodes.csv')['ml_address'].tolist()
ml_set = set(ml_nodes)

# ================== Bridging Node Detection ==================
bridge_candidates = set()
for src, tgt, _ in tx_edges:
    if src in ml_set and tgt not in ml_set:
        bridge_candidates.add(tgt)
    elif tgt in ml_set and src not in ml_set:
        bridge_candidates.add(src)

print(f"Detected {len(bridge_candidates)} potential bridging nodes.")

# ================== Build Subgraph with Laundering + Bridging Nodes ==================
ml_and_bridge_nodes = ml_set.union(bridge_candidates)
subgraph_vertices = [v.index for v in G.vs if v['name'] in ml_and_bridge_nodes]
bridge_subgraph = G.subgraph(subgraph_vertices)
bridge_subgraph_u = bridge_subgraph.as_undirected()

# ================== Community Detection (Louvain) ==================
communities = bridge_subgraph_u.community_multilevel()
membership = communities.membership
num_communities = len(set(membership))
print(f"Detected {num_communities} communities among {len(bridge_subgraph_u.vs)} nodes.")

# ================== Organize Addresses by Community ==================
community_dict = defaultdict(list)
for idx, c in enumerate(membership):
    addr = bridge_subgraph_u.vs[idx]['name']
    community_dict[c].append(addr)

name_to_idx = {v['name']: v.index for v in bridge_subgraph_u.vs}

# Analyze each community
for cid, comm_addrs in community_dict.items():
    print(f"Community {cid}: size={len(comm_addrs)}")

    comm_idxs = [name_to_idx[n] for n in comm_addrs if n in name_to_idx]
    if not comm_idxs:
        print(f"    Warning: no valid nodes found for Community {cid}")
        continue

    comm_subgraph = bridge_subgraph_u.subgraph(comm_idxs)

    density = comm_subgraph.density()
    avg_deg = sum(comm_subgraph.degree()) / len(comm_subgraph.vs)
    clust_coeff = comm_subgraph.transitivity_avglocal_undirected()

    print(f"    Density: {density:.4f}, Avg Degree: {avg_deg:.2f}, Clustering: {clust_coeff:.4f}")

# ================== Analyze Shared Outflow Addresses (>=3 senders to same target) ==================
def find_common_neighbors(comm_nodes, tx_edges):
    neighbors = defaultdict(int)
    for src, tgt, _ in tqdm(tx_edges):
        if src in comm_nodes:
            neighbors[tgt] += 1
    return {k: v for k, v in neighbors.items() if v >= 10}

shared_targets = find_common_neighbors(ml_set, tx_edges)
print(f"Shared outflow targets (>= laundering addresses): {list(shared_targets.keys())}")

# ================== Check If Bridging Nodes Connect Multiple Communities ==================
def is_bridge_node(node_idx, membership, graph):
    neighbors = graph.neighbors(node_idx)
    neighbor_comms = set(membership[n] for n in neighbors)
    return len(neighbor_comms) > 1

bridge_node_multi_comm = []
for v in bridge_subgraph_u.vs:
    if v['name'] in bridge_candidates:
        if is_bridge_node(v.index, membership, bridge_subgraph_u):
            bridge_node_multi_comm.append(v['name'])

print(f"Bridging nodes connected to multiple communities: {len(bridge_node_multi_comm)}")

# ================== Save Community Statistics ==================
community_stats = []
for cid, comm_addrs in community_dict.items():
    comm_idxs = [name_to_idx[n] for n in comm_addrs if n in name_to_idx]
    if not comm_idxs:
        continue
    comm_subgraph = bridge_subgraph_u.subgraph(comm_idxs)
    density = comm_subgraph.density()
    avg_deg = sum(comm_subgraph.degree()) / len(comm_subgraph.vs)
    clust_coeff = comm_subgraph.transitivity_avglocal_undirected()

    community_stats.append({
        'community_id': cid,
        'num_nodes': len(comm_addrs),
        'density': round(density, 4),
        'avg_degree': round(avg_deg, 2),
        'clustering_coeff': round(clust_coeff, 4)
    })

pd.DataFrame(community_stats).to_csv('a_community_stats.csv', index=False)
print("Community statistics saved to u_community_stats.csv")

# ================== Save Shared Outflow Targets ==================
shared_out_df = pd.DataFrame([
    {'shared_target': addr, 'num_senders': count}
    for addr, count in tqdm(shared_targets.items())
])
shared_out_df.to_csv('c2_shared_outflow_targets.csv', index=False)
print("Shared outflow targets saved to u_shared_outflow_targets.csv")

# ================== Save Bridging Node Info ==================
bridge_node_multi_comm_set = set(bridge_node_multi_comm)

bridge_df = pd.DataFrame([
    {'address': addr, 'multi_community': addr in bridge_node_multi_comm_set}
    for addr in tqdm(bridge_candidates, desc='Processing bridge candidates')
])

bridge_df.to_csv('a_bridging_nodes.csv', index=False)
print("Bridging node information saved to bridging_nodes.csv")
