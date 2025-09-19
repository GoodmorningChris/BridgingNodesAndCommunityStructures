import networkx as nx
import pandas as pd
from tqdm import tqdm
from typing import Dict, Iterable, List, Tuple, Set

def build_full_graph(transaction_dfs: Dict[str, pd.DataFrame]) -> nx.DiGraph:
    """
    Build a directed graph from all transactions in transaction_dfs.
    Edge attrs: weight (float ETH), timestamp (int)
    """
    print("Building transaction graph...")
    G = nx.DiGraph()
    edges = []

    for addr, df in tqdm(transaction_dfs.items()):
        if df.empty:
            continue
        for _, row in df.iterrows():
            src = row.get('from')
            dst = row.get('to')
            val = row.get('value')
            ts = row.get('timeStamp')
            # Validate minimal fields
            if pd.isna(src) or pd.isna(dst) or pd.isna(val) or pd.isna(ts):
                continue
            try:
                weight = float(val)
                timestamp = int(ts)
            except Exception:
                continue
            edges.append((src, dst, {'weight': weight, 'timestamp': timestamp}))

    G.add_edges_from(edges)
    return G

def build_graph_from_address_list(addresses: Iterable[str], transaction_dfs: Dict[str, pd.DataFrame]) -> nx.DiGraph:
    """
    Given a list of addresses and transaction_dfs, build a subgraph that only keeps
    transactions where both endpoints are in addresses.
    """
    address_set: Set[str] = set(addresses)
    print("Creating subgraph from provided address list...")
    G_sub = nx.DiGraph()

    for addr in tqdm(addresses):
        df = transaction_dfs.get(addr, pd.DataFrame(columns=['from', 'to', 'value', 'timeStamp']))
        if df.empty:
            continue
        for _, row in df.iterrows():
            src = row.get('from')
            dst = row.get('to')
            if src in address_set and dst in address_set:
                try:
                    weight = float(row['value'])
                    timestamp = int(row['timeStamp'])
                except Exception:
                    continue
                G_sub.add_edge(src, dst, weight=weight, timestamp=timestamp)

    return G_sub

def build_detected_graph_with_bridges(G: nx.DiGraph, ml_nodes: List[str]) -> nx.DiGraph:
    """
    Build a subgraph that includes predicted laundering nodes and their bridge neighbors
    (neighbors that connect to >= 2 laundering nodes).
    """
    ml_nodes = [node for node in ml_nodes if node in G]
    print("Start building detected graph with bridges:", len(ml_nodes))
    ml_set = set(ml_nodes)
    bridge_candidates = {}

    for ml in tqdm(ml_nodes):
        for neighbor in G.neighbors(ml):
            if neighbor in ml_set:
                continue
            if neighbor not in bridge_candidates:
                bridge_candidates[neighbor] = set()
            bridge_candidates[neighbor].add(ml)

    bridge_nodes = [n for n, links in bridge_candidates.items() if len(links) >= 2]
    all_nodes = set(ml_nodes) | set(bridge_nodes)
    G_detected = G.subgraph(all_nodes).copy()

    print(f"Original graph | nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")
    print(f"Detected subgraph | nodes: {G_detected.number_of_nodes()}, edges: {G_detected.number_of_edges()}")

    return G_detected
