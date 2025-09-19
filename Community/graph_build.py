import igraph as ig
import pandas as pd
from typing import Dict, List, Tuple, Set
from tqdm import tqdm

def build_edges_for_targets(all_addresses: List[str],
                            tx_dfs: Dict[str, pd.DataFrame]) -> Tuple[List[Tuple[str,str]], List[Tuple[str,str,float]], Set[str]]:
    edges: List[Tuple[str,str]] = []
    tx_edges: List[Tuple[str,str,float]] = []
    target_addrs = set(all_addresses)
    neighbor_addrs: Set[str] = set()

    for addr in tqdm(all_addresses):
        df = tx_dfs[addr]
        if df.empty:
            continue
        for _, row in df.iterrows():
            src, dst, val = row['from'], row['to'], row['value']
            if pd.isna(src) or pd.isna(dst):
                continue
            if src in target_addrs or dst in target_addrs:
                edges.append((src, dst))
                tx_edges.append((src, dst, float(val)))
                neighbor_addrs.add(src)
                neighbor_addrs.add(dst)
    return edges, tx_edges, neighbor_addrs

def build_igraph_from_edges(edges: List[Tuple[str,str]], nodes: List[str]) -> ig.Graph:
    addr2id = {a: i for i, a in enumerate(nodes)}
    G = ig.Graph(directed=True)
    G.add_vertices(len(nodes))
    G.vs['name'] = nodes
    G.add_edges([(addr2id[u], addr2id[v]) for u, v in edges if u in addr2id and v in addr2id])
    return G
