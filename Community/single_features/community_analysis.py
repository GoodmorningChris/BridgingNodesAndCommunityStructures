from collections import defaultdict
from typing import Dict, List, Tuple
import pandas as pd
import igraph as ig

def louvain_communities(G_u: ig.Graph) -> Tuple[List[int], int]:
    communities = G_u.community_multilevel()
    membership = communities.membership
    return membership, len(set(membership))

def group_addresses_by_community(G_u: ig.Graph, membership: List[int]) -> Dict[int, List[str]]:
    comm: Dict[int, List[str]] = defaultdict(list)
    for idx, c in enumerate(membership):
        comm[c].append(G_u.vs[idx]['name'])
    return comm

def community_stats_df(G_u: ig.Graph, community_dict: Dict[int, List[str]]) -> pd.DataFrame:
    name_to_idx = {v['name']: v.index for v in G_u.vs}
    stats = []
    for cid, addrs in community_dict.items():
        idxs = [name_to_idx[n] for n in addrs if n in name_to_idx]
        if not idxs:
            continue
        subg = G_u.subgraph(idxs)
        density = subg.density()
        avg_deg = sum(subg.degree()) / len(subg.vs)
        clust = subg.transitivity_avglocal_undirected()
        stats.append({
            'community_id': cid,
            'num_nodes': len(addrs),
            'density': round(density, 4),
            'avg_degree': round(avg_deg, 2),
            'clustering_coeff': round(clust, 4),
        })
    return pd.DataFrame(stats)
