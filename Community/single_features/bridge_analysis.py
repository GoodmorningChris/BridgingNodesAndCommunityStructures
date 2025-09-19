from typing import List, Set
import igraph as ig

def detect_bridging_candidates(tx_edges, laundering_set: Set[str]) -> Set[str]:
    """
    A node is a bridging candidate if it is adjacent to an ML node but itself is not in the ML set.
    """
    candidates: Set[str] = set()
    for src, tgt, _ in tx_edges:
        if src in laundering_set and tgt not in laundering_set:
            candidates.add(tgt)
        elif tgt in laundering_set and src not in laundering_set:
            candidates.add(src)
    return candidates

def bridging_nodes_multi_community(G_u: ig.Graph, membership: list, candidates: Set[str]) -> List[str]:
    """
    A bridging node connects to >1 distinct communities in the undirected subgraph.
    """
    name_to_idx = {v['name']: v.index for v in G_u.vs}
    multi_comm = []
    for addr in candidates:
        if addr not in name_to_idx:
            continue
        v_idx = name_to_idx[addr]
        neigh = G_u.neighbors(v_idx)  # indices
        neigh_comms = set(membership[n] for n in neigh)
        if len(neigh_comms) > 1:
            multi_comm.append(addr)
    return multi_comm
