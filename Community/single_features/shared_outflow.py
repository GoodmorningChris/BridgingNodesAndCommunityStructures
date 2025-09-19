from collections import defaultdict
from typing import Dict, Iterable, List, Tuple
from tqdm import tqdm

def find_shared_outflow_targets(comm_nodes: Iterable[str],
                                tx_edges: List[Tuple[str,str,float]],
                                min_senders: int = 3) -> Dict[str, int]:
    """
    Count targets that receive transfers from >= min_senders distinct source addresses in comm_nodes.
    """
    senders_per_target: Dict[str, set] = defaultdict(set)
    comm_set = set(comm_nodes)
    for src, tgt, _ in tqdm(tx_edges):
        if src in comm_set:
            senders_per_target[tgt].add(src)
    return {t: len(s) for t, s in senders_per_target.items() if len(s) >= min_senders}
