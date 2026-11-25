"""
Leiden robustness check for the Louvain community detection (thesis Section 3.6.4).

The network for each election is built by running the study's own pipeline script
(community_detection.py for 2020, build_network_2024.py for 2024) up to the point
where Louvain is called, so both algorithms see exactly the same graph.

For each network it reports:
  - Louvain (python-louvain, random_state=42) and Leiden (leidenalg, modularity,
    resolution 1.0, seed 42) community counts and modularity Q
  - agreement between the two partitions (NMI and adjusted Rand index)
  - for the largest Louvain communities, the best-matching Leiden community (Jaccard)
  - the number of Louvain communities that are internally disconnected
  - community label counts (NPP-aligned / NDC-aligned / Mixed, mean polarity +/-0.3)

Usage (from the folder holding the scripts and data):
    python leiden_robustness.py
Writes leiden_results.json.
"""
import json
from collections import Counter, defaultdict

import networkx as nx
import community as community_louvain
import igraph as ig
import leidenalg
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

SEED = 42
CUT = "partition = community_louvain.best_partition"


def build(script, graph_var):
    """Run a pipeline script up to the Louvain call; return its namespace."""
    src = open(script, encoding="utf-8").read()
    ns = {"__name__": "__pipeline__"}
    exec(compile(src[: src.index(CUT)], script, "exec"), ns)
    return ns, ns[graph_var]


def leiden(G):
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    edges = [(idx[u], idx[v]) for u, v in G.edges()]
    weights = [G[u][v].get("weight", 1) for u, v in G.edges()]
    g = ig.Graph(n=len(nodes), edges=edges)
    part = leidenalg.find_partition(
        g, leidenalg.ModularityVertexPartition, weights=weights, n_iterations=-1, seed=SEED
    )
    return {nodes[i]: c for i, c in enumerate(part.membership)}


def labels(partition, polarity_of):
    members = defaultdict(list)
    for n, c in partition.items():
        members[c].append(n)
    out = Counter()
    for c, ms in members.items():
        pol = [p for p in (polarity_of(m) for m in ms) if p is not None]
        mean = sum(pol) / len(pol) if pol else 0.0
        out["NPP-aligned" if mean > 0.3 else "NDC-aligned" if mean < -0.3 else "Mixed"] += 1
    return dict(out)


def compare(G, polarity_of):
    lou = community_louvain.best_partition(G, random_state=SEED)
    lei = leiden(G)
    nodes = list(G.nodes())
    a = [lou[n] for n in nodes]
    b = [lei[n] for n in nodes]

    lou_m, lei_m = defaultdict(set), defaultdict(set)
    for n in nodes:
        lou_m[lou[n]].add(n)
        lei_m[lei[n]].add(n)

    top = []
    for c, ms in sorted(lou_m.items(), key=lambda kv: -len(kv[1]))[:5]:
        best = max(lei_m.values(), key=lambda s: len(s & ms))
        top.append({
            "louvain_size": len(ms),
            "best_leiden_size": len(best),
            "jaccard": round(len(ms & best) / len(ms | best), 4),
        })

    disconnected = sum(1 for ms in lou_m.values() if not nx.is_connected(G.subgraph(ms)))
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "louvain": {"communities": len(lou_m), "Q": round(community_louvain.modularity(lou, G), 4),
                    "labels": labels(lou, polarity_of),
                    "disconnected_communities": disconnected},
        "leiden": {"communities": len(lei_m), "Q": round(community_louvain.modularity(lei, G), 4),
                   "labels": labels(lei, polarity_of)},
        "agreement": {"NMI": round(normalized_mutual_info_score(a, b), 4),
                      "ARI": round(adjusted_rand_score(a, b), 4)},
        "largest_louvain_communities": top,
    }


if __name__ == "__main__":
    results = {}

    ns20, G20 = build("community_detection.py", "G_undirected")
    def pol20(n):  # same rule as community_detection.py
        d = G20.nodes[n]
        return d.get("polarity", 0.0) if d.get("candidate") != "unknown" else None
    results["2020"] = compare(G20, pol20)

    ns24, G24 = build("build_network_2024.py", "G_und")
    p24 = {f"u{i}": float(r["polarity"]) for i, r in ns24["df"].iterrows()}
    results["2024"] = compare(G24, lambda n: p24.get(n) if n.startswith("u") else None)

    with open("leiden_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
