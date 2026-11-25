import pandas as pd
import json
import networkx as nx
from collections import defaultdict
import csv

print("="*60)
print("GHANA 2020 ELECTION - COMMUNITY DETECTION PIPELINE")
print("="*60)

# ── 1. LOAD DATA ───────────────────────────────────────────
print("\n[1/6] Loading processed data...")
try:
    df = pd.read_csv("ghana_2020_processed.csv", encoding='utf-8')
except:
    df = pd.read_csv("ghana_2020_processed.csv", encoding='latin-1')

df['mentions'] = df['mentions'].apply(
    lambda x: eval(x) if isinstance(x, str) and x.startswith('[') else []
)
df['hashtags'] = df['hashtags'].apply(
    lambda x: eval(x) if isinstance(x, str) and x.startswith('[') else []
)
print(f"  Loaded {len(df)} tweets")

# ── 2. ASSIGN PARTISAN POLARITY ────────────────────────────
print("\n[2/6] Assigning partisan polarity scores...")

# NPP = +1, NDC = -1, mixed = 0
polarity_map = {
    'Nana': 1.0,   # NPP aligned
    'John': -1.0,  # NDC aligned
    'NaJo': 0.0,   # mixed / cross-partisan
    'JoNa': 0.0,
    'Jona': 0.0,
}
df['polarity'] = df['Candidate'].map(polarity_map).fillna(0.0)

print(f"  NPP-aligned tweets  (+1.0): {(df['polarity'] == 1.0).sum()}")
print(f"  NDC-aligned tweets  (-1.0): {(df['polarity'] == -1.0).sum()}")
print(f"  Cross-partisan       (0.0): {(df['polarity'] == 0.0).sum()}")

# ── 3. BUILD MENTION NETWORK ───────────────────────────────
print("\n[3/6] Building mention network graph...")

G = nx.DiGraph()

# Each tweet = a node (proxy user)
# Edge: tweet_user → mentioned_user
# Node attributes: candidate label, polarity, stance

edge_count = 0
node_polarity = {}  # track polarity per proxy user

for idx, row in df.iterrows():
    source = f"u{idx}"
    # Add source node with attributes
    G.add_node(source,
               candidate=str(row['Candidate']),
               polarity=float(row['polarity']),
               stance=float(row['Stance']) if pd.notna(row['Stance']) else 0.0)
    node_polarity[source] = float(row['polarity'])

    for mentioned in row['mentions']:
        target = f"@{mentioned}"
        if not G.has_node(target):
            G.add_node(target, candidate='unknown', polarity=0.0, stance=0.0)
        G.add_edge(source, target, weight=1)
        edge_count += 1

print(f"  Nodes: {G.number_of_nodes():,}")
print(f"  Edges: {G.number_of_edges():,}")
print(f"  Graph density: {nx.density(G):.6f}")

# ── 4. CONVERT TO UNDIRECTED FOR COMMUNITY DETECTION ──────
print("\n[4/6] Running community detection (Louvain)...")
G_undirected = G.to_undirected()

# Remove isolated nodes (no connections)
isolates = list(nx.isolates(G_undirected))
G_undirected.remove_nodes_from(isolates)
print(f"  Removed {len(isolates):,} isolated nodes")
print(f"  Working graph — Nodes: {G_undirected.number_of_nodes():,} | Edges: {G_undirected.number_of_edges():,}")

# Install community package if needed
try:
    import community as community_louvain
except ImportError:
    print("  Installing python-louvain...")
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-louvain"])
    import community as community_louvain

# Run Louvain
print("  Running Louvain algorithm...")
partition = community_louvain.best_partition(G_undirected, random_state=42)
modularity = community_louvain.modularity(partition, G_undirected)

num_communities = len(set(partition.values()))
print(f"  Communities detected: {num_communities}")
print(f"  Modularity (Q):       {modularity:.4f}")

# ── 5. ANALYZE COMMUNITIES ─────────────────────────────────
print("\n[5/6] Analyzing community properties...")

# Group nodes by community
community_members = defaultdict(list)
for node, comm_id in partition.items():
    community_members[comm_id].append(node)

# For each community, compute:
# - size
# - mean polarity (echo chamber indicator)
# - NPP vs NDC composition
# - dominant hashtags

results = []
for comm_id, members in community_members.items():
    polarities = []
    stances    = []
    candidates = []
    hashtags_in_comm = defaultdict(int)

    for node in members:
        data = G_undirected.nodes[node]
        if data.get('candidate') != 'unknown':
            polarities.append(data.get('polarity', 0.0))
            stances.append(data.get('stance', 0.0))
            candidates.append(data.get('candidate', 'unknown'))

    # Get hashtags for tweets in this community
    for node in members:
        if node.startswith('u'):
            try:
                idx = int(node[1:])
                for tag in df.iloc[idx]['hashtags']:
                    hashtags_in_comm[tag] += 1
            except:
                pass

    top_tags = sorted(hashtags_in_comm.items(), key=lambda x: x[1], reverse=True)[:5]
    npp_count = candidates.count('Nana')
    ndc_count = candidates.count('John')
    cross_count = candidates.count('NaJo') + candidates.count('JoNa') + candidates.count('Jona')
    total_labeled = npp_count + ndc_count + cross_count

    mean_polarity = sum(polarities) / len(polarities) if polarities else 0.0

    # Label community
    if mean_polarity > 0.3:
        label = "NPP-ALIGNED"
    elif mean_polarity < -0.3:
        label = "NDC-ALIGNED"
    else:
        label = "MIXED"

    results.append({
        'community_id':   comm_id,
        'size':           len(members),
        'mean_polarity':  round(mean_polarity, 4),
        'label':          label,
        'npp_count':      npp_count,
        'ndc_count':      ndc_count,
        'cross_count':    cross_count,
        'npp_pct':        round(npp_count / total_labeled * 100, 1) if total_labeled > 0 else 0,
        'ndc_pct':        round(ndc_count / total_labeled * 100, 1) if total_labeled > 0 else 0,
        'top_hashtags':   [f"#{t[0]}({t[1]})" for t in top_tags],
    })

# Sort by size
results.sort(key=lambda x: x['size'], reverse=True)

print(f"\n  Top 10 communities by size:")
print(f"  {'ID':>4} {'Size':>7} {'Polarity':>9} {'Label':<14} {'NPP%':>5} {'NDC%':>5}  Top Hashtags")
print(f"  {'-'*85}")
for r in results[:10]:
    tags = ' '.join(r['top_hashtags'][:3])
    print(f"  {r['community_id']:>4} {r['size']:>7,} {r['mean_polarity']:>9.4f} {r['label']:<14} {r['npp_pct']:>5}% {r['ndc_pct']:>5}%  {tags}")

# ── 6. SAVE RESULTS ────────────────────────────────────────
print("\n[6/6] Saving results...")

# Save community assignments
with open("community_assignments.json", "w") as f:
    json.dump(partition, f)
print("  community_assignments.json saved")

# Save community summary
with open("community_summary.json", "w") as f:
    json.dump(results, f, indent=2)
print("  community_summary.json saved")

# Save results as CSV
keys = results[0].keys()
with open("community_summary.csv", "w", newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(results)
print("  community_summary.csv saved")

# ── FINAL SUMMARY ──────────────────────────────────────────
npp_comms  = sum(1 for r in results if r['label'] == 'NPP-ALIGNED')
ndc_comms  = sum(1 for r in results if r['label'] == 'NDC-ALIGNED')
mixed_comms = sum(1 for r in results if r['label'] == 'MIXED')

print(f"""
{'='*60}
RESULTS SUMMARY
{'='*60}
Total communities detected : {num_communities}
Modularity Q               : {modularity:.4f}
  NPP-aligned communities  : {npp_comms}
  NDC-aligned communities  : {ndc_comms}
  Mixed communities        : {mixed_comms}

Interpretation:
  Q > 0.3  = meaningful community structure (echo chambers present)
  Q > 0.5  = strong community structure
  Q > 0.7  = very strong community structure
{'='*60}
""")