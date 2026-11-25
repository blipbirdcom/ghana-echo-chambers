import pandas as pd
import json
import re
import math
import networkx as nx
from collections import defaultdict
import csv

print("=" * 60)
print("GHANA 2024 ELECTION - COMMUNITY DETECTION PIPELINE")
print("=" * 60)

# ── 1. LOAD DATA ───────────────────────────────────────────
print("\n[1/7] Loading 2024 dataset...")
with open("ghana_2024_tweets_20260811_2110_merged.json", encoding="utf-8") as f:
    raw = json.load(f)

df = pd.DataFrame(raw)
print(f"  Tweets loaded: {len(df):,}")

# ── FIX: Extract hashtags and retweets from text ───────────
print("\n  Extracting hashtags and retweet signals from text...")

def extract_hashtags_from_text(text):
    if not isinstance(text, str):
        return []
    return [h.lower() for h in re.findall(r'#(\w+)', text)]

def extract_mentions_from_text(text):
    if not isinstance(text, str):
        return []
    return [m.lower() for m in re.findall(r'@(\w+)', text)]

def detect_retweet(text):
    if not isinstance(text, str):
        return False, None
    match = re.match(r'^RT @(\w+)', text.strip())
    return (True, match.group(1).lower()) if match else (False, None)

df['hashtags_extracted'] = df['text'].apply(extract_hashtags_from_text)
df['mentions'] = df['text'].apply(extract_mentions_from_text)

rt_results = df['text'].apply(detect_retweet)
df['is_retweet_detected'] = rt_results.apply(lambda x: x[0])
df['rt_target'] = rt_results.apply(lambda x: x[1])

# Use detected retweet if API field missed it
df['is_retweet_final'] = df['is_retweet'] | df['is_retweet_detected']
df['retweeted_user_final'] = df['retweeted_user'].where(
    df['retweeted_user'].notna(), df['rt_target']
)

total_rts = df['is_retweet_final'].sum()
total_hashtags = df['hashtags_extracted'].apply(len).sum()
print(f"  Hashtags extracted from text: {total_hashtags:,}")
print(f"  Retweets detected: {total_rts:,} ({total_rts/len(df)*100:.1f}%)")

# Sample check
print(f"\n  Sample hashtags from first 5 rows:")
for i, row in df.head(5).iterrows():
    print(f"    Row {i}: {row['hashtags_extracted']}")

# ── 2. ASSIGN PARTISAN POLARITY ────────────────────────────
print("\n[2/7] Assigning partisan polarity scores...")

NPP_HASHTAGS = {
    "npp2024", "bawumia2024", "breakthe8", "4morefornana",
    "npp", "bawumia", "nppforward", "4moretodomore",
    "incompetentmahama", "failedmahama", "4moreformorejobs",
    "nppwin", "bawumia2024win", "4moretodomoreforyou",
    "votenpp", "votenpp2024", "maintainnanaaddo"
}
NDC_HASHTAGS = {
    "ndc2024", "mahama2024", "johndramanimahama",
    "ndc", "mahama", "johnmahama", "rescuemission",
    "mahama2024win", "vote4mahama", "johnmahama2024",
    "mahamainaugration", "mahamainauguration",
    "ndcwin", "vote4ndc", "itrustjm", "ivotedjohnmahama"
}

def assign_polarity(hashtags):
    npp = sum(1 for h in hashtags if h in NPP_HASHTAGS)
    ndc = sum(1 for h in hashtags if h in NDC_HASHTAGS)
    if npp > 0 and ndc == 0:
        return 1.0
    elif ndc > 0 and npp == 0:
        return -1.0
    elif npp > 0 and ndc > 0:
        return 0.0
    else:
        return 0.0

df['polarity'] = df['hashtags_extracted'].apply(assign_polarity)

npp_count = (df['polarity'] == 1.0).sum()
ndc_count = (df['polarity'] == -1.0).sum()
mixed_count = (df['polarity'] == 0.0).sum()

print(f"  NPP-aligned (+1.0): {npp_count:,}")
print(f"  NDC-aligned (-1.0): {ndc_count:,}")
print(f"  Unassigned   (0.0): {mixed_count:,}")

# ── 3. BUILD NETWORK ───────────────────────────────────────
print("\n[3/7] Building interaction network...")

G = nx.DiGraph()

for idx, row in df.iterrows():
    source = f"u{idx}"
    G.add_node(source,
               polarity=float(row['polarity']),
               username=str(row.get('username', '')))

    # Retweet edges (weight 2)
    rt_user = row['retweeted_user_final']
    if row['is_retweet_final'] and rt_user:
        target = f"@{str(rt_user).lower()}"
        if not G.has_node(target):
            G.add_node(target, polarity=0.0, username=str(rt_user))
        if G.has_edge(source, target):
            G[source][target]['weight'] += 2
        else:
            G.add_edge(source, target, weight=2)

    # Mention edges (weight 1)
    for mentioned in row['mentions']:
        target = f"@{mentioned}"
        if not G.has_node(target):
            G.add_node(target, polarity=0.0, username=mentioned)
        if G.has_edge(source, target):
            G[source][target]['weight'] += 1
        else:
            G.add_edge(source, target, weight=1)

print(f"  Nodes: {G.number_of_nodes():,}")
print(f"  Edges: {G.number_of_edges():,}")

# ── 4. COMMUNITY DETECTION ─────────────────────────────────
print("\n[4/7] Running Louvain community detection...")

G_und = G.to_undirected()
isolates = list(nx.isolates(G_und))
G_und.remove_nodes_from(isolates)
print(f"  Removed {len(isolates):,} isolated nodes")
print(f"  Working graph: {G_und.number_of_nodes():,} nodes, {G_und.number_of_edges():,} edges")

import community as community_louvain
partition = community_louvain.best_partition(G_und, random_state=42)
modularity = community_louvain.modularity(partition, G_und)
num_communities = len(set(partition.values()))

print(f"  Communities detected: {num_communities}")
print(f"  Modularity (Q):       {modularity:.4f}")

# ── 5. CHARACTERIZE COMMUNITIES ───────────────────────────
print("\n[5/7] Computing structural metrics...")

community_members = defaultdict(list)
for node, comm_id in partition.items():
    community_members[comm_id].append(node)

# IE ratio
internal_edges = defaultdict(int)
external_edges = defaultdict(int)

for idx, row in df.iterrows():
    source = f"u{idx}"
    source_comm = partition.get(source)
    if source_comm is None:
        continue

    all_targets = list(row['mentions'])
    if row['is_retweet_final'] and row['retweeted_user_final']:
        all_targets.append(str(row['retweeted_user_final']).lower())

    for t in all_targets:
        target = f"@{t}"
        target_comm = partition.get(target)
        if target_comm == source_comm:
            internal_edges[source_comm] += 1
        else:
            external_edges[source_comm] += 1

def shannon_entropy(dist):
    total = sum(dist.values())
    if total == 0:
        return 0.0
    return round(-sum((c/total)*math.log2(c/total) for c in dist.values() if c > 0), 4)

node_polarity = {f"u{idx}": float(row['polarity']) for idx, row in df.iterrows()}

results = []
for comm_id, members in community_members.items():
    polarities = [node_polarity.get(m, 0.0) for m in members if m.startswith('u')]
    hashtag_dist = defaultdict(int)

    for m in members:
        if m.startswith('u'):
            try:
                idx = int(m[1:])
                for tag in df.iloc[idx]['hashtags_extracted']:
                    hashtag_dist[tag] += 1
            except:
                pass

    mean_pol = sum(polarities) / len(polarities) if polarities else 0.0
    ie_int = internal_edges.get(comm_id, 0)
    ie_ext = external_edges.get(comm_id, 0)
    ie_ratio = round(ie_int / ie_ext, 4) if ie_ext > 0 else (float('inf') if ie_int > 0 else 0.0)
    entropy = shannon_entropy(hashtag_dist)
    top_tags = sorted(hashtag_dist.items(), key=lambda x: x[1], reverse=True)[:5]

    npp = sum(1 for p in polarities if p == 1.0)
    ndc = sum(1 for p in polarities if p == -1.0)
    total_labeled = npp + ndc

    label = "NPP-ALIGNED" if mean_pol > 0.3 else ("NDC-ALIGNED" if mean_pol < -0.3 else "MIXED")

    results.append({
        "community_id":  comm_id,
        "size":          len(members),
        "mean_polarity": round(mean_pol, 4),
        "label":         label,
        "npp_count":     npp,
        "ndc_count":     ndc,
        "npp_pct":       round(npp/total_labeled*100, 1) if total_labeled > 0 else 0,
        "ndc_pct":       round(ndc/total_labeled*100, 1) if total_labeled > 0 else 0,
        "ie_ratio":      ie_ratio,
        "entropy":       entropy,
        "top_hashtags":  [f"#{t[0]}({t[1]})" for t in top_tags],
    })

results.sort(key=lambda x: x['size'], reverse=True)

# ── 6. PRINT RESULTS ──────────────────────────────────────
print(f"\n{'='*95}")
print(f"TOP 15 COMMUNITIES — GHANA 2024 ELECTION TWITTER NETWORK")
print(f"{'='*95}")
print(f"{'ID':>4} {'Size':>6} {'Polarity':>9} {'Label':<14} {'IE Ratio':>9} {'Entropy':>8} {'NPP%':>6} {'NDC%':>6}  Top Hashtags")
print(f"{'-'*95}")
for r in results[:15]:
    ie = f"{r['ie_ratio']:.3f}" if r['ie_ratio'] != float('inf') else "∞"
    tags = ' '.join(r['top_hashtags'][:3])
    print(f"{r['community_id']:>4} {r['size']:>6,} {r['mean_polarity']:>9.4f} "
          f"{r['label']:<14} {ie:>9} {r['entropy']:>8.4f} "
          f"{r['npp_pct']:>6}% {r['ndc_pct']:>6}%  {tags}")

npp_comms = sum(1 for r in results if r['label'] == 'NPP-ALIGNED')
ndc_comms = sum(1 for r in results if r['label'] == 'NDC-ALIGNED')
mix_comms  = sum(1 for r in results if r['label'] == 'MIXED')

print(f"""
{'='*60}
SUMMARY — GHANA 2024
{'='*60}
Total communities : {num_communities}
Modularity Q      : {modularity:.4f}
NPP-aligned       : {npp_comms}
NDC-aligned       : {ndc_comms}
Mixed             : {mix_comms}
{'='*60}
""")

# ── 7. SAVE ────────────────────────────────────────────────
with open("community_assignments_2024.json", "w") as f:
    json.dump(partition, f)

with open("community_summary_2024.json", "w") as f:
    json.dump(results, f, indent=2)

keys = results[0].keys()
with open("community_summary_2024.csv", "w", newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(results)

print("Saved: community_assignments_2024.json")
print("Saved: community_summary_2024.json")
print("Saved: community_summary_2024.csv")
print("\nReady for cross-election comparison.")