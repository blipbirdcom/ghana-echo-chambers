import pandas as pd
import json
import math
import networkx as nx
from collections import defaultdict

print("="*60)
print("COMPUTING ECHO CHAMBER STRUCTURAL METRICS")
print("="*60)

# ── Load data ──────────────────────────────────────────────
print("\n[1/5] Loading data and community assignments...")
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

with open("community_assignments.json") as f:
    partition = json.load(f)

with open("community_summary.json") as f:
    community_summary = json.load(f)

print(f"  Tweets loaded: {len(df):,}")
print(f"  Nodes with community assignments: {len(partition):,}")

# Map node → community
node_to_comm = partition  # e.g. {"u0": 1, "u1": 9, ...}

# Map index → community for tweet rows
df['node_id'] = ['u' + str(i) for i in df.index]
df['community'] = df['node_id'].map(node_to_comm)

# ── IE RATIO ──────────────────────────────────────────────
print("\n[2/5] Computing Internal-to-External (IE) ratios...")

internal_edges = defaultdict(int)
external_edges = defaultdict(int)

for idx, row in df.iterrows():
    source_node = f"u{idx}"
    source_comm = node_to_comm.get(source_node)
    if source_comm is None:
        continue
    for mentioned in row['mentions']:
        target_node = f"@{mentioned}"
        target_comm = node_to_comm.get(target_node)
        if target_comm is None:
            external_edges[source_comm] += 1
        elif target_comm == source_comm:
            internal_edges[source_comm] += 1
        else:
            external_edges[source_comm] += 1

ie_ratios = {}
for comm_id in set(list(internal_edges.keys()) + list(external_edges.keys())):
    internal = internal_edges.get(comm_id, 0)
    external = external_edges.get(comm_id, 0)
    if external > 0:
        ie_ratios[comm_id] = round(internal / external, 4)
    elif internal > 0:
        ie_ratios[comm_id] = float('inf')
    else:
        ie_ratios[comm_id] = 0.0

print(f"  IE ratios computed for {len(ie_ratios)} communities")

# ── INFORMATION ENTROPY ───────────────────────────────────
print("\n[3/5] Computing information entropy per community...")

# Use hashtags as proxy for information sources
# (no URLs in this dataset — hashtags are the information signal)
comm_hashtag_dist = defaultdict(lambda: defaultdict(int))

for _, row in df.iterrows():
    comm = row['community']
    if pd.isna(comm):
        continue
    for tag in row['hashtags']:
        comm_hashtag_dist[int(comm)][tag] += 1

def shannon_entropy(dist):
    total = sum(dist.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in dist.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return round(entropy, 4)

entropy_scores = {}
for comm_id, tag_dist in comm_hashtag_dist.items():
    entropy_scores[comm_id] = shannon_entropy(tag_dist)

print(f"  Entropy scores computed for {len(entropy_scores)} communities")

# ── SENTIMENT ANALYSIS PER COMMUNITY ─────────────────────
print("\n[4/5] Computing sentiment distribution per community...")

comm_sentiment = defaultdict(list)
for _, row in df.iterrows():
    comm = row['community']
    if pd.isna(comm) or pd.isna(row['Stance']):
        continue
    comm_sentiment[int(comm)].append(float(row['Stance']))

sentiment_stats = {}
for comm_id, scores in comm_sentiment.items():
    sentiment_stats[comm_id] = {
        'mean':     round(sum(scores) / len(scores), 4),
        'negative': sum(1 for s in scores if s < 0),
        'neutral':  sum(1 for s in scores if s == 0),
        'positive': sum(1 for s in scores if s > 0),
        'total':    len(scores)
    }

# ── COMPILE FULL METRICS TABLE ────────────────────────────
print("\n[5/5] Compiling full metrics table...")

# Enrich community summary with new metrics
comm_lookup = {r['community_id']: r for r in community_summary}

enriched = []
for r in community_summary:
    cid = r['community_id']
    ie  = ie_ratios.get(cid, 0.0)
    ent = entropy_scores.get(cid, 0.0)
    sen = sentiment_stats.get(cid, {})

    enriched.append({
        **r,
        'ie_ratio':         ie,
        'entropy':          ent,
        'mean_sentiment':   sen.get('mean', 0.0),
        'pct_negative':     round(sen.get('negative', 0) / sen.get('total', 1) * 100, 1),
        'pct_positive':     round(sen.get('positive', 0) / sen.get('total', 1) * 100, 1),
    })

enriched.sort(key=lambda x: x['size'], reverse=True)

# ── PRINT RESULTS ─────────────────────────────────────────
print(f"""
{'='*90}
FULL STRUCTURAL METRICS — TOP 15 COMMUNITIES
{'='*90}
{'ID':>4} {'Size':>7} {'Polarity':>9} {'Label':<14} {'IE Ratio':>9} {'Entropy':>8} {'Sentiment':>10}
{'-'*90}""")

for r in enriched[:15]:
    ie_display = f"{r['ie_ratio']:.3f}" if r['ie_ratio'] != float('inf') else "  ∞"
    print(f"{r['community_id']:>4} {r['size']:>7,} {r['mean_polarity']:>9.4f} "
          f"{r['label']:<14} {ie_display:>9} {r['entropy']:>8.4f} {r['mean_sentiment']:>10.4f}")

# Highlight key findings
npp_top = [r for r in enriched if r['label'] == 'NPP-ALIGNED'][:3]
ndc_top = [r for r in enriched if r['label'] == 'NDC-ALIGNED'][:3]

print(f"""
{'='*60}
KEY FINDINGS SUMMARY
{'='*60}
Modularity Q = 0.5641 (STRONG echo chamber structure)

LARGEST NPP COMMUNITY (C{npp_top[0]['community_id']}):
  Size:        {npp_top[0]['size']:,} nodes
  Polarity:    {npp_top[0]['mean_polarity']} (near-pure NPP)
  IE Ratio:    {npp_top[0]['ie_ratio']}
  Entropy:     {npp_top[0]['entropy']}
  Neg sentiment: {npp_top[0]['pct_negative']}%

LARGEST NDC COMMUNITY (C{ndc_top[0]['community_id']}):
  Size:        {ndc_top[0]['size']:,} nodes
  Polarity:    {ndc_top[0]['mean_polarity']}
  IE Ratio:    {ndc_top[0]['ie_ratio']}
  Entropy:     {ndc_top[0]['entropy']}
  Neg sentiment: {ndc_top[0]['pct_negative']}%
{'='*60}
""")

# Save enriched results
import csv
with open("full_metrics.json", "w") as f:
    json.dump(enriched, f, indent=2)

keys = enriched[0].keys()
with open("full_metrics.csv", "w", newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(enriched)

print("full_metrics.json saved")
print("full_metrics.csv saved")
print("\nAll metrics computed. Ready for Chapter Four write-up.")