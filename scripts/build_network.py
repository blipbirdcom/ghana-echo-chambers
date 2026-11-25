import pandas as pd
import re
import json
from collections import defaultdict

# ── Load data ──────────────────────────────────────────────
print("Loading data...")
try:
    df = pd.read_csv("All_Tweets_Ghana_2020_Elections_L.csv", encoding='utf-8')
except:
    df = pd.read_csv("All_Tweets_Ghana_2020_Elections_L.csv", encoding='latin-1')

# Rename for consistency
df = df.rename(columns={'tweet': 'Tweet', 'candidate': 'Candidate', 'Sentiment': 'Stance'})
df = df[['Tweet', 'Candidate', 'Stance']].dropna(subset=['Tweet'])

print(f"Total tweets loaded: {len(df)}")
print(f"Candidate breakdown:\n{df['Candidate'].value_counts()}\n")

# ── Extract retweets (RT @username ...) ────────────────────
def extract_rt_target(text):
    match = re.match(r'^RT @(\w+)', str(text).strip())
    return match.group(1).lower() if match else None

# ── Extract mentions (@username) ───────────────────────────
def extract_mentions(text):
    return [m.lower() for m in re.findall(r'@(\w+)', str(text))]

# ── Extract hashtags ───────────────────────────────────────
def extract_hashtags(text):
    return [h.lower() for h in re.findall(r'#(\w+)', str(text))]

# ── Apply extractions ──────────────────────────────────────
df['rt_target']  = df['Tweet'].apply(extract_rt_target)
df['mentions']   = df['Tweet'].apply(extract_mentions)
df['hashtags']   = df['Tweet'].apply(extract_hashtags)
df['is_retweet'] = df['rt_target'].notna()

print(f"Total retweets (RT @): {df['is_retweet'].sum()}")
print(f"Total original tweets: {(~df['is_retweet']).sum()}\n")

# ── Build retweet edges ────────────────────────────────────
# Each retweet = edge from (tweeter_label → rt_target)
# We use tweet index as proxy tweeter ID since no user IDs exist
retweet_edges = []
for idx, row in df[df['is_retweet']].iterrows():
    retweet_edges.append({
        "source_id":    f"user_{idx}",          # proxy user ID
        "target":       row['rt_target'],        # who they retweeted
        "candidate":    row['Candidate'],        # NPP or NDC alignment
        "stance":       row['Stance'],
        "tweet_text":   row['Tweet'][:100],
    })

print(f"Retweet edges extracted: {len(retweet_edges)}")

# ── Build mention edges ────────────────────────────────────
mention_edges = []
for idx, row in df.iterrows():
    for mentioned_user in row['mentions']:
        mention_edges.append({
            "source_id":  f"user_{idx}",
            "target":     mentioned_user,
            "candidate":  row['Candidate'],
            "stance":     row['Stance'],
        })

print(f"Mention edges extracted: {len(mention_edges)}")

# ── Hashtag frequency ──────────────────────────────────────
hashtag_counts = defaultdict(int)
hashtag_by_candidate = defaultdict(lambda: defaultdict(int))

for _, row in df.iterrows():
    for tag in row['hashtags']:
        hashtag_counts[tag] += 1
        hashtag_by_candidate[row['Candidate']][tag] += 1

top_hashtags = sorted(hashtag_counts.items(), key=lambda x: x[1], reverse=True)[:30]

print(f"\nTop 30 hashtags across all tweets:")
for tag, count in top_hashtags:
    print(f"  #{tag}: {count}")

print(f"\nTop 15 hashtags — Nana (NPP) tweets:")
for tag, count in sorted(hashtag_by_candidate['Nana'].items(), key=lambda x: x[1], reverse=True)[:15]:
    print(f"  #{tag}: {count}")

print(f"\nTop 15 hashtags — John (NDC) tweets:")
for tag, count in sorted(hashtag_by_candidate['John'].items(), key=lambda x: x[1], reverse=True)[:15]:
    print(f"  #{tag}: {count}")

# ── Save outputs ───────────────────────────────────────────
df.to_csv("ghana_2020_processed.csv", index=False)
print(f"\nProcessed dataset saved → ghana_2020_processed.csv")

with open("retweet_edges.json", "w") as f:
    json.dump(retweet_edges, f, indent=2)
print(f"Retweet edges saved → retweet_edges.json")

with open("mention_edges.json", "w") as f:
    json.dump(mention_edges, f, indent=2)
print(f"Mention edges saved → mention_edges.json")

with open("top_hashtags.json", "w") as f:
    json.dump(top_hashtags, f, indent=2)
print(f"Hashtag counts saved → top_hashtags.json")

print("\nDone. Ready for network construction.")