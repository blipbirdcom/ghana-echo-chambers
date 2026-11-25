import os
import requests
import json
from datetime import datetime
import time

API_KEY = os.environ.get("TWITTERAPI_IO_KEY", "")  # set your own key; never commit it

HASHTAGS = [
    "#GhanaDecides2024",
    "#GhanaElections2024",
    "#NPP2024",
    "#NDC2024",
    "#Bawumia2024",
    "#Mahama2024",
    "#IncompetentMahama",
    "#FailedMahama",
    "#BreakThe8",
    "#4MoreForNana",
    "#GhanaDecides",
]

def search_tweets(query, max_results=5000):
    url = "https://api.twitterapi.io/twitter/tweet/advanced_search"
    headers = {"X-API-Key": API_KEY}
    
    tweets = []
    cursor = None
    page = 1
    
    while len(tweets) < max_results:
        params = {
            "query": query,
            "queryType": "Latest",
        }
        if cursor:
            params["cursor"] = cursor

        try:
            response = requests.get(url, headers=headers, params=params, timeout=30)
            
            if response.status_code == 429:
                print(f"  Rate limited — waiting 60 seconds...")
                time.sleep(60)
                continue
                
            if response.status_code != 200:
                print(f"  Error {response.status_code}: {response.text[:200]}")
                break

            data = response.json()
            batch = data.get("tweets", [])
            
            if not batch:
                print(f"  No more tweets after page {page}")
                break

            for tweet in batch:
                # Filter to date range manually as extra safety
                tweets.append({
                    "id":                 str(tweet.get("id", "")),
                    "date":               tweet.get("createdAt", ""),
                    "user_id":            str(tweet.get("author", {}).get("id", "")),
                    "username":           tweet.get("author", {}).get("userName", ""),
                    "display_name":       tweet.get("author", {}).get("name", ""),
                    "location":           tweet.get("author", {}).get("location", ""),
                    "followers":          tweet.get("author", {}).get("followers", 0),
                    "text":               tweet.get("text", ""),
                    "retweet_count":      tweet.get("retweetCount", 0),
                    "like_count":         tweet.get("likeCount", 0),
                    "reply_count":        tweet.get("replyCount", 0),
                    "is_retweet":         tweet.get("isRetweet", False),
                    "retweeted_user":     tweet.get("retweetedTweet", {}).get("author", {}).get("userName")
                                          if tweet.get("retweetedTweet") else None,
                    "retweeted_tweet_id": str(tweet.get("retweetedTweet", {}).get("id", ""))
                                          if tweet.get("retweetedTweet") else None,
                    "hashtags":           [h.lower() for h in tweet.get("hashtags", [])],
                    "lang":               tweet.get("lang", ""),
                })

            cursor = data.get("next_cursor") or data.get("cursor")
            has_more = data.get("has_next_page", True)
            
            print(f"  Page {page} — {len(batch)} tweets — total so far: {len(tweets)}")
            page += 1

            if not cursor or not has_more:
                print(f"  Reached end of available tweets")
                break

            time.sleep(1)  # polite pause between pages

        except Exception as e:
            print(f"  Exception on page {page}: {e}")
            break

    return tweets


# ── Main ───────────────────────────────────────────────────
print("=" * 60)
print("Ghana 2024 Election Scrape — twitterapi.io")
print("=" * 60)

all_tweets = []

for tag in HASHTAGS:
    query = f"{tag} since:2024-10-01 until:2024-12-31 lang:en"
    print(f"\nScraping: {query}")
    
    tweets = search_tweets(query, max_results=5000)
    all_tweets.extend(tweets)
    print(f"  -> TOTAL for {tag}: {len(tweets)} tweets")
    
    time.sleep(3)  # pause between hashtags

# Deduplicate by tweet ID
seen = set()
unique = []
for t in all_tweets:
    if t["id"] not in seen:
        seen.add(t["id"])
        unique.append(t)

print(f"\n{'='*60}")
print(f"Raw total:        {len(all_tweets)}")
print(f"After dedup:      {len(unique)}")
print(f"{'='*60}")

filename = f"ghana_2024_tweets_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(unique, f, ensure_ascii=False, indent=2)

print(f"Saved to: {filename}")