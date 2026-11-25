"""
twitterapi_topup_2024.py
========================
OPTIONAL top-up collector for the 2024 Ghana election corpus via twitterapi.io.

Run this ONLY if you decide to expand the 2024 dataset beyond the current 12,800
unique tweets to narrow the size asymmetry with the 2020 corpus (99,356 tweets).
At $0.15 per 1,000 tweets, doubling to ~25k costs roughly $2.

WHAT IT DOES
------------
  - Queries the same 11 election hashtags used in the original collection.
  - Pulls tweets in the Oct 1 - Dec 31, 2024 window.
  - MERGES with your existing JSON and DEDUPLICATES by tweet id, so re-running
    never double-counts and only NEW tweets are added.
  - Writes a timestamped merged JSON and prints how many unique tweets you now have.

SAFETY / COST CONTROL
---------------------
  - Hard cap via --max-new (default 15,000) so you cannot overspend by accident.
  - Prints a running cost estimate.
  - Stops as soon as the cap is hit or all hashtags are exhausted.

SETUP
-----
  1) Set your API key as an environment variable (do NOT hard-code it):
       PowerShell:  $env:TWITTERAPI_IO_KEY = "your_key_here"
  2) pip install requests
  3) cd C:\\Users\\Sanchez\\Downloads\\Downloads\\Research600\\XScrape
     python twitterapi_topup_2024.py --max-new 15000

NOTE
----
twitterapi.io endpoint shapes can change. The request/parse section is isolated
in fetch_page() and parse_tweets() so you can adjust field names in one place if
the API response differs from what is assumed here.
"""

import os
import sys
import json
import time
import glob
import argparse
from datetime import datetime

import requests


BASE_DIR = r"C:\Users\Sanchez\Downloads\Downloads\Research600\XScrape"

HASHTAGS = [
    "#GhanaDecides2024", "#GhanaElections2024", "#NPP2024", "#NDC2024",
    "#Bawumia2024", "#Mahama2024", "#IncompetentMahama", "#FailedMahama",
    "#BreakThe8", "#4MoreForNana", "#GhanaDecides",
]

START_DATE = "2024-10-01"
END_DATE = "2024-12-31"

COST_PER_1000 = 0.15  # USD

# twitterapi.io advanced search endpoint (adjust if your plan differs)
API_URL = "https://api.twitterapi.io/twitter/tweet/advanced_search"


def load_existing_corpus():
    """Load the most recent existing 2024 JSON and return (tweets, seen_ids, path)."""
    candidates = sorted(glob.glob(os.path.join(BASE_DIR, "ghana_2024_tweets_*.json")))
    if not candidates:
        print("[info] No existing 2024 JSON found; starting a fresh corpus.")
        return [], set(), None
    latest = candidates[-1]
    with open(latest, "r", encoding="utf-8") as f:
        data = json.load(f)
    tweets = data if isinstance(data, list) else data.get("tweets", [])
    seen = set()
    for t in tweets:
        tid = str(t.get("id") or t.get("tweet_id") or t.get("id_str") or "")
        if tid:
            seen.add(tid)
    print(f"[load] Existing corpus: {latest}")
    print(f"[load] {len(tweets):,} tweets, {len(seen):,} unique ids.")
    return tweets, seen, latest


def fetch_page(query, cursor, api_key):
    """Fetch one page of results. Returns (json_or_None, error_or_None)."""
    headers = {"X-API-Key": api_key}
    params = {
        "query": query,
        "queryType": "Latest",
    }
    if cursor:
        params["cursor"] = cursor
    try:
        r = requests.get(API_URL, headers=headers, params=params, timeout=30)
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}: {r.text[:200]}"
        return r.json(), None
    except requests.RequestException as e:
        return None, str(e)


def parse_tweets(payload):
    """Extract (tweets_list, next_cursor, has_next) from an API payload."""
    tweets = payload.get("tweets") or payload.get("data") or []
    next_cursor = payload.get("next_cursor") or payload.get("cursor") or ""
    has_next = payload.get("has_next_page", bool(next_cursor))
    return tweets, next_cursor, has_next


def tweet_id_of(t):
    return str(t.get("id") or t.get("tweet_id") or t.get("id_str") or "")


def main():
    ap = argparse.ArgumentParser(description="Optional top-up collector for 2024 Ghana tweets.")
    ap.add_argument("--max-new", type=int, default=15000,
                    help="Hard cap on NEW unique tweets to add (cost control).")
    ap.add_argument("--per-hashtag-pages", type=int, default=50,
                    help="Max pages to pull per hashtag before moving on.")
    ap.add_argument("--sleep", type=float, default=0.5,
                    help="Seconds to sleep between API calls (politeness / rate limits).")
    args = ap.parse_args()

    api_key = os.environ.get("TWITTERAPI_IO_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "[error] Set your API key first:\n"
            '  PowerShell:  $env:TWITTERAPI_IO_KEY = "your_key_here"'
        )

    tweets, seen_ids, _ = load_existing_corpus()
    start_count = len(seen_ids)
    new_added = 0

    print(f"[plan] Target: up to {args.max_new:,} NEW unique tweets "
          f"(est. max cost ${args.max_new/1000*COST_PER_1000:.2f}).")
    print(f"[plan] Window: {START_DATE} .. {END_DATE} across {len(HASHTAGS)} hashtags.\n")

    stop = False
    for tag in HASHTAGS:
        if stop:
            break
        query = f"{tag} since:{START_DATE} until:{END_DATE}"
        cursor = ""
        print(f"[hash] {tag}")
        for page in range(args.per_hashtag_pages):
            payload, err = fetch_page(query, cursor, api_key)
            if err:
                print(f"       [warn] {err}")
                break
            page_tweets, cursor, has_next = parse_tweets(payload)
            if not page_tweets:
                break

            page_new = 0
            for t in page_tweets:
                tid = tweet_id_of(t)
                if not tid or tid in seen_ids:
                    continue
                seen_ids.add(tid)
                tweets.append(t)
                new_added += 1
                page_new += 1
                if new_added >= args.max_new:
                    stop = True
                    break

            print(f"       page {page+1}: +{page_new} new "
                  f"(total new: {new_added:,}, est. cost ${new_added/1000*COST_PER_1000:.2f})")

            if stop or not has_next or not cursor:
                break
            time.sleep(args.sleep)

    # Save merged corpus
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out_path = os.path.join(BASE_DIR, f"ghana_2024_tweets_{stamp}_merged.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tweets, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 64)
    print("TOP-UP COMPLETE")
    print("=" * 64)
    print(f"  Started with : {start_count:,} unique tweets")
    print(f"  Newly added  : {new_added:,}")
    print(f"  Now total    : {len(seen_ids):,} unique tweets")
    print(f"  Est. cost    : ${new_added/1000*COST_PER_1000:.2f}")
    print(f"  Saved        : {out_path}")
    print("=" * 64)
    print("\nNext: re-run your 2024 network build on the merged file, then re-run")
    print("subsampling_robustness.py so the comparison reflects the larger corpus.")


if __name__ == "__main__":
    main()