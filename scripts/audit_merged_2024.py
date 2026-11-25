"""
audit_merged_2024.py
====================
Integrity check for the merged 2024 corpus BEFORE it feeds the network build.

Verifies:
  1) Total count and unique-id count (dedup sanity).
  2) Date range of tweets, and how many fall OUTSIDE the Oct 1 - Dec 31, 2024
     analysis window. Out-of-window tweets must be dropped before analysis.
  3) Writes a cleaned, in-window-only file if any out-of-window tweets are found.

USAGE (PowerShell)
------
  cd C:\\Users\\Sanchez\\Downloads\\Downloads\\Research600\\XScrape
  python audit_merged_2024.py --file ghana_2024_tweets_20260811_2110_merged.json
"""

import os
import json
import argparse
from datetime import datetime, timezone

BASE_DIR = r"C:\Users\Sanchez\Downloads\Downloads\Research600\XScrape"

WINDOW_START = datetime(2024, 10, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2024, 12, 31, 23, 59, 59, tzinfo=timezone.utc)


def parse_tweet_date(t):
    """Try common twitterapi.io / Twitter date fields. Return aware datetime or None."""
    # 1) createdAt as Twitter format: "Wed Oct 30 12:34:56 +0000 2024"
    for key in ("createdAt", "created_at"):
        v = t.get(key)
        if isinstance(v, str) and v:
            for fmt in ("%a %b %d %H:%M:%S %z %Y", "%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
                try:
                    dt = datetime.strptime(v, fmt)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    return dt
                except ValueError:
                    continue
    # 2) Derive from snowflake id (Twitter epoch = 1288834974657 ms)
    tid = t.get("id") or t.get("id_str") or t.get("tweet_id")
    if tid:
        try:
            snowflake = int(tid)
            ms = (snowflake >> 22) + 1288834974657
            return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        except (ValueError, TypeError):
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="Merged 2024 JSON filename.")
    ap.add_argument("--write-clean", action="store_true",
                    help="Write an in-window-only cleaned file.")
    args = ap.parse_args()

    path = args.file if os.path.isabs(args.file) else os.path.join(BASE_DIR, args.file)
    if not os.path.exists(path):
        raise SystemExit(f"[error] File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tweets = data if isinstance(data, list) else data.get("tweets", [])
    print(f"[load] {len(tweets):,} tweets from {os.path.basename(path)}")

    # Unique ids
    ids = [str(t.get("id") or t.get("id_str") or t.get("tweet_id") or "") for t in tweets]
    ids = [i for i in ids if i]
    unique_ids = set(ids)
    print(f"[dedup] {len(unique_ids):,} unique ids "
          f"({len(ids) - len(unique_ids):,} duplicate id rows)")

    # Date audit
    dated = 0
    undated = 0
    in_window = []
    out_window = []
    min_dt = None
    max_dt = None
    for t in tweets:
        dt = parse_tweet_date(t)
        if dt is None:
            undated += 1
            in_window.append(t)  # keep undated by default; flagged below
            continue
        dated += 1
        min_dt = dt if min_dt is None or dt < min_dt else min_dt
        max_dt = dt if max_dt is None or dt > max_dt else max_dt
        if WINDOW_START <= dt <= WINDOW_END:
            in_window.append(t)
        else:
            out_window.append((t, dt))

    print(f"\n[date ] Parsed dates for {dated:,} tweets; {undated:,} had no parseable date.")
    if min_dt and max_dt:
        print(f"[date ] Range: {min_dt.date()}  ..  {max_dt.date()}")
    print(f"[date ] In-window (Oct 1 - Dec 31 2024): {len(in_window):,}")
    print(f"[date ] OUT-of-window: {len(out_window):,}")

    if out_window:
        print("\n[warn ] Out-of-window sample (first 5):")
        for t, dt in out_window[:5]:
            txt = (t.get("text") or "")[:60].replace("\n", " ")
            print(f"         {dt.date()}  {txt}")

    if args.write_clean and out_window:
        clean_path = path.replace(".json", "_inwindow.json")
        with open(clean_path, "w", encoding="utf-8") as f:
            json.dump(in_window, f, ensure_ascii=False, indent=2)
        print(f"\n[save ] Cleaned in-window file -> {clean_path}")
        print(f"[save ] {len(in_window):,} tweets retained for analysis.")
    elif out_window:
        print("\n[note ] Re-run with --write-clean to save an in-window-only file.")
    else:
        print("\n[ok   ] All dated tweets fall within the analysis window. No cleaning needed.")


if __name__ == "__main__":
    main()