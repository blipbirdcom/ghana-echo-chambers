"""
subsampling_robustness.py
=========================
Subsampling robustness check for the 2020 vs 2024 modularity comparison.

WHY THIS EXISTS
---------------
Modularity (Q) is sensitive to network size and sparsity: smaller, sparser
networks tend to yield higher Q as a mathematical property of the optimization,
independent of any genuine change in community sealing. The 2020 network is built
from 99,356 tweets; the 2024 network from 12,800. That ~8:1 asymmetry means part
of the observed jump (Q = 0.5641 -> 0.8187) could be a size artifact.

This script disentangles the two. It randomly downsamples the 2020 tweet corpus
to the size of the 2024 corpus (default 12,800), rebuilds the mention network,
runs Louvain, and records Q. It repeats this N times (default 100) and reports
the full distribution. If the mean subsampled 2020 Q stays well below 0.8187, the
2024 increase reflects genuine structural hardening, not size. If it approaches
0.8187, the cross-election difference must be read with caution.

INPUTS  (edit PATHS below if your filenames differ)
------
  - 2020 combined CSV with a tweet-text column (default: ghana_2020_combined.csv)

OUTPUTS
-------
  - subsampling_results_2020.json        (per-iteration Q + summary stats)
  - subsampling_distribution_2020.png    (histogram vs the 2024 Q reference line)

USAGE (PowerShell, no && chaining)
------
  cd C:\\Users\\Sanchez\\Downloads\\Downloads\\Research600\\XScrape
  python subsampling_robustness.py
  # optional overrides:
  python subsampling_robustness.py --iterations 200 --target 12800 --seed 42
"""

import os
import re
import json
import argparse
import random
from collections import Counter

import pandas as pd
import numpy as np
import networkx as nx
import community as community_louvain  # python-louvain (import name: community)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# CONFIG — adjust ONLY if your local filenames differ
# ---------------------------------------------------------------------------
BASE_DIR = r"C:\Users\Sanchez\Downloads\Downloads\Research600\XScrape"

# 2020 corpus produced by build_network.py (has a 'Tweet' text column).
CSV_2020 = os.path.join(BASE_DIR, "ghana_2020_processed.csv")

# Candidate names for the tweet-text column (first match wins).
TEXT_COLUMN_CANDIDATES = ["Tweet", "text", "tweet", "tweet_text", "full_text", "content"]

# The 2024 modularity value to compare against (merged 14,030-tweet corpus rebuild).
Q_2024_REFERENCE = 0.8184

# The published full-2020 modularity value (for context in the plot/report).
Q_2020_FULL = 0.5641

OUTPUT_JSON = os.path.join(BASE_DIR, "subsampling_results_2020.json")
OUTPUT_PLOT = os.path.join(BASE_DIR, "subsampling_distribution_2020.png")


# ---------------------------------------------------------------------------
# Network construction — MUST mirror build_network_2024.py exactly
# (mention network: directed edges from author -> each @mentioned user,
#  extracted from tweet text; isolated nodes removed; Louvain on the
#  undirected projection with random_state=42)
# ---------------------------------------------------------------------------
MENTION_RE = re.compile(r"@(\w+)")


def extract_mentions(text):
    """Return list of mentioned usernames (lowercased) from a tweet's text."""
    if not isinstance(text, str):
        return []
    return [m.lower() for m in MENTION_RE.findall(text)]


def rt_target(text):
    """Return RT target username (lowercased) if the tweet is an RT, else None."""
    m = re.match(r"^RT @(\w+)", str(text).strip())
    return m.group(1).lower() if m else None


def build_mention_network(texts, authors=None):
    """
    Build the interaction network EXACTLY as build_network_2024.py does:
      - one source node per tweet: u{idx}
      - RT '@user' target edge, weight 2 (from RT prefix detection)
      - mention '@user' target edges, weight 1
      - undirected projection, isolated nodes removed
    The `authors` argument is accepted for signature compatibility but not
    needed: source nodes are per-tweet indices, matching the main pipeline.
    """
    G = nx.DiGraph()
    for idx, text in enumerate(texts):
        source = f"u{idx}"
        G.add_node(source)
        t = rt_target(text)
        if t:
            tgt = f"@{t}"
            if G.has_edge(source, tgt):
                G[source][tgt]["weight"] += 2
            else:
                G.add_edge(source, tgt, weight=2)
        for mn in extract_mentions(text):
            tgt = f"@{mn}"
            if G.has_edge(source, tgt):
                G[source][tgt]["weight"] += 1
            else:
                G.add_edge(source, tgt, weight=1)

    # Project to undirected and remove isolated nodes — matches main pipeline
    Gu = G.to_undirected()
    Gu.remove_nodes_from(list(nx.isolates(Gu)))
    return Gu


def compute_modularity(G, seed=42):
    """Run Louvain and return (Q, n_communities, n_nodes, n_edges)."""
    if G.number_of_edges() == 0:
        return 0.0, 0, G.number_of_nodes(), 0
    partition = community_louvain.best_partition(G, random_state=seed, weight="weight")
    Q = community_louvain.modularity(partition, G, weight="weight")
    n_comms = len(set(partition.values()))
    return Q, n_comms, G.number_of_nodes(), G.number_of_edges()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def detect_text_column(df):
    for c in TEXT_COLUMN_CANDIDATES:
        if c in df.columns:
            return c
    # Last resort: pick the object column with the longest average string
    obj_cols = [c for c in df.columns if df[c].dtype == object]
    if not obj_cols:
        raise ValueError(
            "No text column found. Edit TEXT_COLUMN_CANDIDATES to match your CSV. "
            f"Columns present: {list(df.columns)}"
        )
    avg_len = {c: df[c].astype(str).str.len().mean() for c in obj_cols}
    best = max(avg_len, key=avg_len.get)
    print(f"[warn] No named text column matched; using longest text column: '{best}'")
    return best


def detect_author_column(df):
    for c in ["author", "username", "screen_name", "user", "handle", "author_handle"]:
        if c in df.columns:
            return c
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Subsampling robustness check for 2020 modularity.")
    ap.add_argument("--csv", default=CSV_2020, help="Path to 2020 combined CSV.")
    ap.add_argument("--iterations", type=int, default=100, help="Number of random draws.")
    ap.add_argument("--target", type=int, default=14030, help="Subsample size (match 2024 corpus).")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed.")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        raise SystemExit(
            f"[error] Could not find 2020 CSV at:\n  {args.csv}\n"
            "Pass the correct path with --csv, e.g.:\n"
            "  python subsampling_robustness.py --csv ghana_2020_combined.csv"
        )

    print(f"[load] Reading {args.csv} ...")
    df = pd.read_csv(args.csv, low_memory=False)
    text_col = detect_text_column(df)
    author_col = detect_author_column(df)
    print(f"[load] {len(df):,} rows | text column: '{text_col}' | "
          f"author column: {author_col if author_col else 'NONE (co-mention fallback)'}")

    texts_all = df[text_col].astype(str).tolist()
    authors_all = df[author_col].astype(str).tolist() if author_col else None

    n_total = len(texts_all)
    target = min(args.target, n_total)
    if target < args.target:
        print(f"[warn] Corpus has only {n_total:,} tweets; subsampling to {target:,} instead of {args.target:,}.")

    # Full-2020 baseline (sanity check that pipeline reproduces ~0.5641)
    print("[base] Building FULL 2020 network for a sanity check (this may take a minute) ...")
    G_full = build_mention_network(texts_all, authors_all)
    q_full, c_full, n_full, e_full = compute_modularity(G_full, seed=args.seed)
    print(f"[base] FULL 2020: Q={q_full:.4f} | communities={c_full} | "
          f"nodes={n_full:,} | edges={e_full:,}  (published full-2020 Q={Q_2020_FULL})")

    # Subsampling loop
    print(f"[run ] {args.iterations} iterations, subsampling to {target:,} tweets each ...")
    q_values = []
    records = []
    for i in range(args.iterations):
        rng = random.Random(args.seed + i)  # reproducible per-iteration seed
        idx = rng.sample(range(n_total), target)
        sub_texts = [texts_all[k] for k in idx]
        sub_authors = [authors_all[k] for k in idx] if authors_all else None

        G = build_mention_network(sub_texts, sub_authors)
        # per-iteration Louvain seed also fixed for full reproducibility
        q, c, n, e = compute_modularity(G, seed=args.seed)
        q_values.append(q)
        records.append({"iteration": i, "Q": q, "communities": c, "nodes": n, "edges": e})

        if (i + 1) % 10 == 0 or i == 0:
            print(f"       iter {i+1:>3}/{args.iterations}: Q={q:.4f} "
                  f"(nodes={n:,}, edges={e:,}, comms={c})")

    q_arr = np.array(q_values)
    summary = {
        "iterations": args.iterations,
        "subsample_size": target,
        "base_seed": args.seed,
        "full_2020_Q_recomputed": round(float(q_full), 4),
        "full_2020_Q_published": Q_2020_FULL,
        "subsampled_2020_Q_mean": round(float(q_arr.mean()), 4),
        "subsampled_2020_Q_std": round(float(q_arr.std(ddof=1)), 4),
        "subsampled_2020_Q_min": round(float(q_arr.min()), 4),
        "subsampled_2020_Q_max": round(float(q_arr.max()), 4),
        "subsampled_2020_Q_median": round(float(np.median(q_arr)), 4),
        "subsampled_2020_Q_ci95_low": round(float(np.percentile(q_arr, 2.5)), 4),
        "subsampled_2020_Q_ci95_high": round(float(np.percentile(q_arr, 97.5)), 4),
        "reference_2024_Q": Q_2024_REFERENCE,
    }

    # Interpretation flag
    mean_q = summary["subsampled_2020_Q_mean"]
    gap = round(Q_2024_REFERENCE - mean_q, 4)
    summary["gap_2024_minus_subsampled_mean"] = gap
    if Q_2024_REFERENCE > summary["subsampled_2020_Q_ci95_high"]:
        verdict = ("2024 Q lies ABOVE the 95% CI of subsampled-2020 Q. "
                   "The increase is NOT explained by size alone: evidence of genuine "
                   "structural hardening between 2020 and 2024.")
    elif Q_2024_REFERENCE >= summary["subsampled_2020_Q_ci95_low"]:
        verdict = ("2024 Q falls WITHIN the 95% CI of subsampled-2020 Q. "
                   "The cross-election difference is partly size-driven and should be "
                   "interpreted with caution.")
    else:
        verdict = ("2024 Q lies BELOW the subsampled-2020 distribution — unexpected; "
                   "re-examine inputs and pipeline consistency.")
    summary["verdict"] = verdict

    out = {"summary": summary, "iterations_detail": records}
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[save] Results  -> {OUTPUT_JSON}")

    # Plot
    plt.figure(figsize=(9, 5.5))
    plt.hist(q_arr, bins=20, color="#4C72B0", edgecolor="white", alpha=0.85,
             label=f"Subsampled 2020 Q (n={args.iterations})")
    plt.axvline(mean_q, color="#4C72B0", linestyle="--", linewidth=2,
                label=f"Subsampled mean = {mean_q:.4f}")
    plt.axvline(Q_2024_REFERENCE, color="#C44E52", linestyle="-", linewidth=2.5,
                label=f"2024 Q = {Q_2024_REFERENCE}")
    plt.axvline(Q_2020_FULL, color="#55A868", linestyle=":", linewidth=2,
                label=f"Full 2020 Q = {Q_2020_FULL}")
    plt.xlabel("Modularity (Q)")
    plt.ylabel("Frequency")
    plt.title("Subsampling robustness check: 2020 downsampled to 2024 corpus size")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=200)
    print(f"[save] Figure   -> {OUTPUT_PLOT}")

    # Console summary
    print("\n" + "=" * 68)
    print("SUBSAMPLING ROBUSTNESS — SUMMARY")
    print("=" * 68)
    print(f"  Full 2020 Q (recomputed)     : {summary['full_2020_Q_recomputed']}")
    print(f"  Subsampled 2020 Q (mean)     : {summary['subsampled_2020_Q_mean']} "
          f"+/- {summary['subsampled_2020_Q_std']}")
    print(f"  Subsampled 2020 Q (95% CI)   : "
          f"[{summary['subsampled_2020_Q_ci95_low']}, {summary['subsampled_2020_Q_ci95_high']}]")
    print(f"  2024 Q (reference)           : {summary['reference_2024_Q']}")
    print(f"  Gap (2024 - subsampled mean) : {summary['gap_2024_minus_subsampled_mean']}")
    print("-" * 68)
    print(f"  VERDICT: {verdict}")
    print("=" * 68)


if __name__ == "__main__":
    main()