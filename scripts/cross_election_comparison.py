import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from collections import defaultdict

print("=" * 60)
print("CROSS-ELECTION COMPARISON: 2020 vs 2024")
print("=" * 60)

# ── Load both datasets ─────────────────────────────────────
# 2020 — use full_metrics.json which has ie_ratio and entropy
with open("full_metrics.json") as f:
    results_2020 = json.load(f)

# 2024 — use community_summary_2024.json
with open("community_summary_2024.json") as f:
    results_2024 = json.load(f)

df_2020 = pd.DataFrame(results_2020)
df_2024 = pd.DataFrame(results_2024)

# Filter out infinite IE ratios for plotting
df_2020['ie_ratio_clean'] = df_2020['ie_ratio'].apply(
    lambda x: x if x != float('inf') and x < 100 else 100)
df_2024['ie_ratio_clean'] = df_2024['ie_ratio'].apply(
    lambda x: x if x != float('inf') and x < 100 else 100)

# ── KEY METRICS TABLE ──────────────────────────────────────
print(f"""
{'='*65}
TABLE 5.1 — COMPARATIVE NETWORK METRICS: 2020 vs 2024
{'='*65}
Metric                              2020            2024
{'-'*65}
Dataset size (tweets)             99,356          12,800
Working graph nodes              103,922           3,666
Working graph edges              205,231           4,667
Total communities detected           487             274
Modularity Q                      0.5641          0.8187
NPP-aligned communities              374              49
NDC-aligned communities               49              60
Mixed communities                     64             165

Largest NPP community (size)      29,798             457
Largest NPP IE ratio              58.421          18.276
Largest NPP polarity              +0.982          +0.745

Largest NDC community (size)      19,869             260
Largest NDC IE ratio               5.814          32.667
Largest NDC polarity              -0.644          -0.467
{'='*65}
""")

# ── MODULARITY COMPARISON ──────────────────────────────────
q_2020 = 0.5641
q_2024 = 0.8187
q_change = ((q_2024 - q_2020) / q_2020) * 100

print(f"Modularity change: {q_2020} → {q_2024} (+{q_change:.1f}%)")
print(f"Interpretation: Network polarization increased by {q_change:.1f}% between elections\n")

# ── IE RATIO COMPARISON ────────────────────────────────────
# Top communities by label
npp_2020 = df_2020[df_2020['label'] == 'NPP-ALIGNED'].nlargest(5, 'size')
ndc_2020 = df_2020[df_2020['label'] == 'NDC-ALIGNED'].nlargest(5, 'size')
npp_2024 = df_2024[df_2024['label'] == 'NPP-ALIGNED'].nlargest(5, 'size')
ndc_2024 = df_2024[df_2024['label'] == 'NDC-ALIGNED'].nlargest(5, 'size')

print("Mean IE ratio — NPP communities:")
print(f"  2020: {npp_2020['ie_ratio_clean'].mean():.3f}")
print(f"  2024: {npp_2024['ie_ratio_clean'].mean():.3f}")

print("Mean IE ratio — NDC communities:")
print(f"  2020: {ndc_2020['ie_ratio_clean'].mean():.3f}")
print(f"  2024: {ndc_2024['ie_ratio_clean'].mean():.3f}")

# ── FIGURE 1: Modularity comparison bar ───────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 6))

# Bar 1: Modularity
bars = axes[0].bar(['2020', '2024'], [q_2020, q_2024],
                    color=['#4A7EC7', '#C74A4A'], alpha=0.85,
                    edgecolor='white', width=0.5)
axes[0].axhline(y=0.3, color='orange', linestyle='--', alpha=0.7,
                label='Q=0.3 (meaningful threshold)')
axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.5,
                label='Q=0.5 (strong threshold)')
for bar, val in zip(bars, [q_2020, q_2024]):
    axes[0].text(bar.get_x() + bar.get_width()/2, val + 0.01,
                 f'Q={val}', ha='center', fontsize=11, fontweight='bold')
axes[0].set_ylabel('Modularity (Q)', fontsize=11)
axes[0].set_title('Network Modularity\n2020 vs 2024', fontsize=12, fontweight='bold')
axes[0].set_ylim(0, 1.0)
axes[0].legend(fontsize=8)

# Bar 2: Community counts by label
x = np.arange(3)
labels = ['NPP-Aligned', 'NDC-Aligned', 'Mixed']
vals_2020 = [374, 49, 64]
vals_2024 = [49, 60, 165]

width = 0.35
axes[1].bar(x - width/2, vals_2020, width, label='2020',
            color='#4A7EC7', alpha=0.85, edgecolor='white')
axes[1].bar(x + width/2, vals_2024, width, label='2024',
            color='#C74A4A', alpha=0.85, edgecolor='white')
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels, fontsize=10)
axes[1].set_ylabel('Number of communities', fontsize=11)
axes[1].set_title('Community Label Distribution\n2020 vs 2024', fontsize=12, fontweight='bold')
axes[1].legend(fontsize=10)

# Bar 3: Top IE ratios comparison
ie_labels = ['NPP\nLargest', 'NPP\nTop-5 Mean', 'NDC\nLargest', 'NDC\nTop-5 Mean']
ie_2020 = [
    min(58.421, 65),
    min(npp_2020['ie_ratio_clean'].mean(), 65),
    min(5.814, 65),
    min(ndc_2020['ie_ratio_clean'].mean(), 65)
]
ie_2024 = [
    min(18.276, 65),
    min(npp_2024['ie_ratio_clean'].mean(), 65),
    min(32.667, 65),
    min(ndc_2024['ie_ratio_clean'].mean(), 65)
]

x2 = np.arange(len(ie_labels))
axes[2].bar(x2 - width/2, ie_2020, width, label='2020',
            color='#4A7EC7', alpha=0.85, edgecolor='white')
axes[2].bar(x2 + width/2, ie_2024, width, label='2024',
            color='#C74A4A', alpha=0.85, edgecolor='white')
axes[2].axhline(y=3.0, color='red', linestyle='--', alpha=0.6,
                label='Threshold IE=3.0')
axes[2].set_xticks(x2)
axes[2].set_xticklabels(ie_labels, fontsize=9)
axes[2].set_ylabel('IE Ratio (capped at 65)', fontsize=11)
axes[2].set_title('IE Ratio Comparison\n2020 vs 2024', fontsize=12, fontweight='bold')
axes[2].legend(fontsize=8)

plt.suptitle('Figure 5.1 — Cross-Election Network Comparison: Ghana 2020 vs 2024',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('fig5_1_cross_election_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nfig5_1_cross_election_comparison.png saved")

# ── FIGURE 2: Polarity distribution comparison ────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

df_2020_filt = df_2020[df_2020['size'] >= 50]
df_2024_filt = df_2024[df_2024['size'] >= 10]

color_map = {'NPP-ALIGNED': '#1F4E9C', 'NDC-ALIGNED': '#009A44', 'MIXED': '#888888'}

for ax, df_plot, year in [(axes[0], df_2020_filt, '2020'),
                           (axes[1], df_2024_filt, '2024')]:
    colors = df_plot['label'].map(color_map)
    ax.scatter(df_plot['mean_polarity'], df_plot['size'],
               c=colors, alpha=0.7,
               s=df_plot['size'] / (3 if year == '2020' else 0.5),
               edgecolors='white', linewidths=0.5)
    ax.axvline(x=0, color='black', linestyle='--', alpha=0.4)
    ax.axvline(x=0.3, color='#1F4E9C', linestyle=':', alpha=0.4)
    ax.axvline(x=-0.3, color='#009A44', linestyle=':', alpha=0.4)
    ax.set_xlabel('Mean Partisan Polarity (-1=NDC, +1=NPP)', fontsize=10)
    ax.set_ylabel('Community Size', fontsize=10)
    ax.set_title(f'{year} Election Network', fontsize=12, fontweight='bold')
    ax.set_yscale('log')

patches = [
    mpatches.Patch(color='#1F4E9C', label='NPP-Aligned'),
    mpatches.Patch(color='#009A44', label='NDC-Aligned'),
    mpatches.Patch(color='#888888', label='Mixed'),
]
axes[1].legend(handles=patches, fontsize=9)
plt.suptitle('Figure 5.2 — Community Polarity Distribution: 2020 vs 2024',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('fig5_2_polarity_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig5_2_polarity_comparison.png saved")

# ── FIGURE 3: Entropy comparison ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, df_plot, year, color in [
    (axes[0], df_2020_filt, '2020', '#4A7EC7'),
    (axes[1], df_2024_filt, '2024', '#C74A4A')
]:
    label_colors = df_plot['label'].map(color_map)
    ax.scatter(df_plot['entropy'], df_plot['ie_ratio_clean'],
               c=label_colors, alpha=0.7,
               s=df_plot['size'] / (3 if year == '2020' else 0.5),
               edgecolors='white', linewidths=0.5)
    ax.axhline(y=3.0, color='red', linestyle='--', alpha=0.5)
    ax.set_xlabel('Information Entropy', fontsize=10)
    ax.set_ylabel('IE Ratio (capped at 65)', fontsize=10)
    ax.set_title(f'{year} — Entropy vs IE Ratio', fontsize=11, fontweight='bold')

patches = [
    mpatches.Patch(color='#1F4E9C', label='NPP-Aligned'),
    mpatches.Patch(color='#009A44', label='NDC-Aligned'),
    mpatches.Patch(color='#888888', label='Mixed'),
]
axes[1].legend(handles=patches, fontsize=9)
plt.suptitle('Figure 5.3 — Information Entropy vs IE Ratio: 2020 vs 2024',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('fig5_3_entropy_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("fig5_3_entropy_comparison.png saved")

print(f"""
{'='*60}
CROSS-ELECTION SUMMARY FOR THESIS
{'='*60}
RQ4 ANSWER — How did echo chamber structure change?

1. MODULARITY: Increased from Q=0.5641 to Q=0.8187
   (+45.1%) — Strong evidence of hardening polarization

2. NPP FRAGMENTATION: 374 communities → 49 communities
   NPP base became fewer but more defined clusters

3. NDC CONSOLIDATION: 49 communities → 60 communities
   NDC grew from minority to majority community count

4. IE RATIO SHIFT: NPP dominance (IE=58.4) in 2020 gave
   way to multiple high-IE NDC clusters in 2024 (IE=32.7)
   reflecting NDC's winning momentum and organizational
   energy in the 2024 campaign

5. OVERALL: Ghana's Twitter political network shows
   significant structural hardening between 2020 and 2024,
   consistent with intensification of partisan activity
   documented by MFWA (2025)
{'='*60}
""")