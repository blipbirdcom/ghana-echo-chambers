import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

print("Generating Chapter Four visualizations...")

# ── Load data ──────────────────────────────────────────────
with open("full_metrics.json") as f:
    metrics = json.load(f)

df_m = pd.DataFrame(metrics)
df_m = df_m[df_m['size'] >= 50].copy()  # filter tiny communities

# Color map
color_map = {
    'NPP-ALIGNED': '#1F4E9C',   # NPP blue
    'NDC-ALIGNED': '#009A44',   # NDC green
    'MIXED':       '#888888',   # grey
}
colors = df_m['label'].map(color_map)

# ── FIGURE 1: Community Size vs Polarity ──────────────────
fig, ax = plt.subplots(figsize=(12, 7))
scatter = ax.scatter(
    df_m['mean_polarity'],
    df_m['size'],
    c=colors,
    alpha=0.7,
    s=df_m['size'] / 30,
    edgecolors='white',
    linewidths=0.5
)

# Annotate top communities
for _, row in df_m[df_m['size'] >= 2000].iterrows():
    ax.annotate(
        f"C{int(row['community_id'])}\n(n={int(row['size']):,})",
        (row['mean_polarity'], row['size']),
        textcoords="offset points", xytext=(8, 4),
        fontsize=8, color='#333333'
    )

ax.axvline(x=0, color='black', linestyle='--', alpha=0.4, linewidth=1)
ax.axvline(x=0.3, color='#1F4E9C', linestyle=':', alpha=0.4, linewidth=1)
ax.axvline(x=-0.3, color='#009A44', linestyle=':', alpha=0.4, linewidth=1)

patches = [
    mpatches.Patch(color='#1F4E9C', label='NPP-Aligned'),
    mpatches.Patch(color='#009A44', label='NDC-Aligned'),
    mpatches.Patch(color='#888888', label='Mixed'),
]
ax.legend(handles=patches, fontsize=10)
ax.set_xlabel('Mean Partisan Polarity Score (−1 = NDC, +1 = NPP)', fontsize=11)
ax.set_ylabel('Community Size (nodes)', fontsize=11)
ax.set_title('Figure 4.1 — Community Size vs Partisan Polarity\nGhana Twitter Network, 2020 General Election', fontsize=12, fontweight='bold')
ax.set_yscale('log')
plt.tight_layout()
plt.savefig('fig4_1_size_vs_polarity.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_1_size_vs_polarity.png saved")

# ── FIGURE 2: IE Ratio comparison (top communities) ───────
top15 = df_m.nlargest(15, 'size').copy()
top15 = top15.sort_values('ie_ratio', ascending=True)
top15['ie_display'] = top15['ie_ratio'].apply(lambda x: min(x, 65))
bar_colors = top15['label'].map(color_map)
labels = [f"C{int(r['community_id'])}\n({r['label'][:3]})" for _, r in top15.iterrows()]

fig, ax = plt.subplots(figsize=(13, 6))
bars = ax.barh(range(len(top15)), top15['ie_display'], color=bar_colors, alpha=0.85, edgecolor='white')

for i, (_, row) in enumerate(top15.iterrows()):
    val = row['ie_ratio']
    label = f"{val:.2f}" if val < 60 else f"{val:.1f} ★"
    ax.text(min(val, 65) + 0.3, i, label, va='center', fontsize=8.5)

ax.set_yticks(range(len(top15)))
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel('Internal-to-External Mention Ratio (IE Ratio)', fontsize=11)
ax.set_title('Figure 4.2 — IE Ratios for Top 15 Communities\n★ = anomalously high (C1: 58.4)', fontsize=12, fontweight='bold')
ax.axvline(x=3.0, color='red', linestyle='--', alpha=0.6, linewidth=1.2,
           label='IE = 3.0 (Garimella et al. high-polarization threshold)')
ax.legend(fontsize=9)
patches = [
    mpatches.Patch(color='#1F4E9C', label='NPP-Aligned'),
    mpatches.Patch(color='#009A44', label='NDC-Aligned'),
    mpatches.Patch(color='#888888', label='Mixed'),
]
ax.legend(handles=patches + [
    mpatches.Patch(color='red', alpha=0.4, label='Threshold IE=3.0')
], fontsize=9)
plt.tight_layout()
plt.savefig('fig4_2_ie_ratios.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_2_ie_ratios.png saved")

# ── FIGURE 3: Entropy vs IE Ratio scatter ─────────────────
fig, ax = plt.subplots(figsize=(11, 7))
mask_large = df_m['size'] >= 500
ax.scatter(
    df_m[mask_large]['entropy'],
    df_m[mask_large]['ie_ratio'].clip(upper=65),
    c=df_m[mask_large]['label'].map(color_map),
    alpha=0.75,
    s=df_m[mask_large]['size'] / 25,
    edgecolors='white', linewidths=0.5
)

for _, row in df_m[df_m['size'] >= 1500].iterrows():
    ax.annotate(
        f"C{int(row['community_id'])}",
        (row['entropy'], min(row['ie_ratio'], 65)),
        textcoords="offset points", xytext=(5, 3),
        fontsize=8.5, color='#333333'
    )

ax.axhline(y=3.0, color='red', linestyle='--', alpha=0.5, linewidth=1)
ax.set_xlabel('Information Entropy (hashtag diversity)', fontsize=11)
ax.set_ylabel('IE Ratio (internal/external mentions, capped at 65)', fontsize=11)
ax.set_title('Figure 4.3 — Information Entropy vs IE Ratio\nEcho Chamber Characterization by Community', fontsize=12, fontweight='bold')
patches = [
    mpatches.Patch(color='#1F4E9C', label='NPP-Aligned'),
    mpatches.Patch(color='#009A44', label='NDC-Aligned'),
    mpatches.Patch(color='#888888', label='Mixed'),
]
ax.legend(handles=patches, fontsize=10)
plt.tight_layout()
plt.savefig('fig4_3_entropy_vs_ie.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_3_entropy_vs_ie.png saved")

# ── FIGURE 4: Sentiment distribution comparison ───────────
top2_npp = df_m[df_m['label'] == 'NPP-ALIGNED'].nlargest(1, 'size').iloc[0]
top2_ndc = df_m[df_m['label'] == 'NDC-ALIGNED'].nlargest(1, 'size').iloc[0]

categories = ['Negative', 'Neutral', 'Positive']
npp_vals = [
    top2_npp['pct_negative'],
    100 - top2_npp['pct_negative'] - top2_npp['pct_positive'],
    top2_npp['pct_positive']
]
ndc_vals = [
    top2_ndc['pct_negative'],
    100 - top2_ndc['pct_negative'] - top2_ndc['pct_positive'],
    top2_ndc['pct_positive']
]

x = np.arange(len(categories))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 6))
bars1 = ax.bar(x - width/2, npp_vals, width, label=f'C1 — NPP (n={int(top2_npp["size"]):,})',
               color='#1F4E9C', alpha=0.85)
bars2 = ax.bar(x + width/2, ndc_vals, width, label=f'C9 — NDC (n={int(top2_ndc["size"]):,})',
               color='#009A44', alpha=0.85)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=11)
ax.set_ylabel('Percentage of tweets (%)', fontsize=11)
ax.set_title('Figure 4.4 — Sentiment Distribution: NPP vs NDC Communities\nGhana 2020 Election Twitter Network', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.set_ylim(0, 100)
plt.tight_layout()
plt.savefig('fig4_4_sentiment_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_4_sentiment_comparison.png saved")

# ── FIGURE 5: Community distribution overview ─────────────
comm_counts = df_m['label'].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].pie(
    comm_counts.values,
    labels=comm_counts.index,
    colors=[color_map[l] for l in comm_counts.index],
    autopct='%1.1f%%',
    startangle=90,
    textprops={'fontsize': 11}
)
axes[0].set_title('Figure 4.5a — Community Label Distribution\n(communities with ≥50 nodes)', fontsize=11, fontweight='bold')

top_sizes = df_m.nlargest(20, 'size')
bar_c = top_sizes['label'].map(color_map)
axes[1].bar(range(len(top_sizes)), top_sizes['size'], color=bar_c, alpha=0.85, edgecolor='white')
axes[1].set_xticks(range(len(top_sizes)))
axes[1].set_xticklabels([f"C{int(r)}" for r in top_sizes['community_id']], fontsize=8, rotation=45)
axes[1].set_ylabel('Community Size (nodes)', fontsize=10)
axes[1].set_title('Figure 4.5b — Top 20 Communities by Size', fontsize=11, fontweight='bold')
patches = [
    mpatches.Patch(color='#1F4E9C', label='NPP-Aligned'),
    mpatches.Patch(color='#009A44', label='NDC-Aligned'),
    mpatches.Patch(color='#888888', label='Mixed'),
]
axes[1].legend(handles=patches, fontsize=9)

plt.tight_layout()
plt.savefig('fig4_5_community_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_5_community_overview.png saved")

print(f"""
{'='*60}
ALL FIGURES GENERATED
{'='*60}
fig4_1_size_vs_polarity.png   — Size vs Polarity scatter
fig4_2_ie_ratios.png          — IE Ratio bar chart
fig4_3_entropy_vs_ie.png      — Entropy vs IE scatter
fig4_4_sentiment_comparison.png — NPP vs NDC sentiment
fig4_5_community_overview.png — Distribution overview
{'='*60}
Ready for Chapter Four write-up.
""")