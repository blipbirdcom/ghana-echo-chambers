"""
visualize_2024.py
=================
Generates the Chapter Four 2024-election figures in the same house style as
visualize_results.py (the 2020 figures). Reads community_summary_2024.json
(the merged 14,030-tweet corpus rebuild).

Outputs:
  fig4_6_size_vs_polarity_2024.png
  fig4_7_ie_ratios_2024.png
  fig4_8_entropy_vs_ie_2024.png
  fig4_9_community_overview_2024.png

Run from the XScrape folder:
  python visualize_2024.py
"""

import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

print("Generating Chapter Four 2024 visualizations...")

with open("community_summary_2024.json", encoding="utf-8") as f:
    data = json.load(f)

df = pd.DataFrame(data)
df = df[df['size'] >= 20].copy()   # 2024 network is smaller; lower size floor

color_map = {
    'NPP-ALIGNED': '#1F4E9C',
    'NDC-ALIGNED': '#009A44',
    'MIXED':       '#888888',
}
df['color'] = df['label'].map(color_map).fillna('#888888')

# -- FIGURE 4.6: Community Size vs Polarity (2024) --------
fig, ax = plt.subplots(figsize=(12, 7))
ax.scatter(df['mean_polarity'], df['size'], c=df['color'], alpha=0.7,
           s=df['size'] / 3, edgecolors='white', linewidths=0.5)
for _, row in df[df['size'] >= 150].iterrows():
    ax.annotate(f"C{int(row['community_id'])}\n(n={int(row['size']):,})",
                (row['mean_polarity'], row['size']),
                textcoords="offset points", xytext=(8, 4),
                fontsize=8, color='#333333')
ax.axvline(x=0, color='black', linestyle='--', alpha=0.4, linewidth=1)
ax.axvline(x=0.3, color='#1F4E9C', linestyle=':', alpha=0.4, linewidth=1)
ax.axvline(x=-0.3, color='#009A44', linestyle=':', alpha=0.4, linewidth=1)
patches = [mpatches.Patch(color='#1F4E9C', label='NPP-Aligned'),
           mpatches.Patch(color='#009A44', label='NDC-Aligned'),
           mpatches.Patch(color='#888888', label='Mixed')]
ax.legend(handles=patches, fontsize=10)
ax.set_xlabel('Mean Partisan Polarity Score (-1 = NDC, +1 = NPP)', fontsize=11)
ax.set_ylabel('Community Size (nodes)', fontsize=11)
ax.set_title('Figure 4.6 - Community Size vs Partisan Polarity\nGhana Twitter Network, 2024 General Election',
             fontsize=12, fontweight='bold')
ax.set_yscale('log')
plt.tight_layout()
plt.savefig('fig4_6_size_vs_polarity_2024.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_6_size_vs_polarity_2024.png saved")

# -- FIGURE 4.7: IE Ratios top 15 (2024) -----------------
top15 = df.nlargest(15, 'size').copy().sort_values('ie_ratio', ascending=True)
IE_CAP = 70
bar_colors = top15['label'].map(color_map).fillna('#888888')
labels = [f"C{int(r['community_id'])}\n({str(r['label'])[:3]})" for _, r in top15.iterrows()]
fig, ax = plt.subplots(figsize=(13, 6))
ax.barh(range(len(top15)), top15['ie_ratio'].clip(upper=IE_CAP),
        color=bar_colors, alpha=0.85, edgecolor='white')
for i, (_, row) in enumerate(top15.iterrows()):
    val = row['ie_ratio']
    label = f"{val:.2f}" if val < IE_CAP else f"{val:.1f} *"
    ax.text(min(val, IE_CAP) + 0.4, i, label, va='center', fontsize=8.5)
ax.set_yticks(range(len(top15)))
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlabel('Internal-to-External Mention Ratio (IE Ratio)', fontsize=11)
ax.set_title('Figure 4.7 - IE Ratios for Top 15 Communities (2024)\n* = anomalously high (C24: 65.0)',
             fontsize=12, fontweight='bold')
ax.axvline(x=3.0, color='red', linestyle='--', alpha=0.6, linewidth=1.2)
patches2 = [mpatches.Patch(color='#1F4E9C', label='NPP-Aligned'),
            mpatches.Patch(color='#009A44', label='NDC-Aligned'),
            mpatches.Patch(color='#888888', label='Mixed'),
            mpatches.Patch(color='red', alpha=0.4, label='Threshold IE=3.0')]
ax.legend(handles=patches2, fontsize=9)
plt.tight_layout()
plt.savefig('fig4_7_ie_ratios_2024.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_7_ie_ratios_2024.png saved")

# -- FIGURE 4.8: Entropy vs IE (2024) --------------------
fig, ax = plt.subplots(figsize=(11, 7))
mask = df['size'] >= 50
ax.scatter(df[mask]['entropy'], df[mask]['ie_ratio'].clip(upper=70),
           c=df[mask]['label'].map(color_map).fillna('#888888'),
           alpha=0.75, s=df[mask]['size'] / 2, edgecolors='white', linewidths=0.5)
for _, row in df[df['size'] >= 200].iterrows():
    ax.annotate(f"C{int(row['community_id'])}",
                (row['entropy'], min(row['ie_ratio'], 70)),
                textcoords="offset points", xytext=(5, 3), fontsize=8.5, color='#333333')
ax.axhline(y=3.0, color='red', linestyle='--', alpha=0.5, linewidth=1)
ax.set_xlabel('Information Entropy (hashtag diversity)', fontsize=11)
ax.set_ylabel('IE Ratio (internal/external mentions, capped at 70)', fontsize=11)
ax.set_title('Figure 4.8 - Information Entropy vs IE Ratio (2024)\nEcho Chamber Characterization by Community',
             fontsize=12, fontweight='bold')
ax.legend(handles=patches, fontsize=10)
plt.tight_layout()
plt.savefig('fig4_8_entropy_vs_ie_2024.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_8_entropy_vs_ie_2024.png saved")

# -- FIGURE 4.9: Community distribution overview (2024) ---
comm_counts = df['label'].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].pie(comm_counts.values, labels=comm_counts.index,
            colors=[color_map.get(l, '#888888') for l in comm_counts.index],
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11})
axes[0].set_title('Figure 4.9a - Community Label Distribution (2024)\n(communities with >=20 nodes)',
                  fontsize=11, fontweight='bold')
top_sizes = df.nlargest(20, 'size')
bar_c = top_sizes['label'].map(color_map).fillna('#888888')
axes[1].bar(range(len(top_sizes)), top_sizes['size'], color=bar_c, alpha=0.85, edgecolor='white')
axes[1].set_xticks(range(len(top_sizes)))
axes[1].set_xticklabels([f"C{int(r)}" for r in top_sizes['community_id']], fontsize=8, rotation=45)
axes[1].set_ylabel('Community Size (nodes)', fontsize=10)
axes[1].set_title('Figure 4.9b - Top 20 Communities by Size (2024)', fontsize=11, fontweight='bold')
axes[1].legend(handles=patches, fontsize=9)
plt.tight_layout()
plt.savefig('fig4_9_community_overview_2024.png', dpi=150, bbox_inches='tight')
plt.close()
print("  fig4_9_community_overview_2024.png saved")

print("\n" + "=" * 60)
print("2024 FIGURES GENERATED")
print("=" * 60)
print("fig4_6_size_vs_polarity_2024.png")
print("fig4_7_ie_ratios_2024.png")
print("fig4_8_entropy_vs_ie_2024.png")
print("fig4_9_community_overview_2024.png")
print("=" * 60)
