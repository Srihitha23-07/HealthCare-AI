"""
Healthcare Data Cleaning & Visualization Project
=================================================
Dataset : healthcare_dataset.csv  (55,500 patient records)
Libraries: Pandas, Matplotlib, Seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── 0. Setup ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
})
PALETTE = ['#2EC4B6', '#FF6B6B', '#FFE66D', '#A8DADC', '#457B9D', '#1D3557']
BG      = '#0F1923'
AX_BG   = '#1A2535'
TC      = '#E8EDF2'

# ── 1. Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv('healthcare_dataset.csv')
print("=" * 58)
print("  HEALTHCARE DATA CLEANING REPORT")
print("=" * 58)
print(f"  Raw dataset : {df.shape[0]:,} rows × {df.shape[1]} columns\n")

# ── 2. Data Cleaning ──────────────────────────────────────────────────────────

# Step 1 – Standardise Name casing
df['Name'] = df['Name'].str.title()
print("[1] Name casing fixed         ✓  (e.g. 'boBBy jACKson' → 'Bobby Jackson')")

# Step 2 – Remove duplicate rows
before = len(df)
df.drop_duplicates(inplace=True)
print(f"[2] Duplicates removed        : {before - len(df)}")

# Step 3 – Fix negative Billing Amount (outlier / data-entry error)
neg = (df['Billing Amount'] < 0).sum()
df['Billing Amount'] = df['Billing Amount'].abs()
print(f"[3] Negative billing fixed    : {neg} rows (took absolute value)")

# Step 4 – Parse dates
df['Date of Admission'] = pd.to_datetime(df['Date of Admission'])
df['Discharge Date']    = pd.to_datetime(df['Discharge Date'])
print("[4] Dates parsed to datetime  ✓")

# Step 5 – Feature engineering
df['Length of Stay'] = (df['Discharge Date'] - df['Date of Admission']).dt.days
df['Admission Year'] = df['Date of Admission'].dt.year
df['Age Group'] = pd.cut(df['Age'],
                          bins=[12, 30, 45, 60, 75, 90],
                          labels=['13-30', '31-45', '46-60', '61-75', '76+'])
print("[5] New features created      : Length of Stay, Admission Year, Age Group")

# Step 6 – Cap billing outliers (IQR)
Q1, Q3 = df['Billing Amount'].quantile([0.25, 0.75])
IQR    = Q3 - Q1
upper  = Q3 + 1.5 * IQR
outliers = (df['Billing Amount'] > upper).sum()
df['Billing Amount'] = df['Billing Amount'].clip(upper=upper)
print(f"[6] Billing outliers capped   : {outliers} rows (above ${upper:,.0f})")

print(f"\n  Clean dataset : {df.shape[0]:,} rows × {df.shape[1]} columns")
print("=" * 58)

# ── 3. Dashboard ──────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 15), facecolor=BG)
fig.suptitle('🏥  Healthcare Analytics Dashboard', fontsize=26,
             color='white', fontweight='bold', y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.35)

def style(ax, title):
    ax.set_facecolor(AX_BG)
    ax.tick_params(colors=TC, labelsize=9)
    ax.xaxis.label.set_color(TC)
    ax.yaxis.label.set_color(TC)
    ax.set_title(title, fontsize=11, fontweight='bold', color=TC, pad=8)
    for sp in ax.spines.values():
        sp.set_edgecolor('#2A3A50')
    ax.grid(color='#2A3A50', linestyle='--', alpha=0.4)

# ── Chart 1: Patients by Medical Condition ────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
cond = df['Medical Condition'].value_counts()
bars = ax1.barh(cond.index, cond.values,
                color=PALETTE[:len(cond)], edgecolor=BG)
for bar, val in zip(bars, cond.values):
    ax1.text(val + 50, bar.get_y() + bar.get_height()/2,
             f'{val:,}', va='center', color=TC, fontsize=8)
style(ax1, 'Patients by Medical Condition')
ax1.set_xlabel('Patient Count')

# ── Chart 2: Billing Amount by Condition ─────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
billing = df.groupby('Medical Condition')['Billing Amount'].mean().sort_values()
ax2.barh(billing.index, billing.values,
         color=PALETTE[:len(billing)], edgecolor=BG)
for i, val in enumerate(billing.values):
    ax2.text(val + 50, i, f'${val:,.0f}', va='center', color=TC, fontsize=8)
style(ax2, 'Avg Billing by Condition')
ax2.set_xlabel('Avg Billing Amount ($)')

# ── Chart 3: Admission Type Distribution ─────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
adm = df['Admission Type'].value_counts()
wedges, texts, autotexts = ax3.pie(
    adm, labels=adm.index, autopct='%1.1f%%',
    colors=PALETTE[:3], startangle=90,
    wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2),
    pctdistance=0.75)
for t in texts:    t.set_color(TC); t.set_fontsize(10)
for at in autotexts: at.set_color(BG); at.set_fontweight('bold'); at.set_fontsize(9)
ax3.set_facecolor(AX_BG)
ax3.set_title('Admission Type Split', fontsize=11, fontweight='bold', color=TC)

# ── Chart 4: Length of Stay by Condition (Box) ───────────────────────────────
ax4 = fig.add_subplot(gs[1, :2])
conditions = df['Medical Condition'].unique()
data_box   = [df[df['Medical Condition'] == c]['Length of Stay'].dropna().values
              for c in conditions]
bp = ax4.boxplot(data_box, labels=conditions, patch_artist=True, notch=True,
                 boxprops=dict(facecolor=PALETTE[4], color=TC),
                 whiskerprops=dict(color=TC), capprops=dict(color=TC),
                 medianprops=dict(color=PALETTE[2], lw=2),
                 flierprops=dict(marker='o', color=PALETTE[1], alpha=0.3, markersize=3))
style(ax4, 'Length of Stay by Medical Condition (Days)')
ax4.set_ylabel('Days')

# ── Chart 5: Test Results Heatmap ────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
pivot = df.pivot_table(index='Medical Condition', columns='Test Results',
                       values='Age', aggfunc='count', fill_value=0)
sns.heatmap(pivot, ax=ax5, cmap='YlOrRd', annot=True, fmt='d',
            linewidths=0.5, annot_kws={'size': 8},
            cbar_kws={'label': 'Patient Count'})
ax5.set_facecolor(AX_BG)
ax5.tick_params(colors=TC, labelsize=8)
ax5.xaxis.label.set_color(TC)
ax5.yaxis.label.set_color(TC)
ax5.set_title('Test Results × Condition', fontsize=11, fontweight='bold', color=TC)
ax5.set_xlabel(''); ax5.set_ylabel('')

# ── Chart 6: Age Distribution ─────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 0])
ax6.hist(df['Age'], bins=25, color=PALETTE[0], edgecolor=BG, alpha=0.9)
ax6.axvline(df['Age'].mean(), color=PALETTE[1], lw=2, linestyle='--',
            label=f"Mean: {df['Age'].mean():.1f}")
ax6.legend(fontsize=8, facecolor=AX_BG, labelcolor=TC)
style(ax6, 'Patient Age Distribution')
ax6.set_xlabel('Age'); ax6.set_ylabel('Count')

# ── Chart 7: Insurance Provider vs Billing ───────────────────────────────────
ax7 = fig.add_subplot(gs[2, 1])
ins = df.groupby('Insurance Provider')['Billing Amount'].mean().sort_values()
bars7 = ax7.bar(ins.index, ins.values,
                color=[PALETTE[i % len(PALETTE)] for i in range(len(ins))],
                edgecolor=BG)
ax7.tick_params(axis='x', rotation=20)
for bar, val in zip(bars7, ins.values):
    ax7.text(bar.get_x() + bar.get_width()/2, val + 50,
             f'${val:,.0f}', ha='center', color=TC, fontsize=7)
style(ax7, 'Avg Billing by Insurance Provider')
ax7.set_ylabel('Avg Billing ($)')

# ── Chart 8: KPI Summary ──────────────────────────────────────────────────────
ax8 = fig.add_subplot(gs[2, 2])
ax8.set_facecolor(AX_BG); ax8.axis('off')
ax8.set_title('Key Metrics', fontsize=11, fontweight='bold', color=TC)
top_cond    = df['Medical Condition'].value_counts().idxmax()
common_test = df['Test Results'].value_counts().idxmax()
avg_stay    = df['Length of Stay'].mean()
kpis = [
    ("Total Patients",    f"{len(df):,}"),
    ("Avg Age",           f"{df['Age'].mean():.1f} yrs"),
    ("Avg Billing",       f"${df['Billing Amount'].mean():,.0f}"),
    ("Avg Stay",          f"{avg_stay:.1f} days"),
    ("Top Condition",     top_cond),
    ("Common Result",     common_test),
]
for i, (label, val) in enumerate(kpis):
    y = 0.85 - i * 0.14
    ax8.text(0.05, y, label, transform=ax8.transAxes, color='#8899AA', fontsize=9)
    ax8.text(0.95, y, val,   transform=ax8.transAxes,
             color=PALETTE[i % len(PALETTE)], fontsize=11,
             fontweight='bold', ha='right')

plt.savefig('dashboard.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("\n✅  Dashboard saved → dashboard.png")
print("\nKey Insights:")
print(f"  • Total patients      : {len(df):,}")
print(f"  • Avg billing amount  : ${df['Billing Amount'].mean():,.2f}")
print(f"  • Avg length of stay  : {df['Length of Stay'].mean():.1f} days")
print(f"  • Most common condition: {top_cond}")
print(f"  • Most common test result: {common_test}")
