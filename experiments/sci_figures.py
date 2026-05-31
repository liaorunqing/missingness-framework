"""SCI/Nature-level publication figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.ticker as ticker
import numpy as np
import os
os.makedirs('paper/figures', exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 9,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'figure.dpi': 250,
    'savefig.dpi': 250,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

C = {
    'navy': '#1a365d', 'teal': '#0d7377', 'coral': '#c0392b',
    'gold': '#b8860b', 'green': '#1a6b3c', 'purple': '#5b2c8e',
    'slate': '#5a6c7d', 'light': '#edf2f7', 'white': '#ffffff',
    'dark': '#1a202c', 'blue': '#2c5f8a', 'red': '#a93226',
    'orange': '#c0561e', 'gray': '#718096',
}

def save(fig, name):
    fig.savefig(f'paper/figures/{name}', dpi=250, bbox_inches='tight',
                facecolor='white', edgecolor='none', pad_inches=0.02)
    plt.close(fig)
    print(f'  {name} saved')

# ================================================================
# FIGURE 1: SCI-Level Framework Architecture
# ================================================================
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.set_xlim(0, 12); ax.set_ylim(0, 5)
ax.axis('off')

# Title
ax.text(6, 4.7, 'Per-Variable Adaptive Missingness Encoding Framework', ha='center', fontsize=15, fontweight='bold', color=C['navy'])

# Four stages as horizontal flow with connecting arrows
stage_data = [
    (0.3, 1.0, 2.5, 2.8, C['light'], '① Raw EHR Data', 'N = 1,731 patients, 7 counties\n16 structured features\nHeterogeneous missingness\nacross 4 mechanisms', C['slate']),
    (3.3, 1.0, 2.5, 2.8, '#e3edf8', '② Mechanism Classification', 'Complete (0%)\nMCAR (<2%)\nMNAR Test Non-ordering\nMNAR Severity-dependent\nRecording Gap', C['navy']),
    (6.3, 1.0, 2.5, 2.8, '#fdf2ec', '③ Adaptive Imputation', 'Median for MCAR\n-1 Flag for Binary MNAR\nMICE for Strong Continuous\nRF for Ordinal MNAR\n+ Missingness Indicators', C['coral']),
    (9.3, 1.0, 2.5, 2.8, '#e6f3ec', '④ Ensemble Prediction', 'LR + GBT + XGBoost\n+ CatBoost + TabPFN\nSimple average\nMortality AUC = 0.923', C['green']),
]

for x, y, w, h, bg, title, desc, tcolor in stage_data:
    # Box with rounded corners
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                  facecolor=bg, edgecolor='#c0c8d0', linewidth=0.8, alpha=0.9))
    # Stage number + title
    ax.text(x + w/2, y + h - 0.3, title, ha='center', va='top', fontsize=11, fontweight='bold', color=tcolor)
    # Description
    ax.text(x + w/2, y + 0.35, desc, ha='center', va='bottom', fontsize=7.8, color=C['slate'], linespacing=1.4)

# Arrows between stages
for x1 in [2.8, 5.8, 8.8]:
    ax.annotate('', xy=(x1 + 0.45, 2.4), xytext=(x1 + 0.05, 2.4),
                arrowprops=dict(arrowstyle='->', color=C['navy'], lw=2.0, connectionstyle='arc3,rad=0'))

# Bottom: mechanism legend
legend_items = [
    (0.5, 0.4, 'Complete', '#b0bec5'), (2.0, 0.4, 'MCAR', '#64b5f6'),
    (3.2, 0.4, 'MNAR Test', C['coral']), (4.6, 0.4, 'MNAR Severity', C['red']),
    (6.2, 0.4, 'Recording Gap', C['purple']), (7.6, 0.4, '+ Indicators', C['orange']),
]
for lx, ly, label, lc in legend_items:
    ax.add_patch(FancyBboxPatch((lx, ly), 0.9, 0.25, boxstyle='round,pad=0.02',
                  facecolor=lc, edgecolor='white', linewidth=0.5, alpha=0.85))
    ax.text(lx + 0.45, ly + 0.125, label, ha='center', fontsize=6.5, color='white' if lc != C['light'] else C['dark'],
            fontweight='bold', va='center')

save(fig, 'fig1_framework.png')

# ================================================================
# FIGURE 2: Recovery Experiment (cleaner design)
# ================================================================
fig, ax = plt.subplots(figsize=(9, 4.5))
vars_labels = ['NIHSS\n($\\beta$=1.12)', 'Troponin\n($\\beta$=0.12)', 'HbA1c\n($\\beta$=0.18)', 'LDL\n($\\beta$=0.11)', 'Aspirin\n($\\beta$=0.04)']
median = [0.080, 0.0026, 0.0008, 0.0000, -0.0004]
mice   = [0.068, 0.0022, 0.0010, 0.0002, 0.0001]
neg1   = [0.094, 0.0045, 0.0005, -0.0007, -0.0007]

x = np.arange(len(vars_labels))
w = 0.22
b1 = ax.bar(x - w, median, w, label='Median', color='#b0bec5', edgecolor='white', lw=0.3)
b2 = ax.bar(x,     mice,   w, label='MICE (Bayesian)', color=C['teal'], edgecolor='white', lw=0.3)
b3 = ax.bar(x + w, neg1,   w, label='$-$1 Flag', color=C['coral'], edgecolor='white', lw=0.3)

ax.set_ylabel('Oracle Recovery Gap (Area Under ROC)', fontweight='bold', color=C['dark'], fontsize=10)
ax.set_title('Oracle Recovery Experiment (MNAR, 30 repeats)', fontweight='bold', color=C['navy'], fontsize=12, pad=10)
ax.set_xticks(x); ax.set_xticklabels(vars_labels, fontsize=9)
ax.axhline(y=0, color=C['dark'], lw=0.5)
ax.set_ylim(-0.015, 0.12)
ax.grid(axis='y', alpha=0.25, lw=0.4)
ax.legend(fontsize=8, framealpha=0.9, edgecolor='#ccc', loc='upper left')

# Value labels on bars > 0.005
for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        if abs(h) > 0.005:
            va = 'bottom' if h > 0 else 'top'
            offset = 0.002 if h > 0 else -0.005
            ax.text(bar.get_x() + bar.get_width()/2, h + offset, f'{h:.3f}',
                    ha='center', fontsize=6.5, fontweight='bold', va=va,
                    color=C['teal'] if abs(h - 0.068) < 0.01 else C['slate'])

# Annotation
ax.annotate('NIHSS dominates:\nstrategy gap = 0.031 AUC',
            xy=(0, 0.094), xytext=(1.6, 0.105),
            arrowprops=dict(arrowstyle='->', color=C['red'], lw=1),
            fontsize=8, color=C['red'], fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', fc='#fff5f5', ec=C['red'], alpha=0.85))

save(fig, 'fig2_controlled_experiment.png')

# ================================================================
# FIGURE 3: Main Results (Nature-style)
# ================================================================
fig, ax = plt.subplots(figsize=(9.5, 4.5))
models = ['LR', 'GBT', 'XGBoost', 'CatBoost', 'TabPFN', 'Ensemble']
x = np.arange(len(models))
w = 0.22

ax.bar(x - w, [0.8906,0.9013,0.9035,0.9064,0,0], w, label='Imputed Only', color='#c8d6e5', edgecolor='white', lw=0.3)
ax.bar(x,     [0,0,0.9105,0.9121,0,0], w, label='Native NaN', color=C['teal'], edgecolor='white', lw=0.3, alpha=0.8)
ind_bars = ax.bar(x + w, [0.9004,0.9050,0.9121,0.9157,0.9214,0.9226], w, label='+ Indicators', color=C['coral'], edgecolor='white', lw=0.3)

ax.set_ylabel('Area Under the ROC Curve (AUC)', fontweight='bold', fontsize=10)
ax.set_title('Mortality Prediction Performance', fontweight='bold', fontsize=12, color=C['navy'], pad=10)
ax.set_xticks(x); ax.set_xticklabels(models, fontsize=10)
ax.set_ylim(0.85, 0.95)
ax.axhline(y=0.8906, linestyle='--', color=C['slate'], alpha=0.4, lw=0.8)
ax.text(5.5, 0.8913, 'Baseline (0.8906)', fontsize=7, color=C['slate'], ha='center')
ax.grid(axis='y', alpha=0.25, lw=0.4)
ax.legend(fontsize=8.5, framealpha=0.9, edgecolor='#ccc', loc='lower right')

# Labels
ps = ['p=0.203','p=0.556','p=0.014','p=0.117','p=0.023','p=0.009']
for i, (bar, p) in enumerate(zip(ind_bars, ps)):
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.002, f'{h:.4f}',
                ha='center', fontsize=7, fontweight='bold', color=C['coral'])
        ax.text(bar.get_x() + bar.get_width()/2, h - 0.013, p, ha='center', fontsize=6.5,
                color='#1a5c2a' if '*' in p else C['slate'], fontweight='bold' if '*' in p else 'normal')

save(fig, 'fig3_main_results.png')

# ================================================================
# FIGURE 4: Decision Tree (clean flow chart)
# ================================================================
fig, ax = plt.subplots(figsize=(9.5, 5.5))
ax.set_xlim(0, 9.5); ax.set_ylim(0, 6); ax.axis('off')
ax.set_title('Imputation Strategy Decision Framework', fontsize=13, fontweight='bold', color=C['navy'], pad=10)

# Main flow using FancyBboxPatch
# Root
ax.add_patch(FancyBboxPatch((3.5, 5.2), 2.5, 0.55, boxstyle='round,pad=0.06',
              facecolor=C['navy'], edgecolor=C['navy'], linewidth=1.2))
ax.text(4.75, 5.475, 'Variable with Missing Values', ha='center', fontsize=10, color='white', fontweight='bold')

# Layer 1: Rate check
ax.plot([4.75, 4.75], [5.2, 4.95], color=C['navy'], lw=1.2)
ax.plot([4.75, 1.5], [4.95, 4.45], color=C['navy'], lw=1.2)
ax.plot([4.75, 8.0], [4.95, 4.45], color=C['navy'], lw=1.2)
ax.text(3.1, 4.85, 'Rate < 5%?', fontsize=8, color=C['slate'])

# Left branch
ax.text(1.0, 4.55, 'YES', fontsize=8, color=C['green'], fontweight='bold')
ax.add_patch(FancyBboxPatch((0.3, 3.9), 2.4, 0.5, boxstyle='round,pad=0.04',
              facecolor='#e8f5e9', edgecolor=C['green'], linewidth=1))
ax.text(1.5, 4.15, 'Median Imputation', ha='center', fontsize=8.5, color=C['green'], fontweight='bold')

# Right branch
ax.text(7.5, 4.55, 'NO', fontsize=8, color=C['red'], fontweight='bold')
ax.plot([8.0, 8.0], [4.45, 4.15], color=C['navy'], lw=1.2)
ax.plot([8.0, 6.5], [4.15, 3.7], color=C['navy'], lw=1.2)
ax.plot([8.0, 9.5], [4.15, 3.7], color=C['navy'], lw=1.2)
ax.text(8.0, 4.25, 'Type?', fontsize=8, color=C['slate'])

# Binary
ax.text(6.8, 3.8, 'Binary/Cat.', fontsize=7.5, color=C['purple'], ha='center', fontweight='bold')
ax.add_patch(FancyBboxPatch((5.5, 3.15), 2.0, 0.5, boxstyle='round,pad=0.04',
              facecolor='#f3e8ff', edgecolor=C['purple'], linewidth=1))
ax.text(6.5, 3.4, '-1 Explicit Unknown', ha='center', fontsize=8, color=C['purple'], fontweight='bold')

# Continuous
ax.text(8.8, 3.8, 'Cont./Ord.', fontsize=7.5, color=C['coral'], ha='center', fontweight='bold')
ax.plot([9.5, 9.5], [3.7, 3.4], color=C['navy'], lw=1.2)
ax.plot([9.5, 9.0], [3.4, 3.0], color=C['navy'], lw=1.2)
ax.plot([9.5, 10.0], [3.4, 3.0], color=C['navy'], lw=1.2)
ax.text(9.5, 3.48, '$|\\beta|>0.15$?', fontsize=7.5, color=C['slate'], ha='center')

ax.text(8.8, 3.08, 'YES', fontsize=7.5, color=C['red'], fontweight='bold')
ax.text(9.9, 3.08, 'NO', fontsize=7.5, color=C['green'], fontweight='bold')

ax.add_patch(FancyBboxPatch((8.2, 2.4), 2.2, 0.5, boxstyle='round,pad=0.04',
              facecolor='#fdf2ec', edgecolor=C['coral'], linewidth=1))
ax.text(9.3, 2.65, 'MICE / RF Predict', ha='center', fontsize=8, color=C['coral'], fontweight='bold')
ax.add_patch(FancyBboxPatch((9.6, 2.4), 1.6, 0.5, boxstyle='round,pad=0.04',
              facecolor=C['light'], edgecolor=C['slate'], linewidth=1))
ax.text(10.4, 2.65, 'Median/-1', ha='center', fontsize=8, color=C['slate'])

# Principles box at bottom
ax.add_patch(FancyBboxPatch((0.3, 0.3), 9.0, 1.9, boxstyle='round,pad=0.08',
              facecolor='white', edgecolor='#d0d5dd', linewidth=0.8))
ax.text(0.6, 2.0, 'Decision Principles', fontsize=10, fontweight='bold', color=C['navy'])
rules = [
    '1. Rate < 5% + MCAR → Median (strategy choice inconsequential at low rates)',
    '2. Binary/Categorical + MNAR/Recording Gap → -1 Explicit Unknown (preserves missingness signal without imputation bias)',
    '3. Continuous/Ordinal + MNAR + Strong Predictor ($|\\beta|>0.15$) → MICE (Bayesian Ridge for continuous, RF for ordinal)',
    '4. Continuous/Ordinal + MNAR + Weak Predictor ($|\\beta|\\leq 0.15$) → Median or -1 Flag (MICE benefit negligible)',
    '5. Rate > 40% → -1 Flag (MICE unreliable under extreme missingness; MAR assumption violated)',
]
for i, r in enumerate(rules):
    ax.text(0.6, 1.65 - i*0.28, r, fontsize=8, color=C['dark'])

save(fig, 'fig4_decision_tree.png')

# ================================================================
# FIGURE 5: Dual Feature Importance
# ================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5))

# LR
feats1 = ['NIHSS', 'TIA prot.', 'Age', 'Hemorrhage', 'NIHSS miss',
          'Lipid miss', 'HbA1c miss', 'Male', 'LOS', 'Trop miss']
vals1 = [1.124, -0.903, 0.683, 0.418, 0.403, -0.372, 0.177, 0.148, -0.127, -0.119]
c1 = [C['coral'] if 'miss' in f.lower() else C['navy'] for f in feats1]
ax1.barh(range(len(feats1)), vals1, color=c1, edgecolor='white', lw=0.3, height=0.65)
ax1.set_yticks(range(len(feats1))); ax1.set_yticklabels(feats1, fontsize=8.5)
ax1.set_xlabel('Standardized $\\beta$', fontsize=10, color=C['dark'])
ax1.set_title('Linear (Logistic Regression)', fontsize=11, fontweight='bold', color=C['navy'])
ax1.axvline(0, color=C['dark'], lw=0.4)
ax1.grid(axis='x', alpha=0.2, lw=0.4)

# SHAP
feats2 = ['NIHSS', 'Age', 'Hemorrhage', 'TIA', 'Lipid miss',
          'LOS', 'Glucose', 'NIHSS miss', 'Systolic', 'HbA1c miss']
vals2 = [1.191, 0.482, 0.306, 0.239, 0.202, 0.182, 0.170, 0.144, 0.125, 0.081]
c2 = [C['coral'] if 'miss' in f.lower() else C['navy'] for f in feats2]
ax2.barh(range(len(feats2)), vals2, color=c2, edgecolor='white', lw=0.3, height=0.65)
ax2.set_yticks(range(len(feats2))); ax2.set_yticklabels(feats2, fontsize=8.5)
ax2.set_xlabel('Mean |SHAP|', fontsize=10, color=C['dark'])
ax2.set_title('Non-linear (XGBoost SHAP)', fontsize=11, fontweight='bold', color=C['navy'])
ax2.grid(axis='x', alpha=0.2, lw=0.4)

fig.suptitle('Feature Importance: Clinical vs. Missingness Indicators', fontsize=13, fontweight='bold', color=C['navy'], y=1.01)
save(fig, 'fig5_feature_importance.png')

# ================================================================
# FIGURE 6: Heatmap
# ================================================================
fig, ax = plt.subplots(figsize=(8, 4))
strats = ['Median', 'MICE', '-1 Flag', 'Zero']
vars_h = ['NIHSS', 'Troponin', 'HbA1c', 'LDL', 'Aspirin']
gaps = np.array([[0.080,0.068,0.094,0.090],[0.003,0.002,0.005,0.003],
                  [0.001,0.001,0.001,0.001],[0.000,0.000,-0.001,-0.001],
                  [-0.000,0.000,-0.001,-0.000]])

im = ax.imshow(gaps, cmap='RdYlGn_r', aspect='auto', vmin=-0.005, vmax=0.1)
ax.set_xticks(range(4)); ax.set_xticklabels(strats, fontsize=10)
ax.set_yticks(range(5)); ax.set_yticklabels(vars_h, fontsize=10)
ax.set_title('Recovery Gap Heatmap (MNAR)', fontsize=12, fontweight='bold', color=C['navy'], pad=10)

for i in range(5):
    for j in range(4):
        v = gaps[i,j]
        ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=9,
                color='white' if abs(v)>0.04 else C['dark'],
                fontweight='bold' if v == gaps[i].min() else 'normal')
    ax.add_patch(plt.Rectangle((np.argmin(gaps[i])-0.5, i-0.5), 1, 1, fill=False, edgecolor=C['green'], lw=2.5))

cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
cbar.set_label('Recovery Gap', fontsize=9)
cbar.ax.tick_params(labelsize=8)
save(fig, 'fig6_heatmap.png')

# ================================================================
# FIGURE 7: Missingness Distribution
# ================================================================
fig, ax = plt.subplots(figsize=(9, 4.5))
vnames = ['Age','Sex','Stroke','LOS','Systolic','Glucose','LDL','HbA1c',
          'NIHSS','Troponin','Aspirin','HTN','Lipid','Diabetes','Depress']
vrates = [0,0,0,0,0.2,0.8,9.6,42.9,4.7,8.8,61.6,29.9,49.5,40.7,77.4]
vcolors = ['#b0bec5']*4 + ['#64b5f6']*2 + [C['coral']]*2 + [C['red']] + [C['coral']] + [C['purple']]*5

ax.barh(vnames, vrates, color=vcolors, edgecolor='white', lw=0.3, height=0.7)
ax.set_xlabel('Missingness Rate (%)', fontsize=10, fontweight='bold', color=C['dark'])
ax.set_title('Variable-Level Missingness Characterization', fontsize=12, fontweight='bold', color=C['navy'], pad=10)
ax.set_xlim(0, 85)
ax.grid(axis='x', alpha=0.2, lw=0.4)

# Legend
leg = [mpatches.Patch(color='#b0bec5', label='Complete (0%)'),
       mpatches.Patch(color='#64b5f6', label='MCAR (<2%)'),
       mpatches.Patch(color=C['coral'], label='MNAR Test'),
       mpatches.Patch(color=C['red'], label='MNAR Severity'),
       mpatches.Patch(color=C['purple'], label='Recording Gap')]
ax.legend(handles=leg, fontsize=7.5, loc='lower right', framealpha=0.9, edgecolor='#ccc', ncol=2)
save(fig, 'fig7_missingness_distribution.png')

print('All SCI-level figures generated.')
