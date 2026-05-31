"""Generate all professional figures for the final paper."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os

os.makedirs('paper/figures', exist_ok=True)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

# Color schemes
C = {
    'navy': '#1B2A4A', 'teal': '#0D9488', 'orange': '#EA580C',
    'green': '#059669', 'red': '#DC2626', 'gray': '#64748B', 'purple': '#7C3AED',
    'light_blue': '#DBEAFE', 'light_orange': '#FFF7ED',
    'light_green': '#ECFDF5', 'light_gray': '#F1F5F9',
    'white': '#FFFFFF', 'black': '#1E293B',
}

def save(fig, name):
    fig.savefig(f'paper/figures/{name}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  {name} saved')

# ============================================================
# FIGURE 1: Framework Overview (Architecture Diagram)
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(12, 6))
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis('off')
ax.set_title('Per-Variable Adaptive Missingness Encoding Framework', fontsize=16, fontweight='bold', color=C['navy'], pad=15)

# Stage 1: Raw Data
ax.add_patch(plt.Rectangle((0.3, 0.5), 2.0, 5.0, fill=True, facecolor=C['light_gray'], edgecolor=C['gray'], linewidth=1.5, alpha=0.5))
ax.text(1.3, 3.0, 'Raw EHR Data\n(N=1,731)', ha='center', fontsize=10, fontweight='bold', color=C['black'])
ax.text(1.3, 1.5, '9 structured\n+ 7 auxiliary', ha='center', fontsize=8, color=C['gray'])

# Arrow
ax.annotate('', xy=(3.0, 3.0), xytext=(2.5, 3.0),
            arrowprops=dict(arrowstyle='->', color=C['navy'], lw=2))

# Stage 2: Per-Variable Classification
ax.add_patch(plt.Rectangle((3.2, 0.5), 2.5, 5.0, fill=True, facecolor=C['light_blue'], edgecolor=C['navy'], linewidth=1.5, alpha=0.3))
ax.text(4.45, 5.0, 'Per-Variable\nClassification', ha='center', fontsize=10, fontweight='bold', color=C['navy'])

# Variable type boxes
types = [('Continuous\nComplete', 4.0, '#059669'), ('Continuous\nLow-Miss', 3.4, '#0D9488'),
         ('Continuous\nMNAR', 2.8, '#EA580C'), ('Ordinal\nMNAR', 2.2, '#DC2626'),
         ('Binary\nMNAR', 1.6, '#7C3AED'), ('Binary\nRecording', 1.0, '#6366F1')]
for label, y, color in types:
    ax.add_patch(plt.Rectangle((3.5, y-0.3), 1.8, 0.6, fill=True, facecolor=color, edgecolor='white', linewidth=1, alpha=0.15))
    ax.text(4.4, y, label, ha='center', fontsize=7, color=color, fontweight='bold')

# Arrow
ax.annotate('', xy=(6.5, 3.0), xytext=(5.9, 3.0),
            arrowprops=dict(arrowstyle='->', color=C['navy'], lw=2))

# Stage 3: Adaptive Imputation
ax.add_patch(plt.Rectangle((6.7, 0.5), 2.5, 5.0, fill=True, facecolor=C['light_orange'], edgecolor=C['orange'], linewidth=1.5, alpha=0.3))
ax.text(7.95, 5.0, 'Adaptive Imputation\nEngine', ha='center', fontsize=10, fontweight='bold', color=C['orange'])

methods = [('MICE\n(Bayesian Ridge)', 4.2, C['orange']), ('-1 Explicit\nUnknown', 3.3, C['orange']),
           ('Clinical Model\n(RF predict)', 2.4, C['orange']), ('Median\nImputation', 1.5, C['orange'])]
for label, y, color in methods:
    ax.add_patch(plt.Rectangle((7.0, y-0.35), 1.9, 0.7, fill=True, facecolor='white', edgecolor=color, linewidth=1))
    ax.text(7.95, y, label, ha='center', fontsize=7.5, color=color)

# Arrow
ax.annotate('', xy=(10.0, 3.0), xytext=(9.4, 3.0),
            arrowprops=dict(arrowstyle='->', color=C['navy'], lw=2))

# Stage 4: Prediction
ax.add_patch(plt.Rectangle((10.2, 0.5), 2.0, 5.0, fill=True, facecolor=C['light_green'], edgecolor=C['green'], linewidth=1.5, alpha=0.3))
ax.text(11.2, 4.5, 'Multi-Model\nEnsemble', ha='center', fontsize=10, fontweight='bold', color=C['green'])
ax.text(11.2, 3.5, 'LR + GBT +\nXGB + CatBoost\n+ TabPFN', ha='center', fontsize=8, color=C['gray'])
ax.text(11.2, 1.8, 'Mortality\nPrediction', ha='center', fontsize=9, fontweight='bold', color=C['red'])

# Bottom labels
ax.text(1.3, 6.2, 'Stage 1', ha='center', fontsize=9, color=C['gray'], style='italic')
ax.text(4.45, 6.2, 'Stage 2', ha='center', fontsize=9, color=C['gray'], style='italic')
ax.text(7.95, 6.2, 'Stage 3', ha='center', fontsize=9, color=C['gray'], style='italic')
ax.text(11.2, 6.2, 'Stage 4', ha='center', fontsize=9, color=C['gray'], style='italic')

save(fig, 'fig1_framework.png')

# ============================================================
# FIGURE 2: Controlled Experiment - Recovery Gap by Variable
# ============================================================
fig, ax = plt.subplots(figsize=(11, 5.5))
variables = ['NIHSS\n(ordinal)', 'Troponin\n(binary)', 'HbA1c\n(continuous)', 'Aspirin\n(binary)', 'LDL\n(continuous)']
median_gaps = [0.080, 0.0026, 0.0008, -0.0004, 0.0000]
mice_gaps = [0.068, 0.0022, 0.0010, 0.0001, 0.0002]
neg1_gaps = [0.094, 0.0045, 0.0005, -0.0007, -0.0007]

x = np.arange(len(variables))
width = 0.25
bars1 = ax.bar(x - width, median_gaps, width, label='Median Imputation', color='#94A3B8', edgecolor='#475569', linewidth=0.8)
bars2 = ax.bar(x, mice_gaps, width, label='MICE (Bayesian Ridge)', color=C['teal'], edgecolor='#0F766E', linewidth=0.8)
bars3 = ax.bar(x + width, neg1_gaps, width, label='-1 Explicit Unknown', color=C['orange'], edgecolor='#C2410C', linewidth=0.8)

ax.set_ylabel('Oracle Recovery Gap (AUC)', fontsize=12, fontweight='bold')
ax.set_title('Controlled Experiment: Imputation Strategy Recovery Performance\n(MNAR, 30 repeats, lower gap = better)', fontsize=14, fontweight='bold', color=C['navy'])
ax.set_xticks(x); ax.set_xticklabels(variables, fontsize=10)
ax.legend(fontsize=10, loc='upper left', framealpha=0.9)
ax.axhline(y=0, color='black', linewidth=0.5, linestyle='-')
ax.set_ylim(-0.01, 0.12)

# Add value labels
for bar in bars1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f'{h:.3f}', ha='center', fontsize=8, fontweight='bold')
for bar in bars2:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f'{h:.3f}', ha='center', fontsize=8, fontweight='bold', color=C['teal'])

# Highlight NIHSS
ax.annotate('NIHSS dominates:\nimputation strategy\nmatters most for the\nstrongest predictor',
            xy=(0, 0.08), xytext=(1.5, 0.10),
            arrowprops=dict(arrowstyle='->', color=C['red'], lw=1.5),
            fontsize=9, color=C['red'], fontweight='bold')

save(fig, 'fig2_controlled_experiment.png')

# ============================================================
# FIGURE 3: Main Results Comparison (all models)
# ============================================================
fig, ax = plt.subplots(figsize=(12, 5.5))
models = ['LR', 'GBT', 'XGBoost', 'CatBoost', 'TabPFN', 'Ensemble']
# ERM baseline
erm_aucs = [0.8906, 0.9013, 0.9035, 0.9064, np.nan, np.nan]
# With indicators
ind_aucs = [0.9004, 0.9050, 0.9121, 0.9157, 0.9214, 0.9226]
# Native NaN
nat_aucs = [np.nan, np.nan, 0.9105, 0.9121, np.nan, np.nan]

x = np.arange(len(models))
width = 0.25
bars1 = ax.bar(x - width, [0.8906, 0.9013, 0.9035, 0.9064, 0, 0], width, label='Baseline (Imputed only)', color='#CBD5E1', edgecolor='#94A3B8')
bars2 = ax.bar(x, [0, 0, 0.9105, 0.9121, 0, 0], width, label='Native NaN Handling', color=C['teal'], edgecolor='#0F766E', alpha=0.7)
bars3 = ax.bar(x + width, [0.9004, 0.9050, 0.9121, 0.9157, 0.9214, 0.9226], width, label='+ Missingness Indicators', color=C['orange'], edgecolor='#C2410C')

ax.set_ylabel('AUC (5-fold CV)', fontsize=12, fontweight='bold')
ax.set_title('Mortality Prediction Performance Across Model Classes', fontsize=14, fontweight='bold', color=C['navy'])
ax.set_xticks(x); ax.set_xticklabels(models, fontsize=11)
ax.legend(fontsize=10, loc='lower right', framealpha=0.9)
ax.set_ylim(0.85, 0.95)
ax.axhline(y=0.8906, linestyle='--', color='gray', alpha=0.5, linewidth=1)
ax.text(5.5, 0.8915, 'ERM-Median baseline', fontsize=8, color='gray')

# Add p-values
p_values = ['p=0.203', 'p=0.556', 'p=0.014*', 'p=0.117', 'p=0.023*', 'p=0.009**']
for i, (p, bar) in enumerate(zip(p_values, bars3)):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.015, p, ha='center', fontsize=7,
            color='darkgreen' if '*' in p else C['gray'], fontweight='bold')

for bar in bars3:
    h = bar.get_height()
    if h > 0:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_y() + h + 0.003, f'{h:.4f}', ha='center', fontsize=8, fontweight='bold')

save(fig, 'fig3_main_results.png')

# ============================================================
# FIGURE 4: Per-Variable Imputation Strategy Decision Tree
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))
ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis('off')
ax.set_title('Per-Variable Imputation Strategy Decision Framework', fontsize=15, fontweight='bold', color=C['navy'], pad=20)

# Root node
ax.add_patch(plt.Rectangle((4.0, 6.5), 2.0, 0.8, fill=True, facecolor=C['navy'], edgecolor=C['navy'], linewidth=2))
ax.text(5.0, 6.9, 'Variable with\nmissing values', ha='center', fontsize=9, color='white', fontweight='bold')

# Split 1
ax.plot([5.0, 5.0], [6.5, 6.0], color=C['navy'], lw=2)
ax.plot([5.0, 2.0], [6.0, 5.5], color=C['navy'], lw=2)
ax.plot([5.0, 8.0], [6.0, 5.5], color=C['navy'], lw=2)
ax.text(5.0, 6.2, 'Missing rate?', ha='center', fontsize=8, color=C['gray'], style='italic')

# Left branch: Low missing
ax.text(3.5, 5.7, '< 5%', fontsize=9, color=C['green'], fontweight='bold')
ax.add_patch(plt.Rectangle((1.2, 4.8), 1.6, 0.6, fill=True, facecolor=C['light_green'], edgecolor=C['green'], linewidth=1.5))
ax.text(2.0, 5.1, 'Median\nImputation', ha='center', fontsize=8, color=C['green'])

# Right branch: High missing
ax.text(6.5, 5.7, '>= 5%', fontsize=9, color=C['red'], fontweight='bold')
ax.plot([8.0, 8.0], [5.5, 5.0], color=C['navy'], lw=1.5)
ax.plot([8.0, 6.5], [5.0, 4.5], color=C['navy'], lw=1.5)
ax.plot([8.0, 9.5], [5.0, 4.5], color=C['navy'], lw=1.5)
ax.text(8.0, 5.2, 'Data type?', ha='center', fontsize=8, color=C['gray'], style='italic')

# Right-left: Binary
ax.text(7.2, 4.7, 'Binary/', fontsize=8, color=C['purple'])
ax.text(7.2, 4.5, 'Categorical', fontsize=8, color=C['purple'])
ax.add_patch(plt.Rectangle((6.0, 3.8), 1.4, 0.6, fill=True, facecolor='#F3E8FF', edgecolor='#7C3AED', linewidth=1.5))
ax.text(6.7, 4.1, '-1 Explicit\nUnknown', ha='center', fontsize=8, color='#7C3AED')

# Right-right: Continuous
ax.text(8.7, 4.7, 'Continuous/', fontsize=8, color=C['orange'])
ax.text(8.7, 4.5, 'Ordinal', fontsize=8, color=C['orange'])
ax.plot([9.5, 9.5], [4.5, 4.0], color=C['navy'], lw=1.5)
ax.plot([9.5, 9.0], [4.0, 3.5], color=C['navy'], lw=1.5)
ax.plot([9.5, 10.0], [4.0, 3.5], color=C['navy'], lw=1.5)

ax.text(9.5, 4.2, 'Strong\npredictor?', ha='center', fontsize=8, color=C['gray'], style='italic')
ax.text(9.2, 3.7, 'Yes', fontsize=8, color=C['red'])
ax.text(9.8, 3.7, 'No', fontsize=8, color=C['green'])

ax.add_patch(plt.Rectangle((8.5, 2.8), 1.0, 0.6, fill=True, facecolor=C['light_orange'], edgecolor=C['orange'], linewidth=1.5))
ax.text(9.0, 3.1, 'MICE\n(Bayesian)', ha='center', fontsize=7, color=C['orange'])
ax.add_patch(plt.Rectangle((9.5, 2.8), 1.0, 0.6, fill=True, facecolor=C['light_gray'], edgecolor=C['gray'], linewidth=1.5))
ax.text(10.0, 3.1, 'Median\nor -1', ha='center', fontsize=7, color=C['gray'])

# Legend box
ax.add_patch(plt.Rectangle((0.5, 1.0), 4.0, 2.0, fill=True, facecolor='white', edgecolor=C['gray'], linewidth=1))
ax.text(0.7, 2.7, 'Key Principle:', fontsize=10, fontweight='bold', color=C['navy'])
ax.text(0.7, 2.3, '1. Strong predictor + MNAR → MICE', fontsize=8, color=C['black'])
ax.text(0.7, 2.0, '2. Binary/Categorical MNAR → -1 flag', fontsize=8, color=C['black'])
ax.text(0.7, 1.7, '3. Low missing rate → Median suffices', fontsize=8, color=C['black'])
ax.text(0.7, 1.4, '4. Complete variables → No imputation', fontsize=8, color=C['black'])

save(fig, 'fig4_decision_tree.png')

# ============================================================
# FIGURE 5: Feature Importance (Combined LR + SHAP)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left: LR coefficients
features_lr = ['NIHSS score', 'TIA (protective)', 'Age', 'Hemorrhage', 'NIHSS missing',
               'Hyperlipid. missing', 'HbA1c missing', 'Male', 'LOS', 'Troponin missing']
coefs = [1.124, -0.903, 0.683, 0.418, 0.403, -0.372, 0.177, 0.148, -0.127, -0.119]
colors_lr = [C['orange'] if 'missing' in f.lower() else C['navy'] for f in features_lr]
ax1.barh(range(len(features_lr)), coefs, color=colors_lr, edgecolor='white', linewidth=0.5)
ax1.set_yticks(range(len(features_lr))); ax1.set_yticklabels(features_lr, fontsize=8)
ax1.set_xlabel('Logistic Regression Coefficient', fontsize=10)
ax1.set_title('Linear Effect (LR)', fontsize=12, fontweight='bold', color=C['navy'])
ax1.axvline(x=0, color='black', linewidth=0.5)
legend1 = [mpatches.Patch(color=C['navy'], label='Clinical feature'),
           mpatches.Patch(color=C['orange'], label='Missingness indicator')]
ax1.legend(handles=legend1, fontsize=8, loc='lower right')

# Right: SHAP importance
features_shap = ['NIHSS score', 'Age', 'Hemorrhage', 'TIA', 'Hyperlipid. miss',
                 'Length of Stay', 'Blood Glucose', 'NIHSS missing', 'Systolic BP', 'HbA1c missing']
shap_vals = [1.191, 0.482, 0.306, 0.239, 0.202, 0.182, 0.170, 0.144, 0.125, 0.081]
colors_sh = [C['orange'] if 'missing' in f.lower() else C['navy'] for f in features_shap]
ax2.barh(range(len(features_shap)), shap_vals, color=colors_sh, edgecolor='white', linewidth=0.5)
ax2.set_yticks(range(len(features_shap))); ax2.set_yticklabels(features_shap, fontsize=8)
ax2.set_xlabel('Mean |SHAP| Value (XGBoost)', fontsize=10)
ax2.set_title('Non-linear Effect (SHAP)', fontsize=12, fontweight='bold', color=C['navy'])
legend2 = [mpatches.Patch(color=C['navy'], label='Clinical feature'),
           mpatches.Patch(color=C['orange'], label='Missingness indicator')]
ax2.legend(handles=legend2, fontsize=8, loc='lower right')

fig.suptitle('Feature Importance: Clinical vs. Missingness Indicators', fontsize=14, fontweight='bold', y=1.01)
save(fig, 'fig5_feature_importance.png')

# ============================================================
# FIGURE 6: Controlled Experiment - Strategy Comparison Heatmap
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5))
strategies = ['Median', 'MICE', '-1 Flag', 'Zero Flag']
variables = ['NIHSS', 'Troponin', 'HbA1c', 'LDL', 'Aspirin']
# Recovery gaps (MNAR, lower = better)
gaps = np.array([
    [0.080, 0.068, 0.094, 0.090],  # NIHSS
    [0.003, 0.002, 0.005, 0.003],  # Troponin
    [0.001, 0.001, 0.001, 0.001],  # HbA1c
    [0.000, 0.000, -0.001, -0.001], # LDL
    [-0.000, 0.000, -0.001, -0.000], # Aspirin
])

im = ax.imshow(gaps, cmap='RdYlGn_r', aspect='auto', vmin=-0.005, vmax=0.1)
ax.set_xticks(range(len(strategies))); ax.set_xticklabels(strategies, fontsize=11)
ax.set_yticks(range(len(variables))); ax.set_yticklabels(variables, fontsize=11)
ax.set_title('Recovery Gap Heatmap (MNAR, lower = better)', fontsize=13, fontweight='bold', color=C['navy'])

# Annotate cells
for i in range(len(variables)):
    for j in range(len(strategies)):
        val = gaps[i, j]
        color = 'white' if abs(val) > 0.04 else 'black'
        weight = 'bold' if val == gaps[i].min() else 'normal'
        ax.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=9, color=color, fontweight=weight)

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Oracle AUC Recovery Gap', fontsize=10)

# Mark best per row
for i in range(len(variables)):
    best_j = np.argmin(gaps[i])
    ax.add_patch(plt.Rectangle((best_j-0.5, i-0.5), 1, 1, fill=False, edgecolor=C['green'], linewidth=3))

ax.text(4.5, -0.7, 'Green boxes = Best strategy per variable', fontsize=8, color=C['green'], fontstyle='italic')
save(fig, 'fig6_heatmap.png')

# ============================================================
# FIGURE 7: Missingness Mechanism Distribution
# ============================================================
fig, ax = plt.subplots(figsize=(10, 5.5))
variables_all = ['Age', 'Sex', 'Stroke Type', 'LOS', 'Systolic BP', 'Glucose', 'LDL', 'HbA1c',
                 'NIHSS', 'Troponin', 'Aspirin', 'HTN Meds', 'Hyperlipid.', 'Diabetes', 'Depression']
miss_rates = [0, 0, 0, 0, 0.2, 0.8, 9.6, 42.9, 4.7, 8.8, 61.6, 29.9, 49.5, 40.7, 77.4]
mech_types = ['Complete', 'Complete', 'Complete', 'Complete', 'MCAR', 'MCAR',
              'MNAR (test)', 'MNAR (test)', 'MNAR (severity)', 'MNAR (test)',
              'Recording gap', 'Recording gap', 'Recording gap', 'Recording gap', 'Recording gap']
colors_m = ['#94A3B8', '#94A3B8', '#94A3B8', '#94A3B8', '#60A5FA', '#60A5FA',
            C['orange'], C['orange'], C['red'], C['orange'],
            '#7C3AED', '#7C3AED', '#7C3AED', '#7C3AED', '#7C3AED']

bars = ax.barh(variables_all, miss_rates, color=colors_m, edgecolor='white', linewidth=0.5)
ax.set_xlabel('Missingness Rate (%)', fontsize=12)
ax.set_title('Variable-Level Missingness Characterization', fontsize=14, fontweight='bold', color=C['navy'])

# Add mechanism labels
for i, (bar, mech) in enumerate(zip(bars, mech_types)):
    if 'Recording' in mech:
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, mech, fontsize=7, color='#7C3AED', fontweight='bold', va='center')
    elif 'MNAR' in mech:
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, mech, fontsize=7, color=C['orange'], fontweight='bold', va='center')
    elif mech != 'Complete':
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, mech, fontsize=7, color='#60A5FA', va='center')

legend = [mpatches.Patch(color='#94A3B8', label='Complete (no missing)'),
          mpatches.Patch(color='#60A5FA', label='MCAR (<2%)'),
          mpatches.Patch(color=C['orange'], label='MNAR (test not ordered)'),
          mpatches.Patch(color=C['red'], label='MNAR (severity-dependent)'),
          mpatches.Patch(color='#7C3AED', label='Recording gap (documentation)')]
ax.legend(handles=legend, fontsize=9, loc='lower right', framealpha=0.9)
ax.set_xlim(0, 90)
save(fig, 'fig7_missingness_distribution.png')

print('\nAll 7 figures generated successfully!')
