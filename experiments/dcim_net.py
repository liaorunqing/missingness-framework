"""DCIM-Net: Dual-Channel Informative Missingness Network."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score


class MissingnessPatternEncoder(nn.Module):
    """Encodes the 9-dimensional missingness pattern into a latent vector.

    Uses separate type embeddings for comorbidity vs lab missingness.
    """
    def __init__(self, n_comorb=5, n_lab=4, d_embed=8, d_model=32, n_heads=4,
                 n_layers=2, use_type_emb=True):
        super().__init__()
        self.n_comorb = n_comorb
        self.n_lab = n_lab
        self.total = n_comorb + n_lab
        self.use_type_emb = use_type_emb

        self.indicator_embed = nn.Linear(1, d_embed, bias=False)

        if use_type_emb:
            self.type_embed = nn.Embedding(2, d_embed)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_embed, nhead=n_heads,
            dim_feedforward=d_embed * 4,
            dropout=0.1, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.proj = nn.Sequential(
            nn.Linear(d_embed * self.total, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, M_comorb, M_lab):
        B = M_comorb.shape[0]
        seq = torch.cat([M_comorb, M_lab], dim=1)  # (B, 9)
        seq_unsq = seq.unsqueeze(-1)  # (B, 9, 1)
        x = self.indicator_embed(seq_unsq)  # (B, 9, d_embed)

        if self.use_type_emb:
            type_ids = torch.cat([
                torch.zeros(self.n_comorb, dtype=torch.long),
                torch.ones(self.n_lab, dtype=torch.long)
            ]).to(M_comorb.device)
            type_emb = self.type_embed(type_ids).unsqueeze(0).expand(B, -1, -1)
            x = x + type_emb

        x = self.transformer(x)
        x = x.reshape(B, -1)
        z_miss = self.proj(x)
        return z_miss


class ValueEncoder(nn.Module):
    """Encodes the observed/imputed structured clinical features."""
    def __init__(self, d_input, d_hidden=64, d_model=32, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_input, d_hidden),
            nn.BatchNorm1d(d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x):
        return self.mlp(x)


class CrossAttentionFusion(nn.Module):
    """Cross-attention: z_obs attends to z_miss."""
    def __init__(self, d_model=32, n_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=0.1, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, z_obs, z_miss):
        """
        Args:
            z_obs: (B, d_model)
            z_miss: (B, d_model)
        Returns:
            z_fused: (B, d_model)
        """
        # Cross-attention: z_obs as query, z_miss as key/value
        z_obs_3d = z_obs.unsqueeze(1)   # (B, 1, d_model)
        z_miss_3d = z_miss.unsqueeze(1)  # (B, 1, d_model)

        attn_out, attn_weights = self.cross_attn(z_obs_3d, z_miss_3d, z_miss_3d)
        attn_out = attn_out.squeeze(1)   # (B, d_model)

        # Residual + norm
        z = self.norm(z_obs + attn_out)

        # FFN
        ffn_out = self.ffn(z)
        z = self.norm2(z + ffn_out)

        return z, attn_weights


class DCIMNet(nn.Module):
    """Dual-Channel Informative Missingness Network."""

    def __init__(self, d_input=9, n_comorb=5, n_lab=4,
                 d_embed=8, d_model=32, n_heads=4, n_miss_layers=2,
                 n_tasks=2, n_classes_task=None, dropout=0.1,
                 use_type_emb=True, use_cross_attn=True):
        super().__init__()
        self.d_model = d_model
        self.use_cross_attn = use_cross_attn
        if n_classes_task is None:
            n_classes_task = [2, 5]

        self.value_encoder = ValueEncoder(d_input, d_hidden=64, d_model=d_model, dropout=dropout)
        self.miss_encoder = MissingnessPatternEncoder(
            n_comorb=n_comorb, n_lab=n_lab, d_embed=d_embed,
            d_model=d_model, n_heads=n_heads, n_layers=n_miss_layers,
            use_type_emb=use_type_emb,
        )

        if use_cross_attn:
            self.fusion = CrossAttentionFusion(d_model=d_model, n_heads=n_heads)

        self.task_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, nc),
            ) for nc in n_classes_task
        ])

        self.n_tasks = n_tasks

    def forward(self, X_struct, M_comorb, M_lab, task_idx=0):
        z_obs = self.value_encoder(X_struct)
        z_miss = self.miss_encoder(M_comorb, M_lab)

        if self.use_cross_attn:
            z_fused, attn_weights = self.fusion(z_obs, z_miss)
        else:
            z_fused = z_obs + z_miss
            attn_weights = None

        logits = self.task_heads[task_idx](z_fused)
        return logits, z_fused, attn_weights

    def get_z_miss(self, M_comorb, M_lab):
        """Get missingness-only representation (for contrastive loss)."""
        return self.miss_encoder(M_comorb, M_lab)

    def get_z_obs(self, X_struct):
        """Get observation-only representation (for contrastive loss)."""
        return self.value_encoder(X_struct)


def contrastive_loss(z_obs, z_miss, temperature=0.1):
    """InfoNCE loss: align z_obs with its own z_miss, separate from others."""
    B = z_obs.shape[0]
    z_obs = F.normalize(z_obs, dim=1)
    z_miss = F.normalize(z_miss, dim=1)

    # Similarity matrix
    sim = torch.matmul(z_obs, z_miss.T) / temperature  # (B, B)
    labels = torch.arange(B, device=z_obs.device)
    loss = F.cross_entropy(sim, labels)
    return loss


def train_dcim_net(model, X_train, M_comorb_train, M_lab_train,
                   y_mortality_train, y_discharge_train,
                   X_val, M_comorb_val, M_lab_val,
                   y_mortality_val, y_discharge_val,
                   epochs=200, batch_size=64, lr=1e-3, weight_decay=1e-4,
                   lambda_contrast=0.1, patience=30, device='cpu', verbose=True):
    """Train DCIM-Net with multi-task + contrastive loss."""

    model = model.to(device)

    # Prepare data
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    Mc_train_t = torch.tensor(M_comorb_train, dtype=torch.float32)
    Ml_train_t = torch.tensor(M_lab_train, dtype=torch.float32)
    y_mort_train_t = torch.tensor(y_mortality_train, dtype=torch.long)
    y_disc_train_t = torch.tensor(y_discharge_train, dtype=torch.long)

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    Mc_val_t = torch.tensor(M_comorb_val, dtype=torch.float32)
    Ml_val_t = torch.tensor(M_lab_val, dtype=torch.float32)
    y_mort_val_t = torch.tensor(y_mortality_val, dtype=torch.long)

    dataset = TensorDataset(X_train_t, Mc_train_t, Ml_train_t, y_mort_train_t, y_disc_train_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_auc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for X_b, Mc_b, Ml_b, y_m_b, y_d_b in loader:
            X_b, Mc_b, Ml_b = X_b.to(device), Mc_b.to(device), Ml_b.to(device)
            y_m_b, y_d_b = y_m_b.to(device), y_d_b.to(device)

            optimizer.zero_grad()

            # Task 0: Mortality prediction
            logits_m, z_fused, _ = model(X_b, Mc_b, Ml_b, task_idx=0)
            loss_m = F.cross_entropy(logits_m, y_m_b)

            # Task 1: Discharge prediction
            logits_d, _, _ = model(X_b, Mc_b, Ml_b, task_idx=1)
            loss_d = F.cross_entropy(logits_d, y_d_b)

            # Contrastive loss
            z_obs = model.get_z_obs(X_b)
            z_miss = model.get_z_miss(Mc_b, Ml_b)
            loss_contrast = contrastive_loss(z_obs, z_miss)

            # Total loss
            loss = loss_m + 0.5 * loss_d + lambda_contrast * loss_contrast
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            X_val_d = X_val_t.to(device)
            Mc_val_d = Mc_val_t.to(device)
            Ml_val_d = Ml_val_t.to(device)

            logits_val, _, _ = model(X_val_d, Mc_val_d, Ml_val_d, task_idx=0)
            probs_val = F.softmax(logits_val, dim=1)[:, 1].cpu().numpy()
            val_auc = roc_auc_score(y_mortality_val, probs_val)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            if verbose:
                print(f'    Early stopping at epoch {epoch+1}, best val AUC={best_val_auc:.4f}')
            break

    # Restore best
    model.load_state_dict(best_state)
    return model, best_val_auc


def evaluate_dcim_net(model, X_test, M_comorb_test, M_lab_test, y_mortality_test,
                      y_discharge_test=None, device='cpu'):
    """Evaluate trained DCIM-Net on test set."""
    model = model.to(device)
    model.eval()

    X_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    Mc_t = torch.tensor(M_comorb_test, dtype=torch.float32).to(device)
    Ml_t = torch.tensor(M_lab_test, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits_m, _, _ = model(X_t, Mc_t, Ml_t, task_idx=0)
        probs_m = F.softmax(logits_m, dim=1)[:, 1].cpu().numpy()

    auc = roc_auc_score(y_mortality_test, probs_m)
    acc = accuracy_score(y_mortality_test, probs_m > 0.5)

    result = {'auc': auc, 'acc': acc}

    if y_discharge_test is not None:
        with torch.no_grad():
            logits_d, _, _ = model(X_t, Mc_t, Ml_t, task_idx=1)
            preds_d = logits_d.argmax(dim=1).cpu().numpy()
        result['discharge_acc'] = accuracy_score(y_discharge_test, preds_d)

    return result


def run_dcim_net_cv(X, M_comorb, M_lab, M_all, y_mortality, y_discharge, folds,
                    d_model=32, d_embed=8, n_heads=4, n_miss_layers=2,
                    epochs=200, lambda_contrast=0.1, device='cpu', verbose=True):
    """Run DCIM-Net with 5-fold CV."""
    results = {'auc': [], 'acc': []}

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        if verbose:
            print(f'  Fold {fold_idx+1}/{len(folds)}', end='', flush=True)

        # Split
        X_tr, X_te = X[train_idx], X[test_idx]
        Mc_tr, Mc_te = M_comorb[train_idx], M_comorb[test_idx]
        Ml_tr, Ml_te = M_lab[train_idx], M_lab[test_idx]
        Ma_tr = M_all[train_idx]
        y_m_tr, y_m_te = y_mortality[train_idx], y_mortality[test_idx]
        y_d_tr = y_discharge[train_idx]

        # Impute and scale
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer

        imp = SimpleImputer(strategy='median')
        X_tr_imp = imp.fit_transform(X_tr)
        X_te_imp = imp.transform(X_te)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_imp)
        X_te_s = scaler.transform(X_te_imp)

        # Further split train -> train/val (80/20)
        np.random.seed(42 + fold_idx)
        n_tr = len(X_tr_s)
        val_idx = np.random.choice(n_tr, size=int(0.2 * n_tr), replace=False)
        tr_idx = np.array([i for i in range(n_tr) if i not in val_idx])

        X_tr_tr = X_tr_s[tr_idx]; X_tr_val = X_tr_s[val_idx]
        Mc_tr_tr = Mc_tr[tr_idx]; Mc_tr_val = Mc_tr[val_idx]
        Ml_tr_tr = Ml_tr[tr_idx]; Ml_tr_val = Ml_tr[val_idx]
        y_m_tr_tr = y_m_tr[tr_idx]; y_m_tr_val = y_m_tr[val_idx]
        y_d_tr_tr = y_d_tr[tr_idx]; y_d_tr_val = y_d_tr[val_idx]

        # Build model
        model = DCIMNet(
            d_input=X_tr_s.shape[1],
            n_comorb=Mc_tr.shape[1],
            n_lab=Ml_tr.shape[1],
            d_embed=d_embed, d_model=d_model, n_heads=n_heads,
            n_miss_layers=n_miss_layers,
            n_tasks=2, n_classes_task=[2, 5],
            dropout=0.1,
        )

        # Train
        model, best_val_auc = train_dcim_net(
            model, X_tr_tr, Mc_tr_tr, Ml_tr_tr,
            y_m_tr_tr, y_d_tr_tr,
            X_tr_val, Mc_tr_val, Ml_tr_val,
            y_m_tr_val, y_d_tr_val,
            epochs=epochs, lambda_contrast=lambda_contrast,
            device=device, verbose=False
        )

        # Evaluate
        res = evaluate_dcim_net(
            model, X_te_s, Mc_te, Ml_te, y_m_te, device=device
        )
        results['auc'].append(res['auc'])
        results['acc'].append(res['acc'])

        if verbose:
            print(f' AUC={res["auc"]:.4f}')

    summary = {
        'auc_mean': np.mean(results['auc']),
        'auc_std': np.std(results['auc']),
    }
    return summary, results
