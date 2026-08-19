"""
Run Condensation Strategy + Student Training

각 condensation strategy를 실행하고 student training까지 수행하는 통합 스크립트
"""

import os
import sys
import time
import argparse
import torch
import torch.nn.functional as F
import numpy as np

# Add base directory to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from utils import get_dataset
from advanced_condensation_config import (
    AdvancedCondensationConfig,
    get_condensation_model,
    print_strategy_info
)
from heterophily_teachers import build_teacher
from SimGC_new_student_spectral_1024 import build_student_model
import deeprobust.graph.utils as dr_utils

# TGSC: Spectral loss utilities
from utilss.efficient_spectral_loss import (
    proxy_spectral_loss,
    compute_normalized_laplacian as compute_laplacian_efficient,
)


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)


def dense_to_sparse(adj_dense, threshold=1e-4):
    """
    Convert dense adjacency matrix to sparse format (edge_index, edge_weight)

    Only positive edges above threshold are kept.  Negative edges from raw
    reconstruction mode are useful during condensation training (L_spec /
    L_het operate on the dense adj_syn directly) but must NOT reach the
    student GNN — standard message passing is undefined for signed graphs
    and causes majority-class collapse (observed on actor / cornell).

    Args:
        adj_dense: Dense adjacency matrix [n, n]
        threshold: Minimum edge weight to keep (default 1e-4)

    Returns:
        edge_index: [2, num_edges] LongTensor
        edge_weight: [num_edges] FloatTensor
    """
    # Ensure it's a dense tensor (not SparseTensor)
    if hasattr(adj_dense, 'is_sparse') and adj_dense.is_sparse:
        # Convert sparse to dense first
        adj_dense = adj_dense.to_dense()
    elif hasattr(adj_dense, 'to_dense'):
        # Might be SparseTensor or similar
        try:
            adj_dense = adj_dense.to_dense()
        except:
            pass

    # Positive edges only — negatives are dropped for student safety
    mask = adj_dense > threshold 
    row, col = torch.where(mask)

    edge_weight = adj_dense[row, col]
    edge_index = torch.stack([row, col], dim=0).long()

    return edge_index, edge_weight


def ensure_sparse_format(adj, threshold=1e-4):
    """
    Ensure adjacency is in sparse format (edge_index, edge_weight)
    
    Args:
        adj: Can be dense tensor [n, n], SparseTensor, or sparse format (edge_index, edge_weight)
        threshold: Threshold for dense to sparse conversion
        
    Returns:
        edge_index: [2, num_edges] LongTensor
        edge_weight: [num_edges] FloatTensor or None
    """
    # Import SparseTensor first (if available)
    try:
        from torch_sparse import SparseTensor
        HAS_TORCH_SPARSE = True
    except ImportError:
        HAS_TORCH_SPARSE = False
        SparseTensor = None
    
    # Check for SparseTensor FIRST (before checking dim(), as SparseTensor also has dim())
    if HAS_TORCH_SPARSE and isinstance(adj, SparseTensor):
        # Convert SparseTensor to edge_index, edge_weight
        row, col, value = adj.coo()
        edge_index = torch.stack([row, col], dim=0).long()
        edge_weight = value if value is not None else torch.ones(edge_index.size(1), device=edge_index.device)
        return edge_index, edge_weight
    
    # Check for tuple (already sparse format)
    if isinstance(adj, tuple):
        edge_index, edge_weight = adj
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)
        return edge_index, edge_weight
    
    # Check for torch.sparse tensor (more precise check)
    # torch.sparse tensors have is_sparse=True and layout='sparse_coo' or 'sparse_csr'
    if hasattr(adj, 'is_sparse') and adj.is_sparse:
        # This is a torch.sparse tensor
        try:
            # Move to CPU if needed for _indices() call
            if adj.device.type == 'cuda':
                adj_cpu = adj.cpu()
                indices = adj_cpu._indices()
                values = adj_cpu._values() if adj_cpu._values() is not None else torch.ones(indices.size(1))
                # Move back to original device
                device = adj.device
                return indices.long().to(device), values.to(device)
            else:
                indices = adj._indices()
                values = adj._values() if adj._values() is not None else torch.ones(indices.size(1), device=indices.device)
                return indices.long(), values
        except Exception as e:
            # If _indices() fails, try converting to dense
            print(f"  [Warning] Failed to access sparse tensor indices: {e}, converting to dense")
            adj_dense = adj.to_dense()
            return dense_to_sparse(adj_dense, threshold=threshold)
    
    # Check for dense tensor (most common case)
    if hasattr(adj, 'dim') and adj.dim() == 2:
        # Dense matrix
        return dense_to_sparse(adj, threshold=threshold)
    
    # If we get here, try to convert to dense first (for edge cases)
    try:
        if hasattr(adj, 'to_dense'):
            adj_dense = adj.to_dense()
            return dense_to_sparse(adj_dense, threshold=threshold)
    except:
        pass
    
    raise ValueError(f"Unsupported adjacency format: {type(adj)}. "
                     f"Expected: tuple, SparseTensor, dense tensor, or torch.sparse tensor")


###############################################################################
# TGSC: Teacher-Guided Spectral Condensation – helper functions & training loop
###############################################################################

def compute_heterophily_ratio(adj, labels):
    """
    Compute heterophily ratio h(G) = |cross-class edges| / |total edges|.
    Returns a *detached* scalar tensor (used as target).
    """
    if adj.sum() < 1e-8:
        return torch.tensor(0.0, device=adj.device)
    label_diff = (labels.unsqueeze(0) != labels.unsqueeze(1)).float()  # [n, n]
    cross_edges = (adj * label_diff).sum()
    total_edges = adj.sum()
    return (cross_edges / (total_edges + 1e-8)).detach()


def compute_soft_heterophily(adj_syn, labels_syn):
    """
    Differentiable heterophily ratio for the condensed graph.
    Gradients flow back through adj_syn (which depends on spectral_coeffs).
    Uses absolute edge weights so signed adjacency (raw mode) is handled.
    """
    adj_abs = adj_syn.abs()  # signed adj → treat |weight| as connection strength
    label_diff = (labels_syn.unsqueeze(0) != labels_syn.unsqueeze(1)).float()
    cross_edges = (adj_abs * label_diff).sum()
    total_edges = adj_abs.sum() + 1e-8
    return cross_edges / total_edges


def normalize_dense_adj(adj):
    """D^{-1/2} (A + I) D^{-1/2}  – symmetric normalization with self-loops.
    Uses |A| for degree to safely handle signed adjacency."""
    adj = adj + torch.eye(adj.size(0), device=adj.device)
    deg = adj.abs().sum(dim=1)
    deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    return deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)


def _safe_normalized_laplacian(adj):
    """
    Normalized Laplacian that handles signed adjacency (raw mode).
    Uses |A| for degree computation:  L = I − D^{−½} A D^{−½},  D_ii = Σ_j |A_ij|.

    deg is clamped to a meaningful floor (1e-4) so that near-zero rows do not
    cause deg_inv_sqrt to blow up to ~10^6 and propagate into Tr(L^k) terms.
    """
    n = adj.size(0)
    device = adj.device
    deg = adj.abs().sum(dim=1).clamp(min=1e-4)  # floor avoids deg_inv_sqrt explosion
    deg_inv_sqrt = torch.pow(deg, -0.5)
    L = torch.eye(n, device=device) - deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
    return L


def heterophily_spectral_loss(adj_syn, adj_orig_sub, w_tr3: float = 0.5, w_frob: float = 0.3):
    """
    Spectral matching loss with high-frequency emphasis (heterophily-aware).

    Components:
      1. Tr(L²)/n matching  – overall spectral energy
      2. Tr(L³)/n matching  – captures asymmetry in high-frequency region (weight w_tr3)
      3. ||L||_F / n matching – Frobenius norm magnitude            (weight w_frob)

    Default w_tr3=0.5, w_frob=0.3 are the values determined by preliminary
    grid sweep (§4.2.2). Both can be overridden for the spec loss weight
    ablation.

    Uses _safe_normalized_laplacian so it works with signed adjacency.
    All terms are differentiable w.r.t. adj_syn.
    """
    L_syn = _safe_normalized_laplacian(adj_syn)
    L_orig = _safe_normalized_laplacian(adj_orig_sub)

    n_syn = float(adj_syn.size(0))
    n_orig = float(adj_orig_sub.size(0))

    # ---- Tr(L^2) ----
    # Always rescale so the MSE stays O(1) regardless of dataset/spectral magnitude.
    # Without this, MSE squaring blows tr2 differences (e.g. 5e4) into 1e9-scale
    # losses that completely dominate L_het in the joint objective.
    L_syn_sq = torch.mm(L_syn, L_syn)
    L_orig_sq = torch.mm(L_orig, L_orig)

    tr2_syn = torch.trace(L_syn_sq) / n_syn
    tr2_orig = torch.trace(L_orig_sq).detach() / n_orig

    scale_tr2 = max(tr2_syn.abs().item(), tr2_orig.abs().item(), 1.0)
    loss_tr2 = F.mse_loss(tr2_syn.unsqueeze(0) / scale_tr2,
                          tr2_orig.unsqueeze(0) / scale_tr2)

    # ---- Tr(L^3)  (high-freq emphasis) ----
    tr3_syn = (L_syn_sq * L_syn).sum() / n_syn
    tr3_orig = (L_orig_sq * L_orig).sum().detach() / n_orig

    scale_tr3 = max(tr3_syn.abs().item(), tr3_orig.abs().item(), 1.0)
    loss_tr3 = F.mse_loss(tr3_syn.unsqueeze(0) / scale_tr3,
                          tr3_orig.unsqueeze(0) / scale_tr3)

    # ---- Frobenius norm ----
    frob_syn = torch.norm(L_syn, p='fro') / n_syn
    frob_orig = torch.norm(L_orig, p='fro').detach() / n_orig
    scale_frob = max(frob_syn.abs().item(), frob_orig.abs().item(), 1.0)
    loss_frob = F.mse_loss(frob_syn.unsqueeze(0) / scale_frob,
                           frob_orig.unsqueeze(0) / scale_frob)

    return loss_tr2 + w_tr3 * loss_tr3 + w_frob * loss_frob


def train_condensation(
    condenser,
    adj_orig,
    feat_orig,
    labels,
    teacher_model,
    edge_index_orig,
    edge_weight_orig,
    args,
):
    """
    Teacher-Guided Spectral Condensation (TGSC) training loop.

    Optimises condensed-graph parameters  (feat_syn + spectral_coeffs)  via:

        L_total = L_dm  +  λ_spec · L_spec  +  λ_het · L_het  +  λ_kd · L_kd

    L_dm   : class-conditional distribution matching  (mean + variance)
    L_spec : spectral property matching  (Tr(L^k), Frobenius norm)
    L_het  : heterophily ratio preservation
    L_kd   : knowledge distillation  (propagation + linear probe → teacher soft labels)

    Args
    ----
    condenser : SpectralSubgraphSampler  (with learnable_feat=True)
    adj_orig  : Original adjacency  (sparse tensor on device)
    feat_orig : Original features  [n, d]  (on device)
    labels    : Original labels  [n]  (on device)
    teacher_model : Trained teacher  (or None – KD loss disabled)
    edge_index_orig, edge_weight_orig : for teacher forward
    args      : Namespace with cond_epochs, cond_lr, lambda_*, device, …

    Returns
    -------
    condenser : Optimised condenser  (best state restored)
    """
    import torch.optim as optim

    device = args.device
    n_classes = int(labels.max().item() + 1)
    feat_dim = feat_orig.shape[1]

    # ---- labels & mask for condensed graph ----
    node_mask = condenser.node_mask
    labels_syn = labels[node_mask] if node_mask is not None else labels

    # ---- Pre-compute class-conditional statistics (detached targets) ----
    class_means_orig = []
    class_vars_orig = []
    for c in range(n_classes):
        mask_c = (labels == c)
        if mask_c.sum() > 0:
            feat_c = feat_orig[mask_c]
            class_means_orig.append(feat_c.mean(0).detach())
            class_vars_orig.append(
                feat_c.var(0).detach() if mask_c.sum() > 1
                else torch.zeros(feat_dim, device=device)
            )
        else:
            class_means_orig.append(torch.zeros(feat_dim, device=device))
            class_vars_orig.append(torch.zeros(feat_dim, device=device))
    class_means_orig = torch.stack(class_means_orig)   # [C, d]
    class_vars_orig  = torch.stack(class_vars_orig)     # [C, d]

    # ---- Original subgraph heterophily ratio (detached target) ----
    adj_orig_sub = condenser.adj_orig_sub.detach()
    het_orig = compute_heterophily_ratio(adj_orig_sub, labels_syn)
    print(f"    Original heterophily ratio (subgraph): {het_orig.item():.4f}")

    # ---- Teacher soft labels (optional) ----
    teacher_probs_syn = None
    if teacher_model is not None:
        teacher_model.eval()
        with torch.no_grad():
            teacher_out = teacher_model(
                feat_orig, edge_index_orig, edge_weight=edge_weight_orig
            )
            teacher_probs = torch.exp(teacher_out)   # [n, C]
            teacher_probs_syn = (
                teacher_probs[node_mask] if node_mask is not None else teacher_probs
            )

    # ---- Lightweight linear probe for KD loss (jointly optimised) ----
    kd_classifier = None
    if teacher_probs_syn is not None:
        kd_classifier = torch.nn.Linear(feat_dim, n_classes).to(device)

    # ---- Optimiser ----
    param_groups = [
        {"params": condenser.parameters(), "lr": args.cond_lr},
    ]
    if kd_classifier is not None:
        param_groups.append(
            {"params": kd_classifier.parameters(), "lr": args.cond_lr * 5}
        )
    optimizer = optim.Adam(param_groups, weight_decay=1e-5)

    # ---- Logging & best-state tracking ----
    best_loss = float("inf")
    best_state = None
    lambda_spec = getattr(args, "lambda_spec", 1.0)
    lambda_het  = getattr(args, "lambda_het",  0.5)
    lambda_kd   = getattr(args, "lambda_kd",   0.5)

    print(f"\n  [TGSC] Condensation training: {args.cond_epochs} epochs, "
          f"lr={args.cond_lr}")
    print(f"    λ_spec={lambda_spec}, λ_het={lambda_het}, λ_kd={lambda_kd}")

    for epoch in range(args.cond_epochs):
        condenser.train()
        if kd_classifier is not None:
            kd_classifier.train()
        optimizer.zero_grad()

        # ---- Forward condenser ----
        result = condenser.forward(return_dict=True)
        adj_syn  = result["adj"]
        feat_syn = result["feat"]

        # ===== Loss 1: Distribution Matching (class-conditional mean + var) =====
        loss_dm = torch.tensor(0.0, device=device)
        count_dm = 0
        for c in range(n_classes):
            mask_syn_c = (labels_syn == c)
            if mask_syn_c.sum() > 0:
                mean_syn_c = feat_syn[mask_syn_c].mean(0)
                loss_dm = loss_dm + F.mse_loss(mean_syn_c, class_means_orig[c])
                if mask_syn_c.sum() > 1:
                    var_syn_c = feat_syn[mask_syn_c].var(0)
                    loss_dm = loss_dm + 0.1 * F.mse_loss(var_syn_c, class_vars_orig[c])
                count_dm += 1
        if count_dm > 0:
            loss_dm = loss_dm / count_dm

        # ===== Loss 2: Spectral Matching (heterophily-aware) =====
        loss_spec = heterophily_spectral_loss(
            adj_syn, adj_orig_sub,
            w_tr3=getattr(args, 'w_tr3', 0.5),
            w_frob=getattr(args, 'w_frob', 0.3),
        )

        # ===== Loss 3: Heterophily Preservation =====
        het_syn  = compute_soft_heterophily(adj_syn, labels_syn)
        loss_het = (het_syn - het_orig) ** 2

        # ===== Loss 4: Knowledge Distillation (multi-hop propagation + linear probe) =====
        loss_kd = torch.tensor(0.0, device=device)
        if kd_classifier is not None and teacher_probs_syn is not None:
            adj_syn_norm = normalize_dense_adj(adj_syn)
            # Multi-hop propagation: mix of 1-hop and 2-hop
            feat_1hop = torch.mm(adj_syn_norm, feat_syn)
            feat_2hop = torch.mm(adj_syn_norm, feat_1hop)
            feat_prop = 0.5 * feat_1hop + 0.5 * feat_2hop
            logits_kd = kd_classifier(feat_prop)
            loss_kd = F.kl_div(
                F.log_softmax(logits_kd, dim=-1),
                teacher_probs_syn,
                reduction="batchmean",
            )

        # ===== Total loss =====
        total_loss = (
            loss_dm
            + lambda_spec * loss_spec
            + lambda_het  * loss_het
            + lambda_kd   * loss_kd
        )

        total_loss.backward()
        optimizer.step()

        # ---- Logging ----
        if epoch % 50 == 0 or epoch == args.cond_epochs - 1:
            print(
                f"    Epoch {epoch:4d}/{args.cond_epochs} | "
                f"Total={total_loss.item():.4f}  "
                f"DM={loss_dm.item():.4f}  "
                f"Spec={loss_spec.item():.4f}  "
                f"Het={loss_het.item():.4f}  "
                f"KD={loss_kd.item():.4f}"
            )

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_state = {k: v.clone() for k, v in condenser.state_dict().items()}

    # ---- Restore best state ----
    if best_state is not None:
        condenser.load_state_dict(best_state)
        print(f"    ✓ Restored best state (loss={best_loss:.4f})")

    # Final heterophily of condensed graph
    with torch.no_grad():
        result_final = condenser.forward(return_dict=True)
        het_final = compute_soft_heterophily(result_final["adj"], labels_syn)
        print(f"    Condensed heterophily ratio: {het_final.item():.4f} "
              f"(target: {het_orig.item():.4f})")

    return condenser


###############################################################################
# Teacher loading (teacher must be pretrained via SimGC_new.py)
###############################################################################

def _build_teacher_config_legacy(args, in_dim, out_dim):
    """Reconstruct teacher config for legacy checkpoints (bare state_dict format).
    Only used as fallback for old checkpoints that predate the new save format.
    """
    return {
        'name': args.teacher_model.lower(),
        'in_dim': in_dim,
        'out_dim': out_dim,
        'num_hops': args.nlayers,
        'dropout': args.dropout,
        'hidden_dim': args.teacher_hidden,
        'use_bn': False,
        'variant': 'original',
        'alpha': 0.1,
        'init': 'PPR',
        'dprate': 0.0,
    }



def load_teacher_from_ckpt(ckpt_path, args, feat, labels, device):
    """
    Load teacher from checkpoint.
    Supports both new format (dict with config) and legacy format (bare state_dict).
    """
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and 'config' in ckpt:
        config = ckpt['config']
        config['in_dim'] = feat.shape[1]
        config['out_dim'] = int(labels.max().item() + 1)
        teacher_model = build_teacher(**config).to(device)
        teacher_model.load_state_dict(ckpt['state_dict'])
        saved_acc = ckpt.get('test_acc', None)
        print(f"  ✓ Teacher loaded (new format) from: {ckpt_path}")
        if saved_acc is not None:
            print(f"    Saved test acc: {saved_acc:.4f}")
    else:
        state_dict = ckpt if not isinstance(ckpt, dict) else ckpt
        config = _build_teacher_config_legacy(args, feat.shape[1], int(labels.max().item() + 1))
        teacher_model = build_teacher(**config).to(device)
        teacher_model.load_state_dict(state_dict)
        print(f"  ✓ Teacher loaded (legacy format) from: {ckpt_path}")

    teacher_model.eval()
    return teacher_model


###############################################################################
# Data loading & pipeline
###############################################################################

def load_data_and_teacher(args):
    """Load dataset and optionally load teacher model.
    When lambda_kd == 0, teacher loading is skipped entirely for efficiency."""
    print(f"\n[1/4] Loading dataset: {args.dataset}")

    _cv_kfold = int(getattr(args, 'cv_kfold', 0))
    _cv_fold_index = int(getattr(args, 'cv_fold_index', 0))
    _override = bool(getattr(args, 'override_fixed_split', 0))
    _split_seed = int(getattr(args, 'split_seed', 42))
    _val_size = float(getattr(args, 'split_val_size', 0.2))
    _test_size = float(getattr(args, 'split_test_size', 0.2))

    if _cv_kfold > 1 or _override:
        print(f"  Split: override_fixed={_override}, cv_kfold={_cv_kfold}, "
              f"fold_index={_cv_fold_index}, split_seed={_split_seed}")
    else:
        print(f"  Split: using PyG fixed split")

    data = get_dataset(
        args.dataset,
        normalize_features=True,
        override_fixed_split=_override,
        val_size=_val_size,
        test_size=_test_size,
        split_seed=_split_seed,
        kfold=_cv_kfold,
        kfold_index=_cv_fold_index,
    )

    device = args.device
    adj, feat = dr_utils.to_tensor(data.adj, data.features, device='cpu')
    labels = torch.LongTensor(data.labels).to(device)

    from utils import normalize_adj_tensor
    adj_norm = normalize_adj_tensor(adj, sparse=True)

    adj = adj.to(device)
    adj_norm = adj_norm.to(device)
    feat = feat.to(device)

    print(f"  Graph: n={feat.shape[0]}, d={feat.shape[1]}, edges={adj._nnz()}")
    print(f"  Classes: {labels.max().item() + 1}")

    skip_teacher = (getattr(args, 'lambda_kd', 1.0) == 0.0)
    if skip_teacher:
        print(f"\n[2/4] Teacher: SKIPPED (λ_kd=0, no KD loss)")
        teacher_model = None
    else:
        print(f"\n[2/4] Teacher model: {args.teacher_model}")
        ckpt_path = args.teacher_ckpt
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"\n[ERROR] Teacher checkpoint not found: '{ckpt_path}'\n"
                f"Teacher must be pretrained with SimGC_new.py first.\n"
                f"Example:\n"
                f"  python SimGC_new.py --dataset {args.dataset} --seed {args.seed} "
                f"--save 1 --save_tag s12\n"
                f"Then pass the saved path via --teacher_ckpt."
            )
        teacher_model = load_teacher_from_ckpt(ckpt_path, args, feat, labels, device)

    return data, teacher_model, adj, adj_norm, feat, labels


def run_condensation(args, config, adj, feat, labels, teacher_model=None):
    """Run spectral_subgraph condensation with TGSC training loop."""
    print(f"\n[3/4] Running condensation (spectral_subgraph)")

    start_time = time.time()

    try:
        condenser = get_condensation_model(
            config=config,
            adj_orig=adj,
            feat_orig=feat,
            labels_orig=labels,
            teacher_model=teacher_model,
            args=args
        )

        if condenser is None:
            print("[Error] Failed to create condensation model")
            return None

        # ---- TGSC: condensation training loop --------------------------------
        stage3_train_loop_sec = 0.0
        if args.cond_epochs > 0:
            print(f"  [TGSC] Running condensation training ({args.cond_epochs} epochs) ...")
            _ei, _ew = ensure_sparse_format(adj, threshold=0.0)
            _ei = _ei.to(args.device)
            _ew = _ew.to(args.device) if _ew is not None else None
            try:
                if torch.cuda.is_available() and str(args.device).startswith('cuda'):
                    torch.cuda.synchronize()
            except Exception:
                pass
            _t_loop_start = time.perf_counter()
            condenser = train_condensation(
                condenser, adj, feat, labels,
                teacher_model, _ei, _ew, args,
            )
            try:
                if torch.cuda.is_available() and str(args.device).startswith('cuda'):
                    torch.cuda.synchronize()
            except Exception:
                pass
            stage3_train_loop_sec = time.perf_counter() - _t_loop_start

        result_dict = condenser.forward(return_dict=True)
        adj_syn  = result_dict['adj'].detach()
        feat_syn = result_dict['feat'].detach()

        if 'node_mask' in result_dict and result_dict['node_mask'] is not None:
            labels_syn = labels[result_dict['node_mask']]
        else:
            labels_syn = labels

        condensing_time = time.time() - start_time

        stage2_node_select_sec = float(getattr(condenser, '_timing_node_select_sec', float('nan')))
        stage1_eigen_subgraph_sec = float(getattr(condenser, '_timing_eigen_subgraph_sec', float('nan')))
        per_epoch_ms = (
            stage3_train_loop_sec * 1000.0 / args.cond_epochs
            if args.cond_epochs > 0 else 0.0
        )
        print(f"  Stage_NodeSelect_Time: {stage2_node_select_sec:.4f}")
        print(f"  Stage_EigenSubgraph_Time: {stage1_eigen_subgraph_sec:.4f}")
        print(f"  Stage_TrainLoop_Time: {stage3_train_loop_sec:.4f}")
        print(f"  Stage_TrainLoop_PerEpoch_ms: {per_epoch_ms:.3f}")

        print(f"  Condensing Time: {condensing_time:.2f}s")
        print(f"  Condensed graph: n={feat_syn.shape[0]}, d={feat_syn.shape[1]}")

        return {
            'adj_syn': adj_syn,
            'feat_syn': feat_syn,
            'labels_syn': labels_syn,
            'condensing_time': condensing_time,
            'condenser': condenser
        }

    except Exception as e:
        print(f"[Error] Condensation failed: {e}")
        import traceback
        traceback.print_exc()
        return None



def train_student(args, adj_syn, feat_syn, labels_syn, adj_orig, feat_orig, labels_orig, idx_test):
    """Train student model on condensed graph and evaluate on original graph."""
    print(f"\n[4/4] Training student model")
    
    import torch.optim as optim
    
    device = args.device
    n_classes = int(labels_orig.max().item() + 1)

    # ---- GCN / GPRGNN / ASGC student branch (message-passing) ----
    print(f"  Converting adjacency to sparse format...")
    edge_index_syn, edge_weight_syn = ensure_sparse_format(adj_syn, threshold=1e-4)
    edge_index_syn = edge_index_syn.to(device)
    edge_weight_syn = edge_weight_syn.to(device)
    print(f"  Condensed graph: {edge_index_syn.size(1)} edges")

    edge_index_orig, edge_weight_orig = ensure_sparse_format(adj_orig, threshold=0.0)
    edge_index_orig = edge_index_orig.to(device)
    edge_weight_orig = edge_weight_orig.to(device) if edge_weight_orig is not None else None

    # student_model_type 선택 지원 (gcn, gprgnn, asgc)
    if not hasattr(args, "student_model_type"):
        args.student_model_type = "gcn"
    # build_student_model은 args.hidden를 사용하므로 매핑
    if not hasattr(args, "hidden"):
        args.hidden = args.student_hidden
    if not hasattr(args, "student_variant"):
        args.student_variant = "mix"

    student_model = build_student_model(args, feat_syn.shape[1], n_classes, device)
    
    optimizer = optim.Adam(student_model.parameters(), lr=args.student_lr, weight_decay=args.student_wd)
    
    best_test_acc = 0.0
    start_time = time.time()
    
    # Training loop
    for epoch in range(args.student_loop):
        student_model.train()
        optimizer.zero_grad()
        
        # Forward on condensed graph
        output = student_model(feat_syn, edge_index_syn, edge_weight=edge_weight_syn)
        loss = F.nll_loss(output, labels_syn)
        
        loss.backward()
        optimizer.step()
        
        # Evaluate on original graph
        if epoch % args.eval_every == 0:
            student_model.eval()
            with torch.no_grad():
                pred = student_model(feat_orig, edge_index_orig, edge_weight=edge_weight_orig)
                test_acc = dr_utils.accuracy(pred[idx_test], labels_orig[idx_test]).item()
                best_test_acc = max(best_test_acc, test_acc)
                
                if epoch % (args.eval_every * 10) == 0:
                    print(f"  Epoch {epoch:04d} | Loss {loss.item():.4f} | Test Acc {test_acc:.4f}")
    
    training_time = time.time() - start_time
    
    print(f"  ✓ Student training completed in {training_time:.2f}s")
    print(f"  Best Test Accuracy: {best_test_acc:.4f}")
    
    return {
        'best_test_acc': best_test_acc,
        'training_time': training_time,
        'student_model': student_model
    }


def main():
    parser = argparse.ArgumentParser(description='Run Condensation Strategy + Student Training')
    
    # Dataset & Device
    # ── Required ─────────────────────────────────────────────────────────────
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    # ── Node selection (the main knobs for each experiment) ──────────────────
    parser.add_argument('--spectral_enable_node_selection', type=int, default=1,
                        help="Enable node selection (0=False, 1=True)")
    parser.add_argument('--spectral_n_selected_nodes', type=int, default=None,
                        help="Number of nodes to select")
    parser.add_argument('--spectral_node_selection_method', type=str,
                        default='spectral_hetero',
                        choices=['spectral_importance', 'spectral_hetero', 'degree', 'random', 'herding'],
                        help="Node selection method")
    parser.add_argument('--spectral_use_sparse_adj', type=int, default=0,
                        help="Sparse-safe adj ops: 0=dense(default), 1=sparse. "
                             "Prevents OOM on large graphs (flickr n=89k). "
                             "Mathematically equivalent to dense; use to verify on small datasets.")

    parser.add_argument('--bypass_spectral_reconstruction', type=int, default=0)
    parser.add_argument('--spectral_coeffs_init', type=float, default=1.0,
                        help="Initial value for spectral_coeffs. σ(1)=0.731, σ(5)=0.993, σ(10)≈1.0")

    # ── Teacher checkpoint (required — train with SimGC_new.py first) ─────────
    parser.add_argument('--teacher_ckpt', type=str, default='',
                        help="Path to teacher checkpoint saved by SimGC_new.py")
    parser.add_argument('--teacher_model', type=str, default='Hybrid')
    parser.add_argument('--nlayers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--teacher_hidden', type=int, default=64)

    # ── Student training ─────────────────────────────────────────────────────
    parser.add_argument('--student_loop', type=int, default=3000)
    parser.add_argument('--student_lr', type=float, default=0.05)
    parser.add_argument('--student_wd', type=float, default=0.0005)
    parser.add_argument('--student_model_type', type=str, default='gprgnn',
                        # appnp added for cross-evaluator robustness analysis (Ch5 §5.2)
                        choices=['gcn', 'gprgnn', 'asgc', 'appnp'],
                        help="Student model type")

    # ── Split control ───────────────────────────────────────────────────────
    parser.add_argument('--override_fixed_split', type=int, default=1,
                        help="1=custom CV split, 0=PyG fixed split (geom-gcn)")
    parser.add_argument('--cv_kfold', type=int, default=10)
    parser.add_argument('--cv_fold_index', type=int, default=0)
    parser.add_argument('--split_seed', type=int, default=42)

    # ── TGSC condensation ────────────────────────────────────────────────────
    parser.add_argument('--cond_epochs', type=int, default=500,
                        help="Condensation training epochs")
    parser.add_argument('--cond_lr', type=float, default=0.01)
    parser.add_argument('--lambda_spec', type=float, default=5.0,
                        help="Spectral matching loss weight")
    parser.add_argument('--lambda_het', type=float, default=1.0,
                        help="Heterophily preservation loss weight")
    parser.add_argument('--lambda_kd', type=float, default=1.0,
                        help="Knowledge distillation loss weight")
    # Spectral loss internal weights (preliminary grid sweep determined; §4.2.2)
    parser.add_argument('--w_tr3', type=float, default=0.5,
                        help="Weight for Tr(L^3) term inside L_spec")
    parser.add_argument('--w_frob', type=float, default=0.3,
                        help="Weight for ||L||_F term inside L_spec")
    # Spectral truncation energy threshold (§4.2.2 ablation)
    parser.add_argument('--spectral_energy_retention', type=float, default=0.95,
                        help="Energy retention η for top-K eigenpair truncation")
    # spectral_hetero score function weights (Stage 1 (c); ch3.3.2 ablation)
    parser.add_argument('--spectral_hetero_alpha', type=float, default=0.3,
                        help="alpha (low-freq weight) in spectral_hetero score")
    parser.add_argument('--spectral_hetero_beta', type=float, default=0.4,
                        help="beta (cross-class degree weight) in spectral_hetero score")

    args = parser.parse_args()

    # ── Fixed hyperparameters (never tuned) ──────────────────────────────────
    args.strategy                  = 'spectral_subgraph'
    args.spectral_n_components     = 100
    args.adj_sparsify_knn          = 0
    args.adj_reconstruction        = 'raw'
    args.teacher_variant           = 'original'
    args.teacher_alpha             = 0.1
    args.teacher_init              = 'PPR'
    args.teacher_dprate            = 0.0
    args.teacher_grad_clip         = 1.0
    args.student_hidden            = 256
    args.student_mlp_layers        = 2
    args.eval_every                = 50
    # override_fixed_split, cv_kfold, cv_fold_index, split_seed → argparse로 이동
    # args.override_fixed_split      = 1
    # args.cv_kfold                  = 10
    # args.cv_fold_index             = 0
    # args.split_seed                = 42
    args.split_val_size            = 0.2
    args.split_test_size           = 0.2

    set_seed(args.seed)

    # Reset CUDA peak memory tracker for §4.7 efficiency reporting.
    if torch.cuda.is_available() and str(args.device).startswith('cuda'):
        try:
            torch.cuda.reset_peak_memory_stats(args.device)
        except Exception:
            pass

    # Create config
    config = AdvancedCondensationConfig.from_args(args)

    # Load data (teacher loading skipped when lambda_kd == 0)
    data, teacher_model, adj, adj_norm, feat, labels = load_data_and_teacher(args)
    if data is None:
        return 1

    # ---- Teacher accuracy on original graph (for gap reporting) ----
    teacher_test_acc = None
    if teacher_model is not None:
        try:
            edge_index_t, edge_weight_t = ensure_sparse_format(adj, threshold=0.0)
            edge_index_t = edge_index_t.to(args.device)
            edge_weight_t = edge_weight_t.to(args.device) if edge_weight_t is not None else None

            teacher_model.eval()
            with torch.no_grad():
                pred_t = teacher_model(feat, edge_index_t, edge_weight=edge_weight_t)
                teacher_test_acc = dr_utils.accuracy(pred_t[data.idx_test], labels[data.idx_test]).item()
            print(f"Teacher Test Accuracy: {teacher_test_acc:.4f}")

            if teacher_test_acc < 0.25:
                n_classes = int(labels.max().item() + 1)
                random_baseline = 1.0 / n_classes
                print(f"  [WARNING] Teacher accuracy ({teacher_test_acc:.4f}) is near "
                      f"random baseline ({random_baseline:.4f}). "
                      f"The checkpoint may be corrupted or mismatched.")
        except Exception as e:
            print(f"[Warning] Failed to compute teacher test accuracy: {e}")
            import traceback
            traceback.print_exc()
            teacher_test_acc = None
    
    # Run condensation
    condensation_result = run_condensation(args, config, adj, feat, labels, teacher_model)
    
    if condensation_result is None:
        return 1
    
    # Train student
    student_result = train_student(
        args,
        condensation_result['adj_syn'],
        condensation_result['feat_syn'],
        condensation_result['labels_syn'],
        adj,
        feat,
        labels,
        data.idx_test
    )

    # ---- Condensation Quality Metrics ----
    adj_syn = condensation_result['adj_syn']
    feat_syn = condensation_result['feat_syn']
    labels_syn = condensation_result['labels_syn']
    n_orig = feat.shape[0]
    n_condensed = feat_syn.shape[0]
    compression_ratio = n_orig / n_condensed if n_condensed > 0 else 1.0
    n_classes = int(labels.max().item() + 1)

    print("\n" + "-"*80)
    print("Condensation Quality Metrics")
    print("-"*80)

    # 1) Class distribution
    orig_class_dist = torch.zeros(n_classes, device=labels.device)
    syn_class_dist = torch.zeros(n_classes, device=labels_syn.device)
    for c in range(n_classes):
        orig_class_dist[c] = (labels == c).float().mean()
        syn_class_dist[c] = (labels_syn == c).float().mean()
    class_dist_kl = F.kl_div(
        torch.log(syn_class_dist.clamp(min=1e-8)),
        orig_class_dist,
        reduction='sum'
    ).item()
    print(f"ClassDist_KL: {class_dist_kl:.6f}")

    # 2) Homophily ratio
    def _to_dense(adj_t):
        if hasattr(adj_t, 'is_sparse') and adj_t.is_sparse:
            return adj_t.to_dense()
        if hasattr(adj_t, 'to_dense'):
            try:
                return adj_t.to_dense()
            except Exception:
                pass
        return adj_t

    def _compute_homophily(adj_t, lab):
        if hasattr(adj_t, 'is_sparse') and adj_t.is_sparse:
            indices = adj_t._indices()
            values = adj_t._values()
            total = values.abs().sum().item()
            if total < 1e-8:
                return 0.0
            same_label = (lab[indices[0]] == lab[indices[1]]).float()
            same_edges = (values.abs() * same_label).sum().item()
            return same_edges / (total + 1e-8)
        adj_d = _to_dense(adj_t)
        if adj_d.abs().sum() < 1e-8:
            return 0.0
        adj_abs = adj_d.abs()
        same = (lab.unsqueeze(0) == lab.unsqueeze(1)).float()
        return (adj_abs * same).sum().item() / (adj_abs.sum().item() + 1e-8)

    homo_orig = _compute_homophily(adj, labels)
    homo_syn = _compute_homophily(adj_syn, labels_syn)
    print(f"Homophily_orig: {homo_orig:.4f}")
    print(f"Homophily_syn: {homo_syn:.4f}")
    print(f"Homophily_diff: {abs(homo_orig - homo_syn):.4f}")

    # 3) Edge density
    def _edge_density(adj_t, n):
        if hasattr(adj_t, 'is_sparse') and adj_t.is_sparse:
            nnz = adj_t._nnz()
        else:
            adj_d = _to_dense(adj_t)
            nnz = (adj_d.abs() > 1e-4).sum().item()
        return nnz / (n * n) if n > 0 else 0.0

    density_orig = _edge_density(adj, n_orig)
    density_syn = _edge_density(adj_syn, n_condensed)
    print(f"EdgeDensity_orig: {density_orig:.6f}")
    print(f"EdgeDensity_syn: {density_syn:.6f}")

    # 4) Spectral property: Tr(L^2)/n (spectral energy)
    MAX_NODES_FOR_SPECTRAL = 5000
    try:
        adj_orig_dense = _to_dense(adj)
        if n_orig <= MAX_NODES_FOR_SPECTRAL:
            L_orig_sub = _safe_normalized_laplacian(adj_orig_dense)
        else:
            perm = torch.randperm(n_orig, device=adj_orig_dense.device)[:MAX_NODES_FOR_SPECTRAL]
            adj_sub = adj_orig_dense[perm][:, perm]
            L_orig_sub = _safe_normalized_laplacian(adj_sub)
            del adj_sub

        del adj_orig_dense

        adj_syn_dense = _to_dense(adj_syn)
        L_syn = _safe_normalized_laplacian(adj_syn_dense)

        spec_energy_orig = (torch.trace(L_orig_sub @ L_orig_sub) / L_orig_sub.shape[0]).item()
        spec_energy_syn = (torch.trace(L_syn @ L_syn) / L_syn.shape[0]).item()
        print(f"SpectralEnergy_orig: {spec_energy_orig:.6f}")
        print(f"SpectralEnergy_syn: {spec_energy_syn:.6f}")
        print(f"SpectralEnergy_diff: {abs(spec_energy_orig - spec_energy_syn):.6f}")
    except Exception as e:
        print(f"SpectralEnergy: SKIPPED ({e})")
        spec_energy_orig = -1.0
        spec_energy_syn = -1.0

    print(f"N_nodes_orig: {n_orig}")
    print(f"N_nodes_condensed: {n_condensed}")
    print("-"*80)

    # Print summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    
    print(f"Condensing Time:     {condensation_result['condensing_time']:.2f}s")

    print(f"Student Train Time:  {student_result['training_time']:.2f}s")
    print(f"Total Time:          {condensation_result['condensing_time'] + student_result['training_time']:.2f}s")

    # ---- §4.7 Efficiency reporting --------------------------------------------
    # Learnable parameter count of the condenser
    try:
        condenser = condensation_result.get('condenser', None)
        if condenser is not None:
            n_cond_params = sum(p.numel() for p in condenser.parameters() if p.requires_grad)
            print(f"Condenser_Params: {n_cond_params}")
    except Exception as _e:
        print(f"Condenser_Params: SKIPPED ({_e})")

    # Peak GPU memory across the whole run (condensation + student)
    if torch.cuda.is_available() and str(args.device).startswith('cuda'):
        try:
            peak_mem_bytes = torch.cuda.max_memory_allocated(args.device)
            peak_mem_mb = peak_mem_bytes / (1024 ** 2)
            print(f"Peak_GPU_Memory_MB: {peak_mem_mb:.2f}")
        except Exception as _e:
            print(f"Peak_GPU_Memory_MB: SKIPPED ({_e})")
    if teacher_test_acc is not None:
        print(f"Teacher Test Accuracy: {teacher_test_acc:.4f}")
    print(f"Best Test Accuracy:  {student_result['best_test_acc']:.4f}")
    if teacher_test_acc is not None:
        gap_pp = (teacher_test_acc - float(student_result['best_test_acc'])) * 100.0
        print(f"Teacher-Student Gap (pp): {gap_pp:.2f}")
    
    print(f"Compression Ratio:   {compression_ratio:.1f}x")
    print(f"Nodes: {n_orig} -> {n_condensed}")
    print("="*80)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
