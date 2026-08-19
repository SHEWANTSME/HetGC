"""
Spectral-based Graph Condensation for Heterophily Datasets

핵심 개선사항:
1. Feature-Structure Decoupling: SpectralPGE로 특성과 구조 분리
2. Spectral Matching Loss: 고주파 정보 보존
3. Alternating Optimization: Feature와 구조를 번갈아 최적화
#1106 수정사항: Student model을 heterophily-aware 모델로 변경 (GPRGNN/AdaptiveSGC)

제안 A (Decoupled Structure Condensation) 구현

Date: 2024-10-24
Updated: 2024-11-06 (Student model heterophily-aware)
"""

# Import everything from base script
from SimGC_new_student import *
from SimGC_new_student import _to_sparse_t, _row_normalize, _build_sparse_from_edge_index

# Import spectral components
from models.spectral_pge_1024 import SpectralPGE, TopKSparsePGE, HybridSpectralPGE
# Import new heterophily-aware PGEs
from models.new_spectral_pge_0120 import (
    HeterophilyAwareSpectralPGE,
    FrequencyAwareSpectralPGE,
    LabelAwareSparsePGE,
)
from utilss.spectral_loss import (
    combined_spectral_loss,
    efficient_spectral_loss,
    compute_normalized_laplacian,
    compare_spectral_properties,
)
# Import NEW efficient spectral loss
from utilss.efficient_spectral_loss import (
    proxy_spectral_loss,
    stochastic_spectral_loss,
    efficient_spectral_loss as efficient_spectral_loss_new,
)
# Import cached spectral loss
from utilss.cached_spectral_loss import CachedSpectralLoss

#1106 수정사항: Heterophily-aware student model import 수정
# models.gprgnn, models.adaptive_sgc가 아니라 heterophily_teachers.py에 있음
from heterophily_teachers import (
    GPRGNNTeacherOriginal,
    GPRGNNTeacher,
    ASGCTeacher,
    AdaptiveSGCTeacher,
)


def add_spectral_args(parser):
    """Add spectral-specific arguments"""
    # Spectral PGE arguments
    parser.add_argument('--use_spectral_pge', type=int, default=1,
                        help='Use SpectralPGE instead of PGE (1=yes, 0=no)')
    parser.add_argument('--spectral_pge_type', type=str, default='basic',
                    choices=['basic', 'topk', 'hybrid', 'none', 'high_rank_residual', 'frequency_aware', 'label_aware_sparse'],
                    help='Type of SpectralPGE: basic (dense), topk (sparse), hybrid, none, high_rank_residual, frequency_aware, label_aware_sparse')
    
    # New PGE-specific arguments
    parser.add_argument('--rank_low', type=int, default=32,
                        help='Low rank for high-rank residual PGE')
    parser.add_argument('--rank_high', type=int, default=128,
                        help='High rank for high-rank residual PGE')
    parser.add_argument('--n_bands', type=int, default=8,
                        help='Number of frequency bands for frequency-aware PGE')
    parser.add_argument('--rank_per_band', type=int, default=32,
                        help='Rank per frequency band')
    parser.add_argument('--k_neighbors', type=int, default=64,
                        help='Number of neighbors for label-aware sparse PGE')
    parser.add_argument('--embed_dim', type=int, default=64,
                        help='Embedding dimension for label-aware sparse PGE')

    parser.add_argument('--spectral_pge_init', type=str, default='spectral',
                        choices=['spectral', 'random', 'identity'],
                        help='Initialization method for SpectralPGE')
    parser.add_argument('--spectral_alpha', type=float, default=1.0,
                        help='Weight for spectral matching loss')
    parser.add_argument('--spectral_loss_type', type=str, default='combined',
                        choices=['combined', 'efficient', 'distribution_only', 'proxy', 'stochastic', 'cached'],
                        help='Type of spectral loss: combined, efficient, distribution_only, proxy (new, fast), stochastic (new, fastest), cached (best balance)')
    parser.add_argument('--spectral_compute_every', type=int, default=10,
                        help='Compute spectral loss every N iterations (for stochastic mode)')
    parser.add_argument('--spectral_cache_every', type=int, default=5,
                        help='Cache eigenvalues every N iterations (for cached mode)')
    parser.add_argument('--spectral_k_eigs', type=int, default=50,
                        help='Number of eigenvalues to match')
    parser.add_argument('--alternate_every', type=int, default=50,
                        help='Alternating optimization frequency')
    parser.add_argument('--optimize_structure_steps', type=int, default=10,
                        help='Number of steps to optimize structure in alternating')
    
    # Student model hyperparameters (aliases for compatibility)
    parser.add_argument('--student_nlayers', type=int, default=None,
                        help='Student model number of layers (overrides --nlayers if set)')
    parser.add_argument('--student_dropout', type=float, default=None,
                        help='Student model dropout (overrides --dropout if set)')
    parser.add_argument('--student_epochs', type=int, default=None,
                        help='Student training epochs (overrides --student_model_loop if set)')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Weight decay for student optimizer')
    
    # GPU selection
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device ID (0 or 1)')
    
    #1106 수정사항: Student model type selection
    parser.add_argument('--student_model_type', type=str, default='gprgnn',
                        choices=['gcn', 'gprgnn', 'asgc'],
                        help='Type of student model: gcn (baseline), gprgnn, asgc (heterophily-aware)')
    parser.add_argument('--student_variant', type=str, default='mix',
                        choices=['original', 'mix'],
                        help='Variant for GPRGNN student model')
    
    return parser


def main_spectral():
    """Main function with spectral condensation"""
    parser = argparse.ArgumentParser(description='Spectral Graph Condensation')
    
    # Load base arguments
    parser = get_parser()
    
    # Add spectral arguments
    parser = add_spectral_args(parser)
    
    args = parser.parse_args()
    
    # Handle argument aliases and overrides
    if args.student_nlayers is not None:
        args.nlayers = args.student_nlayers
    if args.student_dropout is not None:
        args.dropout = args.student_dropout
    if args.student_epochs is not None:
        args.student_model_loop = args.student_epochs
    
    # Original condensation logic but with modifications
    print("\n" + "="*80)
    print("🌟 Spectral-based Graph Condensation (Proposal A)")
    print("="*80)
    print(f"  GPU Device: cuda:{args.gpu}")
    print(f"  Feature-Structure Decoupling: {'ON' if args.use_spectral_pge else 'OFF'}")
    print(f"  SpectralPGE Type: {args.spectral_pge_type}")
    print(f"  Spectral Loss Weight: {args.spectral_alpha}")
    print(f"  Alternating Optimization: Every {args.alternate_every} steps")
    #1106 수정사항: Student model type 출력
    print(f"  Student Model Type: {args.student_model_type.upper()}")
    print(f"  Student NLayers: {args.nlayers}")
    print(f"  Student Dropout: {args.dropout}")
    print(f"  Student Epochs: {args.student_model_loop}")
    print(f"  Weight Decay: {args.weight_decay}")
    print("="*80 + "\n")
    
    # Call original main with hooks
    _run_condensation_with_spectral(args)


#1106 수정사항: Heterophily-aware student model 생성 함수
def build_student_model(args, nfeat, nclass, device):
    """Build student model based on args.student_model_type"""
    if args.student_model_type == 'gcn':
        # Original GCN (baseline)
        from models.basicgnn import GCN as GCN_PYG
        return GCN_PYG(
            nfeat=nfeat,
            nhid=args.hidden or 256,
            nclass=nclass,
            nlayers=args.nlayers,
            dropout=args.dropout or 0.0
        ).to(device)
    
    elif args.student_model_type == 'gprgnn':
        #1106 수정사항: GPRGNN student model (variant에 따라 선택)
        if args.student_variant == 'original':
            return GPRGNNTeacherOriginal(
                in_dim=nfeat,
                out_dim=nclass,
                hidden_dim=args.hidden or 64,
                num_hops=args.nlayers,
                dropout=args.dropout or 0.5,
                dprate=0.5,
                alpha=0.1,
                init='PPR'
            ).to(device)
        else:  # 'mix' variant
            return GPRGNNTeacher(
                in_dim=nfeat,
                out_dim=nclass,
                hidden_dim=None,
                num_hops=args.nlayers,
                init='ppr',
                alpha=0.1,
                dropout=args.dropout or 0.5,
                use_bn=False
            ).to(device)
    
    elif args.student_model_type == 'asgc':
        #1106 수정사항: AdaptiveSGC student model (new version - end-to-end trainable)
        return ASGCTeacher(
            in_dim=nfeat,
            out_dim=nclass,
            num_hops=args.nlayers,
            dropout=args.dropout or 0.5
        ).to(device)

    elif args.student_model_type == 'appnp':
        from models.appnp_student import APPNPStudent
        return APPNPStudent(
            in_dim=nfeat,
            hidden_dim=args.hidden or 64,
            out_dim=nclass,
            K=10,
            alpha=0.1,
            dropout=args.dropout or 0.5,
        ).to(device)

    else:
        raise ValueError(f"Unknown student model type: {args.student_model_type}")


def _run_condensation_with_spectral(args):
    """Run condensation with spectral modifications"""
    
    # Set seed
    set_seed(int(args.seed))
    
    # Set device with GPU selection
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu}'
        torch.cuda.set_device(args.gpu)
    else:
        device = 'cpu'
    
    # Load data (same as original)
    import deeprobust.graph.utils as dr_utils
    from utils import get_dataset
    
    data = get_dataset(
        str(args.dataset),
        normalize_features=True,
        override_fixed_split=True, # 이게 False로 되어있었음 -> True로 변경
        # True로 변경하면 
        val_size=0.2,
        test_size=0.2,
        split_seed=int(args.seed),
    )
    
    adj_raw, feat = dr_utils.to_tensor(data.adj, data.features, device='cpu')
    labels = torch.LongTensor(data.labels).to(device)
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    d, nclass = feat.shape[1], int(labels.max() + 1)
    n = labels.size(0)
    
    print(f"[Data] {args.dataset}: n={n}, d={d}, classes={nclass}")
    print(f"  Train: {len(idx_train)}, Val: {len(idx_val)}, Test: {len(idx_test)}")
    
    # Normalize adjacency
    if dr_utils.is_sparse_tensor(adj_raw):
        adj_raw = dr_utils.normalize_adj_tensor(adj_raw, sparse=True)
    else:
        adj_raw = dr_utils.normalize_adj_tensor(adj_raw)
    
    adj_raw_t = _to_sparse_t(adj_raw).to(device)
    feat = feat.to(device)
    
    # Homophily check
    h_ratio = compute_homophily_ratio(adj_raw_t, labels)
    is_hetero_mode = (h_ratio < 0.5) if args.auto_homophily else (args.dataset in HETERO_DATASETS)
    print(f"[Mode] Homophily={h_ratio:.3f} → {'Heterophily' if is_hetero_mode else 'Homophily'} mode")
    
    # Load teacher
    print("\n[Loading Teacher...]")
    teacher_ckpt = args.teacher_ckpt_override or f"saved_model/teacher/{args.dataset}_teacher.pt"
    if not os.path.exists(teacher_ckpt):
        raise FileNotFoundError(f"Teacher checkpoint not found: {teacher_ckpt}")
    
    state = torch.load(teacher_ckpt, map_location='cpu')
    
    # Infer model type and variant from state dict
    model_type = 'hybrid'  # default
    variant = 'mix'  # default
    num_hops = None  # 👈 None으로 초기화 (checkpoint에서 추론)
    hidden_dim = None
    
    # Check if it's a Hybrid model (has "gpr." or "asgc." prefix) or single model
    has_gpr_prefix = any(k.startswith('gpr.') for k in state.keys())
    has_asgc_prefix = any(k.startswith('asgc.') for k in state.keys())
    has_mix_logit = 'mix_logit' in state
    
    if has_gpr_prefix or has_asgc_prefix or has_mix_logit:
        # Hybrid model
        model_type = 'hybrid'
        if 'gpr.lin1.weight' in state:
            variant = 'original'
            hidden_dim = state['gpr.lin1.weight'].shape[0]
            if 'gpr.prop.temp' in state:
                num_hops = state['gpr.prop.temp'].shape[0] - 1
        elif 'gpr.gamma' in state:  # 👈 Mix variant
            variant = 'mix'
            num_hops = state['gpr.gamma'].shape[0] - 1
            if 'gpr.encoder.0.weight' in state:
                hidden_dim = state['gpr.encoder.0.weight'].shape[0]
        elif 'gpr.encoder.0.weight' in state:
            variant = 'mix'
            hidden_dim = state['gpr.encoder.0.weight'].shape[0]
            # num_hops는 다른 키에서 추론 시도
    else:
        # Single model (GPRGNN or AdaptiveSGC)
        if 'gamma' in state:
            # GPRGNN
            model_type = 'gprgnn'
            num_hops = state['gamma'].shape[0] - 1  # 👈 먼저 추론
            if 'lin1.weight' in state:
                variant = 'original'
                hidden_dim = state['lin1.weight'].shape[0]
                if 'prop.temp' in state:
                    num_hops = state['prop.temp'].shape[0] - 1
            elif 'encoder.0.weight' in state:
                variant = 'mix'
                hidden_dim = state['encoder.0.weight'].shape[0]
        elif 'coeffs' in state:
            # AdaptiveSGC
            model_type = 'asgc'
            num_hops = state['coeffs'].shape[1] - 1  # 👈 shape[1]!
    
    # Fallback: args.nlayers를 사용 (마지막 수단)
    if num_hops is None:
        num_hops = args.nlayers
        print(f"[Warning] Could not infer num_hops from checkpoint, using args.nlayers={num_hops}")
    
    teacher_model = build_teacher(
        name=model_type,
        in_dim=d,
        out_dim=nclass,
        num_hops=num_hops,
        dropout=args.dropout,
        hidden_dim=hidden_dim,
        variant=variant if model_type in ['hybrid', 'gprgnn'] else None,
    ).to(device)
    
    teacher_model.load_state_dict(state)
    teacher_model.eval()
    print(f"[Teacher] Loaded: {teacher_ckpt}")
    print(f"  Model type: {model_type}, Variant: {variant}, Num hops: {num_hops}, Hidden: {hidden_dim}")
    
    # Evaluate teacher
    with torch.no_grad():
        teacher_out = teacher_model.forward(feat, adj_raw_t.to(device))
        teacher_acc = dr_utils.accuracy(teacher_out[idx_test], labels[idx_test]).item()
        print(f"[Teacher] Test accuracy: {teacher_acc:.4f}")
    
    # Prepare synthetic graph
    print("\n[Initializing Synthetic Graph...]")
    n_syn = int(n * args.reduction_rate)
    print(f"  Original nodes: {n}, Synthetic nodes: {n_syn} ({args.reduction_rate*100:.1f}%)")
    
    # Synthetic labels (class-balanced)
    from collections import Counter
    labels_train = labels[idx_train]
    cnt = Counter(labels_train.cpu().numpy())
    labels_syn = []
    for c in range(nclass):
        if c in cnt:
            labels_syn += [c] * int(np.ceil(cnt[c] * args.reduction_rate))
    
    # Ensure labels_syn has exactly n_syn elements
    if len(labels_syn) < n_syn:
        # Pad with random classes if needed
        remaining = n_syn - len(labels_syn)
        labels_syn += [c % nclass for c in range(remaining)]
    labels_syn = torch.LongTensor(labels_syn[:n_syn]).to(device)
    
    # Synthetic features (learnable)
    feat_syn = nn.Parameter(torch.randn(n_syn, d, device=device, requires_grad=True))
    
    # ★ SpectralPGE (Feature-independent!)
    if args.use_spectral_pge:
        print(f"\n[SpectralPGE] Type: {args.spectral_pge_type}, Init: {args.spectral_pge_init}")
        
        if args.spectral_pge_type == 'basic':
            pge = SpectralPGE(
                nfeat=d,
                nnodes=n_syn,
                device=device,
                args=args,
                init_method=args.spectral_pge_init
            ).to(device)
            
        elif args.spectral_pge_type == 'topk':
            pge = TopKSparsePGE(
                nfeat=d,
                nnodes=n_syn,
                k=args.syn_topk or 32,
                device=device,
                args=args
            ).to(device)
            
        elif args.spectral_pge_type == 'hybrid':
            pge = HybridSpectralPGE(
                nfeat=d,
                nnodes=n_syn,
                device=device,
                args=args
            ).to(device)
            
        elif args.spectral_pge_type == 'high_rank_residual':
            pge = HeterophilyAwareSpectralPGE(
                nfeat=d,
                nnodes=n_syn,
                rank_low=getattr(args, 'rank_low', 32),
                rank_high=getattr(args, 'rank_high', 128),
                device=device,
                args=args
            ).to(device)
            print(f"  Low rank: {getattr(args, 'rank_low', 32)}, High rank: {getattr(args, 'rank_high', 128)}")
            
        elif args.spectral_pge_type == 'frequency_aware':
            pge = FrequencyAwareSpectralPGE(
                nfeat=d,
                nnodes=n_syn,
                rank_per_band=getattr(args, 'rank_per_band', 32),
                n_bands=getattr(args, 'n_bands', 8),
                device=device,
                args=args
            ).to(device)
            print(f"  Bands: {getattr(args, 'n_bands', 8)}, Rank per band: {getattr(args, 'rank_per_band', 32)}")
            
        elif args.spectral_pge_type == 'label_aware_sparse':
            # Label-aware PGE needs labels
            pge = LabelAwareSparsePGE(
                nfeat=d,
                nnodes=n_syn,
                labels=labels_syn,
                n_classes=nclass,
                k=getattr(args, 'k_neighbors', 64),
                embed_dim=getattr(args, 'embed_dim', 64),
                device=device,
                args=args
            ).to(device)
            print(f"  k neighbors: {getattr(args, 'k_neighbors', 64)}, Embed dim: {getattr(args, 'embed_dim', 64)}")
            # Print heterophily stats
            if hasattr(pge, 'get_heterophily_stats'):
                stats = pge.get_heterophily_stats()
                print(f"  Initial heterophily ratio: {stats['homophily_ratio']:.4f}")
                print(f"  Inter-class bias: {stats['hetero_bias']:.4f}")
            
        elif args.spectral_pge_type == 'none': # 1025 새벽에 추가
            # Disable spectral PGE (fallback to original PGE)
            from models.parametrized_adj import PGE
            pge = PGE(nfeat=d, nnodes=n_syn, device=device, args=args).to(device)
            print("[PGE] Using original feature-dependent PGE (spectral disabled)")
        
        print(f"  Parameters: {pge.get_num_params():,}")
        
    else:
        # Use original PGE
        from models.parametrized_adj import PGE
        pge = PGE(nfeat=d, nnodes=n_syn, device=device, args=args).to(device)
        print(f"[PGE] Using original feature-dependent PGE")
    
    # Validation model (for feature propagation)
    from models.basicgnn import SGC as SGC_PYG
    validation_model = SGC_PYG(
        nfeat=d,
        nhid=args.hidden or 256,
        nclass=nclass,
        nlayers=args.nlayers,
        sgc=True
    ).to(device)
    
    # Optimizers
    opt_feat = optim.Adam([feat_syn], lr=args.lr_feat or 0.05)
    opt_pge = optim.Adam(pge.parameters(), lr=args.lr_pge or 0.01)
    
    # Prepare real graph statistics
    print("\n[Computing Real Graph Statistics...]")
    with torch.no_grad():
        # # Convert SparseTensor to dense for spectral analysis -> 기존 코드 내용(1025) -> OOM Error
        # row, col, val = adj_raw_t.coo()
        # adj_orig_dense = torch.zeros(n, n, device=device)
        # adj_orig_dense[row, col] = val
        
        # # Sample for efficiency (if too large)
        # if n > 2000:
        #     print(f"  Graph too large ({n} nodes), sampling 2000 nodes for spectral matching")
        #     sample_idx = torch.randperm(n, device=device)[:2000]
        #     adj_orig_sample = adj_orig_dense[sample_idx][:, sample_idx]
        # else:
        #     adj_orig_sample = adj_orig_dense
        
        # # Compute spectral properties
        # print("  Computing eigenvalues...")
        # try:
        #     L_orig = compute_normalized_laplacian(adj_orig_sample)
        #     k_eigs = min(args.spectral_k_eigs, adj_orig_sample.size(0))
        #     eigs_orig = torch.linalg.eigvalsh(L_orig)[-k_eigs:]
        #     print(f"  Top-{k_eigs} eigenvalues computed")
        # except Exception as e:
        #     print(f"  [Warning] Eigenvalue computation failed: {e}")
        #     eigs_orig = None
        # Sample first to avoid OOM for large graphs
        try:
            row, col, val = adj_raw_t.coo()
            
            # Sample nodes first for large graphs (before creating dense matrix)
            if n > 2000:
                print(f"  Graph too large ({n} nodes), sampling 2000 nodes for spectral matching")
                sample_idx = torch.randperm(n, device=device)[:2000]
                
                # Filter edges to only include sampled nodes
                # Create mapping from original idx to sampled idx
                node_mask = torch.zeros(n, dtype=torch.bool, device=device)
                node_mask[sample_idx] = True
                edge_mask = node_mask[row] & node_mask[col]
                
                row_sampled = row[edge_mask]
                col_sampled = col[edge_mask]
                val_sampled = val[edge_mask]
                
                # Remap indices to [0, sample_size)
                idx_map = torch.zeros(n, dtype=torch.long, device=device)
                idx_map[sample_idx] = torch.arange(len(sample_idx), device=device)
                row_sampled = idx_map[row_sampled]
                col_sampled = idx_map[col_sampled]
                
                # Create dense adjacency for sampled subgraph
                n_sample = len(sample_idx)
                adj_orig_sample = torch.zeros(n_sample, n_sample, device=device)
                adj_orig_sample[row_sampled, col_sampled] = val_sampled
                print(f"  Sampled subgraph: {n_sample} nodes, {edge_mask.sum().item()} edges")
                
            else:
                # Small graph: create full dense matrix
                print(f"  Creating dense adjacency matrix for {n} nodes...")
                adj_orig_dense = torch.zeros(n, n, device=device)
                adj_orig_dense[row, col] = val
                adj_orig_sample = adj_orig_dense
            
            # Compute spectral properties
            print("  Computing eigenvalues...")
            try:
                L_orig = compute_normalized_laplacian(adj_orig_sample)
                k_eigs = min(args.spectral_k_eigs, adj_orig_sample.size(0))
                eigs_orig = torch.linalg.eigvalsh(L_orig)[-k_eigs:]
                print(f"  Top-{k_eigs} eigenvalues computed: {eigs_orig[:5].cpu().numpy()}")
            except Exception as e:
                print(f"  [Warning] Eigenvalue computation failed: {e}")
                eigs_orig = None
                
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  [OOM Error] Failed to create dense matrix even after sampling")
                print(f"  Falling back: Spectral loss will be disabled for this run")
                eigs_orig = None
                adj_orig_sample = None
                # Clear cache to recover memory
                torch.cuda.empty_cache()
            else:
                raise e
    
    # Condensation loop
    print(f"\n[Condensing] Starting {args.condensing_loop} iterations...")
    print("="*80)
    
    best_val = 0.0
    best_test = 0.0
    
    # Initialize cached spectral loss (if using cached mode)
    cached_spectral_loss_fn = None
    if args.spectral_loss_type == 'cached' and adj_orig_sample is not None:
        cached_spectral_loss_fn = CachedSpectralLoss(
            k_eigs=args.spectral_k_eigs,
            cache_every=getattr(args, 'spectral_cache_every', 5)
        )
        # Pre-compute original eigenvalues
        cached_spectral_loss_fn.compute_and_cache_original(adj_orig_sample)
    
    for step in range(args.condensing_loop + 1):
        teacher_model.eval()
        
        # === Alternating Optimization ===
        # Every 'alternate_every' steps, switch between feature and structure
        if step % args.alternate_every < args.optimize_structure_steps:
            # Optimize structure (freeze features)
            opt_pge.zero_grad()
            feat_syn.requires_grad = False
        else:
            # Optimize features (freeze structure)
            opt_feat.zero_grad()
            feat_syn.requires_grad = True
        
        # Generate synthetic adjacency
        if args.use_spectral_pge:
            if args.spectral_pge_type == 'topk' or args.spectral_pge_type == 'label_aware_sparse':
                # Returns sparse (edge_index, edge_weight)
                pge_output = pge()
                if isinstance(pge_output, tuple):
                    edge_index_syn, edge_weight_syn = pge_output
                else:
                    # Fallback: if it returns dense, convert
                    adj_syn_soft = pge_output
                    adj_syn = adj_syn_soft.clone()
                    adj_syn[adj_syn < args.threshold] = 0
                    edge_index_syn = torch.nonzero(adj_syn).T
                    edge_weight_syn = adj_syn[edge_index_syn[0], edge_index_syn[1]]
                
                # Convert to dense for some losses
                adj_syn_soft = torch.zeros(n_syn, n_syn, device=device)
                if edge_index_syn.size(1) > 0:
                    adj_syn_soft[edge_index_syn[0], edge_index_syn[1]] = edge_weight_syn
            else:
                # Returns dense (high_rank_residual, frequency_aware, basic, hybrid)
                adj_syn_soft = pge()  # Note: No features input!
                
                # Sparsify
                if args.syn_topk > 0:
                    k = min(args.syn_topk, n_syn)
                    vals, idxs = torch.topk(adj_syn_soft, k=k, dim=1)
                    mask = torch.zeros_like(adj_syn_soft)
                    mask.scatter_(1, idxs, 1.0)
                    adj_syn_soft = adj_syn_soft * mask
                
                # Hard threshold
                adj_syn = adj_syn_soft.clone()
                adj_syn[adj_syn < args.threshold] = 0
                edge_index_syn = torch.nonzero(adj_syn).T
                edge_weight_syn = adj_syn[edge_index_syn[0], edge_index_syn[1]]
        else:
            # Original PGE (feature-dependent)
            adj_syn_soft = pge(feat_syn)
            adj_syn = adj_syn_soft.clone()
            adj_syn[adj_syn < args.threshold] = 0
            edge_index_syn = torch.nonzero(adj_syn).T
            edge_weight_syn = adj_syn[edge_index_syn[0], edge_index_syn[1]]
        
        # Normalize edges
        edge_index_syn, edge_weight_syn = gcn_norm(edge_index_syn, edge_weight_syn, n_syn)
        
        # === Compute Losses ===
        
        # 1. Teacher alignment loss
        output_syn = teacher_model.forward(feat_syn, edge_index_syn, edge_weight=edge_weight_syn)
        hard_loss = F.nll_loss(output_syn, labels_syn)
        
        # 2. Feature distribution loss (concat loss)
        concat_loss = torch.tensor(0.0, device=device)
        if args.feat_alpha > 0:
            # Propagate features on synthetic graph
            with torch.no_grad():
                validation_model.eval()
                concat_feat = feat[idx_train].to(device)
                temp = feat
                for _ in range(args.nlayers):
                    aggr = validation_model.convs[0].propagate(adj_raw_t.to(device), x=temp)
                    concat_feat = torch.cat((concat_feat, aggr[idx_train]), dim=1)
                    temp = aggr
                
                # Per-class mean/std
                num_class_dict = Counter(labels_train.cpu().numpy())
                concat_feat_mean = []
                concat_feat_std = []
                coeff = []
                coeff_sum = 0.0
                for c in range(nclass):
                    if c in num_class_dict:
                        index = torch.where(labels_train == c)
                        coe = num_class_dict[c] / max(num_class_dict.values())
                        coeff_sum += coe
                        coeff.append(coe)
                        concat_feat_mean.append(concat_feat[index].mean(dim=0))
                        concat_feat_std.append(concat_feat[index].std(dim=0))
                    else:
                        coeff.append(0.0)
                        concat_feat_mean.append(None)
                        concat_feat_std.append(None)
            
            # Synthetic graph propagation
            concat_feat_syn = feat_syn
            temp_syn = feat_syn
            for _ in range(args.nlayers):
                aggr_syn = validation_model.convs[0].propagate(edge_index_syn, x=temp_syn, edge_weight=edge_weight_syn)
                concat_feat_syn = torch.cat((concat_feat_syn, aggr_syn), dim=1)
                temp_syn = aggr_syn
            
            # Per-class matching
            mse = nn.MSELoss()
            for c in range(nclass):
                if c in num_class_dict and concat_feat_mean[c] is not None:
                    index = torch.where(labels_syn == c)
                    if feat_syn[index].shape[0] > 0:
                        mean_loss = coeff[c] * mse(concat_feat_mean[c], concat_feat_syn[index].mean(dim=0))
                        if feat_syn[index].shape[0] > 1:
                            std_loss = coeff[c] * mse(concat_feat_std[c], concat_feat_syn[index].std(dim=0))
                            concat_loss += (mean_loss + std_loss)
                        else:
                            concat_loss += mean_loss
            
            concat_loss = concat_loss / max(coeff_sum, 1e-12)
        
        # 3. ★ Spectral Matching Loss (NEW!)
        spectral_loss = torch.tensor(0.0, device=device)
        if args.spectral_alpha > 0 and args.use_spectral_pge and adj_orig_sample is not None:
            try:
                if args.spectral_loss_type == 'combined':
                    weights = {
                        'distribution': 1.0,
                        'trace': 0.5,
                        'gap': 0.3,
                        'freq_response': 0.0,  # Skip for efficiency
                    }
                    spectral_loss, components = combined_spectral_loss(
                        adj_syn_soft, adj_orig_sample, weights=weights
                    )
                    
                elif args.spectral_loss_type == 'efficient':
                    spectral_loss = efficient_spectral_loss(adj_syn_soft, adj_orig_sample)
                    
                elif args.spectral_loss_type == 'distribution_only':
                    from utils.spectral_loss_1024 import spectral_distribution_loss
                    spectral_loss = spectral_distribution_loss(
                        adj_syn_soft, adj_orig_sample, k=args.spectral_k_eigs, alpha=1.0
                    )
                
                elif args.spectral_loss_type == 'proxy':
                    # NEW: Proxy loss (no eigenvalue computation)
                    spectral_loss = proxy_spectral_loss(adj_syn_soft, adj_orig_sample)
                
                elif args.spectral_loss_type == 'stochastic':
                    # NEW: Stochastic loss (compute every N iterations)
                    spectral_loss = stochastic_spectral_loss(
                        adj_syn_soft, adj_orig_sample, 
                        step=step,
                        compute_every=getattr(args, 'spectral_compute_every', 10),
                        sample_size=500
                    )
                
                elif args.spectral_loss_type == 'cached':
                    # NEW: Cached loss (best balance of speed and accuracy)
                    if cached_spectral_loss_fn is not None:
                        spectral_loss = cached_spectral_loss_fn(
                            adj_syn_soft, adj_orig_sample, step
                        )
                    else:
                        # Fallback if not initialized
                        spectral_loss = torch.tensor(0.0, device=device)
                    
            except Exception as e:
                print(f"[Warning] Spectral loss computation failed: {e}")
                spectral_loss = torch.tensor(0.0, device=device)
        elif args.spectral_alpha > 0 and args.use_spectral_pge and adj_orig_sample is None:
            # Spectral loss disabled due to OOM
            if step == 0:
                print(f"[Info] Spectral loss is disabled due to memory constraints")
        
        # 4. Heterophily losses (optional, keep for compatibility)
        mixing_loss = torch.tensor(0.0, device=device)
        transition_loss = torch.tensor(0.0, device=device)
        
        if is_hetero_mode and args.mixing_alpha > 0:
            # Class mixing matrix (simplified)
            label_onehot = F.one_hot(labels_syn, num_classes=nclass).float()
            exp_mix = label_onehot.t() @ adj_syn_soft @ label_onehot
            exp_mix = (exp_mix + exp_mix.t()) / (exp_mix.sum() + 1e-12)
            
            # Real mixing (from training nodes)
            with torch.no_grad():
                row, col, _ = adj_raw_t.coo()
                train_mask_bool = torch.zeros(n, dtype=torch.bool, device=device)
                train_mask_bool[idx_train] = True
                edge_mask = train_mask_bool[row] & train_mask_bool[col]
                row_train, col_train = row[edge_mask], col[edge_mask]
                
                real_mix = torch.zeros(nclass, nclass, device=device)
                for c1 in range(nclass):
                    for c2 in range(nclass):
                        mask = (labels[row_train] == c1) & (labels[col_train] == c2)
                        real_mix[c1, c2] = mask.sum().float()
                real_mix = (real_mix + real_mix.t()) / (real_mix.sum() + 1e-12)
            
            mixing_loss = F.mse_loss(exp_mix, real_mix)
        
        # Total loss
        loss = (
            1.0 * hard_loss +
            args.feat_alpha * concat_loss +
            args.spectral_alpha * spectral_loss +
            args.mixing_alpha * mixing_loss
        )
        
        # Backward
        loss.backward()
        
        # Step optimizer (alternating)
        if step % args.alternate_every < args.optimize_structure_steps:
            opt_pge.step()
        else:
            opt_feat.step()
        
        # Logging
        if step % 100 == 0 or step == args.condensing_loop:
            with torch.no_grad():
                # Teacher accuracy on synthetic graph
                teacher_model.eval()
                output_syn_eval = teacher_model.forward(feat_syn, edge_index_syn, edge_weight=edge_weight_syn)
                teacher_syn_acc = dr_utils.accuracy(output_syn_eval, labels_syn).item()
            
            # Quick student evaluation (outside no_grad)
            if step % 100 == 0:
                #1106 수정사항: Heterophily-aware student model 사용
                student = build_student_model(args, d, nclass, device)
                
                # Train student on synthetic graph (mini training)
                # Detach synthetic graph to avoid gradient issues
                feat_syn_detach = feat_syn.detach()
                edge_index_syn_detach = edge_index_syn.detach() if isinstance(edge_index_syn, torch.Tensor) else edge_index_syn
                edge_weight_syn_detach = edge_weight_syn.detach() if isinstance(edge_weight_syn, torch.Tensor) else edge_weight_syn
                
                opt_student = optim.Adam(student.parameters(), lr=float(args.lr_model), weight_decay=float(args.weight_decay))
                
                # Use student_epochs parameter (increased from 100)
                student_train_epochs = args.student_model_loop if hasattr(args, 'student_model_loop') else 100
                for _ in range(student_train_epochs):
                    student.train()
                    #1106 수정사항: Forward 호출 시 edge_weight 처리
                    if args.student_model_type == 'gcn':
                        out_s = student.forward(feat_syn_detach, edge_index_syn_detach, edge_weight=edge_weight_syn_detach)
                    else:
                        # GPRGNN/AdaptiveSGC: edge_index와 edge_weight를 직접 사용
                        out_s = student.forward(feat_syn_detach, edge_index_syn_detach, edge_weight=edge_weight_syn_detach)
                    
                    loss_s = F.nll_loss(out_s, labels_syn)
                    opt_student.zero_grad()
                    loss_s.backward()
                    opt_student.step()
                
                # Eval on full graph
                with torch.no_grad():
                    student.eval()
                    #1106 수정사항: Full graph evaluation
                    if args.student_model_type == 'gcn':
                        out_full = student.forward(feat, adj_raw_t.to(device))
                    else:
                        # GPRGNN/AdaptiveSGC: SparseTensor를 edge_index로 변환
                        row, col, val = adj_raw_t.coo()
                        edge_index_full = torch.stack([row, col], dim=0)
                        out_full = student.forward(feat, edge_index_full, edge_weight=val)
                    
                    test_acc = dr_utils.accuracy(out_full[idx_test], labels[idx_test]).item()
                
                    if test_acc > best_test:
                        best_test = test_acc
                    
                    print(f"[Step {step:04d}] Loss: {loss.item():.4f} | "
                          f"Teacher@Syn: {teacher_syn_acc:.2f} | "
                          f"Test: {test_acc:.4f} (best: {best_test:.4f})")
                    print(f"  └─ hard: {hard_loss.item():.4f}, concat: {concat_loss.item():.4f}, "
                          f"spectral: {spectral_loss.item():.4f}")
            else:
                # Only print teacher accuracy (no student evaluation)
                with torch.no_grad():
                    teacher_model.eval()
                    output_syn_eval = teacher_model.forward(feat_syn, edge_index_syn, edge_weight=edge_weight_syn)
                    teacher_syn_acc = dr_utils.accuracy(output_syn_eval, labels_syn).item()
                
                print(f"[Step {step:04d}] Loss: {loss.item():.4f} | Teacher@Syn: {teacher_syn_acc:.2f}")
                print(f"  └─ hard: {hard_loss.item():.4f}, concat: {concat_loss.item():.4f}, spectral: {spectral_loss.item():.4f}")
            
            # Spectral analysis (every 500 steps) - outside the if/else
            if step % 500 == 0 and args.spectral_alpha > 0 and adj_orig_sample is not None:
                print("\n  [Spectral Analysis]")
                compare_spectral_properties(adj_syn_soft, adj_orig_sample, 
                                              name_syn='Synthetic', name_orig='Original')
    
    print("\n" + "="*80)
    print(f"[Done] Best Test Accuracy: {best_test:.4f}")
    print("="*80)
    
    # Save results
    save_dir = f"logs/final_condensed_graph_pt/{args.dataset}"
    os.makedirs(save_dir, exist_ok=True)
    
    torch.save(feat_syn.data, f"{save_dir}/feat_syn.pt")
    torch.save(pge.state_dict(), f"{save_dir}/pge.pt")
    torch.save({'test_acc': best_test, 'args': args}, f"{save_dir}/results.pt")
    
    print(f"\n[Saved] Results saved to {save_dir}/")


def get_parser():
    """Get argument parser (copy from original)"""
    parser = argparse.ArgumentParser()
    
    # Basic
    parser.add_argument('--dataset', type=str, default='Texas')
    parser.add_argument('--reduction_rate', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    
    # Teacher
    parser.add_argument('--teacher_ckpt_override', type=str, default='')
    parser.add_argument('--teacher_model', type=str, default='Hybrid')
    parser.add_argument('--nlayers', type=int, default=2)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--auto_homophily', type=int, default=1)
    
    # Condensation
    parser.add_argument('--condensing_loop', type=int, default=1500)
    parser.add_argument('--threshold', type=float, default=0.01)
    parser.add_argument('--syn_topk', type=int, default=32)
    parser.add_argument('--lr_feat', type=float, default=0.05)
    parser.add_argument('--lr_pge', type=float, default=0.01)
    
    # Loss weights
    parser.add_argument('--feat_alpha', type=float, default=5.0)
    parser.add_argument('--mixing_alpha', type=float, default=1.0)
    
    # Student
    parser.add_argument('--student_model', type=str, default='GCN')
    parser.add_argument('--lr_model', type=float, default=0.01,
                        help='Learning rate for student model training')
    #1106 수정사항: 누락된 student_model_loop argument 추가
    parser.add_argument('--student_model_loop', type=int, default=600,
                        help='Number of training epochs for student model')
    
    return parser


if __name__ == '__main__':
    main_spectral()

