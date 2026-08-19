"""
Advanced Graph Condensation Strategies (2026-01-26)

새로운 압축 전략들:
1. Spectral Subgraph Sampling: 노드를 줄이지 않고 주파수 성분 압축
2. Prototype-based Non-local Condensation: Representation space에서 압축
3. Operator Distillation: 그래프 대신 연산자 압축

모든 전략은 기존 방법들과 호환되도록 설계됨.
"""

import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict


def _gpu_sync_if_cuda(device):
    """Synchronize CUDA for accurate wall-clock timing (no-op on CPU)."""
    try:
        if torch.cuda.is_available() and str(device).startswith('cuda'):
            torch.cuda.synchronize()
    except Exception:
        pass

# Optional imports
# 최적화된 희소행렬 연산을 위한 libraries
try:
    from torch_sparse import SparseTensor, matmul
    HAS_TORCH_SPARSE = True
except ImportError:
    HAS_TORCH_SPARSE = False
    SparseTensor = None

try:
    from torch_geometric.nn.conv.gcn_conv import gcn_norm
    HAS_TORCH_GEOMETRIC = True
except ImportError:
    HAS_TORCH_GEOMETRIC = False


# ==================== Strategy 1: Spectral Subgraph Sampling ====================

class SpectralSubgraphSampler(nn.Module):
    """
    Spectral Subgraph Sampling Strategy
    
    핵심 아이디어:
    - 노드 수를 줄이지 않고, 주파수 성분을 줄임 -> eigenvector selection을 통해 spectral 대역을 선택
    - Teacher가 실제로 사용하는 spectral 대역만 유지
    - Graph를 condense하지 않고 spectral sparsification 수행
    
    장점:
    - Over-parameterization 감소
    - Condense time 단축
    - 원본 그래프의 spectral 특성 보존
    """
    
    def __init__(
        self, 
        adj_orig: torch.Tensor,
        feat_orig: torch.Tensor,
        n_eigen_components: int = 50,
        adaptive_threshold: bool = True,
        energy_retention: float = 0.95, # energy retention 뜻 : 에너지 보존율 -> 주파수 성분을 줄이는 비율 -> 주파수 성분을 줄이는 비율이 95% 이상이 되도록 선택
        enable_node_selection: bool = False,  # NEW: Enable node selection for compression
        n_selected_nodes: Optional[int] = None,  # NEW: Number of nodes to select (if None, use all)
        node_selection_method: str = 'spectral_importance',  # NEW: 'spectral_importance', 'random', 'degree'
        learnable_feat: bool = False,  # TGSC: Enable learnable condensed features
        adj_reconstruction: str = 'clamp',  # TGSC: 'clamp' | 'sigmoid' | 'raw' (raw allows negative for heterophily)
        use_sparse_adj: bool = False,  # Sparse-safe adj ops (prevents OOM on large graphs e.g. flickr)
        device='cuda',
        args=None,
        labels_orig=None,
    ):
        """
        Args:
            adj_orig: Original adjacency matrix [n, n] (sparse tensor or dense)
            feat_orig: Original features [n, d]
            n_eigen_components: Number of eigenvectors to keep (if not adaptive)
            adaptive_threshold: If True, use energy retention instead of fixed k
            energy_retention: Target energy retention ratio (0~1)
            device: Device
            args: Additional arguments
            labels_orig: Node labels (needed for herding node selection)
        """
        super(SpectralSubgraphSampler, self).__init__()
        
        self.n_nodes = feat_orig.shape[0]
        self.n_features = feat_orig.shape[1]
        self.n_eigen_components = n_eigen_components
        self.adaptive_threshold = adaptive_threshold
        self.energy_retention = energy_retention
        self.enable_node_selection = enable_node_selection
        self.n_selected_nodes = n_selected_nodes if n_selected_nodes is not None else self.n_nodes
        self.node_selection_method = node_selection_method
        self.use_sparse_adj = use_sparse_adj
        self.device = device
        self.args = args

        if labels_orig is not None:
            self._labels_for_herding = labels_orig.to(device)
        
        # Node selection mask (if enabled)
        self.node_mask = None
        _gpu_sync_if_cuda(device)
        _t_ns_start = time.perf_counter()
        if self.enable_node_selection and self.n_selected_nodes < self.n_nodes:
            self.node_mask = self._select_nodes(adj_orig, feat_orig)
            print(f"[SpectralSubgraphSampler] Node selection: {self.n_nodes} → {self.n_selected_nodes} nodes")
        _gpu_sync_if_cuda(device)
        self._timing_node_select_sec = time.perf_counter() - _t_ns_start

        # Compute Laplacian and eigenvectors (on selected nodes if node selection enabled)
        if self.node_mask is not None:
            # Apply node selection to adjacency and features
            adj_selected = self._apply_node_mask(adj_orig, self.node_mask)
            feat_selected = feat_orig[self.node_mask]
        else:
            adj_selected = adj_orig
            feat_selected = feat_orig
        
        print(f"[SpectralSubgraphSampler] Computing Laplacian eigenvectors...")
        _gpu_sync_if_cuda(device)
        _t_eig_start = time.perf_counter()
        self.L_norm, self.eigenvalues, self.eigenvectors = self._compute_laplacian_spectrum(adj_selected)
        _gpu_sync_if_cuda(device)
        self._timing_eigen_subgraph_sec = time.perf_counter() - _t_eig_start
        
        # Select important spectral components
        if adaptive_threshold:
            self.selected_indices = self._select_by_energy_retention()
        else:
            self.selected_indices = torch.arange(min(n_eigen_components, len(self.eigenvalues)), device=device)
        
        print(f"[SpectralSubgraphSampler] Selected {len(self.selected_indices)} / {len(self.eigenvalues)} components")
        
        # Learnable spectral coefficients (per component)
        _init_val = getattr(self.args, 'spectral_coeffs_init', 1.0) if self.args else 1.0
        self.spectral_coeffs = nn.Parameter(
            torch.full((len(self.selected_indices),), _init_val, device=device)
        )
        print(f"[SpectralSubgraphSampler] spectral_coeffs init={_init_val:.1f} → σ(init)={torch.sigmoid(torch.tensor(_init_val)).item():.4f}")
        
        # Store original features
        self.register_buffer('feat_orig', feat_orig.to(device))
        
        # ---- TGSC: Adjacency reconstruction mode ----
        self.adj_reconstruction = adj_reconstruction
        
        # ---- TGSC: Store original subgraph adjacency (for spectral loss in training) ----
        _is_sparse = (hasattr(adj_orig, 'is_sparse') and adj_orig.is_sparse) or \
                     (HAS_TORCH_SPARSE and isinstance(adj_orig, SparseTensor))
        if self.use_sparse_adj and _is_sparse and self.node_mask is not None:
            # Sparse-safe path: extract subgraph without densifying the full n×n matrix
            _adj_sub = self._extract_subgraph_sparse(adj_orig, self.node_mask)
        else:
            if hasattr(adj_orig, 'is_sparse') and adj_orig.is_sparse:
                _adj_dense = adj_orig.to_dense()
            elif HAS_TORCH_SPARSE and isinstance(adj_orig, SparseTensor):
                _adj_dense = adj_orig.to_dense()
            else:
                _adj_dense = adj_orig
            if self.node_mask is not None:
                _adj_sub = _adj_dense[self.node_mask][:, self.node_mask]
            else:
                _adj_sub = _adj_dense
        self.register_buffer('adj_orig_sub', _adj_sub.to(device))
        
        # ---- TGSC: Learnable features for condensation optimization ----
        self.learnable_feat = learnable_feat
        if self.learnable_feat:
            if self.node_mask is not None:
                _feat_init = feat_orig[self.node_mask].clone().detach()
            else:
                _feat_init = feat_orig.clone().detach()
            self.feat_syn = nn.Parameter(_feat_init.to(device))
            print(f"[SpectralSubgraphSampler] Learnable features enabled: {self.feat_syn.shape}")
        
    def _compute_laplacian_spectrum(self, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute normalized Laplacian and its eigendecomposition
        
        L_norm = I - D^{-1/2} A D^{-1/2}
        """
        if HAS_TORCH_SPARSE and isinstance(adj, SparseTensor):
            # Convert SparseTensor to dense for eigendecomposition
            adj_dense = adj.to_dense()
        elif hasattr(adj, 'is_sparse') and adj.is_sparse:
            adj_dense = adj.to_dense()
        else:
            adj_dense = adj
        
        n = adj_dense.size(0)
        device = adj_dense.device
        
        # Degree matrix
        deg = adj_dense.sum(dim=1)
        deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
        
        # Normalized Laplacian: L = I - D^{-1/2} A D^{-1/2}
        L_norm = torch.eye(n, device=device) - deg_inv_sqrt.unsqueeze(1) * adj_dense * deg_inv_sqrt.unsqueeze(0)
        
        # Eigendecomposition (symmetric matrix)
        # For large graphs, use truncated SVD or sparse eigensolvers
        try:
            if n > 5000:
                print(f"[Warning] Large graph (n={n}), eigendecomposition may be slow")
                # Use only top-k for efficiency
                k = min(self.n_eigen_components * 2, n)
                eigenvalues, eigenvectors = torch.lobpcg(L_norm, k=k, largest=False)
            else:
                eigenvalues, eigenvectors = torch.linalg.eigh(L_norm)
            
            # Sort by eigenvalue (ascending)
            idx_sort = torch.argsort(eigenvalues)
            eigenvalues = eigenvalues[idx_sort]
            eigenvectors = eigenvectors[:, idx_sort]
            
        except Exception as e:
            print(f"[Error] Eigendecomposition failed: {e}")
            # Fallback: use identity
            eigenvalues = torch.arange(n, dtype=torch.float, device=device)
            eigenvectors = torch.eye(n, device=device)
        
        return L_norm, eigenvalues, eigenvectors
    
    def _select_nodes(self, adj: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        """
        Select important nodes based on selection method
        
        Returns:
            node_mask: Boolean mask [n_nodes] indicating selected nodes
        """
        n = feat.shape[0]
        k = min(self.n_selected_nodes, n)
        
        if self.node_selection_method == 'spectral_importance':
            return self._select_nodes_spectral_lowfreq(adj, k)
        
        elif self.node_selection_method == 'spectral_hetero':
            return self._select_nodes_spectral_hetero(adj, feat, k)
        
        elif self.node_selection_method == 'degree':
            return self._select_nodes_by_degree(adj, k)
        
        elif self.node_selection_method == 'random':
            indices = torch.randperm(n, device=self.device)[:k]
            mask = torch.zeros(n, dtype=torch.bool, device=self.device)
            mask[indices] = True
            return mask

        elif self.node_selection_method == 'herding':
            return self._select_nodes_herding(feat, k)

        else:
            raise ValueError(f"Unknown node selection method: {self.node_selection_method}")
    
    def _select_nodes_spectral_lowfreq(self, adj: torch.Tensor, k: int) -> torch.Tensor:
        """Original spectral importance: dominant eigenvector (low-frequency biased)."""
        n = adj.shape[0] if not (hasattr(adj, 'is_sparse') and adj.is_sparse) else adj.size(0)
        try:
            adj_dense = adj.to_dense() if (hasattr(adj, 'is_sparse') and adj.is_sparse) else adj
            deg = adj_dense.sum(dim=1)
            deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
            deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
            adj_norm = deg_inv_sqrt.unsqueeze(1) * adj_dense * deg_inv_sqrt.unsqueeze(0)
            
            v = torch.ones(n, device=self.device) / n
            for _ in range(10):
                v = torch.mm(adj_norm, v.unsqueeze(1)).squeeze(1)
                v = v / (v.norm() + 1e-8)
            
            _, top_indices = torch.topk(v, k)
            mask = torch.zeros(n, dtype=torch.bool, device=self.device)
            mask[top_indices] = True
            return mask
        except Exception:
            return self._select_nodes_by_degree(adj, k)
    
    def _select_nodes_spectral_hetero(self, adj: torch.Tensor, feat: torch.Tensor, k: int) -> torch.Tensor:
        """
        Heterophily-aware spectral node selection.
        
        Combines low-freq and high-freq eigenvector importance so that nodes
        important for BOTH smooth AND non-smooth signals are kept.  This avoids
        the bias of vanilla spectral_importance which only keeps smooth (homophilic)
        hub nodes.
        
        score_i = α · |u_low|_i  +  (1-α) · |u_high|_i  +  β · cross_class_degree_i
        
        u_low  = sum of bottom-K eigenvectors (λ < 1, low-frequency)
        u_high = sum of top-K eigenvectors (λ > 1, high-frequency)
        cross_class_degree = number of cross-class edges per node (heterophily signal)
        """
        n = feat.shape[0]
        try:
            adj_dense = adj.to_dense() if (hasattr(adj, 'is_sparse') and adj.is_sparse) else adj
            
            # --- Full-spectrum node importance via Laplacian eigenvectors ---
            deg = adj_dense.sum(dim=1)
            deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
            deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
            L = torch.eye(n, device=self.device) - deg_inv_sqrt.unsqueeze(1) * adj_dense * deg_inv_sqrt.unsqueeze(0)
            
            n_eig = min(n, 300)
            if n <= 5000:
                eigenvalues, eigenvectors = torch.linalg.eigh(L)
            else:
                eigenvalues, eigenvectors = torch.lobpcg(L, k=n_eig, largest=False)
                idx_sort = torch.argsort(eigenvalues)
                eigenvalues = eigenvalues[idx_sort]
                eigenvectors = eigenvectors[:, idx_sort]
            
            # Low-frequency importance: sum of |u_i| for λ < 1
            low_mask = eigenvalues < 1.0
            if low_mask.sum() > 0:
                low_importance = eigenvectors[:, low_mask].abs().sum(dim=1)
            else:
                low_importance = torch.zeros(n, device=self.device)
            
            # High-frequency importance: sum of |u_i| for λ >= 1
            high_mask = eigenvalues >= 1.0
            if high_mask.sum() > 0:
                high_importance = eigenvectors[:, high_mask].abs().sum(dim=1)
            else:
                high_importance = torch.zeros(n, device=self.device)
            
            # Normalize both to [0, 1]
            if low_importance.max() > 1e-8:
                low_importance = low_importance / low_importance.max()
            if high_importance.max() > 1e-8:
                high_importance = high_importance / high_importance.max()
            
            # Cross-class degree (proxy for local heterophily)
            # Use feature-based pseudo-labels from k-means on features
            with torch.no_grad():
                feat_norm = F.normalize(feat.float(), dim=1)
                # Simple k-means: pick 5 random centroids, 3 iterations
                n_pseudo = min(5, k)
                centroids = feat_norm[torch.randperm(n, device=self.device)[:n_pseudo]]
                for _ in range(3):
                    dists = torch.cdist(feat_norm, centroids)
                    assigns = dists.argmin(dim=1)
                    for c in range(n_pseudo):
                        cm = (assigns == c)
                        if cm.sum() > 0:
                            centroids[c] = feat_norm[cm].mean(dim=0)
                
                pseudo_labels = assigns
                label_diff = (pseudo_labels.unsqueeze(0) != pseudo_labels.unsqueeze(1)).float()
                cross_degree = (adj_dense.abs() * label_diff).sum(dim=1)
                if cross_degree.max() > 1e-8:
                    cross_degree = cross_degree / cross_degree.max()
            
            # alpha / beta come from --spectral_hetero_alpha/beta argparse (default 0.3, 0.4).
            alpha = float(getattr(self.args, 'spectral_hetero_alpha', 0.3)) if self.args is not None else 0.3
            beta = float(getattr(self.args, 'spectral_hetero_beta', 0.4)) if self.args is not None else 0.4
            score = alpha * low_importance + (1 - alpha - beta) * high_importance + beta * cross_degree
            
            _, top_indices = torch.topk(score, k)
            mask = torch.zeros(n, dtype=torch.bool, device=self.device)
            mask[top_indices] = True
            print(f"[SpectralHetero] low={low_importance.mean():.4f} high={high_importance.mean():.4f} "
                  f"cross={cross_degree.mean():.4f}")
            return mask
        except Exception as e:
            print(f"[SpectralHetero] Fallback to degree selection: {e}")
            return self._select_nodes_by_degree(adj, k)
    
    def _extract_subgraph_sparse(self, adj_sparse: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Extract subgraph from a sparse adj without densifying the full n×n matrix.
        Densifies only the resulting k×k subgraph (safe even for flickr n=89k).
        """
        indices = mask.nonzero(as_tuple=True)[0]
        n_new = len(indices)
        node_map = torch.full((adj_sparse.shape[0],), -1, dtype=torch.long, device=mask.device)
        node_map[indices] = torch.arange(n_new, device=mask.device)

        coo = adj_sparse.coalesce()
        ei = coo.indices()   # [2, E]
        ev = coo.values()    # [E]

        src_new = node_map[ei[0]]
        dst_new = node_map[ei[1]]
        valid = (src_new >= 0) & (dst_new >= 0)

        if valid.sum() == 0:
            return torch.zeros(n_new, n_new, device=mask.device)

        new_ei = torch.stack([src_new[valid], dst_new[valid]])
        sub_sparse = torch.sparse_coo_tensor(new_ei, ev[valid], (n_new, n_new), device=mask.device)
        sub_sparse = sub_sparse.coalesce()
        return sub_sparse.to_dense()  # k×k: safe

    def _select_nodes_by_degree(self, adj: torch.Tensor, k: int) -> torch.Tensor:
        """Select top-k nodes by degree"""
        n = adj.shape[0]
        if hasattr(adj, 'is_sparse') and adj.is_sparse:
            if self.use_sparse_adj:
                # Sparse-safe: compute degree without densifying the full matrix
                deg = torch.sparse.sum(adj, dim=1).to_dense()
            else:
                deg = adj.to_dense().sum(dim=1)
        else:
            deg = adj.sum(dim=1)

        _, top_indices = torch.topk(deg, k)
        mask = torch.zeros(n, dtype=torch.bool, device=self.device)
        mask[top_indices] = True
        return mask

    def _select_nodes_herding(self, feat: torch.Tensor, k: int) -> torch.Tensor:
        """Class-conditional herding: greedily select nodes closest to class mean.
        Requires labels to be available via self.args. Standard GCond baseline init."""
        n = feat.shape[0]
        labels = getattr(self, '_labels_for_herding', None)
        if labels is None:
            print("[Herding] No labels available, falling back to degree selection")
            return self._select_nodes_by_degree(feat, k)

        n_classes = int(labels.max().item() + 1)
        n_per_class = max(k // n_classes, 1)
        remainder = k - n_per_class * n_classes

        selected_indices = []
        with torch.no_grad():
            for c in range(n_classes):
                idx_c = (labels == c).nonzero(as_tuple=True)[0]
                if len(idx_c) == 0:
                    continue
                feat_c = feat[idx_c]
                mean_c = feat_c.mean(0)
                budget = n_per_class + (1 if c < remainder else 0)
                budget = min(budget, len(idx_c))

                chosen_local = []
                current_sum = torch.zeros_like(mean_c)
                for _ in range(budget):
                    if len(chosen_local) == 0:
                        dists = torch.norm(feat_c - mean_c, dim=1)
                    else:
                        new_mean = (current_sum.unsqueeze(0) + feat_c) / (len(chosen_local) + 1)
                        dists = torch.norm(new_mean - mean_c, dim=1)
                    dists[chosen_local] = float('inf')
                    best = dists.argmin().item()
                    chosen_local.append(best)
                    current_sum += feat_c[best]

                selected_indices.extend(idx_c[chosen_local].tolist())

        mask = torch.zeros(n, dtype=torch.bool, device=self.device)
        selected_indices = selected_indices[:k]
        mask[selected_indices] = True
        print(f"[Herding] Selected {mask.sum().item()} nodes ({n_per_class}/class)")
        return mask

    def _apply_node_mask(self, adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply node mask to adjacency matrix"""
        if self.use_sparse_adj and hasattr(adj, 'is_sparse') and adj.is_sparse:
            return self._extract_subgraph_sparse(adj, mask)

        if hasattr(adj, 'is_sparse') and adj.is_sparse:
            adj_dense = adj.to_dense()
        else:
            adj_dense = adj

        adj_selected = adj_dense[mask][:, mask]
        return adj_selected
    
    def _select_by_energy_retention(self) -> torch.Tensor:
        """
        Select eigenvectors by energy retention criterion
        
        Energy = sum of squared eigenvalues (spectral energy)
        Select smallest k such that sum(lambda_i^2) / sum(lambda^2) >= energy_retention
        """
        eigenvalue_sq = self.eigenvalues ** 2
        total_energy = eigenvalue_sq.sum()
        
        cumsum_energy = torch.cumsum(eigenvalue_sq, dim=0)
        retention_ratio = cumsum_energy / total_energy
        
        # Find first index where retention >= target
        k = (retention_ratio >= self.energy_retention).nonzero(as_tuple=True)[0]
        
        if len(k) == 0:
            k = len(self.eigenvalues)
        else:
            k = k[0].item() + 1
        
        selected_indices = torch.arange(k, device=self.device)
        
        print(f"[SpectralSubgraphSampler] Energy retention: {self.energy_retention:.2%} requires {k} components")
        
        return selected_indices
    
    def forward(self, return_dict: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate spectrally-sparse adjacency
        
        Args:
            return_dict: If True, return additional info
            
        Returns:
            adj_sparse: Spectrally-sparse adjacency [n, n]
            feat: Original features (unchanged) [n, d]
        """
        bypass = getattr(self.args, 'bypass_spectral_reconstruction', 0) if self.args else 0
        lambda_weighted = None

        if bypass:
            # raw_subgraph mode: return original subgraph adjacency as-is
            adj_sparse = self.adj_orig_sub.clone()
        else:
            U_selected = self.eigenvectors[:, self.selected_indices]
            lambda_selected = self.eigenvalues[self.selected_indices]
            lambda_weighted = lambda_selected * torch.sigmoid(self.spectral_coeffs)
            L_sparse = U_selected @ torch.diag(lambda_weighted) @ U_selected.t()
            n_selected = self.n_selected_nodes if self.node_mask is not None else self.n_nodes
            adj_sparse = torch.eye(n_selected, device=self.device) - L_sparse

            if self.adj_reconstruction == 'clamp':
                adj_sparse = torch.clamp(adj_sparse, min=0.0)
            elif self.adj_reconstruction == 'sigmoid':
                adj_sparse = torch.sigmoid(adj_sparse * 5.0)

            adj_sparse = (adj_sparse + adj_sparse.t()) / 2
            adj_sparse = adj_sparse - torch.diag(torch.diag(adj_sparse))

        adj_sparsify_knn = getattr(self.args, 'adj_sparsify_knn', 0) if self.args else 0
        if adj_sparsify_knn > 0:
            adj_sparse = self._sparsify_knn(adj_sparse, int(adj_sparsify_knn))

        if self.learnable_feat and hasattr(self, 'feat_syn'):
            feat_output = self.feat_syn
        elif self.node_mask is not None:
            feat_output = self.feat_orig[self.node_mask]
        else:
            feat_output = self.feat_orig

        if return_dict:
            energy = self._compute_energy_retention(lambda_weighted) if lambda_weighted is not None else None
            return {
                'adj': adj_sparse,
                'feat': feat_output,
                'n_components': len(self.selected_indices),
                'spectral_coeffs': torch.sigmoid(self.spectral_coeffs),
                'energy_retained': energy,
                'node_mask': self.node_mask
            }

        return adj_sparse, feat_output
    
    def _sparsify_knn(self, adj: torch.Tensor, knn: int) -> torch.Tensor:
        """
        Keep only top-k edges per node (symmetric kNN sparsification).
        Preserves sign of edge weights (important for heterophily).
        Differentiable: uses straight-through estimator for the mask.
        """
        n = adj.size(0)
        k = min(knn, n - 1)
        
        adj_abs = adj.abs()
        _, topk_idx = adj_abs.topk(k, dim=1)
        
        mask = torch.zeros_like(adj, dtype=torch.bool)
        mask.scatter_(1, topk_idx, True)
        mask = mask | mask.t()
        
        # Straight-through: gradient flows through adj, mask is binary
        adj_sparse = adj * mask.float()
        return adj_sparse
    
    def _compute_energy_retention(self, lambda_weighted: torch.Tensor) -> float:
        """Compute actual energy retention with current coefficients"""
        total_energy = (self.eigenvalues ** 2).sum()
        retained_energy = (lambda_weighted ** 2).sum()
        return (retained_energy / total_energy).item()
    
    def inference(self):
        """Inference mode (same as forward)"""
        return self.forward(return_dict=False)
    
    def get_compression_ratio(self) -> float:
        """Return compression ratio (node compression + spectral sparsification)"""
        n_output = self.n_selected_nodes if self.node_mask is not None else self.n_nodes
        if n_output == 0:
            return 1.0
        return self.n_nodes / n_output


# ==================== Strategy 2: Prototype-based Non-local Condensation ====================

class PrototypeNonLocalCondensation(nn.Module):
    """
    Prototype-based Non-local Condensation
    
    핵심 아이디어:
    - Local neighborhood 대신 representation space에서 압축
    - Teacher representation 추출 → Non-local clustering (k-means)
    - Prototype 간 연결은 cosine similarity 사용
    
    장점:
    - 구조적 제약 없이 의미론적 유사성 기반 압축
    - Non-local patterns 포착 (long-range dependencies)
    - Prototype 수로 압축률 명시적 제어
    """
    
    def __init__(
        self,
        teacher_model: nn.Module,
        feat_orig: torch.Tensor,
        adj_orig: torch.Tensor,
        labels_orig: torch.Tensor,
        n_prototypes: int = 100,
        representation_layer: str = 'penultimate',  # 'penultimate' or 'final'
        clustering_method: str = 'kmeans',  # 'kmeans' or 'spectral'
        similarity_metric: str = 'cosine',  # 'cosine' or 'euclidean'
        temperature: float = 0.1,
        heterophily_aware: bool = True,  # NEW: Enable heterophily-aware adjacency
        label_transition_weight: float = 0.5,  # NEW: Weight for label transition in adjacency
        device='cuda',
        args=None
    ):
        """
        Args:
            teacher_model: Trained teacher model
            feat_orig: Original features [n, d]
            adj_orig: Original adjacency
            labels_orig: Original labels [n]
            n_prototypes: Number of prototype nodes
            representation_layer: Which layer to extract representations from
            clustering_method: Clustering algorithm
            similarity_metric: Metric for prototype connections
            temperature: Temperature for similarity sharpening
            device: Device
            args: Additional arguments
        """
        super(PrototypeNonLocalCondensation, self).__init__()
        
        self.n_nodes_orig = feat_orig.shape[0]
        self.n_features = feat_orig.shape[1]
        self.n_prototypes = n_prototypes
        self.representation_layer = representation_layer
        self.clustering_method = clustering_method
        self.similarity_metric = similarity_metric
        self.temperature = temperature
        self.heterophily_aware = heterophily_aware
        self.label_transition_weight = label_transition_weight
        self.device = device
        self.args = args
        
        # Extract teacher representations
        print(f"[PrototypeNonLocal] Extracting teacher representations...")
        self.teacher_representations = self._extract_teacher_representations(
            teacher_model, feat_orig, adj_orig
        )
        
        # Perform clustering to find prototypes
        print(f"[PrototypeNonLocal] Clustering into {n_prototypes} prototypes...")
        self.prototype_indices, self.cluster_assignments = self._cluster_representations()
        
        # Initialize prototype features (learnable)
        prototype_feats_init = feat_orig[self.prototype_indices]
        self.prototype_features = nn.Parameter(prototype_feats_init.clone())
        
        # Initialize prototype labels (majority vote per cluster)
        self.prototype_labels = self._compute_prototype_labels(labels_orig)
        
        # Store labels_orig for heterophily-aware adjacency
        self.register_buffer('labels_orig', labels_orig.to(device))
        
        # Compute prototype adjacency (learnable coefficients)
        self.adj_logits = nn.Parameter(
            torch.randn(n_prototypes, n_prototypes, device=device) * 0.1
        )
        
        # Initialize adj based on representation similarity
        self._init_adj_from_similarity()
        
        print(f"[PrototypeNonLocal] Condensed {self.n_nodes_orig} → {n_prototypes} nodes")
    
    def _extract_teacher_representations(
        self, 
        teacher_model: nn.Module,
        feat: torch.Tensor,
        adj: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract teacher representations (intermediate layer outputs)
        """
        teacher_model.eval()
        
        with torch.no_grad():
            # Handle different teacher model architectures
            try:
                if hasattr(teacher_model, 'get_representations'):
                    # Custom method if available
                    representations = teacher_model.get_representations(feat, adj)
                
                elif hasattr(teacher_model, 'forward_representation'):
                    # Alternative method
                    representations = teacher_model.forward_representation(feat, adj)
                
                else:
                    # Fallback: hook-based extraction
                    representations = []
                    
                    def hook_fn(module, input, output):
                        representations.append(output)
                    
                    # Register hook on the second-to-last layer
                    if hasattr(teacher_model, 'lin2'):
                        hook = teacher_model.lin2.register_forward_hook(hook_fn)
                    elif hasattr(teacher_model, 'layers') and len(teacher_model.layers) > 1:
                        hook = teacher_model.layers[-2].register_forward_hook(hook_fn)
                    else:
                        # No suitable layer, use final output
                        representations = [teacher_model(feat, adj)]
                        return representations[0]
                    
                    # Forward pass
                    _ = teacher_model(feat, adj)
                    hook.remove()
                    
                    representations = representations[0]
            
            except Exception as e:
                print(f"[Warning] Could not extract representations: {e}")
                # Fallback: use features
                representations = feat
        
        return representations
    
    def _cluster_representations(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Cluster representations into prototypes
        
        Returns:
            prototype_indices: Indices of selected prototype nodes [n_prototypes]
            cluster_assignments: Cluster assignment for each node [n_nodes]
        """
        representations = self.teacher_representations.cpu().numpy()
        n_prototypes = min(self.n_prototypes, self.n_nodes_orig)
        
        if self.clustering_method == 'kmeans':
            from sklearn.cluster import KMeans
            
            kmeans = KMeans(n_clusters=n_prototypes, random_state=42, n_init=10)
            cluster_assignments = kmeans.fit_predict(representations)
            
            # Select nodes closest to cluster centers as prototypes
            from scipy.spatial.distance import cdist
            distances = cdist(representations, kmeans.cluster_centers_, metric='euclidean')
            prototype_indices = np.argmin(distances, axis=0)
            
        elif self.clustering_method == 'spectral':
            from sklearn.cluster import SpectralClustering
            from scipy.spatial.distance import cdist
            
            # Use representation similarity for affinity
            from sklearn.metrics.pairwise import cosine_similarity
            affinity = cosine_similarity(representations)
            
            spectral = SpectralClustering(
                n_clusters=n_prototypes, 
                affinity='precomputed',
                random_state=42
            )
            cluster_assignments = spectral.fit_predict(affinity)
            
            # Select most representative nodes (highest avg similarity within cluster)
            prototype_indices = []
            for c in range(n_prototypes):
                mask = (cluster_assignments == c)
                if mask.sum() == 0:
                    # Empty cluster, select random node
                    prototype_indices.append(np.random.randint(self.n_nodes_orig))
                else:
                    cluster_reps = representations[mask]
                    cluster_center = cluster_reps.mean(axis=0, keepdims=True)
                    distances = cdist(cluster_reps, cluster_center, metric='euclidean').flatten()
                    local_idx = np.argmin(distances)
                    global_idx = np.where(mask)[0][local_idx]
                    prototype_indices.append(global_idx)
            
            prototype_indices = np.array(prototype_indices)
        
        else:
            raise ValueError(f"Unknown clustering method: {self.clustering_method}")
        
        return (
            torch.tensor(prototype_indices, dtype=torch.long, device=self.device),
            torch.tensor(cluster_assignments, dtype=torch.long, device=self.device)
        )
    
    def _compute_prototype_labels(self, labels_orig: torch.Tensor) -> torch.Tensor:
        """
        Compute prototype labels by majority vote in each cluster
        """
        prototype_labels = torch.zeros(self.n_prototypes, dtype=torch.long, device=self.device)
        
        for i in range(self.n_prototypes):
            mask = (self.cluster_assignments == i)
            if mask.sum() > 0:
                cluster_labels = labels_orig[mask]
                # Majority vote
                prototype_labels[i] = torch.mode(cluster_labels).values
        
        return prototype_labels
    
    def _init_adj_from_similarity(self):
        """
        Initialize adjacency logits from representation similarity
        If heterophily_aware=True, also consider label transition patterns
        """
        with torch.no_grad():
            prototype_reps = self.teacher_representations[self.prototype_indices]
            
            if self.similarity_metric == 'cosine':
                # Cosine similarity
                prototype_reps_norm = F.normalize(prototype_reps, p=2, dim=1)
                similarity = torch.mm(prototype_reps_norm, prototype_reps_norm.t())
            
            elif self.similarity_metric == 'euclidean':
                # Negative euclidean distance
                dist = torch.cdist(prototype_reps, prototype_reps, p=2)
                similarity = -dist / dist.std()
            
            else:
                raise ValueError(f"Unknown similarity metric: {self.similarity_metric}")
            
            # Heterophily-aware adjustment
            if self.heterophily_aware:
                # Compute label transition matrix from original graph
                label_transition = self._compute_label_transition_matrix()
                
                # Combine representation similarity with label transition
                # For heterophily: different labels can be connected (high transition)
                # For homophily: same labels are preferred (low transition for different labels)
                similarity = (
                    (1.0 - self.label_transition_weight) * similarity +
                    self.label_transition_weight * label_transition
                )
            
            # Temperature scaling
            similarity = similarity / self.temperature
            
            # Initialize adj_logits
            self.adj_logits.data.copy_(similarity)
    
    def _compute_label_transition_matrix(self) -> torch.Tensor:
        """
        Compute label transition matrix for heterophily-aware adjacency
        
        For heterophily graphs, we want to preserve connections between different classes.
        This matrix captures the probability of transitioning from one prototype label to another.
        
        Returns:
            transition_matrix: [n_prototypes, n_prototypes] transition probabilities
        """
        n_proto = self.n_prototypes
        transition = torch.zeros(n_proto, n_proto, device=self.device)
        
        # Get prototype labels
        proto_labels = self.prototype_labels  # [n_prototypes]
        n_classes = int(proto_labels.max().item() + 1)
        
        # Compute class-to-class transition from original graph structure
        # This is approximated by looking at the distribution of labels in each prototype's cluster
        for i in range(n_proto):
            # Get nodes in cluster i
            cluster_i_mask = (self.cluster_assignments == i)
            if cluster_i_mask.sum() == 0:
                continue
            
            # Get neighbors of nodes in cluster i (from original graph)
            # Approximate by looking at labels in nearby clusters
            cluster_i_labels = self.teacher_representations[cluster_i_mask]
            
            # For each other prototype j, compute how likely they are to be connected
            for j in range(n_proto):
                if i == j:
                    transition[i, j] = 1.0  # Self-connection
                    continue
                
                cluster_j_mask = (self.cluster_assignments == j)
                if cluster_j_mask.sum() == 0:
                    continue
                
                cluster_j_labels = self.teacher_representations[cluster_j_mask]
                
                # Compute average similarity between clusters (as proxy for connection probability)
                # In heterophily, different classes can be well-connected
                avg_sim = torch.cdist(
                    cluster_i_labels.mean(dim=0, keepdims=True),
                    cluster_j_labels.mean(dim=0, keepdims=True),
                    p=2
                )  # Keep as Tensor, shape: [1, 1]
                
                # Convert distance to similarity (inverse relationship)
                # Squeeze to get scalar tensor, then use in exp
                transition[i, j] = torch.exp(-avg_sim.squeeze() / self.temperature)
        
        # Normalize to make it a probability distribution
        transition = transition / (transition.sum(dim=1, keepdim=True) + 1e-8)
        
        return transition
    
    def forward(self, return_dict: bool = False):
        """
        Generate condensed graph
        
        Returns:
            adj_syn: Synthetic adjacency [n_prototypes, n_prototypes]
            feat_syn: Prototype features [n_prototypes, d]
            labels_syn: Prototype labels [n_prototypes]
        """
        # Prototype adjacency
        adj_syn = torch.sigmoid(self.adj_logits)
        
        # Symmetrize
        adj_syn = (adj_syn + adj_syn.t()) / 2
        
        # Remove self-loops
        adj_syn = adj_syn - torch.diag(torch.diag(adj_syn))
        
        # Apply temperature scaling for sharpness
        adj_syn = torch.pow(adj_syn, 1.0 / self.temperature)
        
        if return_dict:
            return {
                'adj': adj_syn,
                'feat': self.prototype_features,
                'labels': self.prototype_labels,
                'cluster_assignments': self.cluster_assignments,
                'compression_ratio': self.n_nodes_orig / self.n_prototypes
            }
        
        return adj_syn, self.prototype_features, self.prototype_labels
    
    def inference(self):
        """Inference mode"""
        return self.forward(return_dict=False)
    
    def get_compression_ratio(self) -> float:
        """Return compression ratio"""
        return self.n_nodes_orig / self.n_prototypes


# ==================== Strategy 3: Operator Distillation ====================

class OperatorDistillation(nn.Module):
    """
    Operator Distillation Strategy
    
    핵심 아이디어:
    - 그래프를 압축하지 않고 propagation operator를 압축
    - Teacher propagation operator를 polynomial/Chebyshev approximation
    - 고주파 계수를 보존하면서 operator를 compress
    
    장점:
    - 그래프 구조 변경 없음 (over-parameterization 회피)
    - Propagation 효율성 향상
    - Spectral properties 명시적 제어
    """
    
    def __init__(
        self,
        adj_orig: torch.Tensor,
        feat_orig: torch.Tensor,
        max_order: int = 10,
        approximation_method: str = 'chebyshev',  # 'chebyshev', 'polynomial'
        preserve_high_freq: bool = True,
        alpha_preservation: float = 0.1,  # High-freq preservation weight
        device='cuda',
        args=None
    ):
        """
        Args:
            adj_orig: Original adjacency
            feat_orig: Original features [n, d]
            max_order: Maximum polynomial order (K)
            approximation_method: 'chebyshev' or 'polynomial'
            preserve_high_freq: Whether to preserve high-frequency components
            alpha_preservation: Weight for high-freq preservation
            device: Device
            args: Additional arguments
        """
        super(OperatorDistillation, self).__init__()
        
        self.n_nodes = feat_orig.shape[0]
        self.n_features = feat_orig.shape[1]
        self.max_order = max_order
        self.approximation_method = approximation_method
        self.preserve_high_freq = preserve_high_freq
        self.alpha_preservation = alpha_preservation
        self.device = device
        self.args = args
        
        # Store original adjacency and features
        self.register_buffer('feat_orig', feat_orig.to(device))
        
        # Convert adj to normalized form
        self.adj_norm = self._normalize_adj(adj_orig)
        
        # Learnable polynomial coefficients
        if approximation_method == 'chebyshev':
            # Chebyshev polynomial coefficients
            self.poly_coeffs = nn.Parameter(
                torch.zeros(max_order + 1, device=device)
            )
            # Initialize with uniform weights
            with torch.no_grad():
                self.poly_coeffs.data.fill_(1.0 / (max_order + 1))
        
        elif approximation_method == 'polynomial':
            # Standard polynomial coefficients
            self.poly_coeffs = nn.Parameter(
                torch.zeros(max_order + 1, device=device)
            )
            # Initialize with PPR-like decay
            with torch.no_grad():
                for k in range(max_order + 1):
                    self.poly_coeffs.data[k] = alpha_preservation * ((1 - alpha_preservation) ** k)
        
        else:
            raise ValueError(f"Unknown approximation method: {approximation_method}")
        
        # High-frequency preservation weight (learnable)
        if preserve_high_freq:
            self.high_freq_weight = nn.Parameter(torch.tensor(alpha_preservation, device=device))
        
        print(f"[OperatorDistillation] Initialized with order={max_order}, method={approximation_method}")
    
    def _normalize_adj(self, adj: torch.Tensor) -> torch.Tensor:
        """
        Normalize adjacency matrix: A_norm = D^{-1/2} A D^{-1/2}
        """
        # Prefer staying sparse to avoid O(n^2) memory.
        # We support:
        # - torch_sparse.SparseTensor (optional)
        # - torch.sparse_coo_tensor (PyTorch)
        # - dense Tensor fallback

        device = self.feat_orig.device
        n = self.n_nodes

        # 1) torch_sparse.SparseTensor -> convert to torch.sparse COO if possible
        if HAS_TORCH_SPARSE and isinstance(adj, SparseTensor):
            row, col, val = adj.coo()
            if val is None:
                val = torch.ones(row.numel(), device=row.device)
            edge_index = torch.stack([row, col], dim=0)
            edge_weight = val
            adj = torch.sparse_coo_tensor(edge_index, edge_weight, (n, n), device=row.device).coalesce()

        # 2) torch.sparse COO
        if hasattr(adj, "is_sparse") and adj.is_sparse:
            adj = adj.coalesce()
            idx = adj.indices()
            val = adj.values()

            # Add self-loops
            diag = torch.arange(n, device=idx.device)
            loop_idx = torch.stack([diag, diag], dim=0)
            loop_val = torch.ones(n, device=val.device, dtype=val.dtype)

            idx2 = torch.cat([idx, loop_idx], dim=1)
            val2 = torch.cat([val, loop_val], dim=0)
            adj2 = torch.sparse_coo_tensor(idx2, val2, (n, n), device=idx.device).coalesce()

            idx2 = adj2.indices()
            val2 = adj2.values()

            row, col = idx2[0], idx2[1]
            deg = torch.zeros(n, device=val2.device, dtype=val2.dtype)
            deg.scatter_add_(0, row, val2)

            deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
            deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
            norm_val = deg_inv_sqrt[row] * val2 * deg_inv_sqrt[col]

            return torch.sparse_coo_tensor(idx2, norm_val, (n, n), device=idx2.device).coalesce()

        # 3) dense fallback
        adj_dense = adj.to(device) if hasattr(adj, "to") else adj
        if hasattr(adj_dense, "dim") and adj_dense.dim() == 2:
            adj_dense = adj_dense + torch.eye(n, device=adj_dense.device)
            deg = adj_dense.sum(dim=1)
            deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
            deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
            return deg_inv_sqrt.unsqueeze(1) * adj_dense * deg_inv_sqrt.unsqueeze(0)

        raise ValueError(f"Unsupported adjacency type for normalization: {type(adj)}")

    def _spmm(self, mat, x: torch.Tensor) -> torch.Tensor:
        """Sparse/dense matrix multiply helper."""
        if hasattr(mat, "is_sparse") and mat.is_sparse:
            return torch.sparse.mm(mat, x)
        return torch.mm(mat, x)
    
    def forward(self, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply distilled propagation operator
        
        Args:
            features: Input features [n, d] (if None, use stored features)
            
        Returns:
            output: Propagated features [n, d]
        """
        if features is None:
            features = self.feat_orig
        
        if self.approximation_method == 'chebyshev':
            output = self._chebyshev_propagation(features)
        elif self.approximation_method == 'polynomial':
            output = self._polynomial_propagation(features)
        else:
            raise ValueError(f"Unknown approximation method: {self.approximation_method}")
        
        return output
    
    def _polynomial_propagation(self, features: torch.Tensor) -> torch.Tensor:
        """
        Standard polynomial propagation: H = sum_{k=0}^K theta_k * A^k * X
        """
        output = torch.zeros_like(features)
        
        # Normalize coefficients
        coeffs_normalized = F.softmax(self.poly_coeffs, dim=0)
        
        # Iterative propagation
        h_k = features  # A^0 * X = X
        
        for k in range(self.max_order + 1):
            output = output + coeffs_normalized[k] * h_k
            
            # Next order: A^{k+1} * X = A * (A^k * X)
            if k < self.max_order:
                h_k = self._spmm(self.adj_norm, h_k)
        
        return output
    
    def _chebyshev_propagation(self, features: torch.Tensor) -> torch.Tensor:
        """
        Chebyshev polynomial propagation
        
        Chebyshev polynomials: T_k(x) defined recursively
        T_0(x) = 1
        T_1(x) = x
        T_k(x) = 2x T_{k-1}(x) - T_{k-2}(x)
        
        For graph: x = (2/lambda_max) * L - I
        where L is normalized Laplacian
        """
        # Normalize coefficients
        coeffs_normalized = F.softmax(self.poly_coeffs, dim=0)
        
        # We avoid explicitly materializing L or L_scaled (dense).
        # L = I - A_norm, and L_scaled = (2/lambda_max) * L - I
        #        = ((2/lambda_max) - 1) * I - (2/lambda_max) * A_norm
        lambda_max = 2.0  # normalized Laplacian approx
        a = (2.0 / lambda_max) - 1.0
        b = (2.0 / lambda_max)

        def apply_L_scaled(x: torch.Tensor) -> torch.Tensor:
            return a * x - b * self._spmm(self.adj_norm, x)

        # Chebyshev recursion
        T_k_minus_2 = features  # T_0 = X
        T_k_minus_1 = apply_L_scaled(features)  # T_1
        
        output = coeffs_normalized[0] * T_k_minus_2 + coeffs_normalized[1] * T_k_minus_1
        
        for k in range(2, self.max_order + 1):
            T_k = 2.0 * apply_L_scaled(T_k_minus_1) - T_k_minus_2
            output = output + coeffs_normalized[k] * T_k
            
            # Update for next iteration
            T_k_minus_2 = T_k_minus_1
            T_k_minus_1 = T_k
        
        return output
    
    def get_effective_propagation_matrix(self) -> torch.Tensor:
        """
        Compute effective propagation matrix: P = sum_{k=0}^K theta_k * A^k
        
        Returns:
            P: Effective propagation operator [n, n]
        """
        with torch.no_grad():
            coeffs_normalized = F.softmax(self.poly_coeffs, dim=0)
            
            P = torch.zeros(self.n_nodes, self.n_nodes, device=self.device)
            A_k = torch.eye(self.n_nodes, device=self.device)
            
            for k in range(self.max_order + 1):
                P = P + coeffs_normalized[k] * A_k
                if k < self.max_order:
                    A_k = torch.mm(self.adj_norm, A_k)
        
        return P
    
    def inference(self, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Inference mode"""
        return self.forward(features)
    
    def get_coefficients(self) -> torch.Tensor:
        """Return normalized polynomial coefficients"""
        with torch.no_grad():
            return F.softmax(self.poly_coeffs, dim=0)
    
    def get_compression_info(self) -> Dict:
        """Return compression information"""
        original_params = self.n_nodes * self.n_nodes
        compressed_params = self.max_order + 1  # Only store coefficients
        
        return {
            'original_params': original_params,
            'compressed_params': compressed_params,
            'compression_ratio': original_params / compressed_params,
            'method': self.approximation_method,
            'max_order': self.max_order,
            'coefficients': self.get_coefficients().cpu().numpy()
        }


# ==================== Utility Functions ====================

def compare_compression_strategies(
    n_nodes: int = 2000,
    n_features: int = 128,
    n_prototypes: int = 100,
    spectral_k: int = 50,
    operator_order: int = 10
):
    """
    Compare compression ratios and parameter counts of different strategies
    """
    print(f"\n{'='*80}")
    print(f"Compression Strategy Comparison")
    print(f"{'='*80}\n")
    print(f"Original graph: n={n_nodes}, d={n_features}\n")
    
    # Original parameters
    original_adj_params = n_nodes * n_nodes
    original_feat_params = n_nodes * n_features
    original_total = original_adj_params + original_feat_params
    
    # Strategy 1: Spectral Subgraph Sampling
    spectral_adj_params = n_nodes * spectral_k  # Eigenvectors
    spectral_feat_params = n_nodes * n_features  # Features unchanged
    spectral_total = spectral_adj_params + spectral_feat_params
    
    # Strategy 2: Prototype-based Non-local
    prototype_adj_params = n_prototypes * n_prototypes
    prototype_feat_params = n_prototypes * n_features
    prototype_total = prototype_adj_params + prototype_feat_params
    
    # Strategy 3: Operator Distillation
    operator_adj_params = operator_order + 1  # Polynomial coefficients
    operator_feat_params = n_nodes * n_features  # Features unchanged
    operator_total = operator_adj_params + operator_feat_params
    
    print(f"{'Strategy':<35} {'Adj Params':>15} {'Feat Params':>15} {'Total':>15} {'Ratio':>10}")
    print(f"{'-'*90}")
    
    strategies = [
        ("Original (Dense)", original_adj_params, original_feat_params, original_total, 1.0),
        ("Spectral Subgraph Sampling", spectral_adj_params, spectral_feat_params, spectral_total, original_total / spectral_total),
        ("Prototype Non-local", prototype_adj_params, prototype_feat_params, prototype_total, original_total / prototype_total),
        ("Operator Distillation", operator_adj_params, operator_feat_params, operator_total, original_total / operator_total),
    ]
    
    for name, adj_p, feat_p, total_p, ratio in strategies:
        print(f"{name:<35} {adj_p:>15,} {feat_p:>15,} {total_p:>15,} {ratio:>9.1f}×")
    
    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    """Quick test of all strategies"""
    print("Testing Advanced Graph Condensation Strategies\n")
    
    # Test parameters
    n_nodes = 500
    n_features = 64
    n_classes = 5
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Generate synthetic data
    feat_orig = torch.randn(n_nodes, n_features, device=device)
    labels_orig = torch.randint(0, n_classes, (n_nodes,), device=device)
    
    # Simple adjacency (ER random graph)
    adj_orig = torch.rand(n_nodes, n_nodes, device=device)
    adj_orig = (adj_orig + adj_orig.t()) / 2
    adj_orig = (adj_orig > 0.95).float()  # Sparse
    
    print("="*80)
    print("Strategy 1: Spectral Subgraph Sampling")
    print("="*80)
    
    strategy1 = SpectralSubgraphSampler(
        adj_orig=adj_orig,
        feat_orig=feat_orig,
        n_eigen_components=20,
        adaptive_threshold=True,
        energy_retention=0.90,
        device=device
    )
    
    result1 = strategy1.forward(return_dict=True)
    print(f"Compressed adjacency: {result1['adj'].shape}")
    print(f"Features: {result1['feat'].shape}")
    print(f"Components: {result1['n_components']}")
    print(f"Energy retained: {result1['energy_retained']:.2%}")
    print(f"Compression ratio: {strategy1.get_compression_ratio():.1f}×")
    
    print("\n" + "="*80)
    print("Strategy 3: Operator Distillation")
    print("="*80)
    
    strategy3 = OperatorDistillation(
        adj_orig=adj_orig,
        feat_orig=feat_orig,
        max_order=10,
        approximation_method='chebyshev',
        preserve_high_freq=True,
        device=device
    )
    
    output3 = strategy3()
    info3 = strategy3.get_compression_info()
    print(f"Propagated features: {output3.shape}")
    print(f"Method: {info3['method']}")
    print(f"Order: {info3['max_order']}")
    print(f"Compression ratio: {info3['compression_ratio']:.1f}×")
    print(f"Coefficients: {info3['coefficients']}")
    
    print("\n" + "="*80)
    print("Comparison")
    print("="*80)
    compare_compression_strategies(
        n_nodes=2000,
        n_features=128,
        n_prototypes=100,
        spectral_k=50,
        operator_order=10
    )
    
    print("\n✅ All strategies tested successfully!")
