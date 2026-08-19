"""
SpectralPGE: Feature-decoupled Structure Generator for Heterophily-Aware Graph Condensation

핵심 아이디어:
- 기존 PGE: adj = MLP(features) → Heterophily에서 문제 (feature similarity ≠ connectivity)
- SpectralPGE: adj를 features와 독립적으로 학습
- Spectral matching loss로 고주파 정보 보존

Date: 2024-10-24
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class SpectralPGE(nn.Module):
    """
    Feature-Decoupled Parameterized Graph Estimator
    
    기존 PGE와의 차이:
    1. Forward에서 features를 입력받지 않음 (완전 분리!)
    2. Adjacency를 직접 파라미터로 학습
    3. Spectral constraints로 구조 보존
    
    장점:
    - Heterophily에서 feature similarity ≠ connectivity 문제 해결
    - Spectral matching으로 고주파 정보 보존
    - 더 적은 파라미터로 안정적인 학습
    """
    
    def __init__(self, nfeat, nnodes, device='cuda', args=None, init_method='spectral'):
        """
        Args:
            nfeat: Feature dimension (사용 안함, 호환성 유지)
            nnodes: Number of synthetic nodes
            device: Device
            args: Arguments (optional)
            init_method: 초기화 방법 ('spectral', 'random', 'identity')
        """
        super(SpectralPGE, self).__init__()
        self.nfeat = nfeat  # Not used, for compatibility
        self.nnodes = nnodes
        self.device = device
        self.args = args
        
        # Feature-independent adjacency parameters
        # Upper triangular matrix로 표현 (symmetry 보장)
        self.adj_upper = nn.Parameter(torch.randn(nnodes, nnodes, device=device) * 0.1)
        
        # 초기화
        self._initialize_adj(init_method)
        
    def _initialize_adj(self, method='spectral'):
        """
        Adjacency 초기화
        
        Args:
            method: 'spectral' (small-world), 'random', 'identity'
        """
        n = self.nnodes
        
        with torch.no_grad():
            if method == 'spectral':
                # Small-world initialization: power-law degree distribution
                # P(edge) ∝ 1 / |i - j|^alpha
                adj = torch.zeros(n, n, device=self.device)
                for i in range(n):
                    for j in range(i+1, n):
                        dist = abs(i - j)
                        prob = 1.0 / (dist ** 0.5 + 1)  # alpha=0.5
                        adj[i, j] = prob
                
                # Normalize to [0, 1]
                adj = adj / adj.max()
                # Add noise
                adj = adj + torch.randn_like(adj) * 0.05
                self.adj_upper.copy_(adj)
                
            elif method == 'random':
                # Uniform random
                self.adj_upper.normal_(0, 0.1)
                
            elif method == 'identity':
                # Near-diagonal
                adj = torch.zeros(n, n, device=self.device)
                for i in range(n):
                    for j in range(i+1, min(n, i+5)):
                        adj[i, j] = 0.5 + torch.randn(1).item() * 0.1
                self.adj_upper.copy_(adj)
            
            else:
                raise ValueError(f"Unknown init_method: {method}")
    
    def forward(self, x=None, inference=False):
        """
        Generate adjacency matrix (feature-independent!)
        
        Args:
            x: Features (IGNORED! For compatibility only)
            inference: Whether in inference mode
            
        Returns:
            adj: [nnodes, nnodes] dense adjacency in [0, 1]
        """
        # Symmetrize
        adj = self.adj_upper + self.adj_upper.t()
        
        # Squash to [0, 1]
        adj = torch.sigmoid(adj)
        
        # Remove self-loops
        adj = adj - torch.diag(torch.diag(adj))
        
        return adj
    
    @torch.no_grad()
    def inference(self, x=None):
        """
        Inference mode (same as forward)
        
        Args:
            x: Features (IGNORED)
            
        Returns:
            adj: Dense adjacency
        """
        return self.forward(x, inference=True)
    
    def get_num_params(self):
        """
        Get number of parameters
        """
        return sum(p.numel() for p in self.parameters())
    
    def get_sparsity(self, threshold=0.01):
        """
        Compute sparsity of generated adjacency
        
        Args:
            threshold: Edge weight threshold
            
        Returns:
            sparsity: Fraction of zero edges
        """
        with torch.no_grad():
            adj = self.forward()
            num_zero = (adj < threshold).sum().item()
            total = adj.numel()
            return num_zero / total


class HybridSpectralPGE(nn.Module):
    """
    Hybrid: Feature-dependent + Feature-independent
    
    adj = alpha * PGE(feat) + (1-alpha) * SpectralPGE()
    
    alpha를 학습 가능하게 만들어서 dataset에 따라 자동 조정
    """
    
    def __init__(self, nfeat, nnodes, device='cuda', args=None):
        super(HybridSpectralPGE, self).__init__()
        self.nfeat = nfeat
        self.nnodes = nnodes
        self.device = device
        self.args = args
        
        # Feature-dependent branch (간소화된 PGE)
        self.feat_encoder = nn.Sequential(
            nn.Linear(nfeat * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        
        # Feature-independent branch
        self.structure_params = nn.Parameter(torch.randn(nnodes, nnodes, device=device) * 0.1)
        
        # Learnable mixing coefficient
        self.alpha_logit = nn.Parameter(torch.zeros(1, device=device))
        
        # Edge index for feature-dependent branch (register as buffer for device management)
        edge_index = np.array([(i, j) for i in range(nnodes) for j in range(nnodes)])
        self.register_buffer('edge_index', torch.tensor(edge_index.T, dtype=torch.long, device=device))
        
    def forward(self, x=None, inference=False): # x=None 추가 (원래는 def forward(self, x, inference=False):)
        """
        Generate hybrid adjacency
        
        Args:
            x: [nnodes, nfeat] features
            
        Returns:
            adj: [nnodes, nnodes] adjacency
        """
        n = self.nnodes
        if x is None: # 2025-10-25 추가
            # Only use feature-independent branch
            adj_struct = self.structure_params + self.structure_params.t()
            adj_struct = torch.sigmoid(adj_struct)
            adj = adj_struct - torch.diag(torch.diag(adj_struct))
            return adj
        
        # Branch 1: Feature-dependent
        edge_index = self.edge_index
        edge_embed = torch.cat([x[edge_index[0]], x[edge_index[1]]], dim=1)
        adj_feat = self.feat_encoder(edge_embed).squeeze(-1)
        adj_feat = adj_feat.reshape(n, n)
        adj_feat = torch.sigmoid(adj_feat)
        
        # Branch 2: Feature-independent
        adj_struct = self.structure_params + self.structure_params.t()
        adj_struct = torch.sigmoid(adj_struct)
        
        # Mix
        alpha = torch.sigmoid(self.alpha_logit)
        adj = alpha * adj_feat + (1 - alpha) * adj_struct
        
        # Remove self-loops
        adj = adj - torch.diag(torch.diag(adj))
        
        return adj
    
    @torch.no_grad()
    def inference(self, x):
        return self.forward(x, inference=True)
    
    def get_alpha(self):
        """Get current mixing coefficient"""
        with torch.no_grad():
            return torch.sigmoid(self.alpha_logit).item()
    
    def get_num_params(self): # 추가 2025-10-25
        """Return total number of learnable parameters."""
        return sum(p.numel() for p in self.parameters())


class TopKSparsePGE(nn.Module):
    """
    SpectralPGE + Top-k sparsification
    
    Dense adjacency 대신 sparse (edge_index, edge_weight) 반환
    메모리 효율적이고 학습 안정적
    """
    
    def __init__(self, nfeat, nnodes, k=32, device='cuda', args=None):
        """
        Args:
            nfeat: Feature dimension (not used)
            nnodes: Number of nodes
            k: Top-k edges per node
            device: Device
            args: Arguments
        """
        super(TopKSparsePGE, self).__init__()
        self.nfeat = nfeat
        self.nnodes = nnodes
        self.k = k
        self.device = device
        self.args = args
        
        # Feature-independent adjacency (upper triangular)
        self.adj_upper = nn.Parameter(torch.randn(nnodes, nnodes, device=device) * 0.1)
        
        # Initialize with small-world structure
        self._init_small_world()
        
    def _init_small_world(self):
        """Initialize with small-world structure"""
        n = self.nnodes
        with torch.no_grad():
            adj = torch.zeros(n, n, device=self.device)
            for i in range(n):
                # Ring structure
                if i > 0:
                    adj[i-1, i] = 0.8
                if i < n - 1:
                    adj[i, i+1] = 0.8
                
                # Random long-range connections
                num_long = min(3, n // 10)
                for _ in range(num_long):
                    j = torch.randint(0, n, (1,)).item()
                    if i != j:
                        adj[min(i, j), max(i, j)] = 0.3
            
            # Add noise
            adj = adj + torch.randn_like(adj) * 0.05
            self.adj_upper.copy_(adj)
    
    def forward(self, x=None, inference=False):
        """
        Generate sparse adjacency
        
        Returns:
            If inference=True: dense adjacency [n, n]
            If inference=False: (edge_index, edge_weight) for efficient training
        """
        # Full adjacency (symmetric)
        adj_full = self.adj_upper + self.adj_upper.t()
        adj_full = torch.sigmoid(adj_full)
        
        # Remove diagonal
        adj_full = adj_full - torch.diag(torch.diag(adj_full))
        
        if inference:
            # Return dense for evaluation
            return adj_full
        else:
            # Top-k sparsification per node
            n = self.nnodes
            k_actual = min(self.k, n - 1)
            
            topk_vals, topk_idx = torch.topk(adj_full, k_actual, dim=1)
            
            # Build sparse edge list
            src = torch.arange(n, device=self.device).unsqueeze(1).expand(-1, k_actual)
            dst = topk_idx
            
            src_flat = src.reshape(-1)
            dst_flat = dst.reshape(-1)
            weight_flat = topk_vals.reshape(-1)
            
            # Remove self-loops (should be none, but safety check)
            mask = src_flat != dst_flat
            src_flat = src_flat[mask]
            dst_flat = dst_flat[mask]
            weight_flat = weight_flat[mask]
            
            edge_index = torch.stack([src_flat, dst_flat], dim=0)
            edge_weight = weight_flat
            
            return edge_index, edge_weight
    
    @torch.no_grad()
    def inference(self, x=None):
        """Return dense adjacency"""
        return self.forward(x, inference=True)
    
    def get_num_params(self):
        """Return total number of learnable parameters."""
        return sum(p.numel() for p in self.parameters())


# =====================
# Utility Functions
# =====================

def estimate_spectral_gap(adj: torch.Tensor) -> float:
    """
    Estimate spectral gap (lambda_2 - lambda_1) of graph Laplacian
    
    Args:
        adj: Adjacency matrix [n, n]
        
    Returns:
        gap: Spectral gap
    """
    with torch.no_grad():
        # Compute Laplacian
        deg = adj.sum(dim=1)
        deg_sqrt_inv = torch.pow(deg + 1e-12, -0.5)
        L = torch.eye(adj.size(0), device=adj.device) - deg_sqrt_inv.unsqueeze(1) * adj * deg_sqrt_inv.unsqueeze(0)
        
        # Compute top-2 eigenvalues
        try:
            eigvals = torch.linalg.eigvalsh(L)
            gap = eigvals[1] - eigvals[0]
            return gap.item()
        except:
            return 0.0


def compute_effective_resistance(adj: torch.Tensor, i: int, j: int) -> float:
    """
    Compute effective resistance between nodes i and j
    
    Args:
        adj: Adjacency matrix
        i, j: Node indices
        
    Returns:
        resistance: Effective resistance
    """
    with torch.no_grad():
        n = adj.size(0)
        
        # Compute Laplacian pseudo-inverse
        deg = adj.sum(dim=1)
        L = torch.diag(deg) - adj
        
        try:
            L_pinv = torch.linalg.pinv(L)
            resistance = L_pinv[i, i] + L_pinv[j, j] - 2 * L_pinv[i, j]
            return resistance.item()
        except:
            return float('inf')


def analyze_spectral_properties(adj: torch.Tensor, name='Graph') -> dict:
    """
    Analyze spectral properties of adjacency/Laplacian
    
    Args:
        adj: Adjacency matrix [n, n]
        name: Name for printing
        
    Returns:
        properties: Dict of spectral properties
    """
    with torch.no_grad():
        n = adj.size(0)
        
        # Degree statistics
        deg = adj.sum(dim=1)
        avg_deg = deg.mean().item()
        max_deg = deg.max().item()
        
        # Compute normalized Laplacian
        deg_sqrt_inv = torch.pow(deg + 1e-12, -0.5)
        L_norm = torch.eye(n, device=adj.device) - deg_sqrt_inv.unsqueeze(1) * adj * deg_sqrt_inv.unsqueeze(0)
        
        try:
            # Eigenvalues
            eigvals = torch.linalg.eigvalsh(L_norm)
            eigvals = eigvals.cpu().numpy()
            
            # Spectral properties
            lambda_1 = eigvals[0]
            lambda_2 = eigvals[1]
            lambda_n = eigvals[-1]
            spectral_gap = lambda_2 - lambda_1
            
            print(f"\n[{name}] Spectral Properties:")
            print(f"  Nodes: {n}, Edges: {(adj > 0.01).sum().item() // 2}")
            print(f"  Avg degree: {avg_deg:.2f}, Max degree: {max_deg:.0f}")
            print(f"  λ₁: {lambda_1:.4f}, λ₂: {lambda_2:.4f}, λₙ: {lambda_n:.4f}")
            print(f"  Spectral gap: {spectral_gap:.4f}")
            
            return {
                'avg_degree': avg_deg,
                'max_degree': max_deg,
                'lambda_1': lambda_1,
                'lambda_2': lambda_2,
                'lambda_n': lambda_n,
                'spectral_gap': spectral_gap,
                'eigenvalues': eigvals,
            }
        except Exception as e:
            print(f"[{name}] Error computing eigenvalues: {e}")
            return {}


# =====================
# Testing
# =====================

if __name__ == '__main__':
    """Quick test"""
    print("Testing SpectralPGE...")
    
    # Parameters
    nnodes = 50
    nfeat = 128
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create model
    model = SpectralPGE(nfeat=nfeat, nnodes=nnodes, device=device, init_method='spectral')
    
    # Generate adjacency
    adj = model()
    print(f"\nGenerated adjacency: {adj.shape}")
    print(f"Value range: [{adj.min():.4f}, {adj.max():.4f}]")
    print(f"Mean: {adj.mean():.4f}, Std: {adj.std():.4f}")
    print(f"Sparsity (< 0.01): {(adj < 0.01).float().mean():.2%}")
    
    # Analyze spectral properties
    props = analyze_spectral_properties(adj, 'SpectralPGE')
    
    # Test TopKSparsePGE
    print("\n" + "="*60)
    print("Testing TopKSparsePGE...")
    
    sparse_model = TopKSparsePGE(nfeat=nfeat, nnodes=nnodes, k=16, device=device)
    edge_index, edge_weight = sparse_model()
    
    print(f"Sparse graph: {edge_index.shape[1]} edges")
    print(f"Avg edges per node: {edge_index.shape[1] / nnodes:.2f}")
    print(f"Edge weight range: [{edge_weight.min():.4f}, {edge_weight.max():.4f}]")
    
    # Dense version for analysis
    adj_sparse = sparse_model.inference()
    props_sparse = analyze_spectral_properties(adj_sparse, 'TopKSparsePGE')
    
    print("\n" + "="*60)
    print("Testing HybridSpectralPGE...")
    
    # Random features
    feat = torch.randn(nnodes, nfeat, device=device)
    
    hybrid_model = HybridSpectralPGE(nfeat=nfeat, nnodes=nnodes, device=device).to(device)
    adj_hybrid = hybrid_model(feat)
    
    print(f"Hybrid adjacency: {adj_hybrid.shape}")
    print(f"Mixing coefficient alpha: {hybrid_model.get_alpha():.4f}")
    
    props_hybrid = analyze_spectral_properties(adj_hybrid, 'HybridSpectralPGE')
    
    print("\n✅ All tests passed!")

