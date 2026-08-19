"""
Cached Spectral Loss for Efficient Eigenvalue Computation

핵심 아이디어:
- Original graph eigenvalues: 한 번만 계산 (변하지 않음, detached)
- Synthetic graph eigenvalues: cache_every마다만 계산

CRITICAL FIX for gradient graph issue:
- cache_every마다만 eigenvalue를 계산하고, 그 값으로 loss를 계산
- 이 값은 gradient를 가져야 하므로 detached하면 안 됨
- 하지만 이전 step의 graph를 clear하기 위해, cache할 때는 detached로 저장
- Loss 계산 시에는 항상 현재 adj_syn에서 새로 계산 (gradient 필요)

실제 구현:
- cache_every마다만 eigenvalue를 계산
- 그 값으로 loss를 계산 (gradient 있음)
- 다음 cache step까지는 이 값을 재사용하되, gradient가 필요하므로 매번 계산
- 하지만 cache_every마다만 실제로 "새로" 계산

Date: 2024-01-22
Updated: 2024-01-22 (Fixed gradient graph issue)
"""

import torch
import torch.nn.functional as F
from typing import Optional, Dict


def compute_normalized_laplacian(adj: torch.Tensor, add_self_loop: bool = False) -> torch.Tensor:
    """
    Compute normalized Laplacian: L = I - D^{-1/2} A D^{-1/2}
    """
    n = adj.size(0)
    device = adj.device
    
    if add_self_loop:
        adj = adj + torch.eye(n, device=device)
    
    deg = adj.sum(dim=1)
    deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    
    L_norm = torch.eye(n, device=device) - deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
    
    return L_norm


class CachedSpectralLoss:
    """
    Spectral loss with intelligent caching
    
    Caching strategy:
    1. Original eigenvalues: Compute once (never changes, detached)
    2. Synthetic eigenvalues: Compute every cache_every iterations
    
    CRITICAL: We compute eigenvalues every cache_every steps.
    The computed eigenvalues have gradients and are used for loss.
    Between cache steps, we skip the loss entirely (return 0) to avoid
    using stale gradients.
    
    This is simpler and avoids gradient graph issues.
    """
    
    def __init__(self, k_eigs: int = 50, cache_every: int = 5):
        """
        Args:
            k_eigs: Number of eigenvalues to match
            cache_every: Compute eigenvalues every N iterations
        """
        self.k_eigs = k_eigs
        self.cache_every = cache_every
        
        # Cache storage
        self.eigs_orig = None  # Detached (never changes)
        self.last_compute_step = -999
    
    def compute_and_cache_original(self, adj_orig: torch.Tensor):
        """
        Compute and cache original eigenvalues (called once)
        
        Args:
            adj_orig: Original adjacency [n_orig, n_orig]
        """
        if self.eigs_orig is None:
            print("[CachedSpectral] Computing original eigenvalues (one-time)...")
            # Use no_grad to prevent computation graph
            with torch.no_grad():
                L_orig = compute_normalized_laplacian(adj_orig)
                
                try:
                    eigs_orig_full = torch.linalg.eigvalsh(L_orig)
                    k = min(self.k_eigs, len(eigs_orig_full))
                    # Detach and clone to break computation graph
                    self.eigs_orig = eigs_orig_full[-k:].detach().clone()
                    print(f"  Cached {k} eigenvalues: {self.eigs_orig[:5].cpu().numpy()}")
                except Exception as e:
                    print(f"  [Warning] Eigenvalue computation failed: {e}")
                    self.eigs_orig = None
    
    def __call__(
        self, 
        adj_syn: torch.Tensor, 
        adj_orig: torch.Tensor, 
        step: int,
        weights: Optional[Dict[str, float]] = None
    ) -> torch.Tensor:
        """
        Compute cached spectral loss
        
        Args:
            adj_syn: Synthetic adjacency
            adj_orig: Original adjacency (for first-time caching)
            step: Current iteration
            weights: Loss component weights
            
        Returns:
            loss: Spectral distribution matching loss (0 if not computing this step)
        """
        # Cache original eigenvalues (first time only)
        if self.eigs_orig is None:
            self.compute_and_cache_original(adj_orig)
            
            if self.eigs_orig is None:
                # Fallback: eigenvalue computation failed
                return torch.tensor(0.0, device=adj_syn.device)
        
        # Only compute eigenvalues every cache_every steps
        should_compute = (step - self.last_compute_step >= self.cache_every)
        
        if not should_compute:
            # Skip computation: return zero loss
            # This avoids gradient graph issues
            return torch.tensor(0.0, device=adj_syn.device)
        
        # Compute eigenvalues (with gradient for current step)
        L_syn = compute_normalized_laplacian(adj_syn)
        
        try:
            eigs_syn_full = torch.linalg.eigvalsh(L_syn)
            k = min(self.k_eigs, len(eigs_syn_full))
            eigs_syn_match = eigs_syn_full[-k:]
            self.last_compute_step = step
            
            # Match distributions
            k_match = min(len(eigs_syn_match), len(self.eigs_orig))
            eigs_syn_match = eigs_syn_match[-k_match:]
            eigs_orig_match = self.eigs_orig[-k_match:]
            
            # MSE loss (with gradients from current adj_syn)
            loss_basic = F.mse_loss(eigs_syn_match, eigs_orig_match)
            
            # High-frequency emphasis (heterophily)
            high_freq_mask = (eigs_orig_match > 1.0)
            if high_freq_mask.sum() > 0:
                loss_high = F.mse_loss(
                    eigs_syn_match[high_freq_mask], 
                    eigs_orig_match[high_freq_mask]
                )
                alpha = weights.get('high_freq', 1.0) if weights else 1.0
                loss = loss_basic + alpha * loss_high
            else:
                loss = loss_basic
            
            return loss
            
        except Exception as e:
            print(f"[Warning] Eigenvalue computation failed at step {step}: {e}")
            return torch.tensor(0.0, device=adj_syn.device)
    
    def reset(self):
        """Reset cache (for new experiment)"""
        self.eigs_orig = None
        self.last_compute_step = -999


# ==================== Testing ====================

if __name__ == '__main__':
    """Test cached spectral loss"""
    import time
    
    print("Testing Cached Spectral Loss\n")
    
    # Create test graphs
    n_syn = 1000
    n_orig = 2000
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    adj_syn = torch.rand(n_syn, n_syn, device=device)
    adj_syn = (adj_syn + adj_syn.t()) / 2
    
    adj_orig = torch.rand(n_orig, n_orig, device=device)
    adj_orig = (adj_orig + adj_orig.t()) / 2
    
    # Test caching
    print("=" * 60)
    print("Cached Spectral Loss (cache_every=5)")
    print("=" * 60)
    
    loss_fn = CachedSpectralLoss(k_eigs=50, cache_every=5)
    
    total_time = 0
    compute_count = 0
    
    for step in range(100):
        # Simulate changing synthetic graph
        adj_syn = adj_syn + torch.randn_like(adj_syn) * 0.01
        adj_syn = (adj_syn + adj_syn.t()) / 2
        
        start = time.time()
        loss = loss_fn(adj_syn, adj_orig, step)
        elapsed = time.time() - start
        total_time += elapsed
        
        if loss.item() > 0:
            compute_count += 1
            print(f"Step {step}: Loss={loss.item():.6f}, time={elapsed*1000:.2f}ms")
    
    print(f"\nTotal time: {total_time*1000:.2f}ms over 100 iterations")
    print(f"Computed: {compute_count} times (every 5 iters)")
    print(f"Avg per iteration: {total_time/100*1000:.2f}ms")
    if compute_count > 0:
        print(f"Avg per compute: {total_time/compute_count*1000:.2f}ms")
    
    print("\n✅ Caching test completed!")
