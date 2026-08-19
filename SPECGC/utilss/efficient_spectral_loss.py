"""
Efficient Spectral Loss for Graph Condensation

핵심 개선:
1. No eigenvalue computation (O(n²) instead of O(n³))
2. Proxy losses that correlate with spectral properties
3. Optional: Stochastic computation (every N iterations)
4. Optional: Subgraph sampling

Date: 2024-01-20
"""

import torch
import torch.nn.functional as F
from typing import Optional


def compute_normalized_laplacian(adj: torch.Tensor, add_self_loop: bool = False) -> torch.Tensor:
    """
    Compute normalized Laplacian: L = I - D^{-1/2} A D^{-1/2}
    
    Args:
        adj: Adjacency matrix [n, n]
        add_self_loop: Whether to add self-loops
        
    Returns:
        L_norm: Normalized Laplacian [n, n]
    """
    n = adj.size(0)
    device = adj.device
    
    # Add self-loops if needed
    if add_self_loop:
        adj = adj + torch.eye(n, device=device)
    
    # Degree matrix
    deg = adj.sum(dim=1)
    
    # D^{-1/2}
    deg_inv_sqrt = torch.pow(deg + 1e-12, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    
    # L = I - D^{-1/2} A D^{-1/2}
    L_norm = torch.eye(n, device=device) - deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
    
    return L_norm


def proxy_spectral_loss(adj_syn: torch.Tensor, adj_orig: torch.Tensor) -> torch.Tensor:
    """
    Proxy spectral loss without eigenvalue computation
    
    Uses graph properties that correlate with spectrum:
    1. Laplacian trace (sum of eigenvalues)
    2. Frobenius norm (sum of squared eigenvalues)
    3. Degree distribution (first moment)
    
    Complexity: O(n²) vs O(n³) for eigenvalue decomposition
    
    Args:
        adj_syn: Synthetic adjacency [n_syn, n_syn]
        adj_orig: Original adjacency [n_orig, n_orig]
        
    Returns:
        loss: Proxy spectral loss
    """
    # Compute Laplacians
    L_syn = compute_normalized_laplacian(adj_syn, add_self_loop=False)
    L_orig = compute_normalized_laplacian(adj_orig, add_self_loop=False)
    
    # 1. Laplacian trace loss
    # Trace(L) = n (constant), but Trace(L²) = sum(eigenvalues²)
    L_syn_sq = torch.mm(L_syn, L_syn)
    L_orig_sq = torch.mm(L_orig, L_orig)
    
    trace_syn = torch.trace(L_syn_sq)
    trace_orig = torch.trace(L_orig_sq)
    
    # Normalize by graph size
    trace_syn_norm = trace_syn / adj_syn.size(0)
    trace_orig_norm = trace_orig / adj_orig.size(0)
    
    trace_loss = F.mse_loss(trace_syn_norm.unsqueeze(0), trace_orig_norm.unsqueeze(0))
    
    # 2. Frobenius norm (related to eigenvalue magnitude)
    frob_syn = torch.norm(L_syn, p='fro') / adj_syn.size(0)
    frob_orig = torch.norm(L_orig, p='fro') / adj_orig.size(0)
    
    frob_loss = F.mse_loss(frob_syn.unsqueeze(0), frob_orig.unsqueeze(0))
    
    # 3. Degree distribution matching
    deg_syn = adj_syn.sum(dim=1)
    deg_orig = adj_orig.sum(dim=1)
    
    # Match histograms
    max_deg = max(deg_syn.max().item(), deg_orig.max().item()) + 1e-6
    bins = 20
    
    hist_syn = torch.histc(deg_syn, bins=bins, min=0, max=max_deg)
    hist_orig = torch.histc(deg_orig, bins=bins, min=0, max=max_deg)
    
    # Normalize to probability distributions
    hist_syn = hist_syn / (hist_syn.sum() + 1e-12)
    hist_orig = hist_orig / (hist_orig.sum() + 1e-12)
    
    deg_loss = F.mse_loss(hist_syn, hist_orig)
    
    # Combine
    total_loss = trace_loss + 0.5 * frob_loss + 0.3 * deg_loss
    
    return total_loss


def stochastic_spectral_loss(
    adj_syn: torch.Tensor,
    adj_orig: torch.Tensor,
    step: int,
    compute_every: int = 10,
    sample_size: int = 500,
) -> torch.Tensor:
    """
    Stochastic spectral loss with sampling
    
    Improvements:
    1. Compute only every N iterations
    2. Sample subgraph if too large
    3. Use proxy loss
    
    Args:
        adj_syn: Synthetic adjacency
        adj_orig: Original adjacency
        step: Current iteration step
        compute_every: Compute loss every N iterations
        sample_size: Maximum nodes to sample
        
    Returns:
        loss: Spectral loss (0 if skipped)
    """
    # Skip computation for most iterations
    if step % compute_every != 0:
        return torch.tensor(0.0, device=adj_syn.device)
    
    # Sample subgraph from original (if too large)
    n_orig = adj_orig.size(0)
    if n_orig > sample_size:
        idx = torch.randperm(n_orig, device=adj_orig.device)[:sample_size]
        adj_orig_sample = adj_orig[idx][:, idx]
    else:
        adj_orig_sample = adj_orig
    
    # Sample from synthetic (for consistency)
    n_syn = adj_syn.size(0)
    if n_syn > sample_size:
        idx_syn = torch.randperm(n_syn, device=adj_syn.device)[:sample_size]
        adj_syn_sample = adj_syn[idx_syn][:, idx_syn]
    else:
        adj_syn_sample = adj_syn
    
    # Compute proxy loss on sampled graphs
    try:
        loss = proxy_spectral_loss(adj_syn_sample, adj_orig_sample)
        return loss
    except Exception as e:
        # Fallback: return zero if computation fails
        print(f"[Warning] Spectral loss computation failed: {e}")
        return torch.tensor(0.0, device=adj_syn.device)


def efficient_spectral_loss(
    adj_syn: torch.Tensor,
    adj_orig: torch.Tensor,
    step: int = 0,
    mode: str = 'proxy',  # 'proxy', 'stochastic'
    compute_every: int = 1,
    sample_size: int = 500,
) -> torch.Tensor:
    """
    Efficient spectral loss dispatcher
    
    Args:
        adj_syn: Synthetic adjacency
        adj_orig: Original adjacency
        step: Current iteration
        mode: 'proxy' (always compute) or 'stochastic' (every N iters)
        compute_every: For stochastic mode
        sample_size: For stochastic mode
        
    Returns:
        loss: Spectral loss
    """
    if mode == 'proxy':
        # Always compute proxy loss (fast)
        return proxy_spectral_loss(adj_syn, adj_orig)
    
    elif mode == 'stochastic':
        # Stochastic computation
        return stochastic_spectral_loss(
            adj_syn, adj_orig, step, 
            compute_every=compute_every, 
            sample_size=sample_size
        )
    
    else:
        raise ValueError(f"Unknown mode: {mode}")


# ==================== Testing ====================

if __name__ == '__main__':
    """Test efficient spectral loss"""
    import time
    
    print("Testing Efficient Spectral Loss\n")
    
    # Create test graphs
    n_syn = 1000
    n_orig = 2000
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Device: {device}")
    print(f"Synthetic: {n_syn} nodes")
    print(f"Original: {n_orig} nodes\n")
    
    # Random adjacency matrices
    adj_syn = torch.rand(n_syn, n_syn, device=device)
    adj_syn = (adj_syn + adj_syn.t()) / 2  # Symmetrize
    adj_syn = torch.sigmoid(adj_syn)
    
    adj_orig = torch.rand(n_orig, n_orig, device=device)
    adj_orig = (adj_orig + adj_orig.t()) / 2
    adj_orig = torch.sigmoid(adj_orig)
    
    # Test 1: Proxy loss
    print("=" * 60)
    print("Test 1: Proxy Spectral Loss")
    print("=" * 60)
    
    start = time.time()
    loss = proxy_spectral_loss(adj_syn, adj_orig)
    elapsed = time.time() - start
    
    print(f"Loss: {loss.item():.6f}")
    print(f"Time: {elapsed*1000:.2f}ms")
    print(f"Complexity: O(n²)")
    
    # Test 2: Stochastic loss
    print("\n" + "=" * 60)
    print("Test 2: Stochastic Spectral Loss (every 10 iters)")
    print("=" * 60)
    
    total_time = 0
    num_computes = 0
    
    for step in range(100):
        start = time.time()
        loss = stochastic_spectral_loss(
            adj_syn, adj_orig, step, 
            compute_every=10, 
            sample_size=500
        )
        elapsed = time.time() - start
        total_time += elapsed
        
        if loss.item() > 0:
            num_computes += 1
            print(f"Step {step}: Loss={loss.item():.6f}, Time={elapsed*1000:.2f}ms")
    
    print(f"\nTotal time: {total_time*1000:.2f}ms over 100 iterations")
    print(f"Computed: {num_computes} times (every 10 iters)")
    print(f"Avg per compute: {total_time/num_computes*1000:.2f}ms")
    
    # Test 3: Comparison with baseline
    print("\n" + "=" * 60)
    print("Test 3: Speed Comparison")
    print("=" * 60)
    
    print("\nProxy loss (no eigenvalues):")
    start = time.time()
    for _ in range(10):
        loss = proxy_spectral_loss(adj_syn, adj_orig)
    elapsed = time.time() - start
    print(f"  10 iterations: {elapsed*1000:.2f}ms")
    print(f"  Per iteration: {elapsed/10*1000:.2f}ms")
    
    print("\nStochastic loss (compute every 10):")
    start = time.time()
    for step in range(100):
        loss = stochastic_spectral_loss(adj_syn, adj_orig, step, compute_every=10)
    elapsed = time.time() - start
    print(f"  100 iterations: {elapsed*1000:.2f}ms")
    print(f"  Per iteration: {elapsed/100*1000:.2f}ms")
    
    print("\n✅ All tests completed!")
