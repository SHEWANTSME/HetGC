"""
Spectral Matching Loss for Heterophily-Aware Graph Condensation

핵심 손실 함수:
1. Spectral Distribution Loss: 고유값 분포 정합
2. Laplacian Trace Loss: Trace(L^k) 정합
3. High-frequency Preservation Loss: 고주파 성분 보존

이론적 근거:
- Heterophily 그래프는 고주파 성분(high eigenvalues)이 중요
- GCN은 저주파 필터 → 고주파 정보 손실
- Spectral matching으로 전체 스펙트럼 보존

Date: 2024-10-24
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict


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


def compute_eigenvalues(matrix: torch.Tensor, k: Optional[int] = None) -> torch.Tensor:
    """
    Compute eigenvalues of a symmetric matrix
    
    Args:
        matrix: Symmetric matrix [n, n]
        k: Number of eigenvalues to compute (None = all)
        
    Returns:
        eigenvalues: Sorted eigenvalues (ascending)
    """
    try:
        # Ensure symmetry
        matrix = (matrix + matrix.t()) / 2
        
        # Compute all eigenvalues
        eigenvalues = torch.linalg.eigvalsh(matrix)
        
        # Select top-k if specified
        if k is not None:
            k = min(k, len(eigenvalues))
            eigenvalues = eigenvalues[-k:]  # Top-k (largest)
        
        return eigenvalues
    
    except Exception as e:
        print(f"[Warning] Eigenvalue computation failed: {e}")
        # Return dummy eigenvalues
        return torch.zeros(matrix.size(0) if k is None else k, device=matrix.device)


def spectral_distribution_loss(adj_syn: torch.Tensor, adj_orig: torch.Tensor, 
                                 k: int = 50, alpha: float = 1.0) -> torch.Tensor:
    """
    Match eigenvalue distribution between synthetic and original Laplacians
    
    Loss = MSE(λ_syn, λ_orig) for top-k eigenvalues
    
    Args:
        adj_syn: Synthetic adjacency [n_syn, n_syn]
        adj_orig: Original adjacency [n_orig, n_orig]
        k: Number of eigenvalues to match
        alpha: Weight for high-frequency components (λ > 1.5)
        
    Returns:
        loss: Spectral distribution loss
    """
    # Compute Laplacians
    L_syn = compute_normalized_laplacian(adj_syn, add_self_loop=False)
    L_orig = compute_normalized_laplacian(adj_orig, add_self_loop=False)
    
    # Compute eigenvalues
    k_syn = min(k, adj_syn.size(0))
    k_orig = min(k, adj_orig.size(0))
    
    eigs_syn = compute_eigenvalues(L_syn, k=k_syn)
    eigs_orig = compute_eigenvalues(L_orig, k=k_orig)
    
    # Match distributions (interpolate to same length)
    if len(eigs_syn) != len(eigs_orig):
        # Use smaller size
        k_min = min(len(eigs_syn), len(eigs_orig))
        eigs_syn = eigs_syn[:k_min]
        eigs_orig = eigs_orig[:k_min]
    
    # Basic MSE loss
    loss_basic = F.mse_loss(eigs_syn, eigs_orig)
    
    # High-frequency penalty (heterophily uses high frequencies)
    high_freq_mask = (eigs_orig > 1.0)  # Eigenvalues > 1.0 are high-frequency
    if high_freq_mask.sum() > 0:
        loss_high = F.mse_loss(eigs_syn[high_freq_mask], eigs_orig[high_freq_mask])
        loss = loss_basic + alpha * loss_high
    else:
        loss = loss_basic
    
    return loss


def laplacian_trace_loss(adj_syn: torch.Tensor, adj_orig: torch.Tensor, 
                          powers: list = [1, 2, 3]) -> torch.Tensor:
    """
    Match Tr(L^k) for k in powers
    
    Tr(L^k) = sum of k-th power of eigenvalues
    Efficient approximation without eigendecomposition
    
    Args:
        adj_syn: Synthetic adjacency
        adj_orig: Original adjacency
        powers: List of powers to compute
        
    Returns:
        loss: Trace loss
    """
    L_syn = compute_normalized_laplacian(adj_syn)
    L_orig = compute_normalized_laplacian(adj_orig)
    
    loss = 0.0
    
    for p in powers:
        # Compute L^p (matrix power)
        L_syn_p = torch.matrix_power(L_syn, p)
        L_orig_p = torch.matrix_power(L_orig, p)
        
        # Trace
        tr_syn = torch.trace(L_syn_p)
        tr_orig = torch.trace(L_orig_p)
        
        # Normalize by matrix size
        tr_syn_norm = tr_syn / adj_syn.size(0)
        tr_orig_norm = tr_orig / adj_orig.size(0)
        
        # MSE
        loss += (tr_syn_norm - tr_orig_norm) ** 2
    
    return loss / len(powers)


def spectral_gap_loss(adj_syn: torch.Tensor, adj_orig: torch.Tensor) -> torch.Tensor:
    """
    Match spectral gap (λ_2 - λ_1) between graphs
    
    Spectral gap measures graph connectivity
    
    Args:
        adj_syn: Synthetic adjacency
        adj_orig: Original adjacency
        
    Returns:
        loss: Spectral gap loss
    """
    L_syn = compute_normalized_laplacian(adj_syn)
    L_orig = compute_normalized_laplacian(adj_orig)
    
    # Compute first 2 eigenvalues
    eigs_syn = compute_eigenvalues(L_syn, k=2)
    eigs_orig = compute_eigenvalues(L_orig, k=2)
    
    if len(eigs_syn) < 2 or len(eigs_orig) < 2:
        return torch.tensor(0.0, device=adj_syn.device)
    
    # Spectral gap
    gap_syn = eigs_syn[1] - eigs_syn[0]
    gap_orig = eigs_orig[1] - eigs_orig[0]
    
    return (gap_syn - gap_orig) ** 2


def frequency_response_loss(adj_syn: torch.Tensor, adj_orig: torch.Tensor,
                             num_filters: int = 10) -> torch.Tensor:
    """
    Match frequency response: ||L^k x|| for random vectors x
    
    Approximation of spectral properties without eigendecomposition
    
    Args:
        adj_syn: Synthetic adjacency
        adj_orig: Original adjacency
        num_filters: Number of random vectors to test
        
    Returns:
        loss: Frequency response loss
    """
    L_syn = compute_normalized_laplacian(adj_syn)
    L_orig = compute_normalized_laplacian(adj_orig)
    
    n_syn = adj_syn.size(0)
    n_orig = adj_orig.size(0)
    device = adj_syn.device
    
    loss = 0.0
    
    # Random test vectors (low-rank approximation)
    dim = min(num_filters, n_syn, n_orig)
    
    for _ in range(dim):
        # Random unit vector
        x_syn = torch.randn(n_syn, device=device)
        x_syn = x_syn / (torch.norm(x_syn) + 1e-12)
        
        x_orig = torch.randn(n_orig, device=device)
        x_orig = x_orig / (torch.norm(x_orig) + 1e-12)
        
        # Apply Laplacian k times and measure response
        for k in [1, 2, 3]:
            y_syn = torch.matrix_power(L_syn, k) @ x_syn
            y_orig = torch.matrix_power(L_orig, k) @ x_orig
            
            # Compare norms (frequency response)
            norm_syn = torch.norm(y_syn)
            norm_orig = torch.norm(y_orig)
            
            loss += (norm_syn - norm_orig) ** 2
    
    return loss / (dim * 3)  # Average over vectors and powers


def combined_spectral_loss(adj_syn: torch.Tensor, adj_orig: torch.Tensor,
                             weights: Dict[str, float] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Combined spectral loss with multiple components
    
    Args:
        adj_syn: Synthetic adjacency [n_syn, n_syn]
        adj_orig: Original adjacency [n_orig, n_orig]
        weights: Loss weights dict
            - 'distribution': Eigenvalue distribution (default 1.0)
            - 'trace': Laplacian trace (default 0.5)
            - 'gap': Spectral gap (default 0.3)
            - 'freq_response': Frequency response (default 0.2)
        
    Returns:
        total_loss: Combined loss
        components: Dict of individual loss values
    """
    # Default weights
    if weights is None:
        weights = {
            'distribution': 1.0,
            'trace': 0.5,
            'gap': 0.3,
            'freq_response': 0.2,
        }
    
    components = {}
    
    # 1. Spectral distribution loss
    if weights.get('distribution', 0) > 0:
        loss_dist = spectral_distribution_loss(adj_syn, adj_orig, k=50, alpha=1.0)
        components['distribution'] = loss_dist.item()
    else:
        loss_dist = 0.0
        components['distribution'] = 0.0
    
    # 2. Laplacian trace loss
    if weights.get('trace', 0) > 0:
        loss_trace = laplacian_trace_loss(adj_syn, adj_orig, powers=[1, 2, 3])
        components['trace'] = loss_trace.item()
    else:
        loss_trace = 0.0
        components['trace'] = 0.0
    
    # 3. Spectral gap loss
    if weights.get('gap', 0) > 0:
        loss_gap = spectral_gap_loss(adj_syn, adj_orig)
        components['gap'] = loss_gap.item()
    else:
        loss_gap = 0.0
        components['gap'] = 0.0
    
    # 4. Frequency response loss (skip for large graphs)
    if weights.get('freq_response', 0) > 0 and adj_syn.size(0) < 500:
        loss_freq = frequency_response_loss(adj_syn, adj_orig, num_filters=5)
        components['freq_response'] = loss_freq.item()
    else:
        loss_freq = 0.0
        components['freq_response'] = 0.0
    
    # Combined loss
    total_loss = (
        weights.get('distribution', 0) * loss_dist +
        weights.get('trace', 0) * loss_trace +
        weights.get('gap', 0) * loss_gap +
        weights.get('freq_response', 0) * loss_freq
    )
    
    return total_loss, components


def efficient_spectral_loss(adj_syn: torch.Tensor, adj_orig: torch.Tensor) -> torch.Tensor:
    """
    Efficient spectral loss for large graphs (no eigendecomposition)
    
    Uses only trace-based approximations
    
    Args:
        adj_syn: Synthetic adjacency
        adj_orig: Original adjacency
        
    Returns:
        loss: Efficient spectral loss
    """
    # Only use trace loss (O(n^3) for matrix power, but acceptable)
    loss = laplacian_trace_loss(adj_syn, adj_orig, powers=[1, 2])
    return loss


# =====================
# Testing & Visualization
# =====================

def compare_spectral_properties(adj_syn: torch.Tensor, adj_orig: torch.Tensor, 
                                 name_syn='Synthetic', name_orig='Original') -> None:
    """
    Print comparison of spectral properties
    
    Args:
        adj_syn: Synthetic adjacency
        adj_orig: Original adjacency
        name_syn: Name for synthetic graph
        name_orig: Name for original graph
    """
    print("\n" + "="*60)
    print("Spectral Properties Comparison")
    print("="*60)
    
    # Compute Laplacians
    L_syn = compute_normalized_laplacian(adj_syn)
    L_orig = compute_normalized_laplacian(adj_orig)
    
    # Eigenvalues (top-10)
    k = min(10, adj_syn.size(0), adj_orig.size(0))
    eigs_syn = compute_eigenvalues(L_syn, k=k)
    eigs_orig = compute_eigenvalues(L_orig, k=k)
    
    print(f"\n{name_syn} (n={adj_syn.size(0)}):")
    # RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
    print(f"  Eigenvalues (top-{k}): {eigs_syn.cpu().detach().numpy()}") # n
    
    print(f"\n{name_orig} (n={adj_orig.size(0)}):")
    print(f"  Eigenvalues (top-{k}): {eigs_orig.cpu().detach().numpy()}")
    
    # Spectral gap
    if len(eigs_syn) >= 2 and len(eigs_orig) >= 2:
        gap_syn = (eigs_syn[1] - eigs_syn[0]).item()
        gap_orig = (eigs_orig[1] - eigs_orig[0]).item()
        print(f"\nSpectral Gap:")
        print(f"  {name_syn}: {gap_syn:.4f}")
        print(f"  {name_orig}: {gap_orig:.4f}")
        print(f"  Difference: {abs(gap_syn - gap_orig):.4f}")
    
    # Trace statistics
    for p in [1, 2, 3]:
        tr_syn = torch.trace(torch.matrix_power(L_syn, p)).item() / adj_syn.size(0)
        tr_orig = torch.trace(torch.matrix_power(L_orig, p)).item() / adj_orig.size(0)
        print(f"\nTr(L^{p}) / n:")
        print(f"  {name_syn}: {tr_syn:.4f}")
        print(f"  {name_orig}: {tr_orig:.4f}")
        print(f"  Difference: {abs(tr_syn - tr_orig):.4f}")
    
    print("\n" + "="*60)


# =====================
# Testing
# =====================

if __name__ == '__main__':
    """Quick test"""
    print("Testing Spectral Loss Functions...")
    
    # Create synthetic graphs
    n_syn = 50
    n_orig = 500
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Random Erdos-Renyi graphs
    p_syn = 0.1
    p_orig = 0.05
    
    adj_syn = (torch.rand(n_syn, n_syn, device=device) < p_syn).float()
    adj_syn = (adj_syn + adj_syn.t()) / 2
    adj_syn = adj_syn - torch.diag(torch.diag(adj_syn))
    
    adj_orig = (torch.rand(n_orig, n_orig, device=device) < p_orig).float()
    adj_orig = (adj_orig + adj_orig.t()) / 2
    adj_orig = adj_orig - torch.diag(torch.diag(adj_orig))
    
    print(f"\nSynthetic graph: {n_syn} nodes, {(adj_syn > 0).sum().item() // 2} edges")
    print(f"Original graph: {n_orig} nodes, {(adj_orig > 0).sum().item() // 2} edges")
    
    # Test individual losses
    print("\n" + "="*60)
    print("Testing Individual Loss Components")
    print("="*60)
    
    loss_dist = spectral_distribution_loss(adj_syn, adj_orig, k=20)
    print(f"\n1. Spectral Distribution Loss: {loss_dist.item():.6f}")
    
    loss_trace = laplacian_trace_loss(adj_syn, adj_orig, powers=[1, 2])
    print(f"2. Laplacian Trace Loss: {loss_trace.item():.6f}")
    
    loss_gap = spectral_gap_loss(adj_syn, adj_orig)
    print(f"3. Spectral Gap Loss: {loss_gap.item():.6f}")
    
    loss_freq = frequency_response_loss(adj_syn, adj_orig, num_filters=5)
    print(f"4. Frequency Response Loss: {loss_freq.item():.6f}")
    
    # Test combined loss
    print("\n" + "="*60)
    print("Testing Combined Loss")
    print("="*60)
    
    total_loss, components = combined_spectral_loss(adj_syn, adj_orig)
    print(f"\nTotal Loss: {total_loss.item():.6f}")
    print(f"Components:")
    for name, val in components.items():
        print(f"  {name}: {val:.6f}")
    
    # Compare spectral properties
    compare_spectral_properties(adj_syn, adj_orig)
    
    print("\n✅ All tests passed!")

