"""
Sparse PGE (Parameterized Graph Estimator)
Dense adjacency 대신 sparse edge_index + edge_weight 직접 학습
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import MLP as PYGMLP
except ImportError:
    PYGMLP = None


class SparsePGE(nn.Module):
    """
    Sparse graph generator using k-NN candidate selection + learnable edge weights
    
    장점:
    1. O(n²) → O(n·k) 메모리/계산
    2. 자연스러운 sparse structure
    3. 학습 안정성 향상
    """
    
    def __init__(self, nfeat, nnodes, k=32, hidden=256, device='cuda', args=None):
        super(SparsePGE, self).__init__()
        self.nfeat = nfeat
        self.nnodes = nnodes
        self.k = k
        self.device = device
        
        # Feature encoder for similarity computation
        # BatchNorm 제거 (batch_size=1 에러 방지)
        self.encoder = nn.Sequential(
            nn.Linear(nfeat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 128),
        )
        
        # Edge weight predictor (feature pair → weight)
        # BatchNorm 제거
        self.edge_predictor = nn.Sequential(
            nn.Linear(nfeat * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        
    def forward(self, features):
        """
        Generate sparse graph structure
        
        Args:
            features: [n_syn, nfeat]
            
        Returns:
            edge_index: [2, num_edges]
            edge_weight: [num_edges]
        """
        n = features.size(0)
        
        # Step 1: Encode features for k-NN
        h = self.encoder(features)  # [n, 128]
        h_norm = F.normalize(h, p=2, dim=1)
        
        # Step 2: Compute similarity matrix
        sim = h_norm @ h_norm.t()  # [n, n]
        
        # Step 3: Top-k neighbors per node
        k_actual = min(self.k, n)
        topk_vals, topk_idx = torch.topk(sim, k_actual, dim=1)
        
        # Step 4: Build sparse edge list with learnable weights (BATCH처리)
        # Build edge list
        src = torch.arange(n, device=self.device).unsqueeze(1).expand(-1, k_actual)  # [n, k]
        dst = topk_idx  # [n, k]
        
        # Flatten
        src_flat = src.reshape(-1)  # [n*k]
        dst_flat = dst.reshape(-1)  # [n*k]
        
        # Remove self-loops
        mask = src_flat != dst_flat
        src_flat = src_flat[mask]
        dst_flat = dst_flat[mask]
        
        if src_flat.size(0) == 0:
            # Fallback: return empty graph
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=self.device)
            edge_weight = torch.zeros(0, device=self.device)
        else:
            # Batch process all edge weights at once!
            feat_src = features[src_flat]  # [num_edges, nfeat]
            feat_dst = features[dst_flat]  # [num_edges, nfeat]
            feat_pairs = torch.cat([feat_src, feat_dst], dim=1)  # [num_edges, nfeat*2]
            
            # Single forward pass for all edges
            edge_weight = self.edge_predictor(feat_pairs).squeeze(-1)  # [num_edges]
            edge_weight = torch.sigmoid(edge_weight)
            
            edge_index = torch.stack([src_flat, dst_flat], dim=0)  # [2, num_edges]
        
        return edge_index, edge_weight
    
    def inference(self, features):
        """
        For evaluation: return dense adjacency matrix
        
        Returns:
            adj: [n, n] dense adjacency
        """
        edge_index, edge_weight = self.forward(features)
        
        n = features.size(0)
        adj = torch.zeros(n, n, device=self.device)
        
        if edge_index.size(1) > 0:
            adj[edge_index[0], edge_index[1]] = edge_weight
        
        return adj


class HeterophilicSparsePGE(nn.Module):
    """
    Heterophily-aware sparse PGE
    
    같은 클래스 vs 다른 클래스 연결을 다르게 처리
    """
    
    def __init__(self, nfeat, nnodes, num_classes, k=32, hidden=256, device='cuda', args=None):
        super(HeterophilicSparsePGE, self).__init__()
        self.nfeat = nfeat
        self.nnodes = nnodes
        self.num_classes = num_classes
        self.k = k
        self.device = device
        
        # Encoder (BatchNorm 제거)
        self.encoder = nn.Sequential(
            nn.Linear(nfeat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 128),
        )
        
        # Intra-class edge predictor (same class)
        self.intra_predictor = nn.Sequential(
            nn.Linear(nfeat * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        
        # Inter-class edge predictor (different class)
        self.inter_predictor = nn.Sequential(
            nn.Linear(nfeat * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        
        # Class-pair bias
        self.class_bias = nn.Parameter(torch.zeros(num_classes, num_classes))
        
    def forward(self, features, labels):
        """
        Generate heterophily-aware sparse graph
        
        Args:
            features: [n_syn, nfeat]
            labels: [n_syn] - class labels
            
        Returns:
            edge_index: [2, num_edges]
            edge_weight: [num_edges]
        """
        n = features.size(0)
        
        # Encode for k-NN
        h = self.encoder(features)
        h_norm = F.normalize(h, p=2, dim=1)
        sim = h_norm @ h_norm.t()
        
        # Top-k per node
        k_actual = min(self.k, n)
        topk_vals, topk_idx = torch.topk(sim, k_actual, dim=1)
        
        # Build edges with class-aware weights (BATCH처리)
        # Build edge list
        src = torch.arange(n, device=self.device).unsqueeze(1).expand(-1, k_actual)
        dst = topk_idx
        
        # Flatten
        src_flat = src.reshape(-1)
        dst_flat = dst.reshape(-1)
        
        # Remove self-loops
        mask = src_flat != dst_flat
        src_flat = src_flat[mask]
        dst_flat = dst_flat[mask]
        
        if src_flat.size(0) == 0:
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=self.device)
            edge_weight = torch.zeros(0, device=self.device)
        else:
            # Batch process
            feat_src = features[src_flat]
            feat_dst = features[dst_flat]
            feat_pairs = torch.cat([feat_src, feat_dst], dim=1)
            
            # Check same class (vectorized)
            labels_src = labels[src_flat]
            labels_dst = labels[dst_flat]
            same_class = (labels_src == labels_dst)  # [num_edges]
            
            # Compute weights for all edges
            w_intra = self.intra_predictor(feat_pairs).squeeze(-1)  # [num_edges]
            w_inter = self.inter_predictor(feat_pairs).squeeze(-1)  # [num_edges]
            
            # Add class-pair bias to inter-class edges
            bias = self.class_bias[labels_src, labels_dst]  # [num_edges]
            w_inter = w_inter + bias
            
            # Select based on same_class
            edge_weight = torch.where(same_class, w_intra, w_inter)
            edge_weight = torch.sigmoid(edge_weight)
            
            edge_index = torch.stack([src_flat, dst_flat], dim=0)
        
        return edge_index, edge_weight
    
    def inference(self, features, labels):
        """
        Return dense adjacency for evaluation
        """
        edge_index, edge_weight = self.forward(features, labels)
        
        n = features.size(0)
        adj = torch.zeros(n, n, device=self.device)
        
        if edge_index.size(1) > 0:
            adj[edge_index[0], edge_index[1]] = edge_weight
        
        return adj


class AdaptiveSparsePGE(nn.Module):
    """
    Adaptive k-NN: k 값도 학습
    각 노드마다 다른 수의 이웃을 가질 수 있음
    """
    
    def __init__(self, nfeat, nnodes, k_max=64, hidden=256, device='cuda'):
        super(AdaptiveSparsePGE, self).__init__()
        self.nfeat = nfeat
        self.nnodes = nnodes
        self.k_max = k_max
        self.device = device
        
        # Node-wise k predictor
        self.k_predictor = nn.Sequential(
            nn.Linear(nfeat, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        
        # Feature encoder
        self.encoder = nn.Sequential(
            nn.Linear(nfeat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 128),
        )
        
        # Edge predictor
        self.edge_mlp = nn.Sequential(
            nn.Linear(nfeat * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
    
    def forward(self, features):
        n = features.size(0)
        
        # Predict k for each node
        k_logits = self.k_predictor(features).squeeze()  # [n]
        k_probs = torch.sigmoid(k_logits)
        k_values = (k_probs * self.k_max).long().clamp(1, self.k_max)
        
        # Encode
        h = self.encoder(features)
        h_norm = F.normalize(h, p=2, dim=1)
        sim = h_norm @ h_norm.t()
        
        # Build edges with adaptive k
        edge_index = []
        edge_weight = []
        
        for i in range(n):
            k_i = k_values[i].item()
            k_i = min(k_i, n - 1)
            
            topk_vals, topk_idx = torch.topk(sim[i], k_i)
            
            for j_local in range(k_i):
                j = topk_idx[j_local].item()
                
                if i == j:
                    continue
                
                feat_pair = torch.cat([features[i], features[j]])
                w = torch.sigmoid(self.edge_mlp(feat_pair.unsqueeze(0)).squeeze())
                
                edge_index.append([i, j])
                edge_weight.append(w)
        
        if len(edge_index) == 0:
            edge_index = torch.zeros(2, 0, dtype=torch.long, device=self.device)
            edge_weight = torch.zeros(0, device=self.device)
        else:
            edge_index = torch.tensor(edge_index, dtype=torch.long, device=self.device).t()
            edge_weight = torch.stack(edge_weight)
        
        return edge_index, edge_weight
    
    def inference(self, features):
        edge_index, edge_weight = self.forward(features)
        
        n = features.size(0)
        adj = torch.zeros(n, n, device=self.device)
        
        if edge_index.size(1) > 0:
            adj[edge_index[0], edge_index[1]] = edge_weight
        
        return adj


# =====================
# Utility functions
# =====================

def estimate_optimal_k(num_nodes, avg_degree_ratio=0.05):
    """
    데이터셋 크기에 따라 적절한 k 추정
    
    Args:
        num_nodes: 합성 그래프 노드 수
        avg_degree_ratio: 평균 차수 비율
        
    Returns:
        optimal_k: 권장 k 값
    """
    k = int(num_nodes * avg_degree_ratio)
    k = max(10, min(k, 128))  # 10 ≤ k ≤ 128
    return k


def compare_graph_statistics(edge_index_real, edge_index_syn, 
                             labels_real, labels_syn):
    """
    Real vs Synthetic 그래프 통계 비교
    """
    from torch_geometric.utils import degree
    
    # Degree statistics
    deg_real = degree(edge_index_real[0])
    deg_syn = degree(edge_index_syn[0])
    
    print(f"Real graph - Avg degree: {deg_real.float().mean():.2f}, "
          f"Max degree: {deg_real.max()}, "
          f"Num edges: {edge_index_real.size(1)}")
    
    print(f"Syn graph  - Avg degree: {deg_syn.float().mean():.2f}, "
          f"Max degree: {deg_syn.max()}, "
          f"Num edges: {edge_index_syn.size(1)}")
    
    # Homophily
    def compute_homophily(edge_index, labels):
        src, dst = edge_index
        same_class = (labels[src] == labels[dst]).float()
        return same_class.mean().item()
    
    homo_real = compute_homophily(edge_index_real, labels_real)
    homo_syn = compute_homophily(edge_index_syn, labels_syn)
    
    print(f"Real homophily: {homo_real:.4f}")
    print(f"Syn homophily:  {homo_syn:.4f}")
    
    return {
        'deg_real_mean': deg_real.float().mean().item(),
        'deg_syn_mean': deg_syn.float().mean().item(),
        'homo_real': homo_real,
        'homo_syn': homo_syn,
    }

