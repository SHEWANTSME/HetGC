"""
Advanced Condensation Strategies Configuration

기존 condensation 방법들과 새로운 전략들을 쉽게 사용할 수 있도록 하는 설정 파일

사용 방법:
1. config를 생성하고 condensation_strategy를 선택
2. get_condensation_model()로 모델 인스턴스 생성
3. 기존 파이프라인에 통합

예시:
    config = AdvancedCondensationConfig(
        condensation_strategy='spectral_subgraph',
        spectral_n_components=50,
        spectral_energy_retention=0.95
    )
    condenser = get_condensation_model(config, adj_orig, feat_orig, ...)
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import torch
import torch.nn as nn


@dataclass
class AdvancedCondensationConfig:
    """
    Configuration for advanced condensation strategies
    
    Strategies:
    - 'spectral_subgraph': Spectral Subgraph Sampling (주파수 기반 압축)
    - 'prototype_nonlocal': Prototype-based Non-local Condensation (representation 기반)
    - 'operator_distillation': Operator Distillation (연산자 압축)
    - 'original': 기존 방법 (spectral PGE 등)
    """
    
    # ==================== General ====================
    condensation_strategy: str = 'spectral_subgraph'  # 'spectral_subgraph', 'prototype_nonlocal', 'operator_distillation', 'original'
    device: str = 'cuda'
    seed: int = 42
    
    # ==================== Spectral Subgraph Sampling ====================
    # Strategy 1: 주파수 성분을 줄이는 방법
    spectral_n_components: int = 50  # Number of eigenvectors to keep (if not adaptive)
    spectral_adaptive_threshold: bool = True  # Use energy retention instead of fixed k
    spectral_energy_retention: float = 0.95  # Target energy retention (0~1)
    spectral_enable_node_selection: bool = False  # NEW: Enable node selection for compression
    spectral_n_selected_nodes: Optional[int] = None  # NEW: Number of nodes to select
    spectral_node_selection_method: str = 'spectral_importance'  # NEW: 'spectral_importance', 'random', 'degree'
    spectral_use_sparse_adj: bool = False  # Sparse-safe adj ops (prevents OOM for large graphs like flickr)
    
    # ==================== TGSC: Teacher-Guided Spectral Condensation ====================
    learnable_feat: bool = False  # Enable learnable condensed features
    adj_reconstruction: str = 'clamp'  # 'clamp' | 'sigmoid' | 'raw' (raw preserves heterophily)
    cond_epochs: int = 0  # Condensation training epochs (0 = disabled, backward compatible)
    cond_lr: float = 0.01  # Condensation optimizer learning rate
    lambda_spec: float = 1.0  # Spectral matching loss weight
    lambda_het: float = 0.5  # Heterophily preservation loss weight
    lambda_kd: float = 0.5  # Knowledge distillation loss weight
    
    # ==================== Prototype Non-local Condensation ====================
    # Strategy 2: Representation space에서 압축
    prototype_n_prototypes: int = 100  # Number of prototype nodes
    prototype_representation_layer: str = 'penultimate'  # 'penultimate' or 'final'
    prototype_clustering_method: str = 'kmeans'  # 'kmeans' or 'spectral'
    prototype_similarity_metric: str = 'cosine'  # 'cosine' or 'euclidean'
    prototype_temperature: float = 0.1  # Temperature for similarity sharpening
    prototype_heterophily_aware: bool = True  # NEW: Enable heterophily-aware adjacency
    prototype_label_transition_weight: float = 0.5  # NEW: Weight for label transition in adjacency
    
    # ==================== Operator Distillation ====================
    # Strategy 3: 연산자 압축
    operator_max_order: int = 10  # Maximum polynomial order (K)
    operator_approximation_method: str = 'chebyshev'  # 'chebyshev' or 'polynomial'
    operator_preserve_high_freq: bool = True  # Preserve high-frequency components
    operator_alpha_preservation: float = 0.1  # High-freq preservation weight
    
    # ==================== Training ====================
    learning_rate: float = 0.001
    num_epochs: int = 1000
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        'feat_matching': 1.0,
        'grad_matching': 0.5,
        'spectral': 0.3,
        'structure': 0.2
    })
    
    # ==================== Evaluation ====================
    eval_every: int = 50
    save_best: bool = True
    verbose: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            'condensation_strategy': self.condensation_strategy,
            'device': self.device,
            'seed': self.seed,
            'spectral': {
                'n_components': self.spectral_n_components,
                'adaptive_threshold': self.spectral_adaptive_threshold,
                'energy_retention': self.spectral_energy_retention,
            },
            'prototype': {
                'n_prototypes': self.prototype_n_prototypes,
                'representation_layer': self.prototype_representation_layer,
                'clustering_method': self.prototype_clustering_method,
                'similarity_metric': self.prototype_similarity_metric,
                'temperature': self.prototype_temperature,
            },
            'operator': {
                'max_order': self.operator_max_order,
                'approximation_method': self.operator_approximation_method,
                'preserve_high_freq': self.operator_preserve_high_freq,
                'alpha_preservation': self.operator_alpha_preservation,
            },
            'training': {
                'learning_rate': self.learning_rate,
                'num_epochs': self.num_epochs,
                'loss_weights': self.loss_weights,
            },
            'evaluation': {
                'eval_every': self.eval_every,
                'save_best': self.save_best,
                'verbose': self.verbose,
            }
        }
    
    @classmethod
    def from_args(cls, args):
        """Create config from argparse arguments"""
        config = cls()
        
        # Override with args if available
        # Check both 'condensation_strategy' and 'strategy' (for compatibility)
        if hasattr(args, 'condensation_strategy'):
            config.condensation_strategy = args.condensation_strategy
        elif hasattr(args, 'strategy'):
            config.condensation_strategy = args.strategy
        
        if hasattr(args, 'device'):
            config.device = args.device
        if hasattr(args, 'seed'):
            config.seed = args.seed
        
        # Spectral options
        if hasattr(args, 'spectral_n_components'):
            config.spectral_n_components = args.spectral_n_components
        if hasattr(args, 'spectral_energy_retention'):
            config.spectral_energy_retention = args.spectral_energy_retention
        if hasattr(args, 'spectral_enable_node_selection'):
            config.spectral_enable_node_selection = bool(args.spectral_enable_node_selection)
        if hasattr(args, 'spectral_n_selected_nodes'):
            config.spectral_n_selected_nodes = args.spectral_n_selected_nodes
        if hasattr(args, 'spectral_node_selection_method'):
            config.spectral_node_selection_method = args.spectral_node_selection_method
        if hasattr(args, 'spectral_use_sparse_adj'):
            config.spectral_use_sparse_adj = bool(args.spectral_use_sparse_adj)
        
        # Prototype options
        if hasattr(args, 'prototype_n_prototypes'):
            config.prototype_n_prototypes = args.prototype_n_prototypes
        if hasattr(args, 'prototype_clustering_method'):
            config.prototype_clustering_method = args.prototype_clustering_method
        if hasattr(args, 'prototype_heterophily_aware'):
            config.prototype_heterophily_aware = bool(args.prototype_heterophily_aware)
        if hasattr(args, 'prototype_label_transition_weight'):
            config.prototype_label_transition_weight = args.prototype_label_transition_weight
        
        # Operator options
        if hasattr(args, 'operator_max_order'):
            config.operator_max_order = args.operator_max_order
        if hasattr(args, 'operator_approximation_method'):
            config.operator_approximation_method = args.operator_approximation_method
        
        # TGSC options
        if hasattr(args, 'learnable_feat'):
            config.learnable_feat = bool(args.learnable_feat)
        if hasattr(args, 'adj_reconstruction'):
            config.adj_reconstruction = args.adj_reconstruction
        if hasattr(args, 'cond_epochs'):
            config.cond_epochs = int(args.cond_epochs)
        if hasattr(args, 'cond_lr'):
            config.cond_lr = float(args.cond_lr)
        if hasattr(args, 'lambda_spec'):
            config.lambda_spec = float(args.lambda_spec)
        if hasattr(args, 'lambda_het'):
            config.lambda_het = float(args.lambda_het)
        if hasattr(args, 'lambda_kd'):
            config.lambda_kd = float(args.lambda_kd)
        
        # Auto-enable learnable features when condensation training is active
        if config.cond_epochs > 0:
            config.learnable_feat = True
        
        return config


def get_condensation_model(
    config: AdvancedCondensationConfig,
    adj_orig: torch.Tensor,
    feat_orig: torch.Tensor,
    labels_orig: Optional[torch.Tensor] = None,
    teacher_model: Optional[nn.Module] = None,
    **kwargs
):
    """
    Factory function to create condensation model based on strategy
    
    Args:
        config: Condensation configuration
        adj_orig: Original adjacency matrix
        feat_orig: Original features
        labels_orig: Original labels (required for prototype strategy)
        teacher_model: Teacher model (required for prototype strategy)
        **kwargs: Additional arguments
        
    Returns:
        Condensation model instance
    """
    from models.advanced_condensation_strategies import (
        SpectralSubgraphSampler,
        PrototypeNonLocalCondensation,
        OperatorDistillation
    )
    
    strategy = config.condensation_strategy.lower()
    
    if strategy == 'spectral_subgraph':
        print(f"[Condensation] Using Spectral Subgraph Sampling")
        print(f"  TGSC: learnable_feat={config.learnable_feat}, adj_reconstruction={config.adj_reconstruction}, cond_epochs={config.cond_epochs}")
        model = SpectralSubgraphSampler(
            adj_orig=adj_orig,
            feat_orig=feat_orig,
            n_eigen_components=config.spectral_n_components,
            adaptive_threshold=config.spectral_adaptive_threshold,
            energy_retention=config.spectral_energy_retention,
            enable_node_selection=config.spectral_enable_node_selection,
            n_selected_nodes=config.spectral_n_selected_nodes,
            node_selection_method=config.spectral_node_selection_method,
            use_sparse_adj=config.spectral_use_sparse_adj,
            learnable_feat=config.learnable_feat,
            adj_reconstruction=config.adj_reconstruction,
            device=config.device,
            args=kwargs.get('args', None),
            labels_orig=labels_orig,
        )
    
    elif strategy == 'prototype_nonlocal':
        print(f"[Condensation] Using Prototype-based Non-local Condensation")
        
        if teacher_model is None:
            raise ValueError("teacher_model is required for prototype_nonlocal strategy")
        if labels_orig is None:
            raise ValueError("labels_orig is required for prototype_nonlocal strategy")
        
        model = PrototypeNonLocalCondensation(
            teacher_model=teacher_model,
            feat_orig=feat_orig,
            adj_orig=adj_orig,
            labels_orig=labels_orig,
            n_prototypes=config.prototype_n_prototypes,
            representation_layer=config.prototype_representation_layer,
            clustering_method=config.prototype_clustering_method,
            similarity_metric=config.prototype_similarity_metric,
            temperature=config.prototype_temperature,
            heterophily_aware=config.prototype_heterophily_aware,
            label_transition_weight=config.prototype_label_transition_weight,
            device=config.device,
            args=kwargs.get('args', None)
        )
    
    elif strategy == 'operator_distillation':
        print(f"[Condensation] Using Operator Distillation")
        model = OperatorDistillation(
            adj_orig=adj_orig,
            feat_orig=feat_orig,
            max_order=config.operator_max_order,
            approximation_method=config.operator_approximation_method,
            preserve_high_freq=config.operator_preserve_high_freq,
            alpha_preservation=config.operator_alpha_preservation,
            device=config.device,
            args=kwargs.get('args', None)
        )
    
    elif strategy == 'original':
        print(f"[Condensation] Using original condensation method")
        # Return None to use original method
        return None
    
    else:
        raise ValueError(f"Unknown condensation strategy: {strategy}")
    
    return model


def print_strategy_info(config: AdvancedCondensationConfig):
    """Print information about selected strategy"""
    print("\n" + "="*80)
    print("Advanced Condensation Strategy Configuration")
    print("="*80 + "\n")
    
    strategy = config.condensation_strategy
    
    print(f"Strategy: {strategy}")
    print(f"Device: {config.device}")
    print(f"Seed: {config.seed}\n")
    
    if strategy == 'spectral_subgraph':
        print("Spectral Subgraph Sampling Parameters:")
        print(f"  - Adaptive threshold: {config.spectral_adaptive_threshold}")
        if config.spectral_adaptive_threshold:
            print(f"  - Energy retention: {config.spectral_energy_retention:.2%}")
        else:
            print(f"  - Number of components: {config.spectral_n_components}")
        print("\n특징:")
        print("  • 노드를 줄이지 않고 주파수 성분을 압축")
        print("  • Teacher가 사용하는 spectral 대역만 유지")
        print("  • Over-parameterization 감소, condense time 단축")
    
    elif strategy == 'prototype_nonlocal':
        print("Prototype-based Non-local Condensation Parameters:")
        print(f"  - Number of prototypes: {config.prototype_n_prototypes}")
        print(f"  - Clustering method: {config.prototype_clustering_method}")
        print(f"  - Similarity metric: {config.prototype_similarity_metric}")
        print(f"  - Temperature: {config.prototype_temperature}")
        print("\n특징:")
        print("  • Representation space에서 압축")
        print("  • Non-local clustering (k-means 등)")
        print("  • Prototype 간 cosine similarity 기반 연결")
    
    elif strategy == 'operator_distillation':
        print("Operator Distillation Parameters:")
        print(f"  - Approximation method: {config.operator_approximation_method}")
        print(f"  - Maximum order: {config.operator_max_order}")
        print(f"  - Preserve high-freq: {config.operator_preserve_high_freq}")
        if config.operator_preserve_high_freq:
            print(f"  - Alpha preservation: {config.operator_alpha_preservation}")
        print("\n특징:")
        print("  • 그래프 대신 propagation operator 압축")
        print("  • Polynomial/Chebyshev approximation")
        print("  • 고주파 계수 보존하면서 연산자 compress")
    
    print("\n" + "="*80 + "\n")


# ==================== Preset Configurations ====================

def get_preset_config(preset_name: str) -> AdvancedCondensationConfig:
    """
    Get preset configuration for common use cases
    
    Presets:
    - 'spectral_aggressive': Aggressive spectral compression (high compression)
    - 'spectral_conservative': Conservative spectral compression (preserve more info)
    - 'prototype_small': Small prototype set
    - 'prototype_medium': Medium prototype set
    - 'prototype_large': Large prototype set
    - 'operator_simple': Low-order operator (fast)
    - 'operator_complex': High-order operator (accurate)
    """
    presets = {
        'spectral_aggressive': AdvancedCondensationConfig(
            condensation_strategy='spectral_subgraph',
            spectral_adaptive_threshold=True,
            spectral_energy_retention=0.80,  # 80% energy
        ),
        'spectral_conservative': AdvancedCondensationConfig(
            condensation_strategy='spectral_subgraph',
            spectral_adaptive_threshold=True,
            spectral_energy_retention=0.98,  # 98% energy
        ),
        'prototype_small': AdvancedCondensationConfig(
            condensation_strategy='prototype_nonlocal',
            prototype_n_prototypes=50,
        ),
        'prototype_medium': AdvancedCondensationConfig(
            condensation_strategy='prototype_nonlocal',
            prototype_n_prototypes=100,
        ),
        'prototype_large': AdvancedCondensationConfig(
            condensation_strategy='prototype_nonlocal',
            prototype_n_prototypes=200,
        ),
        'operator_simple': AdvancedCondensationConfig(
            condensation_strategy='operator_distillation',
            operator_max_order=5,
            operator_approximation_method='polynomial',
        ),
        'operator_complex': AdvancedCondensationConfig(
            condensation_strategy='operator_distillation',
            operator_max_order=20,
            operator_approximation_method='chebyshev',
        ),
    }
    
    if preset_name not in presets:
        raise ValueError(f"Unknown preset: {preset_name}. Available: {list(presets.keys())}")
    
    return presets[preset_name]


if __name__ == '__main__':
    """Example usage"""
    print("Advanced Condensation Configuration Examples\n")
    
    # Example 1: Spectral strategy
    print("="*80)
    print("Example 1: Spectral Subgraph Sampling")
    print("="*80)
    
    config1 = AdvancedCondensationConfig(
        condensation_strategy='spectral_subgraph',
        spectral_energy_retention=0.95
    )
    print_strategy_info(config1)
    
    # Example 2: Prototype strategy
    print("="*80)
    print("Example 2: Prototype Non-local Condensation")
    print("="*80)
    
    config2 = AdvancedCondensationConfig(
        condensation_strategy='prototype_nonlocal',
        prototype_n_prototypes=100
    )
    print_strategy_info(config2)
    
    # Example 3: Operator strategy
    print("="*80)
    print("Example 3: Operator Distillation")
    print("="*80)
    
    config3 = AdvancedCondensationConfig(
        condensation_strategy='operator_distillation',
        operator_max_order=10,
        operator_approximation_method='chebyshev'
    )
    print_strategy_info(config3)
    
    # Example 4: Using presets
    print("="*80)
    print("Example 4: Using Presets")
    print("="*80 + "\n")
    
    preset_config = get_preset_config('spectral_conservative')
    print(f"Preset: 'spectral_conservative'")
    print(f"Strategy: {preset_config.condensation_strategy}")
    print(f"Energy retention: {preset_config.spectral_energy_retention:.2%}")
    
    print("\n✅ Configuration examples complete!")
