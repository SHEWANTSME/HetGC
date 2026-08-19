"""
Student(condensing) pipeline (stages 2 & 3) split from the monolithic script.

- Loads dataset and a trained teacher ckpt (from new_log_savepoint/savepoint_*)
- Runs SimGC condensing (synthetic features + PGE adjacency) referencing SimGC_transductive.py
- Trains a student model on condensed graph, evaluates on the full graph
- Supports heterophily/homophily defaults and model-aware teacher building
"""

# OLD PIPELINE -> YOU CAN IGNORE THIS FILE

import os
import glob  # teacher ckpt 경로에 와일드카드(glob) 전달을 허용하기 위해 사용
import gc
import math
import time
import random
import argparse
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import deeprobust.graph.utils as dr_utils
from torch_sparse import SparseTensor, matmul
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from heterophily_teachers import build_teacher
from models.parametrized_adj import PGE
from models.basicgnn import GCN as GCN_PYG, GIN as GIN_PYG, SGC as SGC_PYG, GraphSAGE as SAGE_PYG, JKNet as JKNet_PYG
from models.mlp import MLP as MLP_PYG
from models.sgc_multi import SGC_Multi as SGC_Multi_PYG


HETERO_DATASETS = {"chameleon", "squirrel", "Cornell", "Texas", "Wisconsin"}
HOMO_DATASETS = {"cora", "citeseer", "pubmed", "ogbn-arxiv"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def make_dirs(*dirs) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


@torch.no_grad()
def _to_sparse_t(adj) -> SparseTensor:
    return SparseTensor(row=adj._indices()[0], col=adj._indices()[1], value=adj._values(), sparse_sizes=adj.size()).t()


def compute_homophily_ratio(adj_st: SparseTensor, labels: torch.Tensor) -> float:
    """간단한 엣지 동질성 비율: 동일 라벨 간 엣지 비중.
    - 중복 카운트를 피하려고 상삼각(row < col)만 사용
    - self-loop는 제외
    """
    row, col, _ = adj_st.coo()
    mask = row != col
    row = row[mask]
    col = col[mask]
    ut_mask = row < col
    row = row[ut_mask]
    col = col[ut_mask]
    if row.numel() == 0:
        return 0.0
    same = (labels[row] == labels[col]).sum().item()
    total = int(row.numel())
    return float(same) / float(max(1, total))


def _row_normalize(m: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    denom = m.sum(dim=1, keepdim=True)
    return m / (denom + eps)


def _build_sparse_from_edge_index(edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int) -> SparseTensor:
    return SparseTensor(row=edge_index[0], col=edge_index[1], value=edge_weight, sparse_sizes=(num_nodes, num_nodes)).t()


def soft_histogram(degrees: torch.Tensor, bins=(0, 1, 2, 4, 8, 16, 1e9), tau: float = 0.5) -> torch.Tensor:
    """연속 값에 대한 소프트-히스토그램. 각 구간 [b0,b1) 에 대해
    sigma((d-b0)/tau) - sigma((d-b1)/tau) 의 평균을 사용.
    """
    sig = torch.sigmoid
    hist = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        left = sig((degrees - float(b0)) / tau)
        right = sig((degrees - float(b1)) / tau)
        mass = (left - right).mean()
        hist.append(mass)
    return torch.stack(hist)


@torch.no_grad()
def get_teacher_hop_weights(teacher_model: nn.Module) -> torch.Tensor:
    # Try direct gamma (mix variant)
    if hasattr(teacher_model, 'gamma'):
        w = getattr(teacher_model, 'gamma')
        return (w.abs() / (w.abs().sum() + 1e-12)).detach()
    # Try original variant temp
    if hasattr(teacher_model, 'prop') and hasattr(teacher_model.prop, 'temp'):
        w = getattr(teacher_model.prop, 'temp')
        return (w.abs() / (w.abs().sum() + 1e-12)).detach()
    # Try hybrid.gpr
    if hasattr(teacher_model, 'gpr'):
        gpr = getattr(teacher_model, 'gpr')
        if hasattr(gpr, 'gamma'):
            w = getattr(gpr, 'gamma')
            return (w.abs() / (w.abs().sum() + 1e-12)).detach()
        if hasattr(gpr, 'prop') and hasattr(gpr.prop, 'temp'):
            w = getattr(gpr.prop, 'temp')
            return (w.abs() / (w.abs().sum() + 1e-12)).detach()
    # Fallback uniform of length 1
    return torch.tensor([1.0], device=next(teacher_model.parameters()).device)


@torch.no_grad()
def khop_stack(adj_t: SparseTensor, x: torch.Tensor, K: int) -> torch.Tensor:
    xs = [x]
    cur = x
    for _ in range(int(K)):
        cur = matmul(adj_t, cur)
        xs.append(cur)
    return torch.stack(xs, dim=0)  # (K+1, N, F)


@torch.no_grad()
def estimate_trace_power(adj_t: SparseTensor, power: int, num_probes: int = 8) -> torch.Tensor:
    n = adj_t.sizes()[0]
    val = torch.tensor(0.0, device='cuda' if torch.cuda.is_available() else 'cpu')
    for _ in range(int(num_probes)):
        r = torch.randint(low=0, high=2, size=(n, 1), device=val.device, dtype=torch.float32) * 2.0 - 1.0
        v = r
        for _ in range(int(power)):
            v = matmul(adj_t, v)
        val = val + (r.t() @ v).squeeze()
    return val / float(max(1, num_probes) * max(1, n))

def compute_class_mixing_from_sparse(adj_st: SparseTensor, labels: torch.Tensor, num_classes: int, node_mask: torch.Tensor = None) -> torch.Tensor:
    """클래스-간 엣지 비율 행렬(대칭) 계산. node_mask가 있으면 내부 서브그래프만 사용.
    반환은 행별 확률 분포(행 합=1)로 정규화된 (C x C) 텐서.
    """
    row, col, _ = adj_st.coo()
    self_mask = row != col
    row = row[self_mask]
    col = col[self_mask]
    if node_mask is not None:
        nm = node_mask
        sub_mask = nm[row] & nm[col]
        row = row[sub_mask]
        col = col[sub_mask]
    if row.numel() == 0:
        return torch.full((num_classes, num_classes), 1.0 / float(max(1, num_classes)), device=labels.device)
    # 상삼각만 유지해 중복 제거
    ut_mask = row < col
    row = row[ut_mask]
    col = col[ut_mask]
    lrow = labels[row]
    lcol = labels[col]
    idx = lrow * num_classes + lcol
    counts = torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes).float()
    # 대칭화
    mix = counts + counts.t()
    # 행 정규화
    return _row_normalize(mix)


def compute_class_mixing_from_edges(edge_index: torch.Tensor, labels: torch.Tensor, num_classes: int, device: str) -> torch.Tensor:
    r = edge_index[0]
    c = edge_index[1]
    mask = r != c
    r = r[mask]
    c = c[mask]
    if r.numel() == 0:
        return torch.full((num_classes, num_classes), 1.0 / float(max(1, num_classes)), device=device)
    # 상삼각만 유지
    ut_mask = r < c
    r = r[ut_mask]
    c = c[ut_mask]
    lrow = labels[r]
    lcol = labels[c]
    idx = lrow * num_classes + lcol
    counts = torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes).float()
    mix = counts + counts.t()
    return _row_normalize(mix)


def degree_histogram_from_sparse(adj_st: SparseTensor, num_nodes: int, node_mask: torch.Tensor = None, bins=(0, 1, 2, 4, 8, 16, 1e9)) -> torch.Tensor:
    row, col, _ = adj_st.coo()
    self_mask = row != col
    row = row[self_mask]
    col = col[self_mask]
    nm = node_mask
    if nm is not None:
        sub_mask = nm[row] & nm[col]
        row = row[sub_mask]
        col = col[sub_mask]
    deg = torch.zeros(num_nodes, device=row.device)
    # 무방향으로 간주하여 양 끝을 모두 카운트
    one = torch.ones_like(row, dtype=deg.dtype)
    deg.scatter_add_(0, row, one)
    deg.scatter_add_(0, col, one)
    if nm is not None:
        deg = deg[nm]
    # 히스토그램 (확률 분포)
    hist = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (deg >= b0) & (deg < b1)
        hist.append(mask.float().mean())
    return torch.stack(hist)


def degree_histogram_from_edges(edge_index: torch.Tensor, num_nodes: int, device: str, bins=(0, 1, 2, 4, 8, 16, 1e9)) -> torch.Tensor:
    r = edge_index[0]
    c = edge_index[1]
    mask = r != c
    r = r[mask]
    c = c[mask]
    # 무방향 취급을 위해 상삼각만 보관하고 양 끝점 모두 카운트
    ut = r < c
    r = r[ut]
    c = c[ut]
    deg = torch.zeros(num_nodes, device=device)
    one = torch.ones_like(r, dtype=deg.dtype)
    deg.scatter_add_(0, r, one)
    deg.scatter_add_(0, c, one)
    hist = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (deg >= b0) & (deg < b1)
        hist.append(mask.float().mean())
    return torch.stack(hist)

def build_paths(root: str, save_root: str, tag: str) -> Tuple[str, str, str]:
    """
    new_log_savepoint 디렉토리 구조를 생성/반환합니다.
    - log_<tag>     : condense 진행 로그
    - savepoint_<tag>/teacher  : (기본값) teacher ckpt를 두는 위치
    - savepoint_<tag>/condense : condense 산출물(feat/pge/student) 저장 위치
    주의: teacher를 다른 스크립트에서 저장했다면 --teacher_ckpt_override로 파일/디렉토리를 지정하세요.
    teacher_ckpt_override 가 있으면 그 경로를 사용하고, 없으면 기본값을 사용합니다.
    """
    base = os.path.join(root, save_root)
    log_dir = os.path.join(base, f"log_{tag}")
    sp_base = os.path.join(base, f"savepoint_{tag}")
    sp_teacher = os.path.join(sp_base, "teacher")
    sp_condense = os.path.join(sp_base, "condense")
    make_dirs(log_dir, sp_teacher, sp_condense)
    return log_dir, sp_teacher, sp_condense


def build_teacher_ckpt_path(sp_teacher: str, args) -> str:
    """
    (기본값) 현재 save_tag 하위(savepoint_<tag>/teacher)에 저장된 ckpt 파일 이름을 구성합니다.
    - 실제로 teacher를 다른 save_tag(예: t1020)로 학습/저장했다면 이 경로는 비어있을 수 있으므로,
      그 경우 반드시 --teacher_ckpt_override를 파일 또는 디렉토리로 넘겨주세요.
    """
    split_tag = f"k{int(args.cv_kfold)}f{int(args.cv_fold_index)}" if int(args.cv_kfold) > 1 else ("rand" if bool(args.override_fixed_split) else "fixed")
    if args.teacher_model == 'GPRGNN':
        return os.path.join(sp_teacher, f"{args.dataset}_GPRGNN_{args.gpr_variant}_n{args.nlayers}_{split_tag}_{args.seed}.pt")
    if args.teacher_model == 'Hybrid':
        return os.path.join(sp_teacher, f"{args.dataset}_Hybrid_{args.gpr_variant}_n{args.nlayers}_{split_tag}_{args.seed}.pt")
    if args.teacher_model == 'ASGC_LSTSQ':
        return os.path.join(sp_teacher, f"{args.dataset}_ASGC_LSTSQ_n{args.nlayers}_{split_tag}_{args.seed}.pt")
    return os.path.join(sp_teacher, f"{args.dataset}_{args.teacher_model}_{split_tag}_{args.seed}.pt")


def choose_condense_defaults(args) -> None:
    ds = str(args.dataset)
    is_hetero = ds in HETERO_DATASETS
    # 기본값만 조정 (사용자가 넘긴 값이 우선)
    if args.threshold is None:
        args.threshold = 0.01
    if args.alignment is None:
        args.alignment = 1
    if args.smoothness is None:
        args.smoothness = 1 if is_hetero else 1
    if args.feat_alpha is None:
        args.feat_alpha = 10.0
    if args.smoothness_alpha is None:
        # heterophily에서는 과도한 smoothness가 해로울 수 있어 더 낮춤
        args.smoothness_alpha = 0.0 if is_hetero else 0.1


def generate_labels_syn(labels_train: torch.Tensor, reduction_rate: float) -> Tuple[torch.Tensor, dict]:
    from collections import Counter
    cpu_labels = labels_train.detach().cpu().numpy()
    counter = Counter(cpu_labels)
    num_class_dict = {}
    labels_syn = []
    for c, num in sorted(counter.items(), key=lambda x: x[1]):
        k = int(math.ceil(num * float(reduction_rate)))
        num_class_dict[c] = k
        labels_syn += [c] * k
    return torch.LongTensor(labels_syn), num_class_dict


def main():
    parser = argparse.ArgumentParser()
    # 공통/데이터셋
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--dataset', type=str, default='Cornell')
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--normalize_features', type=bool, default=True)
    # 분할
    parser.add_argument('--override_fixed_split', type=int, default=1)
    parser.add_argument('--cv_kfold', type=int, default=10)
    parser.add_argument('--cv_fold_index', type=int, default=0)
    parser.add_argument('--split_val_size', type=float, default=0.2)
    parser.add_argument('--split_test_size', type=float, default=0.2)
    parser.add_argument('--split_seed', type=int, default=42)
    # 저장/로그 루트
    parser.add_argument('--save_root', type=str, default='new_log_savepoint')
    parser.add_argument('--save_tag', type=str, default='condense_1020')
    parser.add_argument('--save', type=int, default=1)
    # Teacher 설정 (아키텍처 로드를 위해 필요)
    parser.add_argument('--teacher_model', type=str, default='Hybrid')
    parser.add_argument('--teacher_hidden', type=int, default=64)
    parser.add_argument('--teacher_use_bn', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--nlayers', type=int, default=1)
    parser.add_argument('--gpr_variant', type=str, default='original')
    parser.add_argument('--gpr_alpha', type=float, default=0.1)
    parser.add_argument('--gpr_init', type=str, default='PPR')
    parser.add_argument('--gpr_dprate', type=float, default=0.0)
    parser.add_argument('--adaptive_version', type=str, default='new')
    parser.add_argument('--asgcn_temperature', type=float, default=1.0)
    parser.add_argument('--teacher_ckpt_override', type=str, default='')
    # Accept but ignore teacher-only args to keep CLI compatible with scripts
    parser.add_argument('--teacher_weight_decay', type=float, default=None)
    parser.add_argument('--teacher_use_raw_adj', type=int, default=0)
    # Condensing 하이퍼
    parser.add_argument('--reduction_rate', type=float, default=0.1)
    parser.add_argument('--alignment', type=int, default=None)
    parser.add_argument('--smoothness', type=int, default=None)
    parser.add_argument('--feat_alpha', type=float, default=None)
    parser.add_argument('--smoothness_alpha', type=float, default=None)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--condensing_loop', type=int, default=1500)
    parser.add_argument('--student_model_loop', type=int, default=2000)
    parser.add_argument('--student_val_stage', type=int, default=100)
    # Homophily 감지 및 heterophily 전용 손실
    parser.add_argument('--auto_homophily', type=int, default=1)
    parser.add_argument('--homophily_threshold', type=float, default=0.5)
    parser.add_argument('--mixing_alpha', type=float, default=1.0)
    parser.add_argument('--degree_alpha', type=float, default=0.5)
    parser.add_argument('--syn_topk', type=int, default=64)
    # 새로운 condensation 방법 (heterophily 전용)
    parser.add_argument('--use_sparse_pge', type=int, default=0)  # Sparse PGE 사용 여부
    parser.add_argument('--init_method', type=str, default='random')  # 'random', 'spectral', 'degree'
    parser.add_argument('--use_heterophilic_pge', type=int, default=0)  # Heterophily-aware PGE
    # Student/validation 모델
    parser.add_argument('--validation_model', type=str, default='GCN') # 압축 그래프 검증용
    parser.add_argument('--model', type=str, default='GCN') # 최종 학생 모델
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--activation', type=str, default='relu')
    parser.add_argument('--lr_model', type=float, default=0.001)

    # (중복 정의 제거됨)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.cuda.set_device(int(args.gpu_id))
    set_seed(int(args.seed))

    import sys
    import os
    root = os.path.abspath(os.path.dirname(__file__))
    log_dir, sp_teacher, sp_condense = build_paths(root, args.save_root, args.save_tag)

    from utils import get_dataset, normalize_adj_tensor
    split_seed = args.split_seed if args.split_seed is not None else args.seed
    data = get_dataset(
        args.dataset,
        args.normalize_features,
        override_fixed_split=bool(args.override_fixed_split),
        val_size=args.split_val_size,
        test_size=args.split_test_size,
        split_seed=int(split_seed) if split_seed is not None else None,
        kfold=int(args.cv_kfold),
        kfold_index=int(args.cv_fold_index),
    )
    adj, feat = dr_utils.to_tensor(data.adj, data.features, device='cpu')
    labels = torch.LongTensor(data.labels).to(device)
    idx_train, idx_val, idx_test = data.idx_train, data.idx_val, data.idx_test
    d = feat.shape[1]
    nclass = int(labels.max().item() + 1)
    del data
    gc.collect()

    adj_raw_t = _to_sparse_t(adj)
    adj_norm = normalize_adj_tensor(adj, sparse=True)
    adj = _to_sparse_t(adj_norm)
    feat = feat.to(device)
    adj = adj.to(device)
    adj_raw_t = adj_raw_t.to(device)

    # Homophily ratio 측정 및 모드 결정
    h_ratio = compute_homophily_ratio(adj_raw_t, labels)
    is_hetero_mode = False
    if int(args.auto_homophily) == 1:
        is_hetero_mode = (h_ratio < float(args.homophily_threshold))
    else:
        is_hetero_mode = (str(args.dataset) in HETERO_DATASETS)
    print(f"[Condense] Homophily ratio={h_ratio:.3f} | Mode={'heterophily' if is_hetero_mode else 'homophily'}")

    # Resolve teacher checkpoint:
    # - 파일 경로(.pt) 그대로 허용
    # - 디렉토리 경로(보통 .../savepoint_*/teacher)를 넘기면 내부에서 파일명 규칙으로 자동 탐색
    # - 와일드카드(glob) 경로(**/teacher/*.pt)도 허용
    override = str(args.teacher_ckpt_override).strip()
    ckpt_path = ''
    if override:
        # 1) glob 패턴 허용: *.pt, **/teacher/*.pt 등
        if any(ch in override for ch in ['*', '?', '[']):
            matches = glob.glob(override, recursive=True)
            # teacher/ 디렉토리의 .pt만 우선 고려
            candidates = [p for p in matches if p.endswith('.pt') and os.path.basename(os.path.dirname(p)) == 'teacher']
            if not candidates:
                candidates = [p for p in matches if p.endswith('.pt')]
            if candidates:
                candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                ckpt_path = candidates[0]
        elif os.path.isfile(override):
            ckpt_path = override
        elif os.path.isdir(override):
            # Build preferred filename pattern
            split_tag = f"k{int(args.cv_kfold)}f{int(args.cv_fold_index)}" if int(args.cv_kfold) > 1 else ("rand" if bool(args.override_fixed_split) else "fixed")
            if args.teacher_model == 'GPRGNN':
                mid = f"GPRGNN_{args.gpr_variant}_n{int(args.nlayers)}"
            elif args.teacher_model == 'Hybrid':
                mid = f"Hybrid_{args.gpr_variant}_n{int(args.nlayers)}"
            elif args.teacher_model == 'ASGC_LSTSQ':
                mid = f"ASGC_LSTSQ_n{int(args.nlayers)}"
            else:
                mid = f"{args.teacher_model}"
            must_prefix = f"{args.dataset}_{mid}"
            must_suffix = f"_{split_tag}_{args.seed}.pt"
            candidates = []
            for root_dir, dirs, files in os.walk(override):
                if os.path.basename(root_dir) != 'teacher':
                    continue
                for fn in files:
                    if fn.endswith('.pt') and fn.startswith(must_prefix) and fn.endswith(must_suffix):
                        candidates.append(os.path.join(root_dir, fn))
            # Fallback: relax pattern to dataset + model family
            if not candidates:
                family_keys = ['GPRGNN', 'Hybrid', 'ASGC', args.teacher_model]
                for root_dir, dirs, files in os.walk(override):
                    if os.path.basename(root_dir) != 'teacher':
                        continue
                    for fn in files:
                        if fn.endswith('.pt') and fn.startswith(args.dataset) and any(k in fn for k in family_keys):
                            candidates.append(os.path.join(root_dir, fn))
            if candidates:
                # Pick newest file
                candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                ckpt_path = candidates[0]
            else:
                ckpt_path = ''
        else:
            ckpt_path = ''
    if not ckpt_path:
        ckpt_path = build_teacher_ckpt_path(sp_teacher, args)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Teacher ckpt not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location='cpu')

    # Teacher build with args; if load fails due to size mismatch, rebuild from ckpt shapes
    name_map = {'GPRGNN': 'gprgnn', 'Adaptive_SGC': 'asgc', 'Hybrid': 'hybrid'}
    if args.teacher_model not in ['GPRGNN', 'Adaptive_SGC', 'Hybrid']:
        raise ValueError(f"Unsupported teacher_model for condense: {args.teacher_model}")

    def build_with(overrides: dict = None):
        kw = dict(
            name=name_map[args.teacher_model],
            in_dim=d,
            out_dim=nclass,
            num_hops=int(args.nlayers),
            dropout=float(args.dropout),
            hidden_dim=int(args.teacher_hidden) if args.teacher_hidden is not None else None,
            use_bn=bool(args.teacher_use_bn),
            variant=str(args.gpr_variant),
            alpha=float(args.gpr_alpha),
            init=str(args.gpr_init),
            dprate=float(args.gpr_dprate),
        )
        if overrides:
            kw.update(overrides)
        if args.teacher_model == 'Adaptive_SGC':
            kw.update({'version': str(args.adaptive_version), 'temperature': float(args.asgcn_temperature)})
        return build_teacher(**kw).to(device)

    teacher_model = build_with()
    try:
        teacher_model.load_state_dict(state)
    except RuntimeError as e:
        # Attempt to infer hidden_dim/num_hops from ckpt and rebuild
        overrides = {}
        if args.teacher_model == 'GPRGNN':
            if 'lin1.weight' in state:  # original
                overrides['variant'] = 'original'
                overrides['hidden_dim'] = int(state['lin1.weight'].shape[0])
                if 'prop.temp' in state:
                    overrides['num_hops'] = int(state['prop.temp'].shape[0] - 1)
            else:  # mix
                overrides['variant'] = 'mix'
                if 'encoder.0.weight' in state:
                    overrides['hidden_dim'] = int(state['encoder.0.weight'].shape[0])
                if 'gamma' in state:
                    overrides['num_hops'] = int(state['gamma'].shape[0] - 1)
        elif args.teacher_model == 'Hybrid':
            # Derive GPR branch settings from ckpt
            if 'gpr.lin1.weight' in state:  # original variant
                overrides['variant'] = 'original'
                # Match Hybrid hidden_dim to inner GPR hidden size
                overrides['hidden_dim'] = int(state['gpr.lin1.weight'].shape[0])
                if 'gpr.prop.temp' in state:
                    overrides['num_hops'] = int(state['gpr.prop.temp'].shape[0] - 1)
            elif 'gpr.encoder.0.weight' in state:
                overrides['variant'] = 'mix'
                if 'gpr.gamma' in state:
                    overrides['num_hops'] = int(state['gpr.gamma'].shape[0] - 1)
        else:
            pass
        # Rebuild
        teacher_model = build_with(overrides)
        try:
            teacher_model.load_state_dict(state)
        except RuntimeError:
            # Final fallback: filter out mismatched tensors and load remaining
            cur = teacher_model.state_dict()
            filtered = {k: v for k, v in state.items() if k in cur and hasattr(cur[k], 'shape') and hasattr(v, 'shape') and cur[k].shape == v.shape}
            dropped = [k for k in state.keys() if k not in filtered]
            if len(dropped) > 0:
                print(f"[Condense] filtered mismatched keys: {dropped[:8]}{'...' if len(dropped)>8 else ''}")
            teacher_model.load_state_dict(filtered, strict=False)
    print(f"[Condense] Loaded teacher ckpt: {ckpt_path}")

    # Defaults selection
    choose_condense_defaults(args)
    if int(args.alignment) == 0:
        args.feat_alpha = 0.0
    if int(args.smoothness) == 0:
        args.smoothness_alpha = 0.0

    # Synthetic labels & parameters
    labels_train = labels[idx_train]
    labels_syn, num_class_dict = generate_labels_syn(labels_train, float(args.reduction_rate))
    labels_syn = labels_syn.to(device)
    n_syn = int(labels_syn.numel())
    
    # === Feature 초기화: Heterophily 모드에서는 coarsening 사용 가능 ===
    if is_hetero_mode and args.init_method != 'random':
        print(f"[Condense] Using {args.init_method} initialization for heterophily")
        import sys
        import os
        sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))
        from coarsening_init import hybrid_init
        try:
            feat_syn_init, labels_syn_init = hybrid_init(
                adj_raw.indices(), feat, labels, n_syn, nclass, 
                device=device, method=args.init_method
            )
            # labels_syn은 이미 class-balanced로 생성되었으므로 유지
            # Feature만 초기화에서 가져옴
            feat_syn = nn.Parameter(feat_syn_init.clone())
            print(f"[Condense] Initialized with {args.init_method} method")
        except Exception as e:
            print(f"[Condense] Init failed ({e}), using random")
            feat_syn = nn.Parameter(torch.randn(n_syn, d, device=device))
    else:
        feat_syn = nn.Parameter(torch.randn(n_syn, d, device=device))
    
    # === PGE 초기화: Heterophily 모드에서는 Sparse PGE 사용 가능 ===
    if is_hetero_mode and int(args.use_sparse_pge) == 1:
        print(f"[Condense] Using Sparse PGE (k={args.syn_topk}) for heterophily")
        from models.sparse_pge import SparsePGE
        pge = SparsePGE(nfeat=d, nnodes=n_syn, k=int(args.syn_topk), device=device, args=args).to(device)
    elif is_hetero_mode and int(args.use_heterophilic_pge) == 1:
        print(f"[Condense] Using Heterophilic PGE (k={args.syn_topk}) for heterophily")
        from models.sparse_pge import HeterophilicSparsePGE
        pge = HeterophilicSparsePGE(nfeat=d, nnodes=n_syn, num_classes=nclass, k=int(args.syn_topk), device=device, args=args).to(device)
    else:
        # 기존 방식 (homophily 또는 sparse PGE 비활성화 시)
        pge = PGE(nfeat=d, nnodes=n_syn, device=device, args=args).to(device)

    # Build validation aggregator for alignment
    if args.validation_model == 'GCN':
        if args.dataset in ["cora", "citeseer"]:
            validation_model = GCN_PYG(nfeat=d, nhid=2048, nclass=nclass, dropout=0.0, nlayers=int(args.nlayers), norm=None, act=None).to(device)
        else:
            # Use dropout=0.0 and eval mode for alignment stability
            validation_model = GCN_PYG(nfeat=d, nhid=int(args.hidden), nclass=nclass, dropout=0.0, nlayers=int(args.nlayers), norm='BatchNorm', act=str(args.activation)).to(device)
    else:
        validation_model = SGC_PYG(nfeat=d, nhid=int(args.hidden), nclass=nclass, nlayers=int(args.nlayers), sgc=True).to(device)

    opt_val = optim.Adam(validation_model.parameters(), lr=float(args.lr_model))
    opt_feat = optim.Adam([feat_syn], lr=0.05)
    opt_pge = optim.Adam(pge.parameters(), lr=0.01)

    # Prepare concat features for alignment (real graph)
    with torch.no_grad():
        validation_model.eval()
        concat_feat = feat[idx_train].to(device)
        temp = feat
        for _ in range(int(args.nlayers)):
            aggr = validation_model.convs[0].propagate(adj.to(device), x=temp.to(device)).detach()
            concat_feat = torch.cat((concat_feat, aggr[idx_train]), dim=1)
            temp = aggr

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
                concat_feat_mean.append(concat_feat[index].mean(dim=0).to(device))
                concat_feat_std.append(concat_feat[index].std(dim=0).to(device))
            else:
                coeff.append(0.0)
                concat_feat_mean.append([])
                concat_feat_std.append([])
        coeff_sum = torch.tensor(coeff_sum, device=device)

    best_val = 0.0
    best_test = 0.0

    start = time.perf_counter()
    for i in range(int(args.condensing_loop) + 1):
        teacher_model.eval()
        opt_pge.zero_grad()
        opt_feat.zero_grad()

        # === PGE forward: Sparse vs Dense 분기 ===
        use_sparse = is_hetero_mode and (int(args.use_sparse_pge) == 1 or int(args.use_heterophilic_pge) == 1)
        
        if use_sparse:
            # Sparse PGE: edge_index, edge_weight 직접 반환
            if int(args.use_heterophilic_pge) == 1:
                edge_index_syn_raw, edge_weight_syn_raw = pge(feat_syn, labels_syn)
            else:
                edge_index_syn_raw, edge_weight_syn_raw = pge(feat_syn)
            
            # Threshold 적용
            valid_edges = edge_weight_syn_raw >= float(args.threshold)
            edge_index_syn = edge_index_syn_raw[:, valid_edges]
            edge_weight_syn = edge_weight_syn_raw[valid_edges]
            
            # adj_syn_soft 복원 (loss 계산용)
            adj_syn_soft = torch.zeros(n_syn, n_syn, device=device)
            if edge_index_syn_raw.size(1) > 0:
                adj_syn_soft[edge_index_syn_raw[0], edge_index_syn_raw[1]] = edge_weight_syn_raw
            
            # adj_syn (hard)
            adj_syn = adj_syn_soft.clone()
            adj_syn[adj_syn < float(args.threshold)] = 0
        else:
            # 기존 Dense PGE 로직 (homophily 또는 sparse 비활성화)
            adj_syn_soft = pge(feat_syn).to(device)
            # per-node top-k sparsification (keep topk including self if present)
            if int(args.syn_topk) > 0:
                k = int(args.syn_topk)
                # topk indices per row
                vals, idxs = torch.topk(adj_syn_soft, k=min(k, adj_syn_soft.size(1)), dim=1)
                mask = torch.zeros_like(adj_syn_soft)
                mask.scatter_(1, idxs, 1.0)
                adj_syn_soft = adj_syn_soft * mask
            # hard graph for forward of models
            adj_syn = adj_syn_soft.clone()
            adj_syn[adj_syn < float(args.threshold)] = 0
            edge_index_syn = torch.nonzero(adj_syn).T
            edge_weight_syn = adj_syn[edge_index_syn[0], edge_index_syn[1]]

        # Smoothness (RBF kernel) — 메모리 안전: 가중치가 양수일 때만, 엣지 청크 처리
        smoothness_loss = torch.tensor(0.0, device=device)
        if float(args.smoothness_alpha) > 0.0:
            E = int(edge_index_syn.size(1))
            if E > 0:
                numerator = torch.tensor(0.0, device=device)
                denominator = torch.tensor(1e-12, device=device)
                ei = edge_index_syn[0]
                ej = edge_index_syn[1]
                chunk = 65536
                for s in range(0, E, chunk):
                    e_end = min(E, s + chunk)
                    idx = slice(s, e_end)
                    diff = feat_syn[ei[idx]] - feat_syn[ej[idx]]  # [B, d]
                    rbf_mean = torch.exp(-0.5 * diff.pow(2)).mean(dim=1)       # [B]
                    numerator = numerator + torch.dot(edge_weight_syn[idx], rbf_mean)
                    denominator = denominator + edge_weight_syn[idx].sum()
                smoothness_loss = - numerator / denominator

        # Normalize synthetic edges
        edge_index_syn, edge_weight_syn = gcn_norm(edge_index_syn, edge_weight_syn, n_syn)
        concat_feat_syn = feat_syn
        temp_syn = feat_syn
        for _ in range(int(args.nlayers)):
            aggr_syn = validation_model.convs[0].propagate(edge_index_syn, x=temp_syn, edge_weight=edge_weight_syn, size=None)
            concat_feat_syn = torch.cat((concat_feat_syn, aggr_syn), dim=1)
            temp_syn = aggr_syn

        # Hard inversion loss with teacher
        output_syn = teacher_model.forward(feat_syn, edge_index_syn, edge_weight=edge_weight_syn)
        hard_loss = F.nll_loss(output_syn, labels_syn)

        # Alignment loss (기본)
        concat_loss = torch.tensor(0.0, device=device)
        mse = nn.MSELoss()
        for c in range(nclass):
            if c in num_class_dict:
                index = torch.where(labels_syn == c)
                mean_loss = coeff[c] * mse(concat_feat_mean[c], concat_feat_syn[index].mean(dim=0))
                std_loss = coeff[c] * mse(concat_feat_std[c], concat_feat_syn[index].std(dim=0))
                if feat_syn[index].shape[0] != 1:
                    concat_loss += (mean_loss + std_loss)
                else:
                    concat_loss += mean_loss
        concat_loss = concat_loss / (coeff_sum + 1e-12)

        # Heterophily 전용 추가 손실: 클래스-믹싱 정합 + 차수 히스토그램 정합
        mixing_loss = torch.tensor(0.0, device=device)
        degree_loss = torch.tensor(0.0, device=device)
        teacher_align_loss = torch.tensor(0.0, device=device)
        spectral_loss = torch.tensor(0.0, device=device)
        transition_loss = torch.tensor(0.0, device=device)
        if is_hetero_mode:
            # 실제 그래프의 클래스 믹싱 행렬(학습 트레인 서브셋 기준)
            train_mask = torch.zeros(labels.size(0), dtype=torch.bool, device=device)
            train_mask[idx_train] = True
            real_mix = compute_class_mixing_from_sparse(adj_raw_t, labels, nclass, node_mask=train_mask)
            # soft mixing: A_soft의 각 노드별 클래스 분포를 사용해 기대 믹싱 근사
            # 라벨 분포(원-핫)
            label_onehot = F.one_hot(labels_syn, num_classes=nclass).float()
            # 기대 클래스-간 연결량: L^T * A_soft * L (정규화 전)
            exp_mix = label_onehot.t() @ adj_syn_soft @ label_onehot
            exp_mix = exp_mix + exp_mix.t()
            syn_mix = _row_normalize(exp_mix)
            mixing_loss = F.mse_loss(syn_mix, real_mix)

            # 차수 분포 히스토그램 정합: soft degree 사용
            real_deg_hist = degree_histogram_from_sparse(adj_raw_t, labels.size(0), node_mask=train_mask)
            soft_deg = adj_syn_soft.sum(dim=1) + adj_syn_soft.sum(dim=0)  # 무방향 근사
            syn_deg_hist = soft_histogram(soft_deg)
            degree_loss = F.mse_loss(syn_deg_hist, real_deg_hist)

            # Teacher-aware alignment: 교사 hop 가중치로 전파 스택 정합
            # adj_t(real), adj_t(syn)
            adj_real_t = adj
            adj_syn_t = _build_sparse_from_edge_index(edge_index_syn, edge_weight_syn, n_syn)
            hop_weights = get_teacher_hop_weights(teacher_model)
            K = int(hop_weights.numel() - 1)
            if K >= 0:
                with torch.no_grad():
                    z_real_stack = khop_stack(adj_real_t, feat, K)[..., :]
                z_syn_stack = khop_stack(adj_syn_t, feat_syn, K)
                # 클래스별 평균 정합(가중합)
                t_loss = z_syn_stack.new_tensor(0.0)
                for c in range(nclass):
                    if c in num_class_dict:
                        idx_r = torch.where(labels == c)[0]
                        idx_s = torch.where(labels_syn == c)[0]
                        if idx_r.numel() > 0 and idx_s.numel() > 0:
                            mu_r = (hop_weights.view(-1, 1, 1) * z_real_stack[:, idx_r].mean(dim=1, keepdim=False)).sum(dim=0)
                            mu_s = (hop_weights.view(-1, 1, 1) * z_syn_stack[:, idx_s].mean(dim=1, keepdim=False)).sum(dim=0)
                            t_loss = t_loss + F.mse_loss(mu_s, mu_r)
                teacher_align_loss = t_loss / (coeff_sum + 1e-12)

            # Spectral loss: 라플라시안 파워 트레이스 근사(상위 스펙트럼 대용)
            # 노멀라이즈드 A 사용. 몇 개의 power에 대해 근사하여 정합
            with torch.no_grad():
                # adj는 이미 normalize된 SparseTensor(adj_norm)의 transpose 형태
                # 합성은 gcn_norm 결과를 Sparse로 변환해 사용
                pass
            try:
                # power k=1..3 근사 평균 제곱 오차
                spec_err = 0.0
                for pw in [1, 2, 3]:
                    tr_real = estimate_trace_power(adj, pw)
                    tr_syn = estimate_trace_power(adj_syn_t, pw)
                    spec_err = spec_err + (tr_real - tr_syn).pow(2)
                spectral_loss = spectral_loss + spec_err
            except Exception:
                spectral_loss = spectral_loss + 0.0
            
            # NEW: Class Transition Matrix Loss (핵심 heterophily 지표!)
            # Original graph transition matrix (computed once, cached)
            if i == 0:
                # Compute once at start
                with torch.no_grad():
                    edge_index_orig = adj_raw_t.coo()[0:2]
                    src_labels = labels[edge_index_orig[0]]
                    dst_labels = labels[edge_index_orig[1]]
                    transition_orig = torch.zeros(nclass, nclass, device=device)
                    for c1 in range(nclass):
                        for c2 in range(nclass):
                            mask = (src_labels == c1) & (dst_labels == c2)
                            transition_orig[c1, c2] = mask.sum().float()
                    row_sums = transition_orig.sum(dim=1, keepdim=True)
                    row_sums[row_sums == 0] = 1
                    transition_orig = transition_orig / row_sums
                    # Store globally (hacky but works)
                    globals()['transition_matrix_orig'] = transition_orig
            
            # Synthetic transition matrix
            if edge_index_syn.size(1) > 0:
                src_labels_syn = labels_syn[edge_index_syn[0]]
                dst_labels_syn = labels_syn[edge_index_syn[1]]
                transition_syn = torch.zeros(nclass, nclass, device=device)
                for c1 in range(nclass):
                    for c2 in range(nclass):
                        mask = (src_labels_syn == c1) & (dst_labels_syn == c2)
                        transition_syn[c1, c2] = mask.sum().float()
                row_sums = transition_syn.sum(dim=1, keepdim=True)
                row_sums[row_sums == 0] = 1
                transition_syn = transition_syn / row_sums
                
                transition_loss = F.mse_loss(transition_syn, globals().get('transition_matrix_orig', torch.zeros(nclass, nclass, device=device)))

        loss = (
            hard_loss
            + float(args.feat_alpha) * concat_loss
            + float(args.smoothness_alpha) * smoothness_loss
            + (float(args.mixing_alpha) * mixing_loss if is_hetero_mode else 0.0)
            + (float(args.degree_alpha) * degree_loss if is_hetero_mode else 0.0)
            + (0.5 * teacher_align_loss if is_hetero_mode else 0.0)
            + (0.1 * spectral_loss if is_hetero_mode else 0.0)
            + (1.0 * transition_loss if is_hetero_mode else 0.0)
        )
        loss.backward()
        if i % 50 < 10:
            opt_pge.step()
        else:
            opt_feat.step()

        # Periodic student validation
        if i >= 100 and i % 100 == 0:
            # === Inference: Sparse vs Dense 분기 ===
            if use_sparse:
                if int(args.use_heterophilic_pge) == 1:
                    adj_syn_eval = pge.inference(feat_syn, labels_syn).detach().to(device)
                else:
                    adj_syn_eval = pge.inference(feat_syn).detach().to(device)
            else:
                adj_syn_eval = pge.inference(feat_syn).detach().to(device)
            
            adj_syn_eval[adj_syn_eval < float(args.threshold)] = 0
            edge_index_syn_e = torch.nonzero(adj_syn_eval).T
            edge_weight_syn_e = adj_syn_eval[edge_index_syn_e[0], edge_index_syn_e[1]]
            edge_index_syn_e, edge_weight_syn_e = gcn_norm(edge_index_syn_e, edge_weight_syn_e, n_syn)

            teacher_output_syn = teacher_model.predict(feat_syn, edge_index_syn_e, edge_weight=edge_weight_syn_e)
            acc_syn = dr_utils.accuracy(teacher_output_syn, labels_syn).item()
            print(f"[Condense] Step {i} | Teacher@Syn {acc_syn:.4f}")

            validation_model.initialize()
            for j in range(int(args.student_model_loop)):
                validation_model.train()
                opt_val.zero_grad()
                out_syn = validation_model.forward(feat_syn, edge_index_syn_e, edge_weight=edge_weight_syn_e)
                l = F.nll_loss(out_syn, labels_syn)
                l.backward()
                opt_val.step()

                if j % int(args.student_val_stage) == 0:
                    validation_model.eval()
                    with torch.no_grad():
                        full_pred = validation_model.predict(feat.to(device), adj.to(device))
                    acc_val = dr_utils.accuracy(full_pred[idx_val], labels[idx_val]).item()
                    acc_test = dr_utils.accuracy(full_pred[idx_test], labels[idx_test]).item()
                    if acc_val > best_val:
                        best_val = acc_val
                        best_test = acc_test
                        if int(args.save) == 1:
                            # Save condense artifacts
                            torch.save(feat_syn, os.path.join(sp_condense, f"feat_{args.dataset}_{args.teacher_model}_{args.validation_model}_{args.reduction_rate}_{args.seed}.pt"))
                            torch.save(pge.state_dict(), os.path.join(sp_condense, f"pge_{args.dataset}_{args.teacher_model}_{args.validation_model}_{args.reduction_rate}_{args.seed}.pt"))
                            torch.save(validation_model.state_dict(), os.path.join(sp_condense, f"student_val_{args.dataset}_{args.teacher_model}_{args.validation_model}_{args.reduction_rate}_{args.seed}.pt"))
            print(f"[Condense] Step {i} | Best Test so far: {best_test:.4f}")

    end = time.perf_counter()
    print(f"[Condense] Duration seconds: {round(end - start)}")

    # Final student training (stage 3)
    # Load artifacts (if saved), else use current feat_syn/pge
    feat_path = os.path.join(sp_condense, f"feat_{args.dataset}_{args.teacher_model}_{args.validation_model}_{args.reduction_rate}_{args.seed}.pt")
    pge_path = os.path.join(sp_condense, f"pge_{args.dataset}_{args.teacher_model}_{args.validation_model}_{args.reduction_rate}_{args.seed}.pt")
    if os.path.exists(feat_path):
        feat_syn = torch.load(feat_path).to(device)
    if os.path.exists(pge_path):
        pge.load_state_dict(torch.load(pge_path, map_location='cpu'))

    # Build student
    if args.model == 'GCN':
        if args.dataset in ["cora", "citeseer"]:
            model = GCN_PYG(nfeat=d, nhid=1024, nclass=nclass, dropout=0.0, nlayers=int(args.nlayers), norm=None, act=None).to(device)
        else:
            model = GCN_PYG(nfeat=d, nhid=int(args.hidden), nclass=nclass, dropout=float(args.dropout), nlayers=int(args.nlayers), norm='BatchNorm', act=str(args.activation)).to(device)
    elif args.model == 'SGC':
        model = SGC_PYG(nfeat=d, nhid=int(args.hidden), nclass=nclass, dropout=0.0, nlayers=int(args.nlayers), sgc=True).to(device)
    elif args.model == 'SAGE':
        model = SAGE_PYG(nfeat=d, nhid=int(args.hidden), nclass=nclass, dropout=float(args.dropout), nlayers=int(args.nlayers), norm='BatchNorm', act=str(args.activation)).to(device)
    elif args.model == 'GIN':
        model = GIN_PYG(nfeat=d, nhid=int(args.hidden), nclass=nclass, dropout=float(args.dropout), nlayers=int(args.nlayers), norm='BatchNorm', act=str(args.activation)).to(device)
    elif args.model == 'JKNet':
        model = JKNet_PYG(nfeat=d, nhid=int(args.hidden), nclass=nclass, dropout=float(args.dropout), nlayers=int(args.nlayers) + 1, norm='BatchNorm', jk='cat', act=str(args.activation)).to(device)
    elif args.model == 'SGC_Multi':
        # SGC-style K-hop 선전파 + MLP 분류기. 여기서 nlayers는 MLP 깊이로 사용
        model = SGC_Multi_PYG(nfeat=d, nhid=int(args.hidden), nclass=nclass, dropout=float(args.dropout), K=int(args.nlayers), nlayers=int(args.nlayers), norm='BatchNorm').to(device)
    else:
        model = MLP_PYG(
            in_channels=d,
            hidden_channels=int(args.hidden),
            out_channels=nclass,
            num_layers=int(args.nlayers),
            dropout=float(args.dropout),
            norm='BatchNorm',
            act=str(args.activation),
        ).to(device)
    if hasattr(model, 'initialize'):
        model.initialize()
    elif hasattr(model, 'reset_parameters'):
        model.reset_parameters()

    # Optional warm-start: if validation_model arch == final model arch, load saved student_val weights
    val_path = os.path.join(sp_condense, f"student_val_{args.dataset}_{args.teacher_model}_{args.validation_model}_{args.reduction_rate}_{args.seed}.pt")
    if os.path.exists(val_path) and str(args.validation_model).lower() == str(args.model).lower():
        try:
            model.load_state_dict(torch.load(val_path, map_location='cpu'), strict=False)
            print(f"[Student] Warm-start from validation weights: {os.path.basename(val_path)}")
        except Exception as _:
            pass
    opt = optim.Adam(model.parameters(), lr=float(args.lr_model))

    # === Final inference: Sparse vs Dense 분기 ===
    if is_hetero_mode and (int(args.use_sparse_pge) == 1 or int(args.use_heterophilic_pge) == 1):
        if int(args.use_heterophilic_pge) == 1:
            adj_syn_final = pge.inference(feat_syn, labels_syn).detach().to(device)
        else:
            adj_syn_final = pge.inference(feat_syn).detach().to(device)
    else:
        adj_syn_final = pge.inference(feat_syn).detach().to(device)
    
    adj_syn_final[adj_syn_final < float(args.threshold)] = 0
    edge_index_syn = torch.nonzero(adj_syn_final).T
    edge_weight_syn = adj_syn_final[edge_index_syn[0], edge_index_syn[1]]
    edge_index_syn, edge_weight_syn = gcn_norm(edge_index_syn, edge_weight_syn, n_syn)

    t_pred_syn = teacher_model.predict(feat_syn, edge_index_syn, edge_weight=edge_weight_syn)
    acc_teacher_syn = dr_utils.accuracy(t_pred_syn, labels_syn).item()
    print(f"[Student] Teacher@Syn = {acc_teacher_syn:.4f}")

    best_val = 0.0
    best_test = 0.0
    start = time.perf_counter()
    for j in range(int(args.student_model_loop) + 1):
        model.train()
        opt.zero_grad()
        out_syn = model.forward(feat_syn, edge_index_syn, edge_weight=edge_weight_syn) if args.model != 'MLP' else model.forward(feat_syn)
        l = F.nll_loss(out_syn, labels_syn)
        l.backward()
        opt.step()

        if j % int(args.student_val_stage) == 0:
            model.eval()
            with torch.no_grad():
                full_out = model.predict(feat.to(device), adj.to(device)) if args.model != 'MLP' else model.predict(feat.to(device))
            acc_train = dr_utils.accuracy(full_out[idx_train], labels[idx_train]).item()
            acc_val = dr_utils.accuracy(full_out[idx_val], labels[idx_val]).item()
            acc_test = dr_utils.accuracy(full_out[idx_test], labels[idx_test]).item()
            print(f"[Student] {j:04d} | Train {acc_train:.4f} | Val {acc_val:.4f} | Test {acc_test:.4f}")
            if acc_val > best_val:
                best_val = acc_val
                best_test = acc_test
                if int(args.save) == 1:
                    torch.save(model.state_dict(), os.path.join(sp_condense, f"student_{args.dataset}_{args.teacher_model}_{args.model}_{args.reduction_rate}_{args.nlayers}_{args.hidden}_{args.dropout}_{args.activation}_{args.seed}.pt"))

    end = time.perf_counter()
    print(f"[Student] Duration seconds: {round(end - start)} | Best Test = {best_test:.4f}")


# def get_parser(): DELETE
#     # main()함수에서 사용한 --lr_model을 다른 python file에서 재사용
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--lr_model', type=float, default=0.01,
#                         help='Learning rate for student model training')
#     return parser


if __name__ == '__main__':
    main()
    #parser = get_parser() DELETE
    #args = parser.parse_args() DELETE



