"""
경량 Teacher 전용 파이프라인 (SimGC_new.py)

목표
- 기존 SimGC_transductive.py 중 Teacher 학습 관련 로직만 추려 간결화
- 데이터셋/모델별로 적합한 학습 함수 선택 (단순/End-to-End/ASGC_LSTSQ)
- Hybrid의 GPR 분기 워밍스타트(ckpt 폴백 탐색) 지원

호환 데이터셋
- homophily: cora, citeseer, pubmed, ogbn-arxiv
- heterophily: chameleon, squirrel, Cornell, Texas, Wisconsin
"""

import os
import time
import math
import gc
import random
import argparse
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import deeprobust.graph.utils as dr_utils
from torch_sparse import SparseTensor, matmul
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from heterophily_teachers import build_teacher


HETERO_DATASETS = {"chameleon", "squirrel", "Cornell", "Texas", "Wisconsin", "actor"}
HOMO_DATASETS = {"cora", "citeseer", "pubmed", "ogbn-arxiv"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def make_dirs(*dirs: List[str]) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def build_default_paths(root: str, save_root: str, tag: str, args=None):
    # New organized structure: logs/teacher_checkpoints/
    base_dir = os.path.join(root, "logs", "teacher_checkpoints")
    
    # hetero/homo 구분
    dataset_type = "hetero" if (args and args.dataset in HETERO_DATASETS) else "homo"
    type_dir = os.path.join(base_dir, f"savepoint_{tag}", dataset_type)
    
    # 상세 설정 경로 생성 (args가 있는 경우)
    if args:
        variant_str = f"{args.gpr_variant}" if hasattr(args, 'gpr_variant') and args.teacher_model in ['GPRGNN', 'Hybrid'] else ""
        detail_str = f"savepoint_{tag}_{dataset_type}_{args.dataset}_{args.teacher_model}"
        if variant_str:
            detail_str += f"_{variant_str}"
        detail_str += f"_n{args.nlayers}_wd{args.teacher_weight_decay}_do{args.dropout}_raw{args.teacher_use_raw_adj}_gprd{args.gpr_dprate}"
        sp_root = os.path.join(type_dir, detail_str)
    else:
        sp_root = os.path.join(type_dir, f"savepoint_{tag}")
    
    #log_dir = os.path.join(base_dir, f"log_{tag}")
    ckpt_dir = os.path.join(sp_root, "teacher")
    make_dirs(ckpt_dir)
    return ckpt_dir
    #make_dirs(log_dir, ckpt_dir)
    #return log_dir, ckpt_dir


def build_teacher_ckpt_path(ckpt_dir: str, args) -> str:
    split_tag = f"k{int(args.cv_kfold)}f{int(args.cv_fold_index)}" if int(args.cv_kfold) > 1 else ("rand" if bool(args.override_fixed_split) else "fixed")
    if args.teacher_model == 'GPRGNN':
        return os.path.join(ckpt_dir, f"{args.dataset}_GPRGNN_{args.gpr_variant}_n{args.nlayers}_{split_tag}_{args.seed}.pt")
    if args.teacher_model == 'Hybrid':
        return os.path.join(ckpt_dir, f"{args.dataset}_Hybrid_{args.gpr_variant}_n{args.nlayers}_{split_tag}_{args.seed}.pt")
    if args.teacher_model == 'ASGC_LSTSQ':
        return os.path.join(ckpt_dir, f"{args.dataset}_ASGC_LSTSQ_n{args.nlayers}_{split_tag}_{args.seed}.pt")
    return os.path.join(ckpt_dir, f"{args.dataset}_{args.teacher_model}_{split_tag}_{args.seed}.pt")


@torch.no_grad()
def _to_sparse_t(adj) -> SparseTensor:
    return SparseTensor(row=adj._indices()[0], col=adj._indices()[1], value=adj._values(), sparse_sizes=adj.size()).t()


def asgc_feat_filter(features: torch.Tensor, adj, K: int, reg_zero: float) -> torch.Tensor:
    """ASGC 논문 기반 특징 필터링 (최소제곱, self-loop 제거)"""
    print(f"[ASGC-Filter] K={K}, reg_zero={reg_zero}, no self-loops")
    n, f = features.shape
    device = features.device

    with torch.no_grad():
        if isinstance(adj, SparseTensor):
            row, col, val = adj.coo()
            edge_index_coo = torch.stack([row, col], dim=0)
            edge_weight = val
        else:
            edge_index_coo = adj.indices()
            edge_weight = adj.values()
        norm_edge_index, norm_weight = gcn_norm(edge_index_coo, edge_weight=edge_weight, num_nodes=n, add_self_loops=False, dtype=features.dtype)
        adj_norm_t = SparseTensor(row=norm_edge_index[0], col=norm_edge_index[1], value=norm_weight, sparse_sizes=(n, n)).t()

        propagated_feats_stack = torch.zeros(K + 1, n, f, device=device)
        propagated_feats_stack[0] = features
        for k in range(1, K + 1):
            propagated_feats_stack[k] = matmul(adj_norm_t, propagated_feats_stack[k - 1])

    filtered_features = torch.zeros_like(features)
    for i in range(f):
        A = propagated_feats_stack[:, :, i].T
        b = features[:, i]
        reg_term = torch.zeros(K + 1, K + 1, device=device)
        reg_term[0, 0] = n * reg_zero
        AtA = A.T @ A + reg_term
        Atb = A.T @ b
        try:
            identity = torch.eye(AtA.shape[0], device=device) * 1e-6
            coeffs = torch.linalg.solve(AtA + identity, Atb)
            filtered_features[:, i] = A @ coeffs
        except torch.linalg.LinAlgError:
            filtered_features[:, i] = b

    if torch.isnan(filtered_features).any():
        print("[ASGC-Filter] NaN detected, fallback to original features")
        return features
    return filtered_features.detach()


def maybe_init_hybrid_gpr_from_ckpt(args, teacher_model, root: str, ckpt_dir: str) -> None:
    if not (args.teacher_model == 'Hybrid' and args.gpr_variant == 'original' and int(args.hybrid_init_gpr_from_ckpt) == 1):
        return
    try:
        split_tag = f"k{int(args.cv_kfold)}f{int(args.cv_fold_index)}" if int(args.cv_kfold) > 1 else ("rand" if bool(args.override_fixed_split) else "fixed")
        default_in_new = os.path.join(ckpt_dir, f"{args.dataset}_GPRGNN_{args.gpr_variant}_n{args.nlayers}_{split_tag}_{args.seed}.pt")

        candidates = []
        user_path = str(args.hybrid_gpr_ckpt_path).strip()
        if user_path:
            candidates.append(user_path)
        candidates.append(default_in_new)

        # 과거 네이밍/디렉토리 호환 탐색
        legacy_roots = ['saved_model_10199', 'saved_model_1019', 'saved_model_1018', 'saved_model_1015', 'saved_model']
        for r in legacy_roots:
            candidates.append(os.path.join(root, r, 'teacher', f"{args.dataset}_GPRGNN_{args.gpr_variant}_n{args.nlayers}_{split_tag}_{args.seed}.pt"))
        for r in legacy_roots:
            candidates.append(os.path.join(root, r, 'teacher', f"{args.dataset}_GPRGNN_{split_tag}_{args.seed}.pt"))

        for path in candidates:
            try:
                if os.path.exists(path):
                    state = torch.load(path, map_location='cpu')
                    missing, unexpected = teacher_model.gpr.load_state_dict(state, strict=False)
                    print(f"[Hybrid GPR init] loaded: {path}. missing={missing}, unexpected={unexpected}")
                    return
            except Exception as e_inner:
                print(f"[Hybrid GPR init] failed at {path}: {e_inner}")
        print(f"[Hybrid GPR init] no usable ckpt among {len(candidates)} candidates")
    except Exception as e:
        print(f"[Hybrid GPR init] exception: {e}")


def train_teacher_simple(args, teacher_model, feat, adj, adj_raw_t, labels, idx_train, idx_val, idx_test, ckpt_path: str):
    start = time.perf_counter()
    wd = args.teacher_weight_decay if args.teacher_weight_decay is not None else args.weight_decay
    optimizer = optim.Adam(teacher_model.parameters(), lr=args.lr_teacher_model, weight_decay=wd)
    scheduler = None
    if int(args.teacher_scheduler) == 1:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=args.teacher_scheduler_factor, patience=args.teacher_scheduler_patience, verbose=False)

    best_val = 0.0
    best_test = 0.0
    max_test = 0.0
    no_improve = 0

    for it in range(int(args.teacher_model_loop) + 1):
        teacher_model.train()
        optimizer.zero_grad()
        _adj_for_teacher = adj_raw_t if int(args.teacher_use_raw_adj) == 1 else adj
        output = teacher_model.forward(feat, _adj_for_teacher)[idx_train]

        if float(args.teacher_label_smoothing) > 0.0:
            eps = min(max(float(args.teacher_label_smoothing), 0.0), 0.999)
            num_classes = int(labels.max().item() + 1)
            with torch.no_grad():
                soft_targets = torch.full((output.size(0), num_classes), eps / num_classes, device=output.device)
                soft_targets.scatter_(1, labels[idx_train].view(-1, 1), 1.0 - eps + (eps / num_classes))
            loss = F.kl_div(output, soft_targets, reduction='batchmean')
        else:
            if int(args.use_class_weight) == 1:
                with torch.no_grad():
                    num_classes = int(labels.max().item() + 1)
                    counts = torch.bincount(labels[idx_train], minlength=num_classes).float()
                    weights = (counts.sum() / (counts + 1e-8))
                    weights = (weights / weights.mean()).to(output.device)
                loss = F.nll_loss(output, labels[idx_train], weight=weights)
            else:
                loss = F.nll_loss(output, labels[idx_train])

        loss.backward()
        if float(args.teacher_grad_clip) > 0.0:
            torch.nn.utils.clip_grad_norm_(teacher_model.parameters(), float(args.teacher_grad_clip))
        optimizer.step()

        if it % int(args.teacher_val_stage) == 0:
            teacher_model.eval()
            with torch.no_grad():
                _adj_for_teacher = adj_raw_t if int(args.teacher_use_raw_adj) == 1 else adj
                pred = teacher_model.predict(feat, _adj_for_teacher)
            acc_train = dr_utils.accuracy(pred[idx_train], labels[idx_train]).item()
            acc_val = dr_utils.accuracy(pred[idx_val], labels[idx_val]).item()
            acc_test = dr_utils.accuracy(pred[idx_test], labels[idx_test]).item()
            max_test = max(max_test, acc_test)
            print(f"[Simple] Epoch {it:04d} | Loss {loss.item():.4f} | Train {acc_train:.4f} | Val {acc_val:.4f} | Test {acc_test:.4f}")

            if scheduler is not None:
                scheduler.step(acc_val)

            if acc_val > best_val:
                best_val = acc_val
                best_test = acc_test
                no_improve = 0
                if int(args.save) == 1:
                    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                    torch.save(teacher_model.state_dict(), ckpt_path)
            else:
                no_improve += 1

            if int(args.teacher_early_stop) == 1 and no_improve >= int(args.teacher_patience):
                print(f"[Simple] EarlyStop at epoch {it}")
                break

    end = time.perf_counter()
    print(f"[Simple] Best-Val {best_val:.4f} | Test@Best-Val {best_test:.4f} | MaxTest {max_test:.4f} | seconds {round(end-start)}")


def train_teacher_end_to_end(args, teacher_model, feat, adj, adj_raw_t, labels, idx_train, idx_val, idx_test, ckpt_path: str, root: str, ckpt_dir: str):
    start = time.perf_counter()

    # 파라미터 그룹 구성 (원 논문 방식: GPR prop에는 wd=0)
    if (args.teacher_model == 'GPRGNN' and args.gpr_variant == 'original') or (args.teacher_model == 'Hybrid' and args.gpr_variant == 'original'):
        param_groups = []
        if hasattr(teacher_model, 'lin1') and hasattr(teacher_model, 'lin2') and hasattr(teacher_model, 'prop'):
            param_groups.extend([
                {'params': teacher_model.lin1.parameters(), 'weight_decay': args.teacher_weight_decay, 'lr': args.lr_teacher_model},
                {'params': teacher_model.lin2.parameters(), 'weight_decay': args.teacher_weight_decay, 'lr': args.lr_teacher_model},
                {'params': teacher_model.prop.parameters(), 'weight_decay': 0.0, 'lr': args.lr_teacher_model},
            ])
        if hasattr(teacher_model, 'gpr') and hasattr(teacher_model.gpr, 'prop'):
            lr_gpr = args.hybrid_lr_gpr if float(args.hybrid_lr_gpr) > 0 else args.lr_teacher_model
            if hasattr(teacher_model.gpr, 'lin1') and hasattr(teacher_model.gpr, 'lin2'):
                param_groups.extend([
                    {'params': teacher_model.gpr.lin1.parameters(), 'weight_decay': args.teacher_weight_decay, 'lr': lr_gpr},
                    {'params': teacher_model.gpr.lin2.parameters(), 'weight_decay': args.teacher_weight_decay, 'lr': lr_gpr},
                ])
            param_groups.append({'params': teacher_model.gpr.prop.parameters(), 'weight_decay': 0.0, 'lr': lr_gpr})
        if hasattr(teacher_model, 'asgc'):
            lr_asgc = args.hybrid_lr_asgc if float(args.hybrid_lr_asgc) > 0 else args.lr_teacher_model
            param_groups.append({'params': teacher_model.asgc.parameters(), 'weight_decay': args.teacher_weight_decay, 'lr': lr_asgc})
        if hasattr(teacher_model, 'mix_logit'):
            lr_mix = args.hybrid_lr_mix if float(args.hybrid_lr_mix) > 0 else args.lr_teacher_model
            param_groups.append({'params': [teacher_model.mix_logit], 'weight_decay': 0.0, 'lr': lr_mix})

        remaining_params = []
        for _, p in teacher_model.named_parameters():
            if p.requires_grad and all(p is not gp for g in param_groups for gp in g['params']):
                remaining_params.append(p)
        if len(remaining_params) > 0:
            param_groups.append({'params': remaining_params, 'weight_decay': args.teacher_weight_decay, 'lr': args.lr_teacher_model})
        optimizer = optim.Adam(param_groups, lr=args.lr_teacher_model)
    else:
        optimizer = optim.Adam(teacher_model.parameters(), lr=args.lr_teacher_model, weight_decay=args.teacher_weight_decay)

    best_val_loss = float('inf')
    best_test_acc = 0.0
    max_test_acc = 0.0
    val_loss_hist = []

    # Hybrid GPR 워밍: 학습 시작 시도
    maybe_init_hybrid_gpr_from_ckpt(args, teacher_model, root, ckpt_dir)

    for it in range(int(args.teacher_model_loop) + 1):
        teacher_model.train()
        optimizer.zero_grad()
        _adj_for_teacher = adj_raw_t if int(args.teacher_use_raw_adj) == 1 else adj
        if isinstance(_adj_for_teacher, SparseTensor):
            row, col, _ = _adj_for_teacher.coo()
            edge_index_for_teacher = torch.stack([col, row], dim=0)# 260326 기존엔 [row,col] 인데 왜 이걸 바꾸는데 효과가 나는진 모름 (그리고 homophily애들은 똑같던데..?)
        else:
            edge_index_for_teacher = _adj_for_teacher
        out = teacher_model.forward(feat, edge_index_for_teacher)

        # Hybrid: 초반 GPR 동결 옵션
        if (args.teacher_model == 'Hybrid' and args.gpr_variant == 'original' and int(args.hybrid_freeze_gpr_epochs) > 0 and it < int(args.hybrid_freeze_gpr_epochs)):
            if hasattr(teacher_model, 'gpr'):
                for p in teacher_model.gpr.parameters():
                    p.requires_grad = False
        else:
            if hasattr(teacher_model, 'gpr'):
                for p in teacher_model.gpr.parameters():
                    if not p.requires_grad:
                        p.requires_grad = True

        if float(args.teacher_label_smoothing) > 0.0:
            eps = min(max(float(args.teacher_label_smoothing), 0.0), 0.999)
            num_classes = int(labels.max().item() + 1)
            with torch.no_grad():
                soft_targets = torch.full((out.size(0), num_classes), eps / num_classes, device=out.device)
                soft_targets.scatter_(1, labels.view(-1, 1), 1.0 - eps + (eps / num_classes))
            loss = F.kl_div(out[idx_train], soft_targets[idx_train], reduction='batchmean')
        else:
            if int(args.use_class_weight) == 1:
                with torch.no_grad():
                    num_classes = int(labels.max().item() + 1)
                    counts = torch.bincount(labels[idx_train], minlength=num_classes).float()
                    weights = (counts.sum() / (counts + 1e-8))
                    weights = (weights / weights.mean()).to(out.device)
                loss = F.nll_loss(out[idx_train], labels[idx_train], weight=weights)
            else:
                loss = F.nll_loss(out[idx_train], labels[idx_train])

        # Hybrid 정규화 결합
        if hasattr(teacher_model, 'get_regularization_loss') and (bool(getattr(args, 'hybrid_entropy_reg', 0)) or bool(getattr(args, 'hybrid_dirichlet_reg', 0))):
            p_mix = torch.exp(out)
            loss = loss + teacher_model.get_regularization_loss(p_mix)

        loss.backward()
        optimizer.step()

        if it % int(args.teacher_val_stage) == 0:
            teacher_model.eval()
            with torch.no_grad():
                if isinstance(_adj_for_teacher, SparseTensor):
                    row, col, _ = _adj_for_teacher.coo()
                    edge_index_for_teacher = torch.stack([col, row], dim=0) # 260326 기존엔 [row,col] 인데 왜 이걸 바꾸는데 효과가 나는진 모름 (그리고 homophily애들은 똑같던데..?)
                else:
                    edge_index_for_teacher = _adj_for_teacher
                pred = teacher_model.predict(feat, edge_index_for_teacher)

                if float(args.teacher_label_smoothing) > 0.0:
                    eps = min(max(float(args.teacher_label_smoothing), 0.0), 0.999)
                    num_classes = int(labels.max().item() + 1)
                    soft_targets = torch.full((pred.size(0), num_classes), eps / num_classes, device=pred.device)
                    soft_targets.scatter_(1, labels.view(-1, 1), 1.0 - eps + (eps / num_classes))
                    val_loss = F.kl_div(pred[idx_val], soft_targets[idx_val], reduction='batchmean')
                else:
                    if int(args.use_class_weight) == 1:
                        num_classes = int(labels.max().item() + 1)
                        counts = torch.bincount(labels[idx_train], minlength=num_classes).float()
                        weights = (counts.sum() / (counts + 1e-8))
                        weights = (weights / weights.mean()).to(pred.device)
                        val_loss = F.nll_loss(pred[idx_val], labels[idx_val], weight=weights)
                    else:
                        val_loss = F.nll_loss(pred[idx_val], labels[idx_val])

            acc_train = dr_utils.accuracy(pred[idx_train], labels[idx_train]).item()
            acc_val = dr_utils.accuracy(pred[idx_val], labels[idx_val]).item()
            acc_test = dr_utils.accuracy(pred[idx_test], labels[idx_test]).item()
            max_test_acc = max(max_test_acc, acc_test)
            print(f"[E2E] Epoch {it:04d} | Loss {loss.item():.4f} | ValLoss {val_loss.item():.4f} | Train {acc_train:.4f} | Val {acc_val:.4f} | Test {acc_test:.4f}")

            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                best_test_acc = acc_test
                if int(args.save) == 1:
                    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                    torch.save(teacher_model.state_dict(), ckpt_path)

            val_loss_hist.append(val_loss.item())
            early_k = max(1, 200 // int(args.teacher_val_stage))
            if int(args.teacher_early_stop) == 1 and it > early_k * int(args.teacher_val_stage):
                if val_loss.item() > np.mean(val_loss_hist[-(early_k + 1):-1]):
                    print(f"[E2E] EarlyStop at epoch {it}")
                    break

            # 혼합 가중치 스케줄 (옵션)
            if hasattr(teacher_model, 'mix_logit') and str(args.hybrid_w_scheduler).lower() != 'none':
                sched = str(args.hybrid_w_scheduler).lower()
                w_min = float(getattr(args, 'hybrid_w_min', 0.0))
                w_max = float(getattr(args, 'hybrid_w_max', 1.0))
                T = max(int(args.teacher_model_loop), 1)
                t = max(min(it / T, 1.0), 0.0)
                if sched in ['increase', 'linear_increase']:
                    w_t = w_min + (w_max - w_min) * t
                elif sched in ['decrease', 'linear_decrease']:
                    w_t = w_min + (w_max - w_min) * (1.0 - t)
                elif sched in ['cosine', 'cos']:
                    w_t = w_min + (w_max - w_min) * 0.5 * (1.0 - math.cos(math.pi * t))
                elif sched in ['val_adaptive', 'adaptive']:
                    step = 0.05
                    with torch.no_grad():
                        # 분기별 성능 비교해 미세 조정
                        if hasattr(teacher_model, 'forward_components'):
                            comp = teacher_model.forward_components(feat, edge_index_for_teacher)
                            logp_g = comp['logp_gpr']
                            logp_a = comp['logp_asgc']
                        else:
                            logp_g = pred
                            logp_a = pred
                        val_g = F.nll_loss(logp_g[idx_val], labels[idx_val]).item()
                        val_a = F.nll_loss(logp_a[idx_val], labels[idx_val]).item()
                        dir_sign = 1.0 if val_g < val_a else -1.0
                        new_logit = teacher_model.mix_logit.data + step * dir_sign
                        new_logit.clamp_(min=-10.0, max=10.0)
                        teacher_model.mix_logit.data.copy_(new_logit)
                    w_t = None
                else:
                    w_t = None
                if w_t is not None:
                    eps = 1e-6
                    w_t = max(min(w_t, 1.0 - eps), eps)
                    logit_t = math.log(w_t / (1.0 - w_t))
                    teacher_model.mix_logit.data.fill_(logit_t)

    end = time.perf_counter()
    print(f"[E2E] Best-ValLoss {best_val_loss:.4f} | Test@Best-Val {best_test_acc:.4f} | MaxTest {max_test_acc:.4f} | seconds {round(end-start)}")


def train_teacher_asgc_lstsq(args, feat, adj, labels, idx_train, idx_val, idx_test, ckpt_path: str):
    start = time.perf_counter()
    filtered = asgc_feat_filter(feat, adj, int(args.nlayers), float(args.asgcn_reg_zero))
    classifier = nn.Linear(filtered.shape[1], int(labels.max().item() + 1)).to(filtered.device)
    optimizer = optim.Adam(classifier.parameters(), lr=args.lr_teacher_model, weight_decay=args.teacher_weight_decay)

    best_val = 0.0
    best_test = 0.0
    max_test = 0.0

    for it in range(int(args.teacher_model_loop) + 1):
        classifier.train()
        optimizer.zero_grad()
        out = classifier(filtered)
        loss = F.cross_entropy(out[idx_train], labels[idx_train])
        loss.backward()
        optimizer.step()

        if it % int(args.teacher_val_stage) == 0:
            classifier.eval()
            with torch.no_grad():
                pred = classifier(filtered)
            acc_train = dr_utils.accuracy(pred[idx_train], labels[idx_train]).item()
            acc_val = dr_utils.accuracy(pred[idx_val], labels[idx_val]).item()
            acc_test = dr_utils.accuracy(pred[idx_test], labels[idx_test]).item()
            max_test = max(max_test, acc_test)
            print(f"[ASGC-LSTSQ] Epoch {it:04d} | Loss {loss.item():.4f} | Train {acc_train:.4f} | Val {acc_val:.4f} | Test {acc_test:.4f}")
            if acc_val > best_val:
                best_val = acc_val
                best_test = acc_test
                if int(args.save) == 1:
                    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                    torch.save(classifier.state_dict(), ckpt_path)

    end = time.perf_counter()
    print(f"[ASGC-LSTSQ] Best-Val {best_val:.4f} | Test@Best-Val {best_test:.4f} | MaxTest {max_test:.4f} | seconds {round(end-start)}")


def choose_train_mode(args, dataset_name: str) -> str:
    if str(args.train_mode).lower() in ['simple', 'end2end', 'asgc_lstsq']:
        return str(args.train_mode).lower()
    # auto 모드: 모델/variant/데이터셋에 따라 분기
    if args.teacher_model == 'ASGC_LSTSQ':
        return 'asgc_lstsq'
    if args.teacher_model == 'Hybrid':
        return 'end2end'
    if args.teacher_model == 'GPRGNN':
        return 'end2end' if args.gpr_variant == 'original' else 'simple'
    if args.teacher_model == 'Adaptive_SGC':
        return 'end2end' if str(args.adaptive_version).lower() == 'new' else 'simple'
    # 기본값
    return 'simple'


def main():
    parser = argparse.ArgumentParser()
    # 기본
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--dataset', type=str, default='Cornell')
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--normalize_features', type=bool, default=True)
    # 모델/학습
    parser.add_argument('--teacher_model', type=str, default='Hybrid')
    parser.add_argument('--nlayers', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--teacher_hidden', type=int, default=64)
    parser.add_argument('--teacher_use_bn', type=int, default=0)
    parser.add_argument('--lr_teacher_model', type=float, default=0.003)
    parser.add_argument('--teacher_weight_decay', type=float, default=0.005)
    parser.add_argument('--teacher_model_loop', type=int, default=3000)
    parser.add_argument('--teacher_val_stage', type=int, default=5)
    parser.add_argument('--teacher_patience', type=int, default=60)
    parser.add_argument('--teacher_scheduler', type=int, default=1)
    parser.add_argument('--teacher_scheduler_factor', type=float, default=0.5)
    parser.add_argument('--teacher_scheduler_patience', type=int, default=5)
    parser.add_argument('--teacher_early_stop', type=int, default=1)
    parser.add_argument('--teacher_grad_clip', type=float, default=0.0)
    parser.add_argument('--teacher_label_smoothing', type=float, default=0.0)
    parser.add_argument('--use_class_weight', type=int, default=1)
    parser.add_argument('--teacher_use_raw_adj', type=int, default=0)
    parser.add_argument('--save', type=int, default=1)
    parser.add_argument('--force_retrain_teacher', type=int, default=0)
    parser.add_argument('--train_mode', type=str, default='auto')  # auto|simple|end2end|asgc_lstsq
    # GPR/ASGC/Hybrid 옵션
    parser.add_argument('--gpr_variant', type=str, default='original')  # original|mix
    parser.add_argument('--gpr_alpha', type=float, default=0.1)
    parser.add_argument('--gpr_init', type=str, default='PPR')
    parser.add_argument('--gpr_dprate', type=float, default=0.0)
    parser.add_argument('--adaptive_version', type=str, default='new')
    parser.add_argument('--asgcn_temperature', type=float, default=1.0)
    parser.add_argument('--asgcn_reg_zero', type=float, default=1e-4)
    # Hybrid 고급
    parser.add_argument('--hybrid_classwise', type=int, default=0)
    parser.add_argument('--hybrid_entropy_reg', type=int, default=0)
    parser.add_argument('--hybrid_entropy_lambda', type=float, default=0.0)
    parser.add_argument('--hybrid_dirichlet_reg', type=int, default=0)
    parser.add_argument('--hybrid_dirichlet_alpha', type=float, default=1.0)
    parser.add_argument('--hybrid_w_scheduler', type=str, default='adaptive')
    parser.add_argument('--hybrid_w_min', type=float, default=0.4)
    parser.add_argument('--hybrid_w_max', type=float, default=0.7)
    parser.add_argument('--hybrid_init_gpr_from_ckpt', type=int, default=1)
    parser.add_argument('--hybrid_gpr_ckpt_path', type=str, default='')
    parser.add_argument('--hybrid_freeze_gpr_epochs', type=int, default=3000)
    parser.add_argument('--hybrid_lr_gpr', type=float, default=0.0005)
    parser.add_argument('--hybrid_lr_asgc', type=float, default=0.003)
    parser.add_argument('--hybrid_lr_mix', type=float, default=0.0005)
    # 데이터 분할
    parser.add_argument('--override_fixed_split', type=int, default=1)
    parser.add_argument('--cv_kfold', type=int, default=10)
    parser.add_argument('--cv_fold_index', type=int, default=0)
    parser.add_argument('--split_val_size', type=float, default=0.2)
    parser.add_argument('--split_test_size', type=float, default=0.2)
    parser.add_argument('--split_seed', type=int, default=42)
    # 저장/로그 루트 (deprecated - now uses logs/teacher_checkpoints/)
    parser.add_argument('--save_root', type=str, default='logs/teacher_checkpoints')
    parser.add_argument('--save_tag', type=str, default='1201')

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.cuda.set_device(int(args.gpu_id)) if device == 'cuda' else None
    set_seed(int(args.seed))

    root = os.path.abspath(os.path.dirname(__file__))
    #log_dir, ckpt_dir = build_default_paths(root, args.save_root, args.save_tag, args)
    ckpt_dir = build_default_paths(root, args.save_root, args.save_tag, args)

    # 데이터 로드
    from utils import get_dataset  # 지역 유틸에서 데이터셋 래퍼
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
    del data
    gc.collect()

    # adj 보존/정규화 (교사 입력 용)
    adj_raw_t = _to_sparse_t(adj)
    from utils import normalize_adj_tensor  # SGC 스타일 정규화
    adj_norm = normalize_adj_tensor(adj, sparse=True)
    adj = _to_sparse_t(adj_norm)

    feat = feat.to(device)
    adj = adj.to(device)
    adj_raw_t = adj_raw_t.to(device)

    # 모델 빌드
    name_map = {'GPRGNN': 'gprgnn', 'Adaptive_SGC': 'asgc', 'Hybrid': 'hybrid'}
    if args.teacher_model in ['GPRGNN', 'Adaptive_SGC', 'Hybrid']:
        build_kwargs = dict(
            name=name_map[args.teacher_model],
            in_dim=feat.shape[1],
            out_dim=int(labels.max().item() + 1),
            num_hops=int(args.nlayers),
            dropout=float(args.dropout),
            hidden_dim=int(args.teacher_hidden),
            use_bn=bool(args.teacher_use_bn),
            variant=str(args.gpr_variant),
            alpha=float(args.gpr_alpha),
            init=str(args.gpr_init),
            dprate=float(args.gpr_dprate),
        )
        if args.teacher_model == 'Adaptive_SGC':
            build_kwargs.update({'version': str(args.adaptive_version), 'temperature': float(args.asgcn_temperature)})
        if args.teacher_model == 'Hybrid':
            build_kwargs.update({
                'classwise': bool(args.hybrid_classwise),
                'enable_entropy_reg': bool(args.hybrid_entropy_reg),
                'entropy_lambda': float(args.hybrid_entropy_lambda),
                'enable_dirichlet_reg': bool(args.hybrid_dirichlet_reg),
                'dirichlet_alpha': float(args.hybrid_dirichlet_alpha),
            })
        teacher_model = build_teacher(**build_kwargs).to(device)
    elif args.teacher_model == 'ASGC_LSTSQ':
        teacher_model = None  # 필터 후 선형 분류기 사용
    else:
        raise ValueError(f"Unsupported teacher_model for SimGC_new: {args.teacher_model}")

    ckpt_path = build_teacher_ckpt_path(ckpt_dir, args)

    mode = choose_train_mode(args, args.dataset)
    print(f"[Config] dataset={args.dataset} | model={args.teacher_model} | variant={args.gpr_variant} | mode={mode} | ckpt={ckpt_path}")

    need_train = bool(args.force_retrain_teacher) or (not os.path.exists(ckpt_path))
    if need_train:
        if mode == 'end2end':
            train_teacher_end_to_end(args, teacher_model, feat, adj, adj_raw_t, labels, idx_train, idx_val, idx_test, ckpt_path, root, ckpt_dir)
        elif mode == 'simple':
            train_teacher_simple(args, teacher_model, feat, adj, adj_raw_t, labels, idx_train, idx_val, idx_test, ckpt_path)
        elif mode == 'asgc_lstsq':
            train_teacher_asgc_lstsq(args, feat, adj, labels, idx_train, idx_val, idx_test, ckpt_path)
        else:
            raise ValueError(f"Unknown train_mode: {mode}")

    # 최종 평가 (best ckpt 기준)
    if args.teacher_model != 'ASGC_LSTSQ':
        teacher_model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
        teacher_model = teacher_model.to(device)
        _adj_for_teacher = adj_raw_t if int(args.teacher_use_raw_adj) == 1 else adj
        with torch.no_grad():
            if isinstance(_adj_for_teacher, SparseTensor):
                row, col, _ = _adj_for_teacher.coo()
                edge_index_for_teacher = torch.stack([row, col], dim=0)
            else:
                edge_index_for_teacher = _adj_for_teacher
            pred = teacher_model.predict(feat, edge_index_for_teacher)
        acc_test = dr_utils.accuracy(pred[idx_test], labels[idx_test]).item()
        print(f"[Final] Test@Best-Val = {100.0 * acc_test:.2f}%")
    else:
        print("[Final] ASGC_LSTSQ uses linear head; best metrics printed above.")


if __name__ == '__main__':
    main()


