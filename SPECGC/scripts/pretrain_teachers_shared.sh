#!/bin/bash
################################################################################
# pretrain_teachers_shared.sh
#
# Teacher 모델 사전 학습 전용 스크립트
# 모든 dataset × seed 조합에 대해 teacher checkpoint를 생성/캐시한다.
# 이후 compare_advanced_strategies13a/b/c.sh가 이 checkpoint를 재사용한다.
#
# 공유 캐시: logs/teacher_checkpoints/shared_v1_teacher_ckpt
#
# 사용법:
#   bash scripts/pretrain_teachers_shared.sh           # 캐시 있으면 스킵
#   FORCE_RETRAIN=1 bash scripts/pretrain_teachers_shared.sh  # 강제 재학습
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 실험 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer")
SEEDS=(42 100 200)
GPU_ID=0

# ---- Teacher (SimGC_new.py, 12번과 동일한 검증된 설정) ----
# 나중에 teacher를 걍 GPRGNN으로 바꾸던 뭐로 바꾸던 해보긴 해야할 듯?
TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_LOOP=3000
TEACHER_LR=0.01
TEACHER_WD=0.0005

# ---- Data Split ----
CV_KFOLD=10
CV_FOLD_INDEX=0
SPLIT_SEED=42

# ---- 공유 캐시 경로 (13a/b/c.sh와 동일해야 함) ----
TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v1_teacher_ckpt"
TIMESTAMP=$(date +%m%d_%H%M)
TEACHER_LOG_DIR="logs/teacher_pretrain_logs/shared_v1_${TIMESTAMP}"
mkdir -p "${TEACHER_CACHE_DIR}" "${TEACHER_LOG_DIR}"

# ---- Force retrain flag ----
FORCE_RETRAIN=${FORCE_RETRAIN:-0}

# ======================== 색상 ========================
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Teacher Training ========================

train_teacher_once() {
    local DATASET=$1
    local SEED=$2

    local CKPT_FILE="${TEACHER_CACHE_DIR}/${DATASET}_${TEACHER_MODEL}_seed${SEED}.pt"
    local TEACHER_LOG="${TEACHER_LOG_DIR}/${DATASET}_s${SEED}_teacher.log"

    if [ -f "${CKPT_FILE}" ] && [ "${FORCE_RETRAIN}" -eq 0 ]; then
        echo -e "${GREEN}[Teacher] Already cached: ${CKPT_FILE}${NC}"
        return 0
    fi

    [ "${FORCE_RETRAIN}" -eq 1 ] && rm -f "${CKPT_FILE}"

    echo -e "${CYAN}[Teacher] Training ${DATASET} seed=${SEED} via SimGC_new.py ...${NC}"

    python "${BASE_DIR}/SimGC_new.py" \
        --dataset "${DATASET}" \
        --seed "${SEED}" \
        --teacher_model "${TEACHER_MODEL}" \
        --nlayers "${TEACHER_NLAYERS}" \
        --dropout "${TEACHER_DROPOUT}" \
        --teacher_hidden "${TEACHER_HIDDEN}" \
        --teacher_model_loop "${TEACHER_LOOP}" \
        --lr_teacher_model "${TEACHER_LR}" \
        --teacher_weight_decay "${TEACHER_WD}" \
        --gpu_id "${GPU_ID}" \
        --force_retrain_teacher 0 \
        --save 1 \
        --save_tag "sv1" \
        --gpr_variant "original" \
        --gpr_alpha 0.1 \
        --gpr_init "PPR" \
        --gpr_dprate 0.0 \
        --hybrid_init_gpr_from_ckpt 1 \
        --hybrid_freeze_gpr_epochs 3000 \
        --hybrid_lr_gpr 0.0005 \
        --hybrid_lr_asgc 0.003 \
        --hybrid_lr_mix 0.0005 \
        --hybrid_w_scheduler "adaptive" \
        --use_class_weight 1 \
        --teacher_use_raw_adj 0 \
        --teacher_early_stop 1 \
        --teacher_patience 100 \
        --teacher_scheduler 1 \
        --override_fixed_split 1 \
        --cv_kfold "${CV_KFOLD}" \
        --cv_fold_index "${CV_FOLD_INDEX}" \
        --split_seed "${SPLIT_SEED}" \
        > "${TEACHER_LOG}" 2>&1

    local STATUS=$?
    if [ ${STATUS} -ne 0 ]; then
        echo -e "${RED}[Teacher] FAILED for ${DATASET} seed=${SEED}${NC}"
        tail -5 "${TEACHER_LOG}" 2>/dev/null || true
        return 1
    fi

    local TEACHER_ACC
    TEACHER_ACC=$(grep -oP "Test@Best-Val = \K[0-9.]+" "${TEACHER_LOG}" | tail -1)

    local CKPT_FROM_LOG
    CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TEACHER_LOG}" | tail -1)

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "${DATASET}_Hybrid_original_n${TEACHER_NLAYERS}_k${CV_KFOLD}f${CV_FOLD_INDEX}_${SEED}.pt" \
            2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}[Teacher] Ckpt not found for ${DATASET} seed=${SEED}${NC}"
        return 1
    fi

    cp "${CKPT_FROM_LOG}" "${CKPT_FILE}"
    echo -e "${GREEN}[Teacher] ${DATASET} seed=${SEED}: acc=${TEACHER_ACC}% → saved${NC}"
    return 0
}

# ======================== 메인 ========================

TOTAL=$((${#DATASETS[@]} * ${#SEEDS[@]}))

echo ""
echo "=========================================="
echo " Teacher Pretraining (shared_v1)"
echo "=========================================="
echo "Datasets:     ${DATASETS[@]}"
echo "Seeds:        ${SEEDS[@]}"
echo "Total:        ${TOTAL} teachers"
echo "Cache dir:    ${TEACHER_CACHE_DIR}"
echo "Force retrain: ${FORCE_RETRAIN}"
echo ""

FAIL=0
CURRENT=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        CURRENT=$((CURRENT+1))
        echo -e "${YELLOW}[${CURRENT}/${TOTAL}] ${DS} seed=${SEED}${NC}"
        train_teacher_once "${DS}" "${SEED}" || {
            echo -e "${RED}[SKIP] Failed: ${DS} seed=${SEED}${NC}"
            FAIL=$((FAIL + 1))
        }
    done
done

echo ""
echo "=========================================="
echo " Pretraining Complete (failures: ${FAIL}/${TOTAL})"
echo "=========================================="
echo "Cache: ${TEACHER_CACHE_DIR}"
echo "Logs:  ${TEACHER_LOG_DIR}"
echo ""
# echo "다음 단계 (순서 무관, 병렬 실행 가능):"
# echo "  bash scripts/compare_advanced_strategies13a.sh  # lambda ablation"
# echo "  bash scripts/compare_advanced_strategies13b.sh  # cond_epochs x cond_lr"
# echo "  bash scripts/compare_advanced_strategies13c.sh  # node method + degree"
# echo ""
