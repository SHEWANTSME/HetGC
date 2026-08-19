#!/bin/bash
################################################################################
# pretrain_teachers_shared_large.sh
#
# pubmed, flickr Teacher 사전 학습
# 16b / 16c 스크립트가 이 checkpoint를 재사용한다.
#
# 캐시: logs/teacher_checkpoints/shared_v1_large_teacher_ckpt/
#
# 사용법:
#   bash scripts/pretrain_teachers_shared_large.sh
#   FORCE_RETRAIN=1 bash scripts/pretrain_teachers_shared_large.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

DATASETS=("pubmed" "flickr")
SEEDS=(42 100 200)
GPU_ID=0

TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_LOOP=3000
TEACHER_LR=0.01
TEACHER_WD=0.0005

TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v1_large_teacher_ckpt"
TIMESTAMP=$(date +%m%d_%H%M)
TEACHER_LOG_DIR="logs/teacher_pretrain_logs/shared_v1_large_${TIMESTAMP}"
mkdir -p "${TEACHER_CACHE_DIR}" "${TEACHER_LOG_DIR}"

FORCE_RETRAIN=${FORCE_RETRAIN:-0}

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

train_teacher_once() {
    local DS=$1 SEED=$2
    local CKPT_FILE="${TEACHER_CACHE_DIR}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt"
    local TLOG="${TEACHER_LOG_DIR}/${DS}_s${SEED}_teacher.log"

    if [ -f "${CKPT_FILE}" ] && [ "${FORCE_RETRAIN}" -eq 0 ]; then
        echo -e "${GREEN}[Teacher] Cached: ${CKPT_FILE}${NC}"
        return 0
    fi
    [ "${FORCE_RETRAIN}" -eq 1 ] && rm -f "${CKPT_FILE}"

    echo -e "${CYAN}[Teacher] Training ${DS} seed=${SEED} ...${NC}"

    python "${BASE_DIR}/SimGC_new.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --teacher_model "${TEACHER_MODEL}" \
        --gpr_variant "original" \
        --nlayers "${TEACHER_NLAYERS}" --dropout "${TEACHER_DROPOUT}" \
        --teacher_hidden "${TEACHER_HIDDEN}" \
        --teacher_model_loop "${TEACHER_LOOP}" \
        --lr_teacher_model "${TEACHER_LR}" \
        --teacher_weight_decay "${TEACHER_WD}" \
        --gpu_id "${GPU_ID}" \
        --force_retrain_teacher 0 \
        --save 1 --save_tag "sv1large" \
        --gpr_alpha 0.1 --gpr_init PPR --gpr_dprate 0.0 \
        --hybrid_init_gpr_from_ckpt 1 \
        --hybrid_freeze_gpr_epochs 3000 \
        --hybrid_lr_gpr 0.0005 --hybrid_lr_asgc 0.003 \
        --hybrid_lr_mix 0.0005 --hybrid_w_scheduler adaptive \
        --use_class_weight 1 \
        --teacher_use_raw_adj 0 \
        --teacher_early_stop 1 --teacher_patience 100 --teacher_scheduler 1 \
        --override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0 --split_seed 42 \
        > "${TLOG}" 2>&1

    local STATUS=$?
    if [ ${STATUS} -ne 0 ]; then
        echo -e "${RED}[Teacher] FAILED: ${DS} seed=${SEED}${NC}"
        tail -5 "${TLOG}" 2>/dev/null || true
        return 1
    fi

    local CKPT_FROM_LOG
    CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TLOG}" 2>/dev/null | tail -1)

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "${DS}_Hybrid_original_n${TEACHER_NLAYERS}*${SEED}.pt" \
            2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}[Teacher] Ckpt not found: ${DS} seed=${SEED}${NC}"
        return 1
    fi

    cp "${CKPT_FROM_LOG}" "${CKPT_FILE}"
    local TACC; TACC=$(grep -oP "Test@Best-Val = \K[0-9.]+" "${TLOG}" | tail -1)
    echo -e "${GREEN}[Teacher] ${DS} seed=${SEED}: acc=${TACC}% → saved${NC}"
    return 0
}

TOTAL=$(( ${#DATASETS[@]} * ${#SEEDS[@]} ))
echo ""
echo "=========================================="
echo " Large Dataset Teacher Pretraining"
echo "=========================================="
echo "Datasets: ${DATASETS[@]}"
echo "Seeds:    ${SEEDS[@]}"
echo "Total:    ${TOTAL} teachers"
echo "Cache:    ${TEACHER_CACHE_DIR}"
echo ""

FAIL=0; CURRENT=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        CURRENT=$((CURRENT+1))
        echo -e "${YELLOW}[${CURRENT}/${TOTAL}] ${DS} seed=${SEED}${NC}"
        train_teacher_once "${DS}" "${SEED}" || FAIL=$((FAIL+1))
    done
done

echo ""
echo "=========================================="
echo " Complete (failures: ${FAIL}/${TOTAL})"
echo "=========================================="
echo "Cache: ${TEACHER_CACHE_DIR}"
echo ""
echo "다음 단계:"
echo "  bash scripts/compare_advanced_strategies16b.sh"
echo "  bash scripts/compare_advanced_strategies16c.sh"
echo ""
