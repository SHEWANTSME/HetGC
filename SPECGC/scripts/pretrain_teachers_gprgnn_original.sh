#!/bin/bash
################################################################################
# pretrain_teachers_gprgnn_original.sh
#
# GPRGNN_original teacher 사전 학습 (17a / 17b 공유 캐시)
#
# 16a에서 GPRGNN_original(teacher_acc≈20%)이 student_acc 전 dataset 1위를
# 차지한 현상을 검증하기 위해 별도 shared_v2 캐시를 생성한다.
#
# 캐시: logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt/
# 사용법:
#   bash scripts/pretrain_teachers_gprgnn_original.sh
#   FORCE_RETRAIN=1 bash scripts/pretrain_teachers_gprgnn_original.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer" "pubmed")
SEEDS=(42 100 200)
GPU_ID=0

TEACHER_MODEL="GPRGNN"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_LOOP=3000
TEACHER_LR=0.01
TEACHER_WD=0.0005

CV_KFOLD=10
CV_FOLD_INDEX=0
SPLIT_SEED=42

TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"
TIMESTAMP=$(date +%m%d_%H%M)
TEACHER_LOG_DIR="logs/teacher_pretrain_logs/shared_v2_gprgnn_orig_${TIMESTAMP}"
mkdir -p "${TEACHER_CACHE_DIR}" "${TEACHER_LOG_DIR}"

FORCE_RETRAIN=${FORCE_RETRAIN:-0}

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

train_teacher_once() {
    local DS=$1 SEED=$2
    local CKPT_FILE="${TEACHER_CACHE_DIR}/${DS}_${TEACHER_MODEL}_original_seed${SEED}.pt"
    local TLOG="${TEACHER_LOG_DIR}/${DS}_s${SEED}_teacher.log"

    if [ -f "${CKPT_FILE}" ] && [ "${FORCE_RETRAIN}" -eq 0 ]; then
        echo -e "${GREEN}[Teacher] Cached: ${CKPT_FILE}${NC}"
        return 0
    fi
    [ "${FORCE_RETRAIN}" -eq 1 ] && rm -f "${CKPT_FILE}"

    echo -e "${CYAN}[Teacher] Training ${DS} seed=${SEED} (GPRGNN_original) ...${NC}"

    python "${BASE_DIR}/SimGC_new.py" \
        --dataset "${DS}" \
        --seed "${SEED}" \
        --teacher_model "${TEACHER_MODEL}" \
        --gpr_variant "original" \
        --gpr_alpha 0.1 \
        --gpr_init "PPR" \
        --gpr_dprate 0.0 \
        --nlayers "${TEACHER_NLAYERS}" \
        --dropout "${TEACHER_DROPOUT}" \
        --teacher_hidden "${TEACHER_HIDDEN}" \
        --teacher_model_loop "${TEACHER_LOOP}" \
        --lr_teacher_model "${TEACHER_LR}" \
        --teacher_weight_decay "${TEACHER_WD}" \
        --gpu_id "${GPU_ID}" \
        --force_retrain_teacher 0 \
        --save 1 \
        --save_tag "sv2gpr" \
        --teacher_early_stop 1 \
        --teacher_patience 100 \
        --teacher_scheduler 1 \
        --override_fixed_split 1 \
        --cv_kfold "${CV_KFOLD}" \
        --cv_fold_index "${CV_FOLD_INDEX}" \
        --split_seed "${SPLIT_SEED}" \
        > "${TLOG}" 2>&1

    local STATUS=$?
    if [ ${STATUS} -ne 0 ]; then
        echo -e "${RED}[Teacher] FAILED for ${DS} seed=${SEED}${NC}"
        tail -5 "${TLOG}" 2>/dev/null || true
        return 1
    fi

    local TEACHER_ACC
    TEACHER_ACC=$(grep -oP "Test@Best-Val = \K[0-9.]+" "${TLOG}" | tail -1)

    # 1차: log에서 ckpt 경로 파싱
    local CKPT_FROM_LOG
    CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TLOG}" | tail -1)

    # 2차: fallback — teacher_checkpoints 아래에서 탐색
    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*${DS}*GPRGNN*sv2gpr*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi
    # 3차: 더 넓은 wildcard
    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*${DS}*GPRGNN*original*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}[Teacher] Ckpt not found for ${DS} seed=${SEED}. Log:${NC}"
        tail -3 "${TLOG}" 2>/dev/null || true
        return 1
    fi

    cp "${CKPT_FROM_LOG}" "${CKPT_FILE}"
    echo -e "${GREEN}[Teacher] ${DS} seed=${SEED}: acc=${TEACHER_ACC}% → saved${NC}"
    return 0
}

# ======================== 메인 ========================

TOTAL=$((${#DATASETS[@]} * ${#SEEDS[@]}))

echo ""
echo "=========================================="
echo " Teacher Pretraining: GPRGNN_original (shared_v2)"
echo "=========================================="
echo "Datasets:      ${DATASETS[@]}"
echo "Seeds:         ${SEEDS[@]}"
echo "Total:         ${TOTAL} teachers"
echo "Cache dir:     ${TEACHER_CACHE_DIR}"
echo "Force retrain: ${FORCE_RETRAIN}"
echo ""
echo "  ※ 16a 발견: GPRGNN_original(teacher≈random)이 student_acc 전 dataset 1위"
echo "     이 캐시를 17a/17b에서 재사용하여 검증한다."
echo ""

FAIL=0
CURRENT=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        CURRENT=$((CURRENT+1))
        echo -e "${YELLOW}[${CURRENT}/${TOTAL}] ${DS} seed=${SEED}${NC}"
        train_teacher_once "${DS}" "${SEED}" || {
            echo -e "${RED}[SKIP] Failed: ${DS} seed=${SEED}${NC}"
            FAIL=$((FAIL+1))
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
echo "다음 단계 (병렬 실행 가능):"
echo "  bash scripts/compare_advanced_strategies17a.sh  # GPU 0: 전 압축률 스위프"
echo "  bash scripts/compare_advanced_strategies17b.sh  # GPU 1: λ_kd ablation"
echo ""
