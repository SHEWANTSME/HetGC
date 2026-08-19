#!/bin/bash
################################################################################
# compare_advanced_strategies20.sh — Strong heterophily deep-dive
#
# Goal: 강한 heterophily dataset에서 L_spec/L_het의 실질 기여를 재검증
#   → 19번에서 actor만 dm_only 대비 큰 gap(+11.79pp)을 보였기에,
#     actor-like dataset (roman-empire, amazon-ratings)에서 재현되는지 확인
#
# Grid: 3 datasets × 8 loss combos × 4 node methods × 5 seeds = 480 실험
#   - Datasets: actor, roman-empire, amazon-ratings
#   - Loss combos: dm_only, spec_only, het_only, kd_only,
#                  spec_het, spec_kd, het_kd, all_three
#   - Node methods: random, degree, spectral_importance, spectral_hetero
#   - Comp level: 0.01 (fixed)
#   - Seeds: 42, 100, 200, 300, 400
#
# Note: spectral_hetero on roman-empire (n=22k) / amazon-ratings (n=24k)는
#       O(n²) label_diff로 OOM 가능성 있음. Option B: 일단 시도, 실패 시
#       FAILED로 기록.
#
# Teacher: GPRGNN_original (shared_v2 cache 재사용, 없으면 auto pretrain)
# Sparse: 1
#
# 실행: bash scripts/compare_advanced_strategies20.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

ALL_DATASETS=("actor" "roman-empire" "amazon-ratings")
SEEDS=(42 100 200 300 400)
GPU_ID=1

COND_EPOCHS=1000
COND_LR=0.01
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
USE_SPARSE=1

GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"
mkdir -p "${GPRGNN_CACHE}"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/ablation20_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,loss_combo,lambda_spec,lambda_het,lambda_kd,"\
"dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Dataset Config ========================

get_dataset_config() {
    # type,default_node_method,student_lr,student_wd,n_nodes,n_classes
    case "$1" in
        actor)          echo "hetero,spectral_importance,0.05,0.005,7600,5";;
        roman-empire)   echo "hetero,spectral_importance,0.01,0.0005,22662,18";;
        amazon-ratings) echo "hetero,spectral_importance,0.01,0.0005,24492,5";;
    esac
}

get_n_selected() {
    local N_ORIG=$1 LEVEL=$2 N_CLS=$3
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Teacher Pretraining ========================

pretrain_gprgnn_orig() {
    local DS=$1 SEED=$2
    local CKPT_FILE="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"

    if [ -f "${CKPT_FILE}" ]; then
        echo -e "${GREEN}[Pretrain] Cached: ${DS} seed=${SEED}${NC}"
        return 0
    fi

    echo -e "${CYAN}[Pretrain] Training GPRorig ${DS} seed=${SEED} ...${NC}"
    local TLOG="${RESULTS_DIR}/pretrain_${DS}_s${SEED}.log"

    local ST
    python "${BASE_DIR}/SimGC_new.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --teacher_model GPRGNN \
        --gpr_variant original \
        --gpr_alpha 0.1 --gpr_init PPR --gpr_dprate 0.0 \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --teacher_model_loop 3000 \
        --lr_teacher_model 0.01 \
        --teacher_weight_decay 0.0005 \
        --gpu_id ${GPU_ID} \
        --force_retrain_teacher 0 \
        --save 1 --save_tag "sv2gpr" \
        --teacher_early_stop 1 --teacher_patience 100 --teacher_scheduler 1 \
        --override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0 --split_seed 42 \
        > "${TLOG}" 2>&1 && ST=0 || ST=$?

    if [ ${ST} -ne 0 ]; then
        echo -e "${RED}[Pretrain] FAILED: ${DS} seed=${SEED}. Log: ${TLOG}${NC}"
        return 1
    fi

    local TACC; TACC=$(grep -oP "Test@Best-Val = \K[0-9.]+" "${TLOG}" | tail -1)
    local CKPT_FROM_LOG; CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TLOG}" | tail -1)

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*${DS}*GPRGNN*sv2gpr*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi
    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*${DS}*GPRGNN*original*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}[Pretrain] Ckpt not found: ${DS} seed=${SEED}${NC}"
        return 1
    fi

    cp "${CKPT_FROM_LOG}" "${CKPT_FILE}"
    echo -e "${GREEN}[Pretrain] ${DS} seed=${SEED}: acc=${TACC}% → saved${NC}"
    return 0
}

# ======================== Run Function ========================

run_one() {
    local PHASE=$1 DS=$2 SEED=$3 COMP_LEVEL=$4 LSPEC=$5 LHET=$6 LKD=$7 LLABEL=$8 NM=$9

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE _DEFAULT_NM SLR SWD N_ORIG N_CLS <<< "${DS_CFG}"

    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${COMP_LEVEL}" "${N_CLS}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local LOG="${RESULTS_DIR}/${PHASE}_${DS}_s${SEED}_${LLABEL}_${NM}_c${COMP_LEVEL}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --spectral_use_sparse_adj "${USE_SPARSE}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model GPRGNN \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop 3000 \
        --student_lr ${SLR} --student_wd ${SWD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LKD} \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1 && ST=0 || ST=$?

    local SA; SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+"          "${LOG}")
    local TA; TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+"       "${LOG}")
    local GAP; GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
    local CR;  CR=$(safe_grep  "Compression Ratio:\s*\K[0-9.]+"          "${LOG}")
    local NO;  NO=$(safe_grep  "N_nodes_orig:\s*\K[0-9]+"                "${LOG}")
    local NC2; NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+"           "${LOG}")

    for V in SA TA; do
        eval "_V=\${$V}"
        if [ -n "${_V}" ] && [ "${_V}" != "N/A" ] && \
           (( $(awk "BEGIN {print (${_V}+0 < 1.0)}") )); then
            eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
        fi
    done

    local STATUS_STR="SUCCESS"
    if [ ${ST} -ne 0 ]; then
        STATUS_STR="FAILED"
        # OOM detection
        if grep -qE "CUDA out of memory|OutOfMemoryError" "${LOG}" 2>/dev/null; then
            STATUS_STR="FAILED_OOM"
        fi
    fi
    echo "    → T=${TA}% S=${SA}% gap=${GAP}pp [${STATUS_STR}]"
    echo "${PHASE},${DS},${SEED},${COMP_LEVEL},${LLABEL},${LSPEC},${LHET},${LKD},"\
"${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${USE_SPARSE},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

write_skip_row() {
    local PHASE=$1 DS=$2 SEED=$3 CL=$4 LLABEL=$5 LSPEC=$6 LHET=$7 LKD=$8 NM=$9
    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE _NM SLR SWD N_ORIG N_CLS <<< "${DS_CFG}"
    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${CL}" "${N_CLS}")
    echo "${PHASE},${DS},${SEED},${CL},${LLABEL},${LSPEC},${LHET},${LKD},"\
"${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${USE_SPARSE},N/A,N/A,N/A,N/A,N/A,N/A,SKIP_NO_CKPT" >> "${SUMMARY_FILE}"
}

# ======================== Header ========================

LOSS_CONFIGS=(
    "0.0 0.0 0.0 dm_only"
    "1.0 0.0 0.0 spec_only"
    "0.0 1.0 0.0 het_only"
    "0.0 0.0 1.0 kd_only"
    "1.0 1.0 0.0 spec_het"
    "1.0 0.0 1.0 spec_kd"
    "0.0 1.0 1.0 het_kd"
    "1.0 1.0 1.0 all_three"
)
NODE_METHODS=("random" "degree" "spectral_importance" "spectral_hetero")
COMP_LEVEL="0.01"

TOTAL=$(( ${#ALL_DATASETS[@]} * ${#LOSS_CONFIGS[@]} * ${#NODE_METHODS[@]} * ${#SEEDS[@]} ))

echo ""
echo "============================================================"
echo " Strategy 20: Strong Heterophily Deep-Dive"
echo "============================================================"
echo "Datasets:    ${ALL_DATASETS[@]} (3개)"
echo "Loss combos: 8 (dm_only~all_three)"
echo "Node methods: ${NODE_METHODS[@]} (4개)"
echo "Comp level:  ${COMP_LEVEL} (fixed)"
echo "Seeds:       ${SEEDS[@]} (5개)"
echo "Sparse:      ${USE_SPARSE}"
echo "Teacher:     GPRGNN_original (shared_v2 cache)"
echo ""
echo "Total:       ${TOTAL} 실험"
echo "Results:     ${RESULTS_DIR}/"
echo "============================================================"
echo ""

# ======================== Step 0: Pretrain ========================

echo "=========================================="
echo " [Step 0] Teacher Pretraining (missing only)"
echo "=========================================="

PRETRAIN_FAIL=0
for DS in "${ALL_DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        pretrain_gprgnn_orig "${DS}" "${SEED}" || PRETRAIN_FAIL=$((PRETRAIN_FAIL+1))
    done
done

if [ "${PRETRAIN_FAIL}" -gt 0 ]; then
    echo -e "${YELLOW}[WARNING] ${PRETRAIN_FAIL} pretrain FAILED — 해당 실험은 SKIP 처리됩니다.${NC}"
fi

# Verify
CKPT_OK=0; CKPT_MISS=0
for DS in "${ALL_DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        if [ -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
            CKPT_OK=$((CKPT_OK+1))
        else
            echo -e "${RED}[Missing] ${DS} seed=${SEED}${NC}"
            CKPT_MISS=$((CKPT_MISS+1))
        fi
    done
done
echo -e "${GREEN}Checkpoints: ${CKPT_OK} OK, ${CKPT_MISS} missing${NC}"
echo ""

# ======================== Main Grid ========================

echo "=========================================="
echo " [Main] Loss × Node Method Grid (${TOTAL} 실험)"
echo "=========================================="

CURRENT=0
for DS in "${ALL_DATASETS[@]}"; do
    for LC in "${LOSS_CONFIGS[@]}"; do
        read -r LSPEC LHET LKD LLABEL <<< "${LC}"
        for NM in "${NODE_METHODS[@]}"; do
            for SEED in "${SEEDS[@]}"; do
                CURRENT=$((CURRENT+1))
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} loss=${LLABEL} method=${NM}${NC}"
                if [ ! -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
                    echo "    → [SKIP] checkpoint missing"
                    write_skip_row "M" "${DS}" "${SEED}" "${COMP_LEVEL}" "${LLABEL}" "${LSPEC}" "${LHET}" "${LKD}" "${NM}"
                    continue
                fi
                run_one "M" "${DS}" "${SEED}" "${COMP_LEVEL}" "${LSPEC}" "${LHET}" "${LKD}" "${LLABEL}" "${NM}"
            done
        done
    done
done

# ======================== Final Summary ========================

SUCCESS_CNT=$(grep -c "SUCCESS" "${SUMMARY_FILE}" || echo 0)
FAILED_CNT=$(grep -cE "FAILED(,|_OOM)" "${SUMMARY_FILE}" || echo 0)
OOM_CNT=$(grep -c "FAILED_OOM" "${SUMMARY_FILE}" || echo 0)
SKIP_CNT=$(grep -c "SKIP" "${SUMMARY_FILE}" || echo 0)

echo ""
echo "============================================================"
echo " 20 Complete — Strong Heterophily Deep-Dive"
echo "============================================================"
echo "Results CSV: ${SUMMARY_FILE}"
echo ""
echo "  SUCCESS:    ${SUCCESS_CNT}"
echo "  FAILED:     ${FAILED_CNT} (OOM: ${OOM_CNT})"
echo "  SKIP:       ${SKIP_CNT}"
echo ""
echo "분석 포인트:"
echo "  1. actor의 spec/het gain(+11.79pp)이 roman-empire/amazon-ratings에서도 재현?"
echo "  2. dataset별 best loss combo는 어느 것?"
echo "  3. spectral_hetero가 22-24k에서 OOM 없이 동작하는가?"
echo ""
echo "분석 예시:"
echo "  df = pd.read_csv('${SUMMARY_FILE}')"
echo "  df = df[df['status']=='SUCCESS']"
echo "  g = df.groupby(['dataset','loss_combo','node_method'])['student_acc'].agg(['mean','std']).round(2)"
echo "  # dm_only 대비 gap"
echo "  dm = df[df['loss_combo']=='dm_only'].groupby(['dataset','node_method'])['student_acc'].mean()"
echo "  all_three = df[df['loss_combo']=='all_three'].groupby(['dataset','node_method'])['student_acc'].mean()"
echo "  gap = (all_three - dm).round(2)"
echo ""
