#!/bin/bash
################################################################################
# compare_advanced_strategies24_split_unified.sh
#
# Purpose: GraphSlim baseline과 동일한 geom-gcn split 0 (60/20/20)으로
#          ours 방법을 재실행하여 fair comparison 확보.
#
# 변경점 (vs 21/22번):
#   --override_fixed_split 0 --cv_kfold 0
#   → PyG 기본 fixed split (geom-gcn split 0) 사용
#
# Grid:
#   Datasets (3): squirrel, actor, chameleon
#   Loss combos (5): raw_subgraph, dm_only, het_only, spec_only, spec_het
#   Node methods (2): random, spectral_importance
#   Comp levels (3): 0.01, 0.05, 0.10  (baseline과 동일 rate)
#   Seeds (5): 42, 100, 200, 300, 400
#   λ_kd=0 고정
#
#   Total: 3 × 5 × 2 × 3 × 5 = 450 실험
#
# Student: GPRGNN (lr=0.01, wd=0.0005, hidden=256)
# Teacher: GPRGNN_original (shared_v2 cache, λ_kd=0이라 KD 미사용)
#
# 실행: bash scripts/compare_advanced_strategies24_split_unified.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== Core config ========================

ALL_DATASETS=("squirrel" "actor" "chameleon")
SEEDS=(42 100 200 300 400)
GPU_ID=1

COND_EPOCHS=1000
COND_LR=0.01
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
USE_SPARSE=1

STUDENT_LR=0.01
STUDENT_WD=0.0005

GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/ablation24_split_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,loss_combo,lambda_spec,lambda_het,lambda_kd,bypass_spectral,"\
"dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,split_type,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Dataset config ========================

get_dataset_config() {
    # type,n_nodes,n_classes
    case "$1" in
        squirrel)   echo "hetero,5201,5";;
        actor)      echo "hetero,7600,5";;
        chameleon)  echo "hetero,2277,5";;
    esac
}

COMP_LEVELS=(0.01 0.05 0.10)
NODE_METHODS=("random" "spectral_importance")

get_n_selected() {
    local N_ORIG=$1 LEVEL=$2 N_CLS=$3
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Loss configs ========================
# format: "λ_spec λ_het λ_kd bypass label"

LOSS_CONFIGS=(
    "0.0 0.0 0.0 1 raw_subgraph"
    "0.0 0.0 0.0 0 dm_only"
    "0.0 1.0 0.0 0 het_only"
    "1.0 0.0 0.0 0 spec_only"
    "1.0 1.0 0.0 0 spec_het"
)

# ======================== Run function ========================

run_one() {
    local PHASE=$1 DS=$2 SEED=$3 COMP_LEVEL=$4 LSPEC=$5 LHET=$6 LKD=$7 BYPASS=$8 LLABEL=$9 NM=${10}

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE N_ORIG N_CLS <<< "${DS_CFG}"

    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${COMP_LEVEL}" "${N_CLS}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local LOG="${RESULTS_DIR}/${PHASE}_${DS}_s${SEED}_${LLABEL}_${NM}_c${COMP_LEVEL}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --override_fixed_split 0 --cv_kfold 0 \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --spectral_use_sparse_adj "${USE_SPARSE}" \
        --bypass_spectral_reconstruction "${BYPASS}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model GPRGNN \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop 3000 \
        --student_lr ${STUDENT_LR} --student_wd ${STUDENT_WD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LKD} \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1 && ST=0 || ST=$?

    local SA; SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    local TA; TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    local GAP; GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
    local CR; CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG}")
    local NO; NO=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG}")
    local NC2; NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG}")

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
        if grep -qE "CUDA out of memory|OutOfMemoryError" "${LOG}" 2>/dev/null; then
            STATUS_STR="FAILED_OOM"
        fi
    elif [ -n "${SA}" ] && [ "${SA}" != "N/A" ] && \
         (( $(awk "BEGIN {print (${SA}+0 < 5.0)}") )); then
        STATUS_STR="FAILED_COLLAPSE"
    fi

    echo "  → T=${TA}% S=${SA}% gap=${GAP}pp [${STATUS_STR}]"
    echo "${PHASE},${DS},${SEED},${COMP_LEVEL},${LLABEL},${LSPEC},${LHET},${LKD},${BYPASS},"\
"${DSTYPE},${NM},${STUDENT_LR},${STUDENT_WD},${NSEL},"\
"${USE_SPARSE},geomgcn_split0,${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

# ======================== Header ========================

TOTAL=$(( ${#ALL_DATASETS[@]} * ${#LOSS_CONFIGS[@]} * ${#NODE_METHODS[@]} * ${#COMP_LEVELS[@]} * ${#SEEDS[@]} ))

echo ""
echo "============================================================"
echo " Strategy 24: Split-unified comparison (geom-gcn split 0)"
echo "============================================================"
echo "Datasets:    ${ALL_DATASETS[@]} (3)"
echo "Loss combos: raw_subgraph, dm_only, het_only, spec_only, spec_het"
echo "Node methods: ${NODE_METHODS[@]}"
echo "Comp levels: ${COMP_LEVELS[@]} (baseline-matching)"
echo "Seeds:       ${SEEDS[@]}"
echo "Student:     GPRGNN (lr=${STUDENT_LR}, wd=${STUDENT_WD})"
echo "Split:       geom-gcn split 0 (60/20/20) ← GraphSlim과 동일"
echo ""
echo "Total:       ${TOTAL} experiments"
echo "Results:     ${RESULTS_DIR}/"
echo "============================================================"
echo ""

# ======================== Checkpoint verification ========================

echo "=========================================="
echo " [Step 0] Teacher Checkpoint Verification"
echo "=========================================="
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

# ======================== Main grid ========================

CURRENT=0
for DS in "${ALL_DATASETS[@]}"; do
    for CL in "${COMP_LEVELS[@]}"; do
        for LC in "${LOSS_CONFIGS[@]}"; do
            read -r LSPEC LHET LKD BYPASS LLABEL <<< "${LC}"
            for NM in "${NODE_METHODS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    CURRENT=$((CURRENT+1))
                    echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} c=${CL} s=${SEED} loss=${LLABEL} method=${NM}${NC}"
                    if [ ! -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
                        echo "  → [SKIP] checkpoint missing"
                        continue
                    fi
                    run_one "M" "${DS}" "${SEED}" "${CL}" "${LSPEC}" "${LHET}" "${LKD}" "${BYPASS}" "${LLABEL}" "${NM}"
                done
            done
        done
    done
done

# ======================== Final summary ========================

SUCCESS_CNT=$(grep -c ",SUCCESS$" "${SUMMARY_FILE}" || echo 0)
FAILED_CNT=$(grep -cE ",FAILED" "${SUMMARY_FILE}" || echo 0)

echo ""
echo "============================================================"
echo " 24 Complete — Split-unified comparison"
echo "============================================================"
echo "Results CSV: ${SUMMARY_FILE}"
echo ""
echo "  SUCCESS: ${SUCCESS_CNT}"
echo "  FAILED:  ${FAILED_CNT}"
echo ""
echo "비교 방법:"
echo "  # Ours (이 실험)"
echo "  ours = pd.read_csv('${SUMMARY_FILE}')"
echo "  # Baseline (GraphSlim)"
echo "  bl = pd.read_csv('logs/student_test_log/graphslim_baseline_0415_0741/results.csv')"
echo "  # 둘 다 geom-gcn split 0 → 같은 test set에서 평가 → 직접 비교 가능"
echo ""
