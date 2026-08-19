#!/bin/bash
################################################################################
# compare_advanced_strategies23.sh — P5 Fix: spectral_coeffs 초기값 실험
#
# 22번 핵심 발견:
#   - squirrel에서 raw_subgraph >> dm_only (-5.34pp) → σ(1)=0.731 attenuation이 손상
#   - spec_het ≈ raw_subgraph → L_spec/L_het는 손상 복구일 뿐
#
# 23번 가설:
#   "spectral_coeffs 초기값을 σ(init)≈1에 가깝게 하면, dm_only ≈ raw_subgraph가 되고,
#    spec_het > raw_subgraph (진짜 구조 학습)가 드러날 것이다"
#
# 설계:
#   - Init values: 1.0 (현재), 5.0 (σ≈0.993), 10.0 (σ≈0.99995)
#   - Datasets: squirrel, actor (22번 신호 dataset)
#   - Loss: raw_subgraph(기준), dm_only, spec_het
#   - Comp: 0.01, 0.03, 0.05, 0.10 (22번에서 패턴 확인된 4점)
#   - Node methods: random, spectral_importance
#   - Seeds: 42, 100, 200, 300, 400
#
# raw_subgraph는 init-independent → init=1.0에서만 1회 실행
# dm_only + spec_het는 init 3종 각각
#
# Total:
#   raw_subgraph: 2 ds × 4 comp × 1 loss × 2 nm × 5 seed = 80
#   dm_only+spec_het: 2 ds × 4 comp × 2 loss × 2 nm × 5 seed × 3 init = 480
#   Grand total = 560
#
# 실행: bash scripts/compare_advanced_strategies23.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

ALL_DATASETS=("squirrel" "actor")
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
RESULTS_DIR="logs/student_test_log/ablation23_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,loss_combo,lambda_spec,lambda_het,lambda_kd,bypass_spectral,"\
"spectral_coeffs_init,dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

get_dataset_config() {
    case "$1" in
        actor)    echo "hetero,spectral_importance,7600,5";;
        squirrel) echo "hetero,spectral_importance,5201,5";;
    esac
}

COMP_LEVELS=(0.01 0.03 0.05 0.10)
NODE_METHODS=("random" "spectral_importance")
INIT_VALUES=(1.0 5.0 10.0)

get_n_selected() {
    local N_ORIG=$1 LEVEL=$2 N_CLS=$3
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# Loss configs: "λ_spec λ_het λ_kd bypass label"
LOSS_RAW="0.0 0.0 0.0 1 raw_subgraph"
LOSS_DM="0.0 0.0 0.0 0 dm_only"
LOSS_SH="1.0 1.0 0.0 0 spec_het"

run_one() {
    local PHASE=$1 DS=$2 SEED=$3 COMP_LEVEL=$4 LSPEC=$5 LHET=$6 LKD=$7 BYPASS=$8 LLABEL=$9
    local NM=${10} INIT_VAL=${11}

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE _DEFAULT_NM N_ORIG N_CLS <<< "${DS_CFG}"

    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${COMP_LEVEL}" "${N_CLS}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local LOG="${RESULTS_DIR}/${PHASE}_${DS}_s${SEED}_${LLABEL}_${NM}_c${COMP_LEVEL}_init${INIT_VAL}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --spectral_use_sparse_adj "${USE_SPARSE}" \
        --bypass_spectral_reconstruction "${BYPASS}" \
        --spectral_coeffs_init "${INIT_VAL}" \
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

    echo "  → S=${SA}% init=${INIT_VAL} [${STATUS_STR}]"
    echo "${PHASE},${DS},${SEED},${COMP_LEVEL},${LLABEL},${LSPEC},${LHET},${LKD},${BYPASS},"\
"${INIT_VAL},${DSTYPE},${NM},${STUDENT_LR},${STUDENT_WD},${NSEL},"\
"${USE_SPARSE},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

# Count total
TOTAL=$(( 2 * 4 * 2 * 5 * 1 + 2 * 4 * 2 * 2 * 5 * 3 ))  # 80 + 480 = 560

echo ""
echo "============================================================"
echo " Strategy 23: P5 Fix — spectral_coeffs init ablation"
echo "============================================================"
echo "Datasets: ${ALL_DATASETS[@]}"
echo "Init values: ${INIT_VALUES[@]} (σ: 0.731, 0.993, 1.000)"
echo "Comp levels: ${COMP_LEVELS[@]}"
echo "Loss: raw_subgraph (init-indep), dm_only, spec_het"
echo "Node methods: ${NODE_METHODS[@]}"
echo "Seeds: ${SEEDS[@]}"
echo ""
echo "Total: ${TOTAL} experiments"
echo "Results: ${RESULTS_DIR}/"
echo "============================================================"
echo ""

CURRENT=0

# ======================== Phase 1: raw_subgraph (init-independent) ========================
echo -e "${YELLOW}=== Phase 1: raw_subgraph baseline (80 experiments) ===${NC}"

for DS in "${ALL_DATASETS[@]}"; do
    for CL in "${COMP_LEVELS[@]}"; do
        for NM in "${NODE_METHODS[@]}"; do
            for SEED in "${SEEDS[@]}"; do
                CURRENT=$((CURRENT+1))
                read -r LSPEC LHET LKD BYPASS LLABEL <<< "${LOSS_RAW}"
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} c=${CL} s=${SEED} raw_subgraph ${NM}${NC}"
                run_one "R" "${DS}" "${SEED}" "${CL}" "${LSPEC}" "${LHET}" "${LKD}" "${BYPASS}" "${LLABEL}" "${NM}" "1.0"
            done
        done
    done
done

# ======================== Phase 2: dm_only + spec_het × 3 inits ========================
echo -e "${YELLOW}=== Phase 2: dm_only + spec_het × init sweep (480 experiments) ===${NC}"

for DS in "${ALL_DATASETS[@]}"; do
    for CL in "${COMP_LEVELS[@]}"; do
        for INIT_VAL in "${INIT_VALUES[@]}"; do
            for LC in "${LOSS_DM}" "${LOSS_SH}"; do
                read -r LSPEC LHET LKD BYPASS LLABEL <<< "${LC}"
                for NM in "${NODE_METHODS[@]}"; do
                    for SEED in "${SEEDS[@]}"; do
                        CURRENT=$((CURRENT+1))
                        echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} c=${CL} s=${SEED} ${LLABEL} ${NM} init=${INIT_VAL}${NC}"
                        run_one "I" "${DS}" "${SEED}" "${CL}" "${LSPEC}" "${LHET}" "${LKD}" "${BYPASS}" "${LLABEL}" "${NM}" "${INIT_VAL}"
                    done
                done
            done
        done
    done
done

# ======================== Summary ========================
SUCCESS_CNT=$(grep -c ",SUCCESS$" "${SUMMARY_FILE}" || echo 0)
FAILED_CNT=$(grep -cE ",FAILED(_OOM)?$" "${SUMMARY_FILE}" || echo 0)
COLLAPSE_CNT=$(grep -c ",FAILED_COLLAPSE$" "${SUMMARY_FILE}" || echo 0)

echo ""
echo "============================================================"
echo " 23 Complete — P5 Fix: spectral_coeffs init ablation"
echo "============================================================"
echo "Results CSV: ${SUMMARY_FILE}"
echo ""
echo "  SUCCESS:         ${SUCCESS_CNT}"
echo "  FAILED:          ${FAILED_CNT}"
echo "  FAILED_COLLAPSE: ${COLLAPSE_CNT}"
echo ""
echo "핵심 분석:"
echo "  1. dm_only(init=5/10) ≈ raw_subgraph 인가?"
echo "     → YES면 σ(1) attenuation이 문제였음 확인"
echo "  2. spec_het(init=5/10) > raw_subgraph 인가?"
echo "     → YES면 L_spec/L_het의 진짜 구조 학습 기여 입증"
echo "  3. spec_het(init=5/10) > spec_het(init=1) 인가?"
echo "     → YES면 init 개선이 전체 성능도 올림"
echo ""
echo "분석:"
echo "  df = pd.read_csv('${SUMMARY_FILE}')"
echo "  df = df[df['status']=='SUCCESS']"
echo "  piv = df.groupby(['dataset','compression_level','node_method','loss_combo','spectral_coeffs_init'])['student_acc'].mean()"
echo ""
