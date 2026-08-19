#!/bin/bash
################################################################################
# compare_advanced_strategies21.sh — Heterophily × Compression Sweep (λ_kd=0)
#
# 가설: 압축률이 커질수록(노드 수가 적어질수록) L_dm만으로는 정보 보존이 부족해지고,
#       L_spec / L_het가 유의미한 이득을 줄 수 있다.
#
# Grid: 8 hetero datasets × 4 loss combos × 4 node methods × 5 comp × 5 seeds
#   - Datasets (7): actor, chameleon, squirrel, roman-empire, amazon-ratings,
#                   wisconsin, cornell  → 4 node methods × 5 comp
#   - Datasets (1): flickr (n=89k)     → 3 node methods × 5 comp
#                   (spectral_hetero 제외: O(n²) 메모리 폭발)
#   - Loss combos (4): dm_only, het_only, spec_only, spec_het (λ_kd=0 고정)
#   - Node methods (4): random, degree, spectral_importance, spectral_hetero
#   - Seeds: 42, 100, 200, 300, 400
#
# Comp levels:
#   - 대부분: 0.001, 0.005, 0.01, 0.03, 0.05 (극단 압축 쪽 조밀하게)
#   - wisconsin/cornell: 0.05, 0.1, 0.2, 0.3, 0.5 (n<260, 극단 불가)
#
# Student_lr / wd: 전 dataset 0.01 / 0.0005 통일 (cross-dataset confound 제거)
#
# Total: 7 × 4 × 4 × 5 × 5 + 1 × 4 × 3 × 5 × 5 = 2800 + 300 = 3100 실험
#
# Teacher: GPRGNN_original (shared_v2 cache, 전 dataset 이미 있음)
#   → λ_kd=0이라 KD 미사용이지만, code에서 teacher_acc logging 위해 로드
# Sparse: 1
#
# 실행: bash scripts/compare_advanced_strategies21.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

ALL_DATASETS=("actor" "chameleon" "squirrel" "roman-empire" "amazon-ratings" "wisconsin" "cornell" "flickr")
SEEDS=(42 100 200 300 400)
GPU_ID=1

COND_EPOCHS=1000
COND_LR=0.01
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
USE_SPARSE=1

# Student LR/WD 통일 (cross-dataset confound 제거)
STUDENT_LR=0.01
STUDENT_WD=0.0005

GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/ablation21_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,loss_combo,lambda_spec,lambda_het,lambda_kd,"\
"dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Dataset Config ========================

get_dataset_config() {
    # type,default_node_method,n_nodes,n_classes
    case "$1" in
        actor)          echo "hetero,spectral_importance,7600,5";;
        chameleon)      echo "hetero,spectral_hetero,2277,5";;
        squirrel)       echo "hetero,spectral_hetero,5201,5";;
        roman-empire)   echo "hetero,spectral_importance,22662,18";;
        amazon-ratings) echo "hetero,spectral_importance,24492,5";;
        wisconsin)      echo "hetero,spectral_hetero,251,5";;
        cornell)        echo "hetero,spectral_hetero,183,5";;
        flickr)         echo "hetero_large,spectral_importance,89250,7";;
    esac
}

get_comp_levels() {
    case "$1" in
        wisconsin|cornell) echo "0.05 0.1 0.2 0.3 0.5";;
        *)                 echo "0.001 0.005 0.01 0.03 0.05";;
    esac
}

# flickr은 spectral_hetero 제외 (O(n²) 메모리 폭발)
get_node_methods() {
    case "$1" in
        flickr) echo "random degree spectral_importance";;
        *)      echo "random degree spectral_importance spectral_hetero";;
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

# ======================== Run Function ========================

run_one() {
    local PHASE=$1 DS=$2 SEED=$3 COMP_LEVEL=$4 LSPEC=$5 LHET=$6 LKD=$7 LLABEL=$8 NM=$9

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE _DEFAULT_NM N_ORIG N_CLS <<< "${DS_CFG}"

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
        --student_lr ${STUDENT_LR} --student_wd ${STUDENT_WD} \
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
        if grep -qE "CUDA out of memory|OutOfMemoryError" "${LOG}" 2>/dev/null; then
            STATUS_STR="FAILED_OOM"
        fi
    fi
    echo "    → T=${TA}% S=${SA}% gap=${GAP}pp [${STATUS_STR}]"
    echo "${PHASE},${DS},${SEED},${COMP_LEVEL},${LLABEL},${LSPEC},${LHET},${LKD},"\
"${DSTYPE},${NM},${STUDENT_LR},${STUDENT_WD},${NSEL},"\
"${USE_SPARSE},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

write_skip_row() {
    local PHASE=$1 DS=$2 SEED=$3 CL=$4 LLABEL=$5 LSPEC=$6 LHET=$7 LKD=$8 NM=$9
    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE _NM N_ORIG N_CLS <<< "${DS_CFG}"
    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${CL}" "${N_CLS}")
    echo "${PHASE},${DS},${SEED},${CL},${LLABEL},${LSPEC},${LHET},${LKD},"\
"${DSTYPE},${NM},${STUDENT_LR},${STUDENT_WD},${NSEL},"\
"${USE_SPARSE},N/A,N/A,N/A,N/A,N/A,N/A,SKIP_NO_CKPT" >> "${SUMMARY_FILE}"
}

# ======================== Header ========================

# Loss combos: λ_kd=0 고정, (λ_spec, λ_het) ∈ {00, 01, 10, 11}
LOSS_CONFIGS=(
    "0.0 0.0 0.0 dm_only"
    "0.0 1.0 0.0 het_only"
    "1.0 0.0 0.0 spec_only"
    "1.0 1.0 0.0 spec_het"
)

# Count total experiments
TOTAL=0
for DS in "${ALL_DATASETS[@]}"; do
    NMS=($(get_node_methods "${DS}"))
    CLS=($(get_comp_levels "${DS}"))
    TOTAL=$(( TOTAL + ${#LOSS_CONFIGS[@]} * ${#NMS[@]} * ${#CLS[@]} * ${#SEEDS[@]} ))
done

echo ""
echo "============================================================"
echo " Strategy 21: Heterophily × Compression Sweep (λ_kd=0)"
echo "============================================================"
echo "Datasets:      ${ALL_DATASETS[@]} (8개)"
echo "Loss combos:   dm_only, het_only, spec_only, spec_het (λ_kd=0)"
echo "Node methods:  random, degree, spectral_importance, spectral_hetero"
echo "  (flickr는 spectral_hetero 제외 → 3 methods)"
echo "Comp levels:   5점 × 2종 (극단 0.001~0.05 / 소형 0.05~0.5)"
echo "Seeds:         ${SEEDS[@]} (5개)"
echo "Student:       lr=${STUDENT_LR}, wd=${STUDENT_WD} (전 dataset 통일)"
echo "Sparse:        ${USE_SPARSE}"
echo "Teacher:       GPRGNN_original (shared_v2 cache, pretrain 생략)"
echo ""
echo "Total:         ${TOTAL} 실험"
echo "Results:       ${RESULTS_DIR}/"
echo "============================================================"
echo ""

# ======================== Teacher Checkpoint Verification ========================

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

if [ "${CKPT_MISS}" -gt 0 ]; then
    echo -e "${YELLOW}[WARNING] ${CKPT_MISS} ckpt missing — 해당 실험은 SKIP_NO_CKPT 처리됩니다.${NC}"
fi
echo ""

# ======================== Main Grid ========================

echo "=========================================="
echo " [Main] Compression × Loss × Node Grid"
echo "=========================================="

CURRENT=0
for DS in "${ALL_DATASETS[@]}"; do
    NMS=($(get_node_methods "${DS}"))
    CLS=($(get_comp_levels "${DS}"))

    for CL in "${CLS[@]}"; do
        for LC in "${LOSS_CONFIGS[@]}"; do
            read -r LSPEC LHET LKD LLABEL <<< "${LC}"
            for NM in "${NMS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    CURRENT=$((CURRENT+1))
                    echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} c=${CL} s=${SEED} loss=${LLABEL} method=${NM}${NC}"
                    if [ ! -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
                        echo "    → [SKIP] checkpoint missing"
                        write_skip_row "M" "${DS}" "${SEED}" "${CL}" "${LLABEL}" "${LSPEC}" "${LHET}" "${LKD}" "${NM}"
                        continue
                    fi
                    run_one "M" "${DS}" "${SEED}" "${CL}" "${LSPEC}" "${LHET}" "${LKD}" "${LLABEL}" "${NM}"
                done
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
echo " 21 Complete — Heterophily × Compression Sweep"
echo "============================================================"
echo "Results CSV: ${SUMMARY_FILE}"
echo ""
echo "  SUCCESS:    ${SUCCESS_CNT}"
echo "  FAILED:     ${FAILED_CNT} (OOM: ${OOM_CNT})"
echo "  SKIP:       ${SKIP_CNT}"
echo ""
echo "분석 포인트:"
echo "  1. comp_level별로 dm_only vs spec_het gap이 변하는가?"
echo "     → 극단 압축(0.001)에서 L_spec/L_het가 L_dm을 돕는 증거?"
echo "  2. node_method에 따라 위 패턴이 달라지는가?"
echo "     → spectral_importance + L_spec이 random보다 극단압축에 강한가?"
echo "  3. 어느 dataset에서 가설이 성립하는가?"
echo ""
echo "분석 예시:"
echo "  df = pd.read_csv('${SUMMARY_FILE}')"
echo "  df = df[df['status']=='SUCCESS']"
echo "  # (dataset, comp) × loss_combo pivot"
echo "  piv = df.groupby(['dataset','compression_level','loss_combo'])['student_acc'].mean().unstack().round(2)"
echo "  # gap vs dm_only"
echo "  gap = (piv['spec_het'] - piv['dm_only']).unstack('compression_level')"
echo ""
