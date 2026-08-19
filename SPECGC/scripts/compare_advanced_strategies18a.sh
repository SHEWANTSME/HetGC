#!/bin/bash
################################################################################
# compare_advanced_strategies18a.sh
#
# 18번 Series — λ_spec × λ_het 재튜닝 (kd=0 기준) + sparse_adj 검증
#
# 배경:
#   17b에서 λ_kd=0이 최적임이 확인됨.
#   16b의 lambda sweep은 Hybrid teacher + kd=1 조건이었으므로,
#   kd=0 조건에서 λ_spec/λ_het 최적값이 달라질 수 있음.
#   특히 λ_het=0(het loss 완전 제거)이 유효한지도 확인한다.
#
# 추가: sparse_adj 검증
#   기존 small dataset에서 --spectral_use_sparse_adj 0/1 결과가 동일한지 확인.
#   동일하면 flickr에서도 1로 사용 가능.
#
# 설계:
#   λ_spec ∈ {1, 5, 10, 20}
#   λ_het  ∈ {0, 1, 2, 5}
#   λ_kd   = 0 (고정)
#   Teacher: GPRGNN_original (shared_v2 캐시)
#   Datasets: squirrel(hetero), cora, citeseer, pubmed(homo)
#   compression_level = 0.01 (고정, 대표값)
#
# Total: 16 λ 조합 × 4 datasets × 3 seeds = 192 실험
#
# sparse_adj 검증 (subset, 추가):
#   λ=(10,2,0) 고정, squirrel + cora, sparse=0 vs sparse=1
#   6 × 2 datasets × 3 seeds = 12 추가 실험 (이미 sparse=0은 위 192에 포함)
#   → sparse=1만 6 실험 추가
#
# 사전 조건: shared_v2_gprgnn_orig_teacher_ckpt (이미 생성됨)
# 실행: bash scripts/compare_advanced_strategies18a.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

DATASETS=("squirrel" "cora" "citeseer" "pubmed")
SEEDS=(42 100 200)
GPU_ID=1

COMP_LEVEL="0.01"
COND_EPOCHS=1000
COND_LR=0.01
LAMBDA_KD="0.0"

TEACHER_MODEL="GPRGNN"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5

GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies18a_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,lambda_spec,lambda_het,lambda_kd,lambda_label,"\
"dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== λ 조합 ========================
# "lambda_spec lambda_het label"
LAMBDA_CONFIGS=(
    "1.0  0.0  spec1_het0"
    "1.0  1.0  spec1_het1"
    "1.0  2.0  spec1_het2"
    "1.0  5.0  spec1_het5"
    "5.0  0.0  spec5_het0"
    "5.0  1.0  spec5_het1"
    "5.0  2.0  spec5_het2"
    "5.0  5.0  spec5_het5"
    "10.0 0.0  spec10_het0"
    "10.0 1.0  spec10_het1"
    "10.0 2.0  spec10_het2"
    "10.0 5.0  spec10_het5"
    "20.0 0.0  spec20_het0"
    "20.0 1.0  spec20_het1"
    "20.0 2.0  spec20_het2"
    "20.0 5.0  spec20_het5"
)

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        squirrel) echo 5201;; cora) echo 2708;;
        citeseer) echo 3327;; pubmed) echo 19717;; *) echo 0;;
    esac
}

get_n_classes() {
    case "$1" in
        squirrel) echo 5;; cora) echo 7;; citeseer) echo 6;; pubmed) echo 3;; *) echo 2;;
    esac
}

get_n_selected() {
    local DS=$1 LEVEL=$2
    local N_ORIG; N_ORIG=$(get_n_nodes "${DS}")
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local N_CLS; N_CLS=$(get_n_classes "${DS}")
    local MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

get_dataset_config() {
    case "$1" in
        squirrel) echo "hetero,spectral_hetero,0.01,0.0005";;
        cora|citeseer|pubmed) echo "homo,spectral_importance,0.01,0.0005";;
        *) echo "unknown,spectral_importance,0.01,0.0005";;
    esac
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Cache Check ========================

echo ""
echo "=========================================="
echo " Strategy 18a: λ_spec × λ_het Sweep (kd=0) + sparse_adj 검증"
echo "=========================================="
echo "Datasets:    ${DATASETS[@]}"
echo "Seeds:       ${SEEDS[@]}"
echo "λ_kd:        ${LAMBDA_KD} (고정)"
echo "λ configs:   ${#LAMBDA_CONFIGS[@]} (spec×het 그리드)"
echo "Total main:  $(( ${#LAMBDA_CONFIGS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} )) 실험"
echo "Teacher:     GPRGNN_original (shared_v2)"
echo ""

CACHE_FAIL=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        CKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
        if [ ! -f "${CKPT}" ]; then
            echo -e "${RED}[Missing] ${CKPT}${NC}"
            CACHE_FAIL=$((CACHE_FAIL+1))
        fi
    done
done

if [ "${CACHE_FAIL}" -gt 0 ]; then
    echo -e "${RED}ERROR: ${CACHE_FAIL} teacher checkpoint(s) missing.${NC}"
    echo "  실행: bash scripts/pretrain_teachers_gprgnn_original.sh"
    exit 1
fi
echo -e "${GREEN}All teacher checkpoints found.${NC}"
echo ""

# ======================== 메인 루프 (λ sweep) ========================

run_one() {
    local DS=$1 SEED=$2 LSPEC=$3 LHET=$4 LLABEL=$5 USE_SPARSE=$6
    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE NM SLR SWD <<< "${DS_CFG}"
    local NSEL; NSEL=$(get_n_selected "${DS}" "${COMP_LEVEL}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local LOG="${RESULTS_DIR}/${DS}_s${SEED}_${LLABEL}_sp${USE_SPARSE}.log"

    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --spectral_use_sparse_adj "${USE_SPARSE}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model "${TEACHER_MODEL}" \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop 3000 \
        --student_lr ${SLR} --student_wd ${SWD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LAMBDA_KD} \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1
    local ST=$?

    local SA; SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+"          "${LOG}")
    local TA; TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+"       "${LOG}")
    local GAP; GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
    local CR; CR=$(safe_grep  "Compression Ratio:\s*\K[0-9.]+"           "${LOG}")
    local NO; NO=$(safe_grep  "N_nodes_orig:\s*\K[0-9]+"                 "${LOG}")
    local NC2; NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+"           "${LOG}")

    for V in SA TA; do
        eval "_V=\${$V}"
        if [ -n "${_V}" ] && [ "${_V}" != "N/A" ] && \
           (( $(awk "BEGIN {print (${_V}+0 < 1.0)}") )); then
            eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
        fi
    done

    local STATUS_STR="SUCCESS"; [ ${ST} -ne 0 ] && STATUS_STR="FAILED"
    echo "${DS},${SEED},${COMP_LEVEL},${LSPEC},${LHET},${LAMBDA_KD},${LLABEL},"\
"${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${USE_SPARSE},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
    echo "${STATUS_STR}: T=${TA}% S=${SA}% gap=${GAP}pp"
}

CURRENT=0
TOTAL=$(( ${#LAMBDA_CONFIGS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} ))

for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
        for LC in "${LAMBDA_CONFIGS[@]}"; do
            read -r LSPEC LHET LLABEL <<< "${LC}"
            CURRENT=$((CURRENT+1))
            echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} λ=(${LSPEC},${LHET},${LAMBDA_KD}) [${LLABEL}]${NC}"
            run_one "${DS}" "${SEED}" "${LSPEC}" "${LHET}" "${LLABEL}" 0
        done
    done
done

# ======================== Sparse 검증 (squirrel, cora × λ=(10,2,0) × seeds) ========================

echo ""
echo "=========================================="
echo " Sparse adj 검증: sparse=1 vs sparse=0"
echo " (squirrel, cora × λ=(10.0,2.0,0.0) × 3 seeds)"
echo "=========================================="

SPARSE_DATASETS=("squirrel" "cora")
SPARSE_TOTAL=$(( ${#SPARSE_DATASETS[@]} * ${#SEEDS[@]} ))
SC=0

for DS in "${SPARSE_DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        SC=$((SC+1))
        echo -e "${CYAN}[sparse ${SC}/${SPARSE_TOTAL}] ${DS} s=${SEED} sparse=1${NC}"
        run_one "${DS}" "${SEED}" "10.0" "2.0" "spec10_het2_sparse" 1
    done
done

echo ""
echo "=========================================="
echo " 18a Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. λ_het=0 (het loss 완전 제거)이 het>0보다 나쁜가? → het loss 기여도 확인"
echo "  2. kd=0 조건에서 optimal λ_spec은? (16b의 kd=1 결과와 비교)"
echo "  3. sparse=0 vs sparse=1: 같은 λ=(10,2,0)에서 동일한 결과인가?"
echo "     → 동일하면 flickr에서 --spectral_use_sparse_adj 1 사용 가능"
echo ""
