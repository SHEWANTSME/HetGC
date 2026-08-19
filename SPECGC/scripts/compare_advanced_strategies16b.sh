#!/bin/bash
################################################################################
# compare_advanced_strategies16b.sh
#
# Phase 2: Lambda ablation sweep (전 dataset)
#
# λ_spec / λ_het / λ_kd 조합 7가지를 비교한다:
#   (1,1,1)   baseline
#   (5,2,1)   현재 hetero best
#   (10,2,1)  spec 강화
#   (5,5,1)   het 강화
#   (5,2,5)   kd 강화
#   (1,5,1)   het only
#   (1,1,5)   kd only
#
# ▸ teacher: shared_v1 캐시 재사용 (5개 소규모 데이터셋)
#            pubmed/flickr는 shared_v1_large 캐시 사용
#            (없으면 먼저 16c_pretrain을 실행)
# ▸ node_method: dataset-type별 고정 (15a best)
# ▸ 압축률: 0.01 단일 (대표값)
#
# Total: 7 λ × 7 datasets × 3 seeds = 147 experiments
#
# 사전 조건:
#   bash scripts/pretrain_teachers_shared.sh          (squirrel~citeseer)
#   bash scripts/pretrain_teachers_shared_large.sh    (pubmed, flickr)
# 실행: bash scripts/compare_advanced_strategies16b.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer" "pubmed" "flickr")
SEEDS=(42 100 200)
GPU_ID=1

COMP_LEVEL="0.01"
COND_EPOCHS=1000
COND_LR=0.01

TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5

# teacher checkpoint 캐시
SMALL_CACHE="logs/teacher_checkpoints/shared_v1_teacher_ckpt"
LARGE_CACHE="logs/teacher_checkpoints/shared_v1_large_teacher_ckpt"

# Lambda 조합 (spec,het,kd)
LAMBDA_CONFIGS=(
    "1.0,1.0,1.0"
    "5.0,2.0,1.0"
    "10.0,2.0,1.0"
    "5.0,5.0,1.0"
    "5.0,2.0,5.0"
    "1.0,5.0,1.0"
    "1.0,1.0,5.0"
)
LAMBDA_LABELS=(
    "1_1_1"
    "5_2_1"
    "10_2_1"
    "5_5_1"
    "5_2_5"
    "1_5_1"
    "1_1_5"
)

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies16b_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,lambda_label,lambda_spec,lambda_het,lambda_kd,"\
"dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        squirrel) echo 5201;; chameleon) echo 2277;; actor) echo 7600;;
        cora) echo 2708;; citeseer) echo 3327;;
        pubmed) echo 19717;; flickr) echo 89250;; *) echo 0;;
    esac
}

get_n_classes() {
    case "$1" in
        squirrel|chameleon|actor) echo 5;; cora) echo 7;; citeseer) echo 6;;
        pubmed) echo 3;; flickr) echo 7;; *) echo 2;;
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

# node_method + student_lr/wd: dataset-type별 고정 (lambda만 sweep)
# pubmed: homo / flickr: hetero_large → spectral_importance
get_dataset_config() {
    case "$1" in
        squirrel|chameleon) echo "hetero,spectral_hetero,0.01,0.0005";;
        actor)              echo "hetero,spectral_importance,0.05,0.005";;
        cora|citeseer|pubmed) echo "homo,spectral_importance,0.01,0.0005";;
        flickr)             echo "hetero_large,spectral_importance,0.01,0.0005";;
        *)                  echo "unknown,spectral_importance,0.01,0.0005";;
    esac
}

get_teacher_ckpt() {
    local DS=$1 SEED=$2
    case "${DS}" in
        pubmed|flickr)
            echo "${LARGE_CACHE}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt";;
        *)
            echo "${SMALL_CACHE}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt";;
    esac
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Cache Check ========================

echo ""
echo "=========================================="
echo " Strategy 16b: Lambda Sweep"
echo "=========================================="
echo "Datasets:  ${DATASETS[@]}"
echo "Seeds:     ${SEEDS[@]}"
echo "Comp:      ${COMP_LEVEL} (fixed)"
echo "Lambdas:   ${#LAMBDA_CONFIGS[@]} configs"
echo "Total:     $((${#LAMBDA_CONFIGS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]})) experiments"
echo ""

# Teacher cache check
CACHE_FAIL=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        CKPT=$(get_teacher_ckpt "${DS}" "${SEED}")
        if [ ! -f "${CKPT}" ]; then
            echo -e "${RED}[Missing] ${CKPT}${NC}"
            CACHE_FAIL=$((CACHE_FAIL+1))
        fi
    done
done

if [ "${CACHE_FAIL}" -gt 0 ]; then
    echo ""
    echo -e "${RED}ERROR: ${CACHE_FAIL} teacher checkpoint(s) missing.${NC}"
    echo "  소규모(squirrel~citeseer): bash scripts/pretrain_teachers_shared.sh"
    echo "  대규모(pubmed/flickr):     bash scripts/pretrain_teachers_shared_large.sh"
    exit 1
fi
echo -e "${GREEN}All teacher checkpoints found.${NC}"
echo ""

# ======================== 메인 루프 ========================

CURRENT=0
TOTAL=$(( ${#LAMBDA_CONFIGS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} ))

for DS in "${DATASETS[@]}"; do
    DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE NM SLR SWD <<< "${DS_CFG}"
    NSEL=$(get_n_selected "${DS}" "${COMP_LEVEL}")

    for SEED in "${SEEDS[@]}"; do
        TCKPT=$(get_teacher_ckpt "${DS}" "${SEED}")

        for i in "${!LAMBDA_CONFIGS[@]}"; do
            CURRENT=$((CURRENT+1))
            LCFG="${LAMBDA_CONFIGS[$i]}"
            LLBL="${LAMBDA_LABELS[$i]}"
            IFS=',' read -r LSPEC LHET LKD <<< "${LCFG}"

            echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} λ=(${LCFG}) ${NM}${NC}"

            LOG="${RESULTS_DIR}/${DS}_s${SEED}_lambda${LLBL}.log"
            T0=$(date +%s)

            python "${BASE_DIR}/run_strategy_with_student.py" \
                --dataset "${DS}" --seed "${SEED}" \
                --spectral_enable_node_selection 1 \
                --spectral_n_selected_nodes "${NSEL}" \
                --spectral_node_selection_method "${NM}" \
                --teacher_ckpt "${TCKPT}" \
                --teacher_model "${TEACHER_MODEL}" \
                --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
                --teacher_hidden ${TEACHER_HIDDEN} \
                --student_loop 3000 \
                --student_lr ${SLR} --student_wd ${SWD} \
                --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
                --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LKD} \
                --device cuda:${GPU_ID} \
                > "${LOG}" 2>&1
            ST=$?; T1=$(date +%s); DT=$((T1-T0))

            SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG}")
            TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG}")
            GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
            CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG}")
            NO=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG}")
            NC=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG}")

            for V in SA TA; do
                eval "_V=\${$V}"
                if [ -n "${_V}" ] && [ "${_V}" != "N/A" ] && \
                   (( $(awk "BEGIN {print (${_V}+0 < 1.0)}") )); then
                    eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
                fi
            done

            STATUS_STR="SUCCESS"; [ ${ST} -ne 0 ] && STATUS_STR="FAILED"
            echo -e "${GREEN}  T=${TA}% S=${SA}% gap=${GAP}pp [${DT}s]${NC}"
            echo "${DS},${SEED},${COMP_LEVEL},${LLBL},${LSPEC},${LHET},${LKD},"\
"${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${TA},${SA},${GAP},${CR},${NO},${NC},${STATUS_STR}" >> "${SUMMARY_FILE}"
        done
    done
done

echo ""
echo "=========================================="
echo " 16b Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. dataset-type별 최적 λ 조합 (homo vs hetero vs hetero_large)"
echo "  2. L_kd(teacher KD) 강화 효과: (5,2,1) vs (5,2,5)"
echo "  3. L_het 과도 강화 역효과 여부: (5,5,1) vs (5,2,1)"
echo "  4. pubmed/flickr에서 λ 패턴이 소규모 homo/hetero와 일치하는지"
echo ""
