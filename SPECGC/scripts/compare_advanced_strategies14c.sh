#!/bin/bash
################################################################################
# compare_advanced_strategies14c.sh
#
# Student lr/wd tuning 실험
# 13번 시리즈는 condensation 파라미터만 탐색 → student 학습 자체는 기본값 고정
# 이 실험에서 student_lr, student_wd 조합을 탐색한다
#
# 설계:
#   압축률: 0.01, 0.05 (대표값 2개)
#   Student configs: 5가지 (lr × wd 조합)
#   Lambda/method/cond: dataset-type별 14a best 고정
#
# 사전 조건: bash scripts/pretrain_teachers_shared.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 실험 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer")
SEEDS=(42 100 200)
GPU_ID=0

COMP_LEVELS=("0.01" "0.05")

# Student configs: "lr,wd"
# baseline: 0.05, 0.0005
STUDENT_CONFIGS=(
    "0.05,0.0005"   # baseline
    "0.01,0.0005"   # lr 낮추기
    "0.1,0.0005"    # lr 높이기
    "0.05,0.005"    # wd 높이기 (정규화 강화)
    "0.01,0.001"    # lr 낮추기 + wd 높이기 (안정적 수렴)
)

# ---- Condensation (14a best, dataset-type별 고정) ----
COND_EPOCHS=1000
COND_LR=0.01

# ---- Teacher (shared_v1에서 로드) ----
TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v1_teacher_ckpt"

# ---- Student (loop 고정, lr/wd만 튜닝) ----
STUDENT_LOOP=3000

# ---- 결과 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies14c_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,dataset_type,node_method,student_lr,student_wd,lambda_spec,lambda_het,lambda_kd,n_nodes_selected,condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

# ======================== 색상 ========================
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        "squirrel") echo 5201;; "chameleon") echo 2277;; "actor") echo 7600;;
        "cora") echo 2708;; "citeseer") echo 3327;; *) echo 0;;
    esac
}

get_n_selected() {
    local N_ORIG; N_ORIG=$(get_n_nodes "$1")
    [ "${N_ORIG}" -eq 0 ] && echo 0 && return
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * $2}")
    [ "${N}" -lt 10 ] && N=10
    echo "${N}"
}

# dataset-type별 최적 설정 반환 (14a 결과 기반)
get_dataset_config() {
    case "$1" in
        "squirrel"|"chameleon"|"actor")
            echo "hetero,spectral_hetero,5.0,2.0,1.0";;
        "cora"|"citeseer")
            echo "homo,spectral_importance,1.0,1.0,1.0";;
        *)
            echo "unknown,spectral_hetero,5.0,1.0,1.0";;
    esac
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo ""; }

# ======================== Teacher Cache Check ========================

check_teacher_cache() {
    local DATASET=$1 SEED=$2
    local CKPT_FILE="${TEACHER_CACHE_DIR}/${DATASET}_${TEACHER_MODEL}_seed${SEED}.pt"
    if [ -f "${CKPT_FILE}" ]; then
        echo -e "${GREEN}[Teacher] Cached: ${CKPT_FILE}${NC}"
        return 0
    else
        echo -e "${RED}[Teacher] NOT FOUND: ${CKPT_FILE}${NC}"
        return 1
    fi
}

# ======================== Condensation Runner ========================

run_condensation() {
    local DS=$1 SEED=$2 NM=$3 NSEL=$4 LOG=$5 TCKPT=$6
    local SLRVAL=$7 SWDVAL=$8 LSPEC=$9 LHET=${10} LKD=${11}

    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" \
        --seed "${SEED}" \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model "${TEACHER_MODEL}" \
        --nlayers ${TEACHER_NLAYERS} \
        --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop ${STUDENT_LOOP} \
        --student_lr ${SLRVAL} \
        --student_wd ${SWDVAL} \
        --cond_epochs ${COND_EPOCHS} \
        --cond_lr ${COND_LR} \
        --lambda_spec ${LSPEC} \
        --lambda_het ${LHET} \
        --lambda_kd ${LKD} \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1

    return $?
}

# ======================== Log Parsing ========================

parse_and_append() {
    local DS=$1 SEED=$2 LEVEL=$3 DSTYPE=$4 NM=$5 SLRVAL=$6 SWDVAL=$7
    local LSPEC=$8 LHET=$9 LKD=${10} NSEL=${11} LOG=${12} DT=${13} STATUS=${14}

    local CT ST
    CT=$(safe_grep "Condensing Time:\s*\K[0-9.]+" "${LOG}"); [ -z "${CT}" ] && CT="N/A"
    ST=$(safe_grep "Student Train Time:\s*\K[0-9.]+" "${LOG}"); [ -z "${ST}" ] && ST="N/A"

    local SA TA GAP
    SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    if [ -n "${SA}" ] && [[ "${SA}" =~ ^[0-9]+\.?[0-9]*$ ]]; then
        (( $(awk "BEGIN {print (${SA} < 1.0)}") )) && SA=$(awk "BEGIN {printf \"%.2f\", ${SA} * 100}")
    else SA="N/A"; fi
    TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    if [ -n "${TA}" ] && [[ "${TA}" =~ ^[0-9]+\.?[0-9]*$ ]]; then
        (( $(awk "BEGIN {print (${TA} < 1.0)}") )) && TA=$(awk "BEGIN {printf \"%.2f\", ${TA} * 100}")
    else TA="N/A"; fi
    GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}"); [ -z "${GAP}" ] && GAP="N/A"

    local CR NO NC2
    CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG}"); [ -z "${CR}" ] && CR="N/A"
    NO=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG}"); [ -z "${NO}" ] && NO="N/A"
    NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG}"); [ -z "${NC2}" ] && NC2="N/A"

    local CKL HO HS HD EDO EDS SEO SES SED
    CKL=$(safe_grep "ClassDist_KL:\s*\K-?[0-9.]+" "${LOG}"); [ -z "${CKL}" ] && CKL="N/A"
    HO=$(safe_grep "Homophily_orig:\s*\K[0-9.]+" "${LOG}"); [ -z "${HO}" ] && HO="N/A"
    HS=$(safe_grep "Homophily_syn:\s*\K[0-9.]+" "${LOG}"); [ -z "${HS}" ] && HS="N/A"
    HD=$(safe_grep "Homophily_diff:\s*\K[0-9.]+" "${LOG}"); [ -z "${HD}" ] && HD="N/A"
    EDO=$(safe_grep "EdgeDensity_orig:\s*\K[0-9.]+" "${LOG}"); [ -z "${EDO}" ] && EDO="N/A"
    EDS=$(safe_grep "EdgeDensity_syn:\s*\K[0-9.]+" "${LOG}"); [ -z "${EDS}" ] && EDS="N/A"
    SEO=$(safe_grep "SpectralEnergy_orig:\s*\K-?[0-9.]+" "${LOG}"); [ -z "${SEO}" ] && SEO="N/A"
    SES=$(safe_grep "SpectralEnergy_syn:\s*\K-?[0-9.]+" "${LOG}"); [ -z "${SES}" ] && SES="N/A"
    SED=$(safe_grep "SpectralEnergy_diff:\s*\K-?[0-9.]+" "${LOG}"); [ -z "${SED}" ] && SED="N/A"

    echo -e "${GREEN}  T=${TA}% S=${SA}% Gap=${GAP} slr=${SLRVAL} swd=${SWDVAL}${NC}"
    echo "${DS},${SEED},${LEVEL},${DSTYPE},${NM},${SLRVAL},${SWDVAL},${LSPEC},${LHET},${LKD},${NSEL},${CT},${ST},${DT},${TA},${SA},${GAP},${CR},${NO},${NC2},${CKL},${HO},${HS},${HD},${EDO},${EDS},${SEO},${SES},${SED},${STATUS}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

TOTAL=$((${#DATASETS[@]} * ${#SEEDS[@]} * ${#COMP_LEVELS[@]} * ${#STUDENT_CONFIGS[@]}))

echo ""
echo "=========================================="
echo " Strategy 14c: Student LR / WD Tuning"
echo "=========================================="
echo "Teacher:  shared_v1 (${TEACHER_CACHE_DIR})"
echo "Datasets: ${DATASETS[@]}"
echo "Seeds:    ${SEEDS[@]}"
echo "Comp:     ${COMP_LEVELS[@]}"
echo "Student:  ${STUDENT_CONFIGS[@]}"
echo "Cond:     epochs=${COND_EPOCHS}, lr=${COND_LR} (고정)"
echo "Method:   dataset-type별 자동 선택"
echo "Total:    ${TOTAL} condensation experiments"
echo "Results:  ${RESULTS_DIR}"
echo ""

# ===== Phase 1: Teacher cache check =====
echo -e "${YELLOW}========== Phase 1: Teacher Cache Check ==========${NC}"

TEACHER_FAIL=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        check_teacher_cache "${DS}" "${SEED}" || TEACHER_FAIL=$((TEACHER_FAIL + 1))
    done
done

if [ ${TEACHER_FAIL} -gt 0 ]; then
    echo ""
    echo -e "${RED}ERROR: ${TEACHER_FAIL} teacher checkpoint(s) not found.${NC}"
    echo -e "${RED}       먼저 실행: bash scripts/pretrain_teachers_shared.sh${NC}"
    exit 1
fi
echo ""

# ===== Phase 2: Student tuning =====
echo -e "${YELLOW}========== Phase 2: Student LR/WD Tuning ==========${NC}"

CURRENT=0
for DS in "${DATASETS[@]}"; do
    DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE NM LSPEC LHET LKD <<< "${DS_CFG}"

    for SEED in "${SEEDS[@]}"; do
        TCKPT="${TEACHER_CACHE_DIR}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt"

        for LEVEL in "${COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${DS}" "${LEVEL}")
            [ "${NSEL}" -le 0 ] && continue

            for SCFG in "${STUDENT_CONFIGS[@]}"; do
                IFS=',' read -r SLRVAL SWDVAL <<< "${SCFG}"
                CURRENT=$((CURRENT+1))
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS}(${DSTYPE}) s=${SEED} c=${LEVEL} slr=${SLRVAL} swd=${SWDVAL} (${NSEL} nodes)${NC}"

                LOG="${RESULTS_DIR}/${DS}_s${SEED}_${LEVEL}_slr${SLRVAL}_swd${SWDVAL}.log"
                T0=$(date +%s)
                run_condensation "${DS}" "${SEED}" "${NM}" "${NSEL}" "${LOG}" "${TCKPT}" \
                    "${SLRVAL}" "${SWDVAL}" "${LSPEC}" "${LHET}" "${LKD}"
                ST=$?; T1=$(date +%s); DT=$((T1-T0))

                if [ ${ST} -ne 0 ]; then
                    echo -e "${RED}[FAIL] ${LOG}${NC}"
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${DSTYPE}" "${NM}" "${SLRVAL}" "${SWDVAL}" \
                        "${LSPEC}" "${LHET}" "${LKD}" "${NSEL}" "${LOG}" "${DT}" "FAILED"
                else
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${DSTYPE}" "${NM}" "${SLRVAL}" "${SWDVAL}" \
                        "${LSPEC}" "${LHET}" "${LKD}" "${NSEL}" "${LOG}" "${DT}" "SUCCESS"
                fi
            done
        done
    done
done

echo ""
echo "=========================================="
echo " 14c Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. lr=0.05 (baseline) vs lr=0.01 vs lr=0.1"
echo "  2. wd=0.0005 vs wd=0.005: 정규화가 소규모 condensed graph에서 중요한지"
echo "  3. 압축률(0.01 vs 0.05)에 따라 최적 student lr이 달라지는지"
echo "  4. heterophily vs homophily 데이터셋별 lr 민감도 차이"
echo ""
