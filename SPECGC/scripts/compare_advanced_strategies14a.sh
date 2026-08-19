#!/bin/bash
################################################################################
# compare_advanced_strategies14a.sh
#
# Best 설정 조합 검증: 13a/b/c 결과를 합쳐 dataset-type별 최적 설정 확인
#
# 비교 대상 (3가지 config):
#   baseline   : epochs=500,  spectral_hetero,    λ=(5.0,1.0,1.0)  ← 12번과 동일
#   hetero_best: epochs=1000, spectral_hetero,    λ=(5.0,2.0,1.0)  ← hetero 데이터셋 최적
#   homo_best  : epochs=1000, spectral_importance,λ=(1.0,1.0,1.0)  ← homo 데이터셋 최적
#
# 분석 포인트:
#   - hetero 데이터셋: baseline < hetero_best 인지 확인
#   - homo 데이터셋:   baseline < homo_best 인지 확인
#   - cross 검증:      hetero config를 homo에 쓰면 손해인지, 반대도 확인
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

COMP_LEVELS=("0.001" "0.01" "0.03" "0.05")

# Config: "name,cond_epochs,cond_lr,node_method,lambda_spec,lambda_het,lambda_kd"
CONFIGS=(
    "baseline,500,0.01,spectral_hetero,5.0,1.0,1.0"
    "hetero_best,1000,0.01,spectral_hetero,5.0,2.0,1.0"
    "homo_best,1000,0.01,spectral_importance,1.0,1.0,1.0"
)

# ---- Teacher (shared_v1에서 로드) ----
TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v1_teacher_ckpt"

# ---- Student (고정) ----
STUDENT_LOOP=3000
STUDENT_LR=0.05
STUDENT_WD=0.0005

# ---- 결과 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies14a_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,config_name,node_method,cond_epochs,cond_lr,lambda_spec,lambda_het,lambda_kd,n_nodes_selected,condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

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
    local CEPOCH=$7 CLR=$8 LSPEC=$9 LHET=${10} LKD=${11}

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
        --student_lr ${STUDENT_LR} \
        --student_wd ${STUDENT_WD} \
        --cond_epochs ${CEPOCH} \
        --cond_lr ${CLR} \
        --lambda_spec ${LSPEC} \
        --lambda_het ${LHET} \
        --lambda_kd ${LKD} \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1

    return $?
}

# ======================== Log Parsing ========================

parse_and_append() {
    local DS=$1 SEED=$2 LEVEL=$3 CFGNAME=$4 NM=$5 CEPOCH=$6 CLR=$7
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

    echo -e "${GREEN}  T=${TA}% S=${SA}% Gap=${GAP} [${CFGNAME}]${NC}"
    echo "${DS},${SEED},${LEVEL},${CFGNAME},${NM},${CEPOCH},${CLR},${LSPEC},${LHET},${LKD},${NSEL},${CT},${ST},${DT},${TA},${SA},${GAP},${CR},${NO},${NC2},${CKL},${HO},${HS},${HD},${EDO},${EDS},${SEO},${SES},${SED},${STATUS}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

TOTAL=$((${#DATASETS[@]} * ${#SEEDS[@]} * ${#COMP_LEVELS[@]} * ${#CONFIGS[@]}))

echo ""
echo "=========================================="
echo " Strategy 14a: Best Config Validation"
echo "=========================================="
echo "Teacher:  shared_v1 (${TEACHER_CACHE_DIR})"
echo "Datasets: ${DATASETS[@]}"
echo "Seeds:    ${SEEDS[@]}"
echo "Comp:     ${COMP_LEVELS[@]}"
echo "Configs:  ${#CONFIGS[@]}개 (baseline / hetero_best / homo_best)"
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

# ===== Phase 2: Condensation =====
echo -e "${YELLOW}========== Phase 2: Best Config Validation ==========${NC}"

CURRENT=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        TCKPT="${TEACHER_CACHE_DIR}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt"

        for LEVEL in "${COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${DS}" "${LEVEL}")
            [ "${NSEL}" -le 0 ] && continue

            for CFG in "${CONFIGS[@]}"; do
                IFS=',' read -r CFGNAME CEPOCH CLR NM LSPEC LHET LKD <<< "${CFG}"
                CURRENT=$((CURRENT+1))
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} c=${LEVEL} [${CFGNAME}] (${NSEL} nodes)${NC}"

                LOG="${RESULTS_DIR}/${DS}_s${SEED}_${LEVEL}_${CFGNAME}.log"
                T0=$(date +%s)
                run_condensation "${DS}" "${SEED}" "${NM}" "${NSEL}" "${LOG}" "${TCKPT}" \
                    "${CEPOCH}" "${CLR}" "${LSPEC}" "${LHET}" "${LKD}"
                ST=$?; T1=$(date +%s); DT=$((T1-T0))

                if [ ${ST} -ne 0 ]; then
                    echo -e "${RED}[FAIL] ${LOG}${NC}"
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${CFGNAME}" "${NM}" "${CEPOCH}" "${CLR}" \
                        "${LSPEC}" "${LHET}" "${LKD}" "${NSEL}" "${LOG}" "${DT}" "FAILED"
                else
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${CFGNAME}" "${NM}" "${CEPOCH}" "${CLR}" \
                        "${LSPEC}" "${LHET}" "${LKD}" "${NSEL}" "${LOG}" "${DT}" "SUCCESS"
                fi
            done
        done
    done
done

echo ""
echo "=========================================="
echo " 14a Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. hetero 데이터셋: hetero_best > baseline 확인"
echo "  2. homo 데이터셋:   homo_best > baseline 확인"
echo "  3. cross 비교: hetero config를 homo에 적용하면 손해인지"
echo "  4. 개선폭이 큰 데이터셋 / 압축률 파악 → 14b로 집중"
echo ""
