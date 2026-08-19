#!/bin/bash
################################################################################
# compare_advanced_strategies13a.sh
#
# Lambda ablation: lambda_spec × lambda_het × lambda_kd 비율 탐색
# Teacher: shared_v1_teacher_ckpt (pretrain_teachers_shared.sh로 사전 학습 필요)
#
# 실험 설계:
#   데이터셋: squirrel, chameleon, actor, cora, citeseer
#   압축률: 0.01 (1%), 0.05 (5%)
#   Node method: spectral_hetero (고정)
#   Lambda 조합: 5가지 (spec/het/kd 비율 탐색)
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
NODE_METHOD="spectral_hetero"  # 고정 (12번 최적)

# Lambda configs: "spec,het,kd"
# baseline: 5.0,1.0,1.0 (12번과 동일)
LAMBDA_CONFIGS=(
    "5.0,1.0,1.0"   # baseline
    "1.0,1.0,1.0"   # all equal (spec 지배 제거)
    "10.0,1.0,1.0"  # spec 2x 강화
    "5.0,2.0,1.0"   # het 강화 (heterophily 데이터에서 유리 예상)
    "5.0,1.0,2.0"   # kd 강화 (teacher 지식 전달 강화)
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

# ---- Condensation (고정) ----
COND_EPOCHS=500
COND_LR=0.01

# ---- 결과 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies13a_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,node_method,lambda_spec,lambda_het,lambda_kd,n_nodes_selected,condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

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

# ======================== Teacher Cache Check (Phase 1) ========================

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
    local DS=$1 SEED=$2 NM=$3 NSEL=$4 LOG=$5 TCKPT=$6 LSPEC=$7 LHET=$8 LKD=$9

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
    local DS=$1 SEED=$2 LEVEL=$3 NM=$4 LSPEC=$5 LHET=$6 LKD=$7 NSEL=$8 LOG=$9 DT=${10} STATUS=${11}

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

    echo -e "${GREEN}  T=${TA}% S=${SA}% Gap=${GAP} λ=[${LSPEC},${LHET},${LKD}]${NC}"
    echo "${DS},${SEED},${LEVEL},${NM},${LSPEC},${LHET},${LKD},${NSEL},${CT},${ST},${DT},${TA},${SA},${GAP},${CR},${NO},${NC2},${CKL},${HO},${HS},${HD},${EDO},${EDS},${SEO},${SES},${SED},${STATUS}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

TOTAL=$((${#DATASETS[@]} * ${#SEEDS[@]} * ${#COMP_LEVELS[@]} * ${#LAMBDA_CONFIGS[@]}))

echo ""
echo "=========================================="
echo " Strategy 13a: Lambda Ablation"
echo "=========================================="
echo "Teacher:   shared_v1 (${TEACHER_CACHE_DIR})"
echo "Datasets:  ${DATASETS[@]}"
echo "Seeds:     ${SEEDS[@]}"
echo "Comp:      ${COMP_LEVELS[@]}"
echo "Method:    ${NODE_METHOD} (고정)"
echo "Lambdas:   ${LAMBDA_CONFIGS[@]}"
echo "Total:     ${TOTAL} condensation experiments"
echo "Results:   ${RESULTS_DIR}"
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

# ===== Phase 2: Lambda ablation =====
echo -e "${YELLOW}========== Phase 2: Lambda Ablation ==========${NC}"

CURRENT=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        TCKPT="${TEACHER_CACHE_DIR}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt"

        for LEVEL in "${COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${DS}" "${LEVEL}")
            [ "${NSEL}" -le 0 ] && continue

            for LCFG in "${LAMBDA_CONFIGS[@]}"; do
                IFS=',' read -r LSPEC LHET LKD <<< "${LCFG}"
                CURRENT=$((CURRENT+1))
                LCFG_LABEL="${LSPEC}_${LHET}_${LKD}"
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} c=${LEVEL} λ=[${LSPEC},${LHET},${LKD}] (${NSEL} nodes)${NC}"

                LOG="${RESULTS_DIR}/${DS}_s${SEED}_${LEVEL}_l${LCFG_LABEL}.log"
                T0=$(date +%s)
                run_condensation "${DS}" "${SEED}" "${NODE_METHOD}" "${NSEL}" "${LOG}" "${TCKPT}" "${LSPEC}" "${LHET}" "${LKD}"
                ST=$?; T1=$(date +%s); DT=$((T1-T0))

                if [ ${ST} -ne 0 ]; then
                    echo -e "${RED}[FAIL] ${LOG}${NC}"
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${LSPEC}" "${LHET}" "${LKD}" "${NSEL}" "${LOG}" "${DT}" "FAILED"
                else
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${LSPEC}" "${LHET}" "${LKD}" "${NSEL}" "${LOG}" "${DT}" "SUCCESS"
                fi
            done
        done
    done
done

echo ""
echo "=========================================="
echo " 13a Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. lambda_spec 비율이 spectral_energy_diff에 미치는 영향"
echo "  2. heterophily 데이터(squirrel/chameleon/actor)에서 lambda_het 강화 효과"
echo "  3. KD 강화가 teacher-student gap에 미치는 영향"
echo ""
