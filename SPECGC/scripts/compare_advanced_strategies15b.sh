#!/bin/bash
################################################################################
# compare_advanced_strategies15b.sh
#
# Priority 1: actor 문제 진단 실험
#
# actor는 14번 시리즈에서 유일하게 개선 실패 (-1.18pp).
# 원인 후보:
#   (A) spectral_hetero의 O(n²) cross_degree가 너무 느려 selection 품질 저하
#   (B) actor의 graph 구조가 다른 hetero 데이터와 달리 특이한 패턴
#   (C) 0.005 구간 역전 현상: seed=42에서 일관적으로 저조
#
# 실험 설계:
#   - actor 단독
#   - node_methods: 4가지 모두 (spectral_hetero, spectral_importance, degree, random)
#   - 압축률: 0.001, 0.003, 0.005, 0.01, 0.03, 0.05 (전 범위)
#   - 14c actor best: slr=0.05, swd=0.005 고정
#   - λ=(5,2,1), cond_epochs=1000, cond_lr=0.01
#   - min_nodes: 15 (5클래스 × 3, Priority 3 정책 적용)
#
# 주의: spectral_hetero는 actor(7600노드)에서 ~33s/run → 전체 약 10분 추가 소요
#
# 사전 조건: bash scripts/pretrain_teachers_shared.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 실험 설정 ========================

DATASETS=("actor")  # 단독 진단
SEEDS=(42 100 200)
GPU_ID=1

COMP_LEVELS=("0.001" "0.003" "0.005" "0.01" "0.03" "0.05")

# spectral_hetero를 마지막에 배치 (느리므로 빠른 것 먼저)
NODE_METHODS=("spectral_importance" "degree" "random" "spectral_hetero")

# actor best settings (14c 기반)
LAMBDA_SPEC=5.0
LAMBDA_HET=2.0
LAMBDA_KD=1.0
COND_EPOCHS=1000
COND_LR=0.01
STUDENT_LR=0.05
STUDENT_WD=0.005
STUDENT_LOOP=3000

# Priority 3: actor 5클래스 → min 15 노드
ACTOR_N_NODES=7600
ACTOR_MIN_NODES=15  # 5 classes × 3

# ---- Teacher ----
TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v1_teacher_ckpt"

# ---- 결과 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies15b_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,node_method,n_nodes_selected,condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

# ======================== 색상 ========================
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Helpers ========================

get_n_selected() {
    local LEVEL=$1
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${ACTOR_N_NODES} * ${LEVEL}}")
    [ "${N}" -lt "${ACTOR_MIN_NODES}" ] && N="${ACTOR_MIN_NODES}"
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
        --lambda_spec ${LAMBDA_SPEC} \
        --lambda_het ${LAMBDA_HET} \
        --lambda_kd ${LAMBDA_KD} \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1

    return $?
}

# ======================== Log Parsing ========================

parse_and_append() {
    local DS=$1 SEED=$2 LEVEL=$3 NM=$4 NSEL=$5 LOG=$6 DT=$7 STATUS=$8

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

    echo -e "${GREEN}  T=${TA}% S=${SA}% Gap=${GAP} n=${NM}${NC}"
    echo "${DS},${SEED},${LEVEL},${NM},${NSEL},${CT},${ST},${DT},${TA},${SA},${GAP},${CR},${NO},${NC2},${CKL},${HO},${HS},${HD},${EDO},${EDS},${SEO},${SES},${SED},${STATUS}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

TOTAL=$((${#SEEDS[@]} * ${#COMP_LEVELS[@]} * ${#NODE_METHODS[@]}))

echo ""
echo "=========================================="
echo " Strategy 15b: Actor Diagnosis"
echo "=========================================="
echo "Dataset:  actor (단독, 7600 노드, 5 클래스)"
echo "Seeds:    ${SEEDS[@]}"
echo "Comp:     ${COMP_LEVELS[@]}"
echo "Methods:  ${NODE_METHODS[@]}"
echo "Settings: slr=${STUDENT_LR}, swd=${STUDENT_WD}, λ=[${LAMBDA_SPEC},${LAMBDA_HET},${LAMBDA_KD}]"
echo "MinNodes: ${ACTOR_MIN_NODES} (5클래스×3)"
echo "Teacher:  ${TEACHER_CACHE_DIR}"
echo "Total:    ${TOTAL} experiments"
echo "Results:  ${RESULTS_DIR}"
echo ""
echo "  [주의] spectral_hetero는 actor에서 ~33s/run → 54회 × 33s ≈ 약 30분 추가"
echo ""

# ===== Phase 1: Teacher cache check =====
echo -e "${YELLOW}========== Phase 1: Teacher Cache Check ==========${NC}"

TEACHER_FAIL=0
for SEED in "${SEEDS[@]}"; do
    check_teacher_cache "actor" "${SEED}" || TEACHER_FAIL=$((TEACHER_FAIL + 1))
done

if [ ${TEACHER_FAIL} -gt 0 ]; then
    echo ""
    echo -e "${RED}ERROR: ${TEACHER_FAIL} teacher checkpoint(s) not found.${NC}"
    echo -e "${RED}       먼저 실행: bash scripts/pretrain_teachers_shared.sh${NC}"
    exit 1
fi
echo ""

# ===== Phase 2: Node method diagnosis =====
echo -e "${YELLOW}========== Phase 2: Actor Node Method Diagnosis ==========${NC}"

CURRENT=0
for NM in "${NODE_METHODS[@]}"; do
    if [ "${NM}" = "spectral_hetero" ]; then
        echo -e "${YELLOW}[INFO] spectral_hetero 시작 — actor(7600노드)에서 ~33s/run 예상${NC}"
    fi

    for SEED in "${SEEDS[@]}"; do
        TCKPT="${TEACHER_CACHE_DIR}/actor_${TEACHER_MODEL}_seed${SEED}.pt"

        for LEVEL in "${COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${LEVEL}")
            CURRENT=$((CURRENT+1))
            echo -e "${CYAN}[${CURRENT}/${TOTAL}] actor s=${SEED} c=${LEVEL} n=${NM} (${NSEL} nodes)${NC}"

            LOG="${RESULTS_DIR}/actor_s${SEED}_${LEVEL}_${NM}.log"
            T0=$(date +%s)
            run_condensation "actor" "${SEED}" "${NM}" "${NSEL}" "${LOG}" "${TCKPT}"
            ST=$?; T1=$(date +%s); DT=$((T1-T0))

            if [ ${ST} -ne 0 ]; then
                echo -e "${RED}[FAIL] ${LOG}${NC}"
                parse_and_append "actor" "${SEED}" "${LEVEL}" "${NM}" "${NSEL}" "${LOG}" "${DT}" "FAILED"
            else
                parse_and_append "actor" "${SEED}" "${LEVEL}" "${NM}" "${NSEL}" "${LOG}" "${DT}" "SUCCESS"
            fi
        done
    done
done

echo ""
echo "=========================================="
echo " 15b Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "진단 포인트:"
echo "  1. spectral_hetero vs 나머지 3가지 method 성능 차이 확인"
echo "     → spectral_hetero가 크게 낮으면 O(n²) 연산 자체의 품질 저하 문제"
echo "     → 비슷하면 actor 자체의 구조 문제 (method와 무관)"
echo "  2. 0.005 구간 역전 현상: seed=42에서만 저조한지 확인"
echo "     → seed 의존적이면 랜덤성 문제 (재현성 취약)"
echo "  3. condensing_time 비교: spectral_hetero가 얼마나 느린지 정량화"
echo "  4. teacher_acc와 student_acc 격차 — actor teacher(33%) 자체가 낮은 상태"
echo ""
