#!/bin/bash
################################################################################
# compare_advanced_strategies15a.sh
#
# Priority 2 + 3: Best 설정 확정 전체 압축률 스위프
#
# 14a/b/c 결과를 통합한 최종 best 설정으로 전 압축률 범위 검증
#
# [변경 1] dataset-type별 최적 설정 완전 적용
#   squirrel, chameleon : spectral_hetero,    λ=(5,2,1), slr=0.01, swd=0.0005
#   actor               : spectral_importance,λ=(5,2,1), slr=0.05, swd=0.005  (14c actor-specific)
#   cora, citeseer      : spectral_importance,λ=(1,1,1), slr=0.01, swd=0.0005
#
# [변경 2] Priority 3 적용: n_classes 기반 최소 노드 수
#   min_nodes = max(n_classes × 3, 10)
#   squirrel/chameleon/actor(5클래스) → min 15
#   citeseer(6클래스) → min 18
#   cora(7클래스) → min 21
#
# 압축률: 0.001, 0.003, 0.005, 0.01, 0.03, 0.05 (전 범위)
# 사전 조건: bash scripts/pretrain_teachers_shared.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 실험 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer")
SEEDS=(42 100 200)
GPU_ID=0

COMP_LEVELS=("0.001" "0.003" "0.005" "0.01" "0.03" "0.05")

# Condensation 고정 (14b best)
COND_EPOCHS=1000
COND_LR=0.01

# ---- Teacher (shared_v1에서 로드) ----
TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v1_teacher_ckpt"

# ---- 결과 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies15a_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,dataset_type,node_method,student_lr,student_wd,lambda_spec,lambda_het,lambda_kd,n_nodes_selected,n_nodes_min_policy,condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

# ======================== 색상 ========================
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        "squirrel") echo 5201;; "chameleon") echo 2277;; "actor") echo 7600;;
        "cora") echo 2708;; "citeseer") echo 3327;; *) echo 0;;
    esac
}

# [Priority 3] n_classes 기반 최소 노드 수
get_n_classes() {
    case "$1" in
        "squirrel"|"chameleon"|"actor") echo 5;;
        "cora") echo 7;;
        "citeseer") echo 6;;
        *) echo 2;;
    esac
}

get_n_selected() {
    local DS=$1 LEVEL=$2
    local N_ORIG; N_ORIG=$(get_n_nodes "${DS}")
    [ "${N_ORIG}" -eq 0 ] && echo 0 && return
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local N_CLS; N_CLS=$(get_n_classes "${DS}")
    local MIN_N; MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

# [Priority 2] dataset별 최종 best 설정
# 형식: "type,node_method,lambda_spec,lambda_het,lambda_kd,student_lr,student_wd"
get_dataset_config() {
    case "$1" in
        "squirrel"|"chameleon")
            echo "hetero,spectral_hetero,5.0,2.0,1.0,0.01,0.0005";;
        "actor")
            # spectral_hetero 제외 (O(n²) 느림 + 14c actor best != slr=0.01)
            echo "hetero,spectral_importance,5.0,2.0,1.0,0.05,0.005";;
        "cora"|"citeseer")
            echo "homo,spectral_importance,1.0,1.0,1.0,0.01,0.0005";;
        *)
            echo "unknown,spectral_hetero,5.0,1.0,1.0,0.05,0.0005";;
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
    local SLR=$7 SWD=$8 LSPEC=$9 LHET=${10} LKD=${11}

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
        --student_loop 3000 \
        --student_lr ${SLR} \
        --student_wd ${SWD} \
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
    local DS=$1 SEED=$2 LEVEL=$3 DSTYPE=$4 NM=$5 SLR=$6 SWD=$7
    local LSPEC=$8 LHET=$9 LKD=${10} NSEL=${11} MIN_POLICY=${12}
    local LOG=${13} DT=${14} STATUS=${15}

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

    echo -e "${GREEN}  T=${TA}% S=${SA}% Gap=${GAP} [${DSTYPE}] n=${NSEL}(min=${MIN_POLICY})${NC}"
    echo "${DS},${SEED},${LEVEL},${DSTYPE},${NM},${SLR},${SWD},${LSPEC},${LHET},${LKD},${NSEL},${MIN_POLICY},${CT},${ST},${DT},${TA},${SA},${GAP},${CR},${NO},${NC2},${CKL},${HO},${HS},${HD},${EDO},${EDS},${SEO},${SES},${SED},${STATUS}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

TOTAL=$((${#DATASETS[@]} * ${#SEEDS[@]} * ${#COMP_LEVELS[@]}))

echo ""
echo "=========================================="
echo " Strategy 15a: Best Settings Full Sweep"
echo "=========================================="
echo "Teacher:  shared_v1 (${TEACHER_CACHE_DIR})"
echo "Datasets: ${DATASETS[@]}"
echo "Seeds:    ${SEEDS[@]}"
echo "Comp:     ${COMP_LEVELS[@]}"
echo "Cond:     epochs=${COND_EPOCHS}, lr=${COND_LR}"
echo "Settings: dataset-type별 자동 선택 (Priority 2)"
echo "MinNodes: n_classes×3 정책 (Priority 3)"
echo "Total:    ${TOTAL} experiments"
echo "Results:  ${RESULTS_DIR}"
echo ""
echo "Dataset별 설정:"
for DS in "${DATASETS[@]}"; do
    CFG=$(get_dataset_config "${DS}")
    echo "  ${DS}: ${CFG}"
done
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

# ===== Phase 2: Best config full sweep =====
echo -e "${YELLOW}========== Phase 2: Best Settings Full Sweep ==========${NC}"

CURRENT=0
for DS in "${DATASETS[@]}"; do
    DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE NM LSPEC LHET LKD SLR SWD <<< "${DS_CFG}"
    N_CLS=$(get_n_classes "${DS}")
    MIN_POLICY=$((N_CLS * 3))

    for SEED in "${SEEDS[@]}"; do
        TCKPT="${TEACHER_CACHE_DIR}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt"

        for LEVEL in "${COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${DS}" "${LEVEL}")
            [ "${NSEL}" -le 0 ] && continue
            CURRENT=$((CURRENT+1))

            echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS}(${DSTYPE}) s=${SEED} c=${LEVEL} n=${NSEL}(min=${MIN_POLICY}) ${NM}${NC}"

            LOG="${RESULTS_DIR}/${DS}_s${SEED}_${LEVEL}.log"
            T0=$(date +%s)
            run_condensation "${DS}" "${SEED}" "${NM}" "${NSEL}" "${LOG}" "${TCKPT}" \
                "${SLR}" "${SWD}" "${LSPEC}" "${LHET}" "${LKD}"
            ST=$?; T1=$(date +%s); DT=$((T1-T0))

            if [ ${ST} -ne 0 ]; then
                echo -e "${RED}[FAIL] ${LOG}${NC}"
                parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${DSTYPE}" "${NM}" "${SLR}" "${SWD}" \
                    "${LSPEC}" "${LHET}" "${LKD}" "${NSEL}" "${MIN_POLICY}" "${LOG}" "${DT}" "FAILED"
            else
                parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${DSTYPE}" "${NM}" "${SLR}" "${SWD}" \
                    "${LSPEC}" "${LHET}" "${LKD}" "${NSEL}" "${MIN_POLICY}" "${LOG}" "${DT}" "SUCCESS"
            fi
        done
    done
done

echo ""
echo "=========================================="
echo " 15a Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. min_nodes 정책 적용 후 citeseer/cora 극단 압축 성능 회복 여부"
echo "  2. 14c best(slr=0.01) 적용 후 cora/citeseer teacher gap 유지 확인"
echo "  3. actor(slr=0.05/wd=0.005 + spectral_importance) vs 이전 spectral_hetero 비교"
echo "  4. 압축률별 성능 커브 전체 모양 (적절한 압축률 sweet spot 확인)"
echo ""
