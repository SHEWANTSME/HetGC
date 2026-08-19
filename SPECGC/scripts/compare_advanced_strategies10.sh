#!/bin/bash
################################################################################
# compare_advanced_strategies10.sh
#
# 목적: heterophily 데이터셋에서 유의미한 condensation 성능 확보
#
# 개선점 (vs strategies9):
#   1. spectral_hetero: 고주파+저주파+cross-class degree 기반 node selection
#      → heterophily 그래프에서 random보다 나은 성능 목표
#   2. adj_sparsify_knn: condensed graph의 edge density 제어
#      → 원본 대비 50~100배 dense한 문제 해결
#   3. TGSC 강화: lambda_spec 5.0, multi-hop KD, cond_epochs 500
#      → spectral 정보 전달 비중 확대
#   4. Teacher 설정 유지 (strategies9 동일)
#
# 실험 축:
#   - Node methods: spectral_hetero (NEW), spectral_importance, random
#   - kNN sparsification: 0 (none), 10, 20
#   - Operator: none (single-stage only, 가장 효과적)
#   - Compression: 0.05, 0.1, 0.3, 0.5
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 실험 설정 ========================

HETEROPHILY_DATASETS=("squirrel" "chameleon" "cornell" "wisconsin" "actor")
HOMOPHILY_DATASETS=("cora" "citeseer")
DATASETS=("${HETEROPHILY_DATASETS[@]}" "${HOMOPHILY_DATASETS[@]}")

SEEDS=(42 100 200)
GPU_ID=1

COMPRESSION_LEVELS=("0.05" "0.1" "0.3" "0.5")
NODE_METHODS=("spectral_hetero" "spectral_importance" "random")
KNN_VALUES=("0" "10" "20")

# Single-stage only (two-stage showed no benefit)
OPERATOR_CFG="none"

# ---- Data Split ----
OVERRIDE_FIXED_SPLIT=1
CV_KFOLD=10
CV_FOLD_INDEX=0
SPLIT_SEED=42

# ---- Teacher (strategies9 동일) ----
TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_VARIANT="original"
TEACHER_ALPHA=0.1
TEACHER_INIT="PPR"
TEACHER_DPRATE=0.0
TEACHER_EPOCHS=2000
TEACHER_LR=0.005
TEACHER_WD=0.0005
TEACHER_PATIENCE=200
TEACHER_GRAD_CLIP=1.0

# ---- Spectral Subgraph ----
SPECTRAL_ENERGY_RETENTION=0.95
SPECTRAL_N_COMPONENTS=100
SPECTRAL_ENABLE_NODE_SELECTION=1

# ---- TGSC (강화) ----
COND_EPOCHS=500
COND_LR=0.01
LAMBDA_SPEC=5.0
LAMBDA_HET=1.0
LAMBDA_KD=1.0
ADJ_RECONSTRUCTION="raw"

# ---- Student ----
STUDENT_LOOP=3000
STUDENT_LR=0.05
STUDENT_WD=0.0005
STUDENT_HIDDEN=256
STUDENT_MODEL_TYPE="gprgnn"

# ---- 결과 저장 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies10_${TIMESTAMP}"
TEACHER_CACHE_DIR="${RESULTS_DIR}/teacher_cache"
mkdir -p "${RESULTS_DIR}"
mkdir -p "${TEACHER_CACHE_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"

echo "dataset,seed,compression_level,node_method,knn,stage1_time,stage2_time,total_condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

# ======================== 색상 ========================
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

# ======================== Helpers ========================

get_n_nodes() {
    local DATASET=$1
    case "${DATASET}" in
        "cora") echo 2708 ;; "citeseer") echo 3327 ;; "pubmed") echo 19717 ;;
        "squirrel") echo 5201 ;; "chameleon") echo 2277 ;;
        "cornell") echo 183 ;; "wisconsin") echo 251 ;; "actor") echo 7600 ;;
        *) echo "0" ;;
    esac
}

get_n_selected_nodes() {
    local DATASET=$1; local LEVEL=$2
    local N_ORIG; N_ORIG=$(get_n_nodes "${DATASET}")
    [ "${N_ORIG}" -eq 0 ] && echo "0" && return
    local N_SELECTED; N_SELECTED=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    [ "${N_SELECTED}" -lt 10 ] && N_SELECTED=10
    echo "${N_SELECTED}"
}

safe_grep() {
    grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo ""
}

get_teacher_ckpt_path() {
    echo "${TEACHER_CACHE_DIR}/${1}_${TEACHER_MODEL}_seed${2}.pt"
}

# ======================== Runner ========================

run_experiment() {
    local DATASET=$1 SEED=$2 N_SELECTED=$3 NODE_METHOD=$4 KNN=$5 LOG_FILE=$6 TEACHER_CKPT=$7

    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DATASET}" \
        --seed "${SEED}" \
        --strategy spectral_subgraph \
        --spectral_energy_retention ${SPECTRAL_ENERGY_RETENTION} \
        --spectral_n_components ${SPECTRAL_N_COMPONENTS} \
        --spectral_enable_node_selection ${SPECTRAL_ENABLE_NODE_SELECTION} \
        --spectral_n_selected_nodes "${N_SELECTED}" \
        --spectral_node_selection_method "${NODE_METHOD}" \
        --adj_sparsify_knn "${KNN}" \
        --teacher_ckpt "${TEACHER_CKPT}" \
        --teacher_model ${TEACHER_MODEL} \
        --nlayers ${TEACHER_NLAYERS} \
        --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --teacher_variant ${TEACHER_VARIANT} \
        --teacher_alpha ${TEACHER_ALPHA} \
        --teacher_init ${TEACHER_INIT} \
        --teacher_dprate ${TEACHER_DPRATE} \
        --teacher_epochs ${TEACHER_EPOCHS} \
        --teacher_lr ${TEACHER_LR} \
        --teacher_wd ${TEACHER_WD} \
        --teacher_patience ${TEACHER_PATIENCE} \
        --teacher_grad_clip ${TEACHER_GRAD_CLIP} \
        --student_loop ${STUDENT_LOOP} \
        --student_lr ${STUDENT_LR} \
        --student_wd ${STUDENT_WD} \
        --student_hidden ${STUDENT_HIDDEN} \
        --student_model_type ${STUDENT_MODEL_TYPE} \
        --cond_epochs ${COND_EPOCHS} \
        --cond_lr ${COND_LR} \
        --lambda_spec ${LAMBDA_SPEC} \
        --lambda_het ${LAMBDA_HET} \
        --lambda_kd ${LAMBDA_KD} \
        --adj_reconstruction ${ADJ_RECONSTRUCTION} \
        --device cuda:${GPU_ID} \
        --override_fixed_split ${OVERRIDE_FIXED_SPLIT} \
        --cv_kfold ${CV_KFOLD} \
        --cv_fold_index ${CV_FOLD_INDEX} \
        --split_seed ${SPLIT_SEED} \
        > "${LOG_FILE}" 2>&1

    return $?
}

# ======================== Log Parsing ========================

parse_and_append() {
    local DATASET=$1 SEED=$2 LEVEL=$3 NODE_METHOD=$4 KNN=$5 LOG_FILE=$6 TOTAL_TIME=$7 STATUS_STR=$8

    local S1T S2T CT ST
    S1T=$(safe_grep "Condensing Time:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${S1T}" ] && S1T=$(safe_grep "Condensation completed in\s+\K[0-9.]+" "${LOG_FILE}")
    [ -z "${S1T}" ] && S1T="N/A"
    S2T="0.0"
    CT="${S1T}"
    ST=$(safe_grep "Student Train Time:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${ST}" ] && ST="N/A"

    local SA TA GAP
    SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG_FILE}")
    if [ -n "${SA}" ] && [[ "${SA}" =~ ^[0-9]+\.?[0-9]*$ ]]; then
        (( $(awk "BEGIN {print (${SA} < 1.0)}") )) && SA=$(awk "BEGIN {printf \"%.2f\", ${SA} * 100}")
    else SA="N/A"; fi

    TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG_FILE}")
    if [ -n "${TA}" ] && [[ "${TA}" =~ ^[0-9]+\.?[0-9]*$ ]]; then
        (( $(awk "BEGIN {print (${TA} < 1.0)}") )) && TA=$(awk "BEGIN {printf \"%.2f\", ${TA} * 100}")
    else TA="N/A"; fi

    GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG_FILE}")
    [ -z "${GAP}" ] && GAP="N/A"

    local CR NO NC2
    CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG_FILE}"); [ -z "${CR}" ] && CR="N/A"
    NO=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG_FILE}"); [ -z "${NO}" ] && NO="N/A"
    NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG_FILE}"); [ -z "${NC2}" ] && NC2="N/A"

    local CKL HO HS HD EDO EDS SEO SES SED
    CKL=$(safe_grep "ClassDist_KL:\s*\K-?[0-9.]+" "${LOG_FILE}"); [ -z "${CKL}" ] && CKL="N/A"
    HO=$(safe_grep "Homophily_orig:\s*\K[0-9.]+" "${LOG_FILE}"); [ -z "${HO}" ] && HO="N/A"
    HS=$(safe_grep "Homophily_syn:\s*\K[0-9.]+" "${LOG_FILE}"); [ -z "${HS}" ] && HS="N/A"
    HD=$(safe_grep "Homophily_diff:\s*\K[0-9.]+" "${LOG_FILE}"); [ -z "${HD}" ] && HD="N/A"
    EDO=$(safe_grep "EdgeDensity_orig:\s*\K[0-9.]+" "${LOG_FILE}"); [ -z "${EDO}" ] && EDO="N/A"
    EDS=$(safe_grep "EdgeDensity_syn:\s*\K[0-9.]+" "${LOG_FILE}"); [ -z "${EDS}" ] && EDS="N/A"
    SEO=$(safe_grep "SpectralEnergy_orig:\s*\K-?[0-9.]+" "${LOG_FILE}"); [ -z "${SEO}" ] && SEO="N/A"
    SES=$(safe_grep "SpectralEnergy_syn:\s*\K-?[0-9.]+" "${LOG_FILE}"); [ -z "${SES}" ] && SES="N/A"
    SED=$(safe_grep "SpectralEnergy_diff:\s*\K-?[0-9.]+" "${LOG_FILE}"); [ -z "${SED}" ] && SED="N/A"

    echo -e "${GREEN}  T=${TA}% S=${SA}% Gap=${GAP}pp R=${CR}x knn=${KNN} dens=${EDS} homo_d=${HD}${NC}"

    echo "${DATASET},${SEED},${LEVEL},${NODE_METHOD},${KNN},${S1T},${S2T},${CT},${ST},${TOTAL_TIME},${TA},${SA},${GAP},${CR},${NO},${NC2},${CKL},${HO},${HS},${HD},${EDO},${EDS},${SEO},${SES},${SED},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

echo ""
echo "=========================================="
echo " Strategy 10: Heterophily-focused improvements"
echo "=========================================="
echo "Node Methods:   ${NODE_METHODS[@]}"
echo "kNN Sparsify:   ${KNN_VALUES[@]}"
echo "Compression:    ${COMPRESSION_LEVELS[@]}"
echo "TGSC:           epochs=${COND_EPOCHS} λ_spec=${LAMBDA_SPEC} λ_het=${LAMBDA_HET} λ_kd=${LAMBDA_KD}"
echo "Datasets:       ${DATASETS[@]}"
echo "Seeds:          ${SEEDS[@]}"
echo "Results:        ${RESULTS_DIR}"
echo ""

TOTAL_EXPS=0
for _ in "${DATASETS[@]}"; do for _ in "${SEEDS[@]}"; do for _ in "${COMPRESSION_LEVELS[@]}"; do
  for _ in "${NODE_METHODS[@]}"; do for _ in "${KNN_VALUES[@]}"; do
    TOTAL_EXPS=$((TOTAL_EXPS + 1))
  done; done
done; done; done
echo "Total experiments: ${TOTAL_EXPS}"
echo ""

CURRENT=0

for DATASET in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        echo ""
        echo -e "${YELLOW}=== ${DATASET} | seed=${SEED} ===${NC}"
        TEACHER_CKPT=$(get_teacher_ckpt_path "${DATASET}" "${SEED}")

        for LEVEL in "${COMPRESSION_LEVELS[@]}"; do
            N_SEL=$(get_n_selected_nodes "${DATASET}" "${LEVEL}")
            [ "${N_SEL}" -le 0 ] && continue

            for NODE_METHOD in "${NODE_METHODS[@]}"; do
                for KNN in "${KNN_VALUES[@]}"; do
                    CURRENT=$((CURRENT + 1))
                    echo -e "${CYAN}--- [${CURRENT}/${TOTAL_EXPS}] ${DATASET} s=${SEED} c=${LEVEL} n=${NODE_METHOD} knn=${KNN} ---${NC}"

                    LOG_TAG="${DATASET}_s${SEED}_${LEVEL}_${NODE_METHOD}_knn${KNN}"
                    LOG_FILE="${RESULTS_DIR}/${LOG_TAG}.log"

                    T0=$(date +%s)
                    run_experiment "${DATASET}" "${SEED}" "${N_SEL}" "${NODE_METHOD}" "${KNN}" "${LOG_FILE}" "${TEACHER_CKPT}"
                    STATUS=$?
                    T1=$(date +%s); DT=$((T1 - T0))

                    if [ ${STATUS} -ne 0 ]; then
                        echo -e "${RED}[FAIL] ${LOG_FILE}${NC}"
                        parse_and_append "${DATASET}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${KNN}" "${LOG_FILE}" "${DT}" "FAILED"
                    else
                        parse_and_append "${DATASET}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${KNN}" "${LOG_FILE}" "${DT}" "SUCCESS"
                    fi
                done
            done
        done
    done
done

echo ""
echo "=========================================="
echo " compare_advanced_strategies10.sh Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "핵심 비교 축:"
echo "  spectral_hetero vs spectral_importance vs random"
echo "  knn=0 vs knn=10 vs knn=20 (edge density 제어)"
echo "  TGSC 강화: λ_spec=${LAMBDA_SPEC}, λ_het=${LAMBDA_HET}, cond_epochs=${COND_EPOCHS}"
echo ""
