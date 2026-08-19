#!/bin/bash
################################################################################
# compare_advanced_strategies11.sh
#
# 목적: 극단적 압축률(1%, 5%, 10%)에서 spectral_hetero의 우위 확인
#       + operator_distillation(two-stage) 조합 효과 재검증
#
# 핵심 실험:
#   A. 극단적 압축률(0.01, 0.05, 0.1) × node method × single-stage
#      → spectral_hetero가 random 대비 극단적 압축에서 얼마나 우위인가
#   B. 기존 유효 압축률(0.3) × node method × operator config
#      → spectral_hetero + operator가 성능 개선을 주는가
#   C. 소규모 데이터셋(cornell, wisconsin) 제외
#
# 데이터셋: squirrel, chameleon, actor, cora, citeseer
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 실험 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer")
SEEDS=(42 100 200)
GPU_ID=1

# Part A: 극단적 압축 + single-stage
EXTREME_COMP_LEVELS=("0.01" "0.05" "0.1")
NODE_METHODS=("spectral_hetero" "spectral_importance" "random")

# Part B: 중간 압축 + operator configs
MID_COMP_LEVELS=("0.3")
OPERATOR_CONFIGS=("none" "polynomial_5" "chebyshev_5")

# ---- Data Split ----
OVERRIDE_FIXED_SPLIT=1
CV_KFOLD=10
CV_FOLD_INDEX=0
SPLIT_SEED=42

# ---- Teacher ----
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

# ---- TGSC (s10 동일) ----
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

# ---- 결과 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies11_${TIMESTAMP}"
TEACHER_CACHE_DIR="${RESULTS_DIR}/teacher_cache"
mkdir -p "${RESULTS_DIR}" "${TEACHER_CACHE_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,node_method,operator_cfg,part,stage1_time,stage2_time,total_condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

# ======================== 색상 ========================
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        "cora") echo 2708;; "citeseer") echo 3327;; "pubmed") echo 19717;;
        "squirrel") echo 5201;; "chameleon") echo 2277;;
        "cornell") echo 183;; "wisconsin") echo 251;; "actor") echo 7600;;
        *) echo 0;;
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
get_teacher_ckpt() { echo "${TEACHER_CACHE_DIR}/${1}_${TEACHER_MODEL}_seed${2}.pt"; }

parse_operator_cfg() {
    case "$1" in
        "none") echo "none 0";; "chebyshev_5") echo "chebyshev 5";;
        "polynomial_5") echo "polynomial 5";; *) echo "none 0";;
    esac
}

# ======================== Common args builder ========================

build_common_args() {
    local DS=$1 SEED=$2 NM=$3 NSEL=$4 TCKPT=$5
    echo "--dataset ${DS} --seed ${SEED} \
        --spectral_energy_retention ${SPECTRAL_ENERGY_RETENTION} \
        --spectral_n_components ${SPECTRAL_N_COMPONENTS} \
        --spectral_enable_node_selection ${SPECTRAL_ENABLE_NODE_SELECTION} \
        --spectral_n_selected_nodes ${NSEL} \
        --spectral_node_selection_method ${NM} \
        --adj_sparsify_knn 0 \
        --teacher_ckpt ${TCKPT} \
        --teacher_model ${TEACHER_MODEL} --nlayers ${TEACHER_NLAYERS} \
        --dropout ${TEACHER_DROPOUT} --teacher_hidden ${TEACHER_HIDDEN} \
        --teacher_variant ${TEACHER_VARIANT} --teacher_alpha ${TEACHER_ALPHA} \
        --teacher_init ${TEACHER_INIT} --teacher_dprate ${TEACHER_DPRATE} \
        --teacher_epochs ${TEACHER_EPOCHS} --teacher_lr ${TEACHER_LR} \
        --teacher_wd ${TEACHER_WD} --teacher_patience ${TEACHER_PATIENCE} \
        --teacher_grad_clip ${TEACHER_GRAD_CLIP} \
        --student_loop ${STUDENT_LOOP} --student_lr ${STUDENT_LR} \
        --student_wd ${STUDENT_WD} --student_hidden ${STUDENT_HIDDEN} \
        --student_model_type ${STUDENT_MODEL_TYPE} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec ${LAMBDA_SPEC} --lambda_het ${LAMBDA_HET} \
        --lambda_kd ${LAMBDA_KD} --adj_reconstruction ${ADJ_RECONSTRUCTION} \
        --device cuda:${GPU_ID} \
        --override_fixed_split ${OVERRIDE_FIXED_SPLIT} \
        --cv_kfold ${CV_KFOLD} --cv_fold_index ${CV_FOLD_INDEX} \
        --split_seed ${SPLIT_SEED}"
}

# ======================== Runner ========================

run_single_stage() {
    local DS=$1 SEED=$2 NM=$3 NSEL=$4 LOG=$5 TCKPT=$6
    local CA; CA=$(build_common_args "${DS}" "${SEED}" "${NM}" "${NSEL}" "${TCKPT}")
    eval python "${BASE_DIR}/run_strategy_with_student.py" --strategy spectral_subgraph ${CA} > "${LOG}" 2>&1
    return $?
}

run_two_stage() {
    local DS=$1 SEED=$2 NM=$3 NSEL=$4 OP_CFG=$5 LOG=$6 TCKPT=$7
    read -r OP_APPROX OP_ORDER < <(parse_operator_cfg "${OP_CFG}")
    OP_APPROX=${OP_APPROX:-none}; OP_ORDER=${OP_ORDER:-0}

    if [ "${OP_APPROX}" = "none" ] || [ "${OP_ORDER}" -eq 0 ]; then
        run_single_stage "${DS}" "${SEED}" "${NM}" "${NSEL}" "${LOG}" "${TCKPT}"
        return $?
    fi

    local CA; CA=$(build_common_args "${DS}" "${SEED}" "${NM}" "${NSEL}" "${TCKPT}")
    eval python "${BASE_DIR}/run_strategy_with_student.py" \
        --strategy operator_distillation \
        --two_stage_first spectral_subgraph \
        --two_stage_second operator_distillation \
        --operator_max_order "${OP_ORDER}" \
        --operator_approximation_method "${OP_APPROX}" \
        ${CA} > "${LOG}" 2>&1
    return $?
}

# ======================== Log Parsing ========================

parse_and_append() {
    local DS=$1 SEED=$2 LEVEL=$3 NM=$4 OP=$5 PART=$6 LOG=$7 DT=$8 STATUS=$9

    local S1T S2T CT ST
    S1T=$(safe_grep "Stage 1 Time:\s*\K[0-9.]+" "${LOG}")
    [ -z "${S1T}" ] && S1T=$(safe_grep "Condensing Time:\s*\K[0-9.]+" "${LOG}")
    [ -z "${S1T}" ] && S1T=$(safe_grep "Condensation completed in\s+\K[0-9.]+" "${LOG}")
    [ -z "${S1T}" ] && S1T="N/A"
    S2T=$(safe_grep "Stage 2 Time:\s*\K[0-9.]+" "${LOG}"); [ -z "${S2T}" ] && S2T="0.0"
    CT=$(safe_grep "Total Condensing:\s*\K[0-9.]+" "${LOG}")
    [ -z "${CT}" ] && CT=$(safe_grep "Condensing Time:\s*\K[0-9.]+" "${LOG}")
    [ -z "${CT}" ] && CT="${S1T}"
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

    echo -e "${GREEN}  [${PART}] T=${TA}% S=${SA}% Gap=${GAP} R=${CR}x Nodes=${NC2}${NC}"
    echo "${DS},${SEED},${LEVEL},${NM},${OP},${PART},${S1T},${S2T},${CT},${ST},${DT},${TA},${SA},${GAP},${CR},${NO},${NC2},${CKL},${HO},${HS},${HD},${EDO},${EDS},${SEO},${SES},${SED},${STATUS}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

# Count experiments
TOTAL_A=0; TOTAL_B=0
for _ in "${DATASETS[@]}"; do for _ in "${SEEDS[@]}"; do
    for _ in "${EXTREME_COMP_LEVELS[@]}"; do for _ in "${NODE_METHODS[@]}"; do TOTAL_A=$((TOTAL_A+1)); done; done
    for _ in "${MID_COMP_LEVELS[@]}"; do for _ in "${NODE_METHODS[@]}"; do for _ in "${OPERATOR_CONFIGS[@]}"; do TOTAL_B=$((TOTAL_B+1)); done; done; done
done; done
TOTAL=$((TOTAL_A + TOTAL_B))

echo ""
echo "=========================================="
echo " Strategy 11: Extreme Compression + Operator Ablation"
echo "=========================================="
echo "Part A: Extreme compression (${EXTREME_COMP_LEVELS[@]}) × node methods × single-stage = ${TOTAL_A}"
echo "Part B: Mid compression (${MID_COMP_LEVELS[@]}) × node methods × operators = ${TOTAL_B}"
echo "Total: ${TOTAL} experiments"
echo "Datasets: ${DATASETS[@]}"
echo "Seeds: ${SEEDS[@]}"
echo "Results: ${RESULTS_DIR}"
echo ""

CURRENT=0

for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        echo -e "\n${YELLOW}=== ${DS} | seed=${SEED} ===${NC}"
        TCKPT=$(get_teacher_ckpt "${DS}" "${SEED}")

        # ===== Part A: Extreme compression, single-stage =====
        for LEVEL in "${EXTREME_COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${DS}" "${LEVEL}")
            [ "${NSEL}" -le 0 ] && continue

            for NM in "${NODE_METHODS[@]}"; do
                CURRENT=$((CURRENT+1))
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] A: ${DS} s=${SEED} c=${LEVEL} n=${NM}${NC}"

                LOG="${RESULTS_DIR}/${DS}_s${SEED}_${LEVEL}_${NM}_none_partA.log"
                T0=$(date +%s)
                run_single_stage "${DS}" "${SEED}" "${NM}" "${NSEL}" "${LOG}" "${TCKPT}"
                ST=$?; T1=$(date +%s); DT=$((T1-T0))

                [ ${ST} -ne 0 ] && echo -e "${RED}[FAIL]${NC}"
                parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${NM}" "none" "A" "${LOG}" "${DT}" "$([ ${ST} -eq 0 ] && echo SUCCESS || echo FAILED)"
            done
        done

        # ===== Part B: Mid compression, with operators =====
        for LEVEL in "${MID_COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${DS}" "${LEVEL}")
            [ "${NSEL}" -le 0 ] && continue

            for NM in "${NODE_METHODS[@]}"; do
                for OP in "${OPERATOR_CONFIGS[@]}"; do
                    CURRENT=$((CURRENT+1))
                    echo -e "${CYAN}[${CURRENT}/${TOTAL}] B: ${DS} s=${SEED} c=${LEVEL} n=${NM} op=${OP}${NC}"

                    LOG="${RESULTS_DIR}/${DS}_s${SEED}_${LEVEL}_${NM}_${OP}_partB.log"
                    T0=$(date +%s)
                    run_two_stage "${DS}" "${SEED}" "${NM}" "${NSEL}" "${OP}" "${LOG}" "${TCKPT}"
                    ST=$?; T1=$(date +%s); DT=$((T1-T0))

                    [ ${ST} -ne 0 ] && echo -e "${RED}[FAIL]${NC}"
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${NM}" "${OP}" "B" "${LOG}" "${DT}" "$([ ${ST} -eq 0 ] && echo SUCCESS || echo FAILED)"
                done
            done
        done
    done
done

echo ""
echo "=========================================="
echo " compare_advanced_strategies11.sh Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  Part A: 극단적 압축(1%,5%,10%)에서 spectral_hetero > random 확인"
echo "  Part B: spectral_hetero + operator(poly/cheby)가 none 대비 개선 확인"
echo "  데이터셋: squirrel, chameleon, actor, cora, citeseer (소규모 제외)"
echo ""
