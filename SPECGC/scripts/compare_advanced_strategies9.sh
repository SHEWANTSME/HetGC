#!/bin/bash
################################################################################
# compare_advanced_strategies9.sh
#
# 개선점 (vs strategies8):
#   1. Teacher 학습 강화: epochs 2000, lr 0.005, patience 200,
#      lr scheduler (ReduceLROnPlateau), gradient clipping
#   2. Two-stage에서도 GNN student 사용 (MLP → GPRGNN)
#   3. 동일 compression rate 유지: 0.05, 0.1, 0.3, 0.5
#   4. Teacher ckpt 별도 캐시 (dataset, seed 단위)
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
NODE_METHODS=("spectral_importance" "degree" "random")
OPERATOR_CONFIGS=("none" "chebyshev_5" "polynomial_5")

# ---- Data Split ----
OVERRIDE_FIXED_SPLIT=1
CV_KFOLD=10
CV_FOLD_INDEX=0
SPLIT_SEED=42

# ---- Teacher (개선된 하이퍼파라미터) ----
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

# ---- TGSC Condensation Training ----
COND_EPOCHS=300
COND_LR=0.01
LAMBDA_SPEC=1.0
LAMBDA_HET=0.5
LAMBDA_KD=0.5
ADJ_RECONSTRUCTION="raw"

# ---- Student (모두 GNN) ----
STUDENT_LOOP=3000
STUDENT_LR=0.05
STUDENT_WD=0.0005
STUDENT_HIDDEN=256
STUDENT_MODEL_TYPE="gprgnn"

# ---- 결과 저장 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies9_${TIMESTAMP}"
TEACHER_CACHE_DIR="${RESULTS_DIR}/teacher_cache"
mkdir -p "${RESULTS_DIR}"
mkdir -p "${TEACHER_CACHE_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"

echo "dataset,seed,compression_level,node_method,operator_cfg,stage1_time,stage2_time,total_condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

# ======================== 색상 ========================
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

# ======================== Helper Functions ========================

get_n_nodes() {
    local DATASET=$1
    case "${DATASET}" in
        "cora") echo 2708 ;;
        "citeseer") echo 3327 ;;
        "pubmed") echo 19717 ;;
        "squirrel") echo 5201 ;;
        "chameleon") echo 2277 ;;
        "cornell") echo 183 ;;
        "wisconsin") echo 251 ;;
        "actor") echo 7600 ;;
        *) echo "0" ;;
    esac
}

get_n_selected_nodes() {
    local DATASET=$1
    local LEVEL=$2
    local N_ORIG
    N_ORIG=$(get_n_nodes "${DATASET}")
    if [ "${N_ORIG}" -eq 0 ]; then
        echo "0"
        return
    fi
    local N_SELECTED
    N_SELECTED=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local MIN_NODES=10
    case "${DATASET}" in
        "cora") MIN_NODES=14 ;;
        "citeseer") MIN_NODES=12 ;;
        *) MIN_NODES=10 ;;
    esac
    if [ "${N_SELECTED}" -lt "${MIN_NODES}" ]; then
        N_SELECTED=${MIN_NODES}
    fi
    echo "${N_SELECTED}"
}

parse_operator_cfg() {
    local CFG=$1
    case "${CFG}" in
        "none")          echo "none 0" ;;
        "chebyshev_5")   echo "chebyshev 5" ;;
        "chebyshev_10")  echo "chebyshev 10" ;;
        "polynomial_5")  echo "polynomial 5" ;;
        "polynomial_10") echo "polynomial 10" ;;
        *)               echo "none 0" ;;
    esac
}

safe_grep() {
    local PATTERN=$1
    local FILE=$2
    grep -oP "${PATTERN}" "${FILE}" 2>/dev/null | tail -1 || echo ""
}

get_teacher_ckpt_path() {
    local DATASET=$1
    local SEED=$2
    echo "${TEACHER_CACHE_DIR}/${DATASET}_${TEACHER_MODEL}_seed${SEED}.pt"
}

# ======================== Experiment Runners ========================

build_common_args() {
    local DATASET=$1
    local SEED=$2
    local NODE_METHOD=$3
    local N_SELECTED=$4
    local TEACHER_CKPT=$5

    echo "--dataset ${DATASET} \
        --seed ${SEED} \
        --spectral_energy_retention ${SPECTRAL_ENERGY_RETENTION} \
        --spectral_n_components ${SPECTRAL_N_COMPONENTS} \
        --spectral_enable_node_selection ${SPECTRAL_ENABLE_NODE_SELECTION} \
        --spectral_n_selected_nodes ${N_SELECTED} \
        --spectral_node_selection_method ${NODE_METHOD} \
        --teacher_ckpt ${TEACHER_CKPT} \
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
        --split_seed ${SPLIT_SEED}"
}

run_experiment() {
    local DATASET=$1
    local SEED=$2
    local LEVEL=$3
    local NODE_METHOD=$4
    local N_SELECTED=$5
    local OP_CFG=$6
    local LOG_FILE=$7
    local TEACHER_CKPT=$8

    read -r OP_APPROX OP_ORDER < <(parse_operator_cfg "${OP_CFG}")
    OP_APPROX=${OP_APPROX:-none}
    OP_ORDER=${OP_ORDER:-0}

    local COMMON_ARGS
    COMMON_ARGS=$(build_common_args "${DATASET}" "${SEED}" "${NODE_METHOD}" "${N_SELECTED}" "${TEACHER_CKPT}")

    if [ "${OP_APPROX}" = "none" ] || [ "${OP_ORDER}" -eq 0 ]; then
        # Single-stage: spectral_subgraph only
        eval python "${BASE_DIR}/run_strategy_with_student.py" \
            --strategy spectral_subgraph \
            ${COMMON_ARGS} \
            > "${LOG_FILE}" 2>&1
    else
        # Two-stage: spectral_subgraph → operator_distillation (GNN student)
        eval python "${BASE_DIR}/run_strategy_with_student.py" \
            --strategy operator_distillation \
            --two_stage_first spectral_subgraph \
            --two_stage_second operator_distillation \
            --operator_max_order "${OP_ORDER}" \
            --operator_approximation_method "${OP_APPROX}" \
            ${COMMON_ARGS} \
            > "${LOG_FILE}" 2>&1
    fi

    return $?
}

# ======================== Log Parsing ========================

parse_and_append_result() {
    local DATASET=$1
    local SEED=$2
    local LEVEL=$3
    local NODE_METHOD=$4
    local OP_CFG=$5
    local LOG_FILE=$6
    local TOTAL_TIME=$7
    local STATUS_STR=$8

    # Time
    local STAGE1_TIME STAGE2_TIME CONDENSING_TIME STUDENT_TIME
    STAGE1_TIME=$(safe_grep "Stage 1 Time:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${STAGE1_TIME}" ] && STAGE1_TIME=$(safe_grep "Condensing Time:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${STAGE1_TIME}" ] && STAGE1_TIME=$(safe_grep "Condensation completed in\s+\K[0-9.]+" "${LOG_FILE}")
    [ -z "${STAGE1_TIME}" ] && STAGE1_TIME="N/A"

    STAGE2_TIME=$(safe_grep "Stage 2 Time:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${STAGE2_TIME}" ] && STAGE2_TIME="0.0"

    CONDENSING_TIME=$(safe_grep "Total Condensing:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${CONDENSING_TIME}" ] && CONDENSING_TIME=$(safe_grep "Condensing Time:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${CONDENSING_TIME}" ] && CONDENSING_TIME="${STAGE1_TIME}"

    STUDENT_TIME=$(safe_grep "Student Train Time:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${STUDENT_TIME}" ] && STUDENT_TIME="N/A"

    # Accuracy
    local STUDENT_ACC TEACHER_ACC GAP_PP
    STUDENT_ACC=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG_FILE}")
    if [ -n "${STUDENT_ACC}" ] && [[ "${STUDENT_ACC}" =~ ^[0-9]+\.?[0-9]*$ ]]; then
        if (( $(awk "BEGIN {print (${STUDENT_ACC} < 1.0)}") )); then
            STUDENT_ACC=$(awk "BEGIN {printf \"%.2f\", ${STUDENT_ACC} * 100}")
        fi
    else
        STUDENT_ACC="N/A"
    fi

    TEACHER_ACC=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG_FILE}")
    if [ -n "${TEACHER_ACC}" ] && [[ "${TEACHER_ACC}" =~ ^[0-9]+\.?[0-9]*$ ]]; then
        if (( $(awk "BEGIN {print (${TEACHER_ACC} < 1.0)}") )); then
            TEACHER_ACC=$(awk "BEGIN {printf \"%.2f\", ${TEACHER_ACC} * 100}")
        fi
    else
        TEACHER_ACC="N/A"
    fi

    GAP_PP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG_FILE}")
    [ -z "${GAP_PP}" ] && GAP_PP="N/A"

    # Compression
    local COMPRESSION_RATIO N_NODES_ORIG N_NODES_COND
    COMPRESSION_RATIO=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${COMPRESSION_RATIO}" ] && COMPRESSION_RATIO="N/A"

    N_NODES_ORIG=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG_FILE}")
    [ -z "${N_NODES_ORIG}" ] && N_NODES_ORIG=$(safe_grep "Graph: n=\K[0-9]+" "${LOG_FILE}")
    [ -z "${N_NODES_ORIG}" ] && N_NODES_ORIG="N/A"

    N_NODES_COND=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG_FILE}")
    [ -z "${N_NODES_COND}" ] && N_NODES_COND="N/A"

    # Quality metrics
    local CLASS_DIST_KL HOMO_ORIG HOMO_SYN HOMO_DIFF
    local EDGE_DENS_ORIG EDGE_DENS_SYN
    local SPEC_ORIG SPEC_SYN SPEC_DIFF

    CLASS_DIST_KL=$(safe_grep "ClassDist_KL:\s*\K-?[0-9.]+" "${LOG_FILE}")
    [ -z "${CLASS_DIST_KL}" ] && CLASS_DIST_KL="N/A"
    HOMO_ORIG=$(safe_grep "Homophily_orig:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${HOMO_ORIG}" ] && HOMO_ORIG="N/A"
    HOMO_SYN=$(safe_grep "Homophily_syn:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${HOMO_SYN}" ] && HOMO_SYN="N/A"
    HOMO_DIFF=$(safe_grep "Homophily_diff:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${HOMO_DIFF}" ] && HOMO_DIFF="N/A"
    EDGE_DENS_ORIG=$(safe_grep "EdgeDensity_orig:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${EDGE_DENS_ORIG}" ] && EDGE_DENS_ORIG="N/A"
    EDGE_DENS_SYN=$(safe_grep "EdgeDensity_syn:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${EDGE_DENS_SYN}" ] && EDGE_DENS_SYN="N/A"
    SPEC_ORIG=$(safe_grep "SpectralEnergy_orig:\s*\K-?[0-9.]+" "${LOG_FILE}")
    [ -z "${SPEC_ORIG}" ] && SPEC_ORIG="N/A"
    SPEC_SYN=$(safe_grep "SpectralEnergy_syn:\s*\K-?[0-9.]+" "${LOG_FILE}")
    [ -z "${SPEC_SYN}" ] && SPEC_SYN="N/A"
    SPEC_DIFF=$(safe_grep "SpectralEnergy_diff:\s*\K-?[0-9.]+" "${LOG_FILE}")
    [ -z "${SPEC_DIFF}" ] && SPEC_DIFF="N/A"

    echo -e "${GREEN}  Result: Teacher=${TEACHER_ACC}% Student=${STUDENT_ACC}% Gap=${GAP_PP}pp Ratio=${COMPRESSION_RATIO}x${NC}"

    echo "${DATASET},${SEED},${LEVEL},${NODE_METHOD},${OP_CFG},${STAGE1_TIME},${STAGE2_TIME},${CONDENSING_TIME},${STUDENT_TIME},${TOTAL_TIME},${TEACHER_ACC},${STUDENT_ACC},${GAP_PP},${COMPRESSION_RATIO},${N_NODES_ORIG},${N_NODES_COND},${CLASS_DIST_KL},${HOMO_ORIG},${HOMO_SYN},${HOMO_DIFF},${EDGE_DENS_ORIG},${EDGE_DENS_SYN},${SPEC_ORIG},${SPEC_SYN},${SPEC_DIFF},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

echo ""
echo "=========================================="
echo " Strategy 9: Improved Teacher + GNN Student"
echo "=========================================="
echo "Datasets:          ${DATASETS[@]}"
echo "Seeds:             ${SEEDS[@]}"
echo "Compression:       ${COMPRESSION_LEVELS[@]}"
echo "Node Methods:      ${NODE_METHODS[@]}"
echo "Operator Configs:  ${OPERATOR_CONFIGS[@]}"
echo ""
echo "Teacher:  ${TEACHER_MODEL} variant=${TEACHER_VARIANT}"
echo "          epochs=${TEACHER_EPOCHS} lr=${TEACHER_LR} wd=${TEACHER_WD}"
echo "          patience=${TEACHER_PATIENCE} grad_clip=${TEACHER_GRAD_CLIP}"
echo "Student:  ${STUDENT_MODEL_TYPE} (GNN for all configs)"
echo "TGSC:     cond_epochs=${COND_EPOCHS} adj_recon=${ADJ_RECONSTRUCTION}"
echo ""
echo "Data Split: kfold=${CV_KFOLD}, fold=${CV_FOLD_INDEX}, split_seed=${SPLIT_SEED}"
echo "Results:    ${RESULTS_DIR}"
echo ""

TOTAL_EXPS=0
for DATASET in "${DATASETS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    for LEVEL in "${COMPRESSION_LEVELS[@]}"; do
      for NODE_METHOD in "${NODE_METHODS[@]}"; do
        for OP_CFG in "${OPERATOR_CONFIGS[@]}"; do
          TOTAL_EXPS=$((TOTAL_EXPS + 1))
        done
      done
    done
  done
done

echo "Total experiments: ${TOTAL_EXPS}"
echo ""

CURRENT=0

for DATASET in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        echo ""
        echo -e "${YELLOW}=================================================${NC}"
        echo -e "${YELLOW}Dataset: ${DATASET} | Seed: ${SEED}${NC}"
        echo -e "${YELLOW}=================================================${NC}"

        TEACHER_CKPT=$(get_teacher_ckpt_path "${DATASET}" "${SEED}")

        for LEVEL in "${COMPRESSION_LEVELS[@]}"; do
            local_n_selected=$(get_n_selected_nodes "${DATASET}" "${LEVEL}")
            if [ "${local_n_selected}" -le 0 ]; then
                echo -e "${RED}[SKIP] Invalid n_selected for ${DATASET}, level=${LEVEL}${NC}"
                continue
            fi

            for NODE_METHOD in "${NODE_METHODS[@]}"; do
                for OP_CFG in "${OPERATOR_CONFIGS[@]}"; do
                    CURRENT=$((CURRENT + 1))
                    echo ""
                    echo -e "${CYAN}--- [${CURRENT}/${TOTAL_EXPS}] ${DATASET} s=${SEED} comp=${LEVEL} node=${NODE_METHOD} op=${OP_CFG} ---${NC}"

                    LOG_TAG="${DATASET}_s${SEED}_${LEVEL}_${NODE_METHOD}_${OP_CFG}"
                    LOG_FILE="${RESULTS_DIR}/${LOG_TAG}.log"

                    EXP_START=$(date +%s)

                    run_experiment "${DATASET}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${local_n_selected}" "${OP_CFG}" "${LOG_FILE}" "${TEACHER_CKPT}"
                    STATUS=$?

                    EXP_END=$(date +%s)
                    EXP_TOTAL=$((EXP_END - EXP_START))

                    if [ ${STATUS} -ne 0 ]; then
                        echo -e "${RED}[FAIL] See ${LOG_FILE}${NC}"
                        parse_and_append_result "${DATASET}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${OP_CFG}" "${LOG_FILE}" "${EXP_TOTAL}" "FAILED"
                    else
                        parse_and_append_result "${DATASET}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${OP_CFG}" "${LOG_FILE}" "${EXP_TOTAL}" "SUCCESS"
                    fi
                done
            done
        done
    done
done

echo ""
echo "=========================================="
echo " compare_advanced_strategies9.sh Complete"
echo "=========================================="
echo "Summary CSV: ${SUMMARY_FILE}"
echo "Logs:        ${RESULTS_DIR}"
echo ""
echo "vs strategies8 개선사항:"
echo "  1. Teacher: epochs ${TEACHER_EPOCHS}, lr ${TEACHER_LR}, patience ${TEACHER_PATIENCE},"
echo "     ReduceLROnPlateau scheduler, grad_clip ${TEACHER_GRAD_CLIP}"
echo "  2. Student: 모든 config에서 GNN (${STUDENT_MODEL_TYPE}) 사용 (MLP 제거)"
echo "  3. Teacher param groups: propagation params에 weight decay 0"
echo ""
