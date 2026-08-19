#!/bin/bash
################################################################################
# compare_advanced_strategies7.sh
#
# 목적:
#   - compare_advanced_strategies6.sh의 문제점 수정 버전
#   - Teacher/Student가 동일한 data split을 사용하도록 통일
#   - Condensation 정합성(integrity) 검증 메트릭 수집
#   - 올바른 log parsing (n_nodes_condensed, quality metrics 등)
#
# 수정된 문제점:
#   1. Data split 불일치: Teacher(StratifiedKFold k=10,f=0) vs Student(PyG fixed)
#      → 둘 다 동일한 cv_kfold/cv_fold_index/split_seed를 사용
#   2. n_nodes_condensed 파싱: 유니코드 화살표(→) 파싱 실패
#      → ASCII '->' 포맷으로 변경 + 개선된 파싱 로직
#   3. Condensation quality 미측정
#      → ClassDist_KL, Homophily 보존, Edge density, Spectral energy 수집
#
# 출력 CSV 컬럼:
#   dataset, seed, compression_level, node_method, operator_cfg,
#   stage1_time, stage2_time, total_condensing_time, student_train_time, total_time,
#   teacher_acc, student_acc, teacher_student_gap_pp,
#   compression_ratio, n_nodes_original, n_nodes_condensed,
#   class_dist_kl, homophily_orig, homophily_syn, homophily_diff,
#   edge_density_orig, edge_density_syn,
#   spectral_energy_orig, spectral_energy_syn, spectral_energy_diff,
#   status
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 설정 ========================

HETEROPHILY_DATASETS=("actor" "squirrel" "chameleon" "wisconsin" "cornell")
HOMOPHILY_DATASETS=("cora" "citeseer" "pubmed")
DATASETS=("${HETEROPHILY_DATASETS[@]}" "${HOMOPHILY_DATASETS[@]}")
SEEDS=(23 42 100 200 300)
GPU_ID=1

COMPRESSION_LEVELS=("0.3" "0.5" "0.7")
NODE_METHODS=("spectral_importance" "degree" "random")
OPERATOR_CONFIGS=("none" "chebyshev_5" "chebyshev_10" "polynomial_5" "polynomial_10")

# ---- Data Split (Teacher와 동일하게 설정) ----
OVERRIDE_FIXED_SPLIT=1
CV_KFOLD=10
CV_FOLD_INDEX=0
SPLIT_SEED=42

# Teacher settings
TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_LOOP=1000
TEACHER_LR=0.01
TEACHER_WD=0.0005

# Spectral Subgraph Sampling
SPECTRAL_ENERGY_RETENTION=0.95
SPECTRAL_N_COMPONENTS=100
SPECTRAL_ENABLE_NODE_SELECTION=1

# Student training
STUDENT_LOOP=3000
STUDENT_LR=0.05
STUDENT_WD=0.0005
STUDENT_HIDDEN=256
STUDENT_MODEL_TYPE="gprgnn"

# 결과 저장
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies7_${TIMESTAMP}"
TEACHER_CACHE_DIR="${RESULTS_DIR}/teacher_cache"
mkdir -p "${RESULTS_DIR}"
mkdir -p "${TEACHER_CACHE_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/compression_ratio_node_operator_ablation.csv"
QUALITY_FILE="${RESULTS_DIR}/condensation_quality.csv"

echo "dataset,seed,compression_level,node_method,operator_cfg,stage1_time,stage2_time,total_condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

# ======================== 색상 ========================
GREEN='\033[0;32m'
RED='\033[0;31m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

print_header() {
    echo ""
    echo "=========================================="
    echo " $1"
    echo "=========================================="
}

print_stage() {
    echo -e "${CYAN}>>> $1${NC}"
}

# ======================== Helper ========================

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

get_spectral_n_selected_nodes() {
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
    if [ "${N_SELECTED}" -lt 10 ]; then
        N_SELECTED=10
    fi
    echo "${N_SELECTED}"
}

parse_operator_cfg() {
    local CFG=$1
    local _APPROX_METHOD _MAX_ORDER
    case "${CFG}" in
        "none")          _APPROX_METHOD=""; _MAX_ORDER=0 ;;
        "chebyshev_5")   _APPROX_METHOD="chebyshev"; _MAX_ORDER=5 ;;
        "chebyshev_10")  _APPROX_METHOD="chebyshev"; _MAX_ORDER=10 ;;
        "polynomial_5")  _APPROX_METHOD="polynomial"; _MAX_ORDER=5 ;;
        "polynomial_10") _APPROX_METHOD="polynomial"; _MAX_ORDER=10 ;;
        *)               _APPROX_METHOD=""; _MAX_ORDER=0 ;;
    esac
    echo "${_APPROX_METHOD} ${_MAX_ORDER}"
}

# ======================== Teacher Training ========================

train_teacher_once() {
    local DATASET=$1
    local SEED=$2

    local TEACHER_CKPT="${TEACHER_CACHE_DIR}/${DATASET}_${TEACHER_MODEL}_seed${SEED}.pt"
    local TEACHER_LOG="${RESULTS_DIR}/${DATASET}_s${SEED}_teacher.log"

    if [ -f "${TEACHER_CKPT}" ]; then
        echo -e "${GREEN}[OK] Teacher checkpoint exists: ${TEACHER_CKPT}${NC}"
        return 0
    fi

    print_stage "Training Teacher (${DATASET}, seed=${SEED}, kfold=${CV_KFOLD}, fold=${CV_FOLD_INDEX})"

    local TEACHER_START TEACHER_END TEACHER_TIME
    TEACHER_START=$(date +%s)

    python "${BASE_DIR}/SimGC_new.py" \
        --dataset "${DATASET}" \
        --seed "${SEED}" \
        --teacher_model "${TEACHER_MODEL}" \
        --nlayers "${TEACHER_NLAYERS}" \
        --dropout "${TEACHER_DROPOUT}" \
        --teacher_hidden "${TEACHER_HIDDEN}" \
        --teacher_model_loop "${TEACHER_LOOP}" \
        --lr_teacher_model "${TEACHER_LR}" \
        --teacher_weight_decay "${TEACHER_WD}" \
        --gpu_id "${GPU_ID}" \
        --force_retrain_teacher 0 \
        --save 1 \
        --save_root "${TEACHER_CACHE_DIR}" \
        --save_tag "cache" \
        --gpr_variant "original" \
        --override_fixed_split "${OVERRIDE_FIXED_SPLIT}" \
        --cv_kfold "${CV_KFOLD}" \
        --cv_fold_index "${CV_FOLD_INDEX}" \
        --split_seed "${SPLIT_SEED}" \
        --teacher_early_stop 1 \
        --teacher_patience 100 \
        > "${TEACHER_LOG}" 2>&1

    local TEACHER_STATUS=$?
    TEACHER_END=$(date +%s)
    TEACHER_TIME=$((TEACHER_END - TEACHER_START))

    if [ ${TEACHER_STATUS} -ne 0 ]; then
        echo -e "${RED}[FAIL] Teacher training failed! (last 30 lines)${NC}"
        tail -n 30 "${TEACHER_LOG}" || true
        return 1
    fi

    local TEACHER_CKPT_FROM_LOG
    TEACHER_CKPT_FROM_LOG=$(grep -oP "ckpt=\K.*\.pt" "${TEACHER_LOG}" | tail -1)

    if [ -z "${TEACHER_CKPT_FROM_LOG}" ] || [ ! -f "${TEACHER_CKPT_FROM_LOG}" ]; then
        TEACHER_CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f -name "${DATASET}_*_${SEED}.pt" 2>/dev/null | sort | tail -1)
        if [ -z "${TEACHER_CKPT_FROM_LOG}" ] || [ ! -f "${TEACHER_CKPT_FROM_LOG}" ]; then
            # Try save_root directory too
            TEACHER_CKPT_FROM_LOG=$(find "${TEACHER_CACHE_DIR}" -type f -name "${DATASET}_*_${SEED}.pt" 2>/dev/null | sort | tail -1)
            if [ -z "${TEACHER_CKPT_FROM_LOG}" ] || [ ! -f "${TEACHER_CKPT_FROM_LOG}" ]; then
                echo -e "${RED}[FAIL] Teacher checkpoint not found${NC}"
                return 1
            fi
        fi
    fi

    cp "${TEACHER_CKPT_FROM_LOG}" "${TEACHER_CKPT}"
    echo -e "${GREEN}[OK] Teacher ready (${TEACHER_TIME}s), cached: ${TEACHER_CKPT}${NC}"
}

# ======================== Runners ========================

build_common_args() {
    local DATASET=$1
    local SEED=$2
    local NODE_METHOD=$3
    local N_SELECTED=$4

    echo "--dataset ${DATASET} \
        --seed ${SEED} \
        --spectral_energy_retention ${SPECTRAL_ENERGY_RETENTION} \
        --spectral_n_components ${SPECTRAL_N_COMPONENTS} \
        --spectral_enable_node_selection ${SPECTRAL_ENABLE_NODE_SELECTION} \
        --spectral_n_selected_nodes ${N_SELECTED} \
        --spectral_node_selection_method ${NODE_METHOD} \
        --teacher_ckpt ${TEACHER_CACHE_DIR}/${DATASET}_${TEACHER_MODEL}_seed${SEED}.pt \
        --teacher_model ${TEACHER_MODEL} \
        --nlayers ${TEACHER_NLAYERS} \
        --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop ${STUDENT_LOOP} \
        --student_lr ${STUDENT_LR} \
        --student_wd ${STUDENT_WD} \
        --student_hidden ${STUDENT_HIDDEN} \
        --student_model_type ${STUDENT_MODEL_TYPE} \
        --cond_epochs 300 \
        --cond_lr 0.01 \
        --lambda_spec 1.0 \
        --lambda_het 0.5 \
        --lambda_kd 0.5 \
        --adj_reconstruction raw \
        --device cuda:${GPU_ID} \
        --override_fixed_split ${OVERRIDE_FIXED_SPLIT} \
        --cv_kfold ${CV_KFOLD} \
        --cv_fold_index ${CV_FOLD_INDEX} \
        --split_seed ${SPLIT_SEED}"
}

run_spectral_node_selection_only() {
    local DATASET=$1
    local SEED=$2
    local LEVEL=$3
    local NODE_METHOD=$4
    local N_SELECTED=$5
    local LOG_FILE=$6

    print_stage "Spectral+NodeSel (${DATASET}, s=${SEED}, comp=${LEVEL}, node=${NODE_METHOD})"

    local COMMON_ARGS
    COMMON_ARGS=$(build_common_args "${DATASET}" "${SEED}" "${NODE_METHOD}" "${N_SELECTED}")

    eval python "${BASE_DIR}/run_strategy_with_student.py" \
        --strategy spectral_subgraph \
        ${COMMON_ARGS} \
        > "${LOG_FILE}" 2>&1

    return $?
}

run_spectral_node_selection_with_operator() {
    local DATASET=$1
    local SEED=$2
    local LEVEL=$3
    local NODE_METHOD=$4
    local N_SELECTED=$5
    local OP_CFG=$6
    local LOG_FILE=$7

    read OP_APPROX OP_ORDER < <(parse_operator_cfg "${OP_CFG}")

    if [ -z "${OP_APPROX}" ] || [ "${OP_ORDER}" -eq 0 ]; then
        run_spectral_node_selection_only "${DATASET}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${N_SELECTED}" "${LOG_FILE}"
        return $?
    fi

    print_stage "Spectral+NodeSel+Op (${DATASET}, s=${SEED}, comp=${LEVEL}, node=${NODE_METHOD}, op=${OP_CFG})"

    local COMMON_ARGS
    COMMON_ARGS=$(build_common_args "${DATASET}" "${SEED}" "${NODE_METHOD}" "${N_SELECTED}")

    eval python "${BASE_DIR}/run_strategy_with_student.py" \
        --strategy operator_distillation \
        --two_stage_first spectral_subgraph \
        --two_stage_second operator_distillation \
        --operator_max_order "${OP_ORDER}" \
        --operator_approximation_method "${OP_APPROX}" \
        ${COMMON_ARGS} \
        > "${LOG_FILE}" 2>&1

    return $?
}

# ======================== Log Parsing (개선) ========================

safe_grep() {
    # grep wrapper that returns empty string instead of failing
    local PATTERN=$1
    local FILE=$2
    grep -oP "${PATTERN}" "${FILE}" 2>/dev/null | tail -1 || echo ""
}

parse_and_append_result() {
    local DATASET=$1
    local SEED=$2
    local LEVEL=$3
    local NODE_METHOD=$4
    local OP_CFG=$5
    local LOG_FILE=$6
    local TOTAL_TIME=$7
    local STATUS_STR=$8

    # ---- Time parsing ----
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

    # ---- Accuracy parsing ----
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

    # ---- Compression parsing (ASCII '->' format) ----
    local COMPRESSION_RATIO N_NODES_ORIG N_NODES_COND
    COMPRESSION_RATIO=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG_FILE}")
    [ -z "${COMPRESSION_RATIO}" ] && COMPRESSION_RATIO="N/A"

    # N_nodes_orig / N_nodes_condensed: use dedicated lines
    N_NODES_ORIG=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG_FILE}")
    if [ -z "${N_NODES_ORIG}" ]; then
        N_NODES_ORIG=$(safe_grep "Graph: n=\K[0-9]+" "${LOG_FILE}")
    fi
    [ -z "${N_NODES_ORIG}" ] && N_NODES_ORIG="N/A"

    N_NODES_COND=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG_FILE}")
    if [ -z "${N_NODES_COND}" ]; then
        # Fallback: parse "Nodes: XXXX -> YYYY" (ASCII arrow)
        local NODES_LINE
        NODES_LINE=$(grep "Nodes:" "${LOG_FILE}" 2>/dev/null | tail -1)
        if [ -n "${NODES_LINE}" ]; then
            N_NODES_COND=$(echo "${NODES_LINE}" | grep -oP -- "->\s*\K[0-9]+" | head -1)
            [ -z "${N_NODES_COND}" ] && N_NODES_COND=$(echo "${NODES_LINE}" | grep -oE "[0-9]+" | tail -1)
        fi
    fi
    [ -z "${N_NODES_COND}" ] && N_NODES_COND="N/A"

    # ---- Quality metrics parsing ----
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

    # ---- Print ----
    echo -e "${GREEN}------------------------------------------------------${NC}"
    echo -e "${GREEN}Result: ${DATASET}, seed=${SEED}, level=${LEVEL}, node=${NODE_METHOD}, op=${OP_CFG}${NC}"
    echo -e "  Condensing:     ${CONDENSING_TIME}s (S1=${STAGE1_TIME}, S2=${STAGE2_TIME})"
    echo -e "  Student Train:  ${STUDENT_TIME}s  |  Total: ${TOTAL_TIME}s"
    echo -e "  Teacher Acc:    ${TEACHER_ACC}%  |  Student Acc: ${STUDENT_ACC}%  |  Gap: ${GAP_PP}pp"
    echo -e "  Compression:    ${COMPRESSION_RATIO}x  |  Nodes: ${N_NODES_ORIG} -> ${N_NODES_COND}"
    echo -e "  ClassDist KL:   ${CLASS_DIST_KL}"
    echo -e "  Homophily:      orig=${HOMO_ORIG}, syn=${HOMO_SYN}, diff=${HOMO_DIFF}"
    echo -e "  Edge Density:   orig=${EDGE_DENS_ORIG}, syn=${EDGE_DENS_SYN}"
    echo -e "  Spectral Energy: orig=${SPEC_ORIG}, syn=${SPEC_SYN}, diff=${SPEC_DIFF}"
    echo -e "${GREEN}------------------------------------------------------${NC}"

    # ---- Append to CSV ----
    echo "${DATASET},${SEED},${LEVEL},${NODE_METHOD},${OP_CFG},${STAGE1_TIME},${STAGE2_TIME},${CONDENSING_TIME},${STUDENT_TIME},${TOTAL_TIME},${TEACHER_ACC},${STUDENT_ACC},${GAP_PP},${COMPRESSION_RATIO},${N_NODES_ORIG},${N_NODES_COND},${CLASS_DIST_KL},${HOMO_ORIG},${HOMO_SYN},${HOMO_DIFF},${EDGE_DENS_ORIG},${EDGE_DENS_SYN},${SPEC_ORIG},${SPEC_SYN},${SPEC_DIFF},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

print_header "Strategy 7: Unified Split + Quality Metrics"
echo "Datasets: ${DATASETS[@]}"
echo "Seeds: ${SEEDS[@]}"
echo "Compression Levels: ${COMPRESSION_LEVELS[@]}"
echo "Node Methods: ${NODE_METHODS[@]}"
echo "Operator Configs: ${OPERATOR_CONFIGS[@]}"
echo "Student Model: ${STUDENT_MODEL_TYPE}"
echo ""
echo "Data Split: override_fixed=${OVERRIDE_FIXED_SPLIT}, kfold=${CV_KFOLD}, fold=${CV_FOLD_INDEX}, split_seed=${SPLIT_SEED}"
echo "Results: ${RESULTS_DIR}"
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

        train_teacher_once "${DATASET}" "${SEED}" || {
            echo -e "${RED}[SKIP] ${DATASET}, seed=${SEED} (teacher failed)${NC}"
            # Write FAILED rows for all combos of this dataset/seed
            for LEVEL in "${COMPRESSION_LEVELS[@]}"; do
                for NODE_METHOD in "${NODE_METHODS[@]}"; do
                    for OP_CFG in "${OPERATOR_CONFIGS[@]}"; do
                        CURRENT=$((CURRENT + 1))
                        echo "${DATASET},${SEED},${LEVEL},${NODE_METHOD},${OP_CFG},N/A,N/A,N/A,N/A,0,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,TEACHER_FAILED" >> "${SUMMARY_FILE}"
                    done
                done
            done
            continue
        }

        for LEVEL in "${COMPRESSION_LEVELS[@]}"; do
            local_n_selected=$(get_spectral_n_selected_nodes "${DATASET}" "${LEVEL}")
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

                    if [ "${OP_CFG}" = "none" ]; then
                        run_spectral_node_selection_only "${DATASET}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${local_n_selected}" "${LOG_FILE}"
                        STATUS=$?
                    else
                        run_spectral_node_selection_with_operator "${DATASET}" "${SEED}" "${LEVEL}" "${NODE_METHOD}" "${local_n_selected}" "${OP_CFG}" "${LOG_FILE}"
                        STATUS=$?
                    fi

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

print_header "compare_advanced_strategies7.sh Complete"
echo "Summary CSV:  ${SUMMARY_FILE}"
echo "Detailed logs: ${RESULTS_DIR}"
echo ""
echo "주요 개선사항:"
echo "  1. Teacher/Student 동일 data split (kfold=${CV_KFOLD}, fold=${CV_FOLD_INDEX}, split_seed=${SPLIT_SEED})"
echo "  2. Condensation quality metrics: ClassDist_KL, Homophily, EdgeDensity, SpectralEnergy"
echo "  3. 개선된 log parsing (ASCII arrow, dedicated N_nodes lines)"
echo ""
