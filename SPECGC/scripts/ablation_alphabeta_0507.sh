#!/bin/bash
################################################################################
# ablation_alphabeta_0507.sh
#
# spectral_hetero score function α/β ablation (ch3.3.2 / §4.2.1 supporting).
#   score = α·imp_low + (1-α-β)·imp_high + β·cross_degree
#   α ∈ {0.1, 0.3, 0.5}     β ∈ {0.2, 0.4, 0.6}
#   Skip (α=0.5, β=0.6) since 1-α-β = -0.1 (high_importance weight invalid).
#   datasets: cora (homo, sanity), actor (hetero, where spec_hetero shines)
#   fixed: spec_het loss combo, comp=0.05, 5 seeds
#   default config (paper) is α=0.3, β=0.4.
#
# Total: 8 valid (α,β) × 2 datasets × 5 seeds = 80 runs
################################################################################

set -e

# Activate pyenv myenv (required for torch_geometric etc.)
export PYENV_ROOT="${PYENV_ROOT:-$HOME/.pyenv}"
export PATH="${PYENV_ROOT}/bin:${PATH}"
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)" 2>/dev/null || true
pyenv activate myenv 2>/dev/null || true

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

SEEDS=(42 100 200 300 400)
GPU_ID=${GPU_ID:-0}

COND_EPOCHS=1000
COND_LR=0.01
USE_SPARSE=1

STUDENT_MODEL_TYPE="gprgnn"
STUDENT_LR=0.01
STUDENT_WD=0.0005
STUDENT_LOOP=3000

GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/ablation_alphabeta_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,alpha,beta,loss_combo,node_method,"\
"student_model_type,n_nodes_selected,split_type,teacher_acc,student_acc,"\
"teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'

get_dataset_config() {
    case "$1" in
        cora)  echo "homo,2708,7";;
        actor) echo "hetero,7600,5";;
    esac
}

get_extra_split_args() {
    case "$1" in
        cora)  echo "--override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0";;
        actor) echo "--override_fixed_split 0 --cv_kfold 0";;
    esac
}

DATASETS=("cora" "actor")
COMP_LEVEL=0.05
NODE_METHOD="spectral_hetero"

# (α, β) pairs — skip invalid 0.5,0.6 (1-α-β<0).
AB_PAIRS=(
    "0.1 0.2"
    "0.1 0.4"
    "0.1 0.6"
    "0.3 0.2"
    "0.3 0.4"
    "0.3 0.6"
    "0.5 0.2"
    "0.5 0.4"
)

get_n_selected() {
    local N_ORIG=$1 LEVEL=$2 N_CLS=$3
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

run_one() {
    local DS=$1 SEED=$2 ALPHA=$3 BETA=$4

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE N_ORIG N_CLS <<< "${DS_CFG}"
    local SPLIT_ARGS; SPLIT_ARGS=$(get_extra_split_args "${DS}")
    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${COMP_LEVEL}" "${N_CLS}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local LOG="${RESULTS_DIR}/${DS}_s${SEED}_a${ALPHA}_b${BETA}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        ${SPLIT_ARGS} \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NODE_METHOD}" \
        --spectral_use_sparse_adj "${USE_SPARSE}" \
        --bypass_spectral_reconstruction 0 \
        --spectral_hetero_alpha "${ALPHA}" \
        --spectral_hetero_beta  "${BETA}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model GPRGNN \
        --nlayers 2 --dropout 0.5 --teacher_hidden 64 \
        --student_model_type "${STUDENT_MODEL_TYPE}" \
        --student_loop ${STUDENT_LOOP} \
        --student_lr ${STUDENT_LR} --student_wd ${STUDENT_WD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec 1.0 --lambda_het 1.0 --lambda_kd 0.0 \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1 && ST=0 || ST=$?

    local SA; SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    local TA; TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    local GAP; GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
    local CR; CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG}")
    local NC2; NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG}")

    for V in SA TA; do
        eval "_V=\${$V}"
        if [ -n "${_V}" ] && [ "${_V}" != "N/A" ] && \
           (( $(awk "BEGIN {print (${_V}+0 < 1.0)}") )); then
            eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
        fi
    done

    local STATUS_STR="SUCCESS"
    if [ ${ST} -ne 0 ]; then
        STATUS_STR="FAILED"
        if grep -qE "CUDA out of memory|OutOfMemoryError" "${LOG}" 2>/dev/null; then
            STATUS_STR="FAILED_OOM"
        fi
    fi

    echo "  -> T=${TA}% S=${SA}% [${STATUS_STR}]"
    echo "ablation_alphabeta,${DS},${SEED},${COMP_LEVEL},${ALPHA},${BETA},spec_het,${NODE_METHOD},"\
"${STUDENT_MODEL_TYPE},${NSEL},auto,${TA},${SA},${GAP},${CR},${N_ORIG},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

TOTAL=$(( ${#DATASETS[@]} * ${#AB_PAIRS[@]} * ${#SEEDS[@]} ))

echo "============================================================"
echo " spectral_hetero α/β Ablation (ch3.3.2 supporting)"
echo "============================================================"
echo "Datasets:  ${DATASETS[@]}"
echo "(α,β):     ${AB_PAIRS[@]}"
echo "seeds:     ${SEEDS[@]}"
echo "Total:     ${TOTAL} runs    Results: ${RESULTS_DIR}/"
echo "============================================================"

CURRENT=0
for DS in "${DATASETS[@]}"; do
    for AB in "${AB_PAIRS[@]}"; do
        read -r ALPHA BETA <<< "${AB}"
        for SEED in "${SEEDS[@]}"; do
            CURRENT=$((CURRENT+1))
            echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} α=${ALPHA} β=${BETA} s=${SEED}${NC}"
            run_one "${DS}" "${SEED}" "${ALPHA}" "${BETA}"
        done
    done
done

echo -e "${GREEN}Done. CSV: ${SUMMARY_FILE}${NC}"
