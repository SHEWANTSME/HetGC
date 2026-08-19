#!/bin/bash
################################################################################
# ablation_b1_spec_weights_0505.sh
#
# Spec loss internal weight ablation (B-1)
#   Inside L_spec = MSE(Tr(L^2)) + w_tr3 * MSE(Tr(L^3)) + w_frob * MSE(||L||_F)
# Sweep:
#   w_tr3  ∈ {0.0, 0.3, 0.5, 1.0}
#   w_frob ∈ {0.0, 0.1, 0.3, 0.5}
# Datasets: cora (homo) + squirrel (hetero)
# Fixed: loss_combo=spec_het, node=spectral_importance, comp=0.05, seeds=5
# Total: 2 × 16 × 5 = 160 runs
#
# Defaults (paper) are w_tr3=0.5, w_frob=0.3.
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

SEEDS=(42 100 200 300 400)
GPU_ID=${GPU_ID:-0}

COND_EPOCHS=1000
COND_LR=0.01
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
USE_SPARSE=1

STUDENT_MODEL_TYPE="gprgnn"
STUDENT_LR=0.01
STUDENT_WD=0.0005
STUDENT_LOOP=3000

GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/ablation_b1_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,w_tr3,w_frob,loss_combo,node_method,"\
"student_model_type,student_lr,student_wd,n_nodes_selected,use_sparse_adj,split_type,"\
"teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,"\
"n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'

get_dataset_config() {
    case "$1" in
        cora)     echo "homo,2708,7";;
        squirrel) echo "hetero,5201,5";;
    esac
}

get_split_type() {
    case "$1" in
        cora)     echo "planetoid_fixed";;
        squirrel) echo "geomgcn_split0";;
    esac
}

get_extra_split_args() {
    case "$1" in
        cora)     echo "--override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0";;
        squirrel) echo "--override_fixed_split 0 --cv_kfold 0";;
    esac
}

ALL_DATASETS=("cora" "squirrel")
COMP_LEVEL=0.05
NODE_METHOD="spectral_importance"

W_TR3_GRID=(0.0 0.3 0.5 1.0)
W_FROB_GRID=(0.0 0.1 0.3 0.5)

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
    local DS=$1 SEED=$2 W_TR3=$3 W_FROB=$4

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE N_ORIG N_CLS <<< "${DS_CFG}"
    local SPLIT_T; SPLIT_T=$(get_split_type "${DS}")
    local SPLIT_ARGS; SPLIT_ARGS=$(get_extra_split_args "${DS}")

    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${COMP_LEVEL}" "${N_CLS}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local TAG="wtr3_${W_TR3}_wfrob_${W_FROB}"
    local LOG="${RESULTS_DIR}/${DS}_s${SEED}_${TAG}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        ${SPLIT_ARGS} \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NODE_METHOD}" \
        --spectral_use_sparse_adj "${USE_SPARSE}" \
        --bypass_spectral_reconstruction 0 \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model GPRGNN \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_model_type "${STUDENT_MODEL_TYPE}" \
        --student_loop ${STUDENT_LOOP} \
        --student_lr ${STUDENT_LR} --student_wd ${STUDENT_WD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec 1.0 --lambda_het 1.0 --lambda_kd 0.0 \
        --w_tr3 "${W_TR3}" --w_frob "${W_FROB}" \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1 && ST=0 || ST=$?

    local SA; SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    local TA; TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    local GAP; GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
    local CR; CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG}")
    local NO; NO=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG}")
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
    elif [ -n "${SA}" ] && [ "${SA}" != "N/A" ] && \
         (( $(awk "BEGIN {print (${SA}+0 < 5.0)}") )); then
        STATUS_STR="FAILED_COLLAPSE"
    fi

    echo "  -> T=${TA}% S=${SA}% [${STATUS_STR}]"
    echo "ablation_b1,${DS},${SEED},${COMP_LEVEL},${W_TR3},${W_FROB},spec_het,${NODE_METHOD},"\
"${STUDENT_MODEL_TYPE},${STUDENT_LR},${STUDENT_WD},${NSEL},"\
"${USE_SPARSE},${SPLIT_T},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

TOTAL=$(( ${#ALL_DATASETS[@]} * ${#W_TR3_GRID[@]} * ${#W_FROB_GRID[@]} * ${#SEEDS[@]} ))

echo ""
echo "============================================================"
echo " B-1 Ablation — Spec Loss Internal Weights (w_tr3, w_frob)"
echo "============================================================"
echo "Datasets:     ${ALL_DATASETS[@]}"
echo "w_tr3 grid:   ${W_TR3_GRID[@]}"
echo "w_frob grid:  ${W_FROB_GRID[@]}"
echo "Comp:         ${COMP_LEVEL}"
echo "Node method:  ${NODE_METHOD}"
echo "Loss combo:   spec_het (lambda_spec=1, lambda_het=1, lambda_kd=0)"
echo "Seeds:        ${SEEDS[@]}"
echo "Total:        ${TOTAL} experiments"
echo "Results:      ${RESULTS_DIR}/"
echo "============================================================"

echo ""
echo " [Step 0] Teacher Checkpoint Verification"
CKPT_OK=0; CKPT_MISS=0
for DS in "${ALL_DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        if [ -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
            CKPT_OK=$((CKPT_OK+1))
        else
            echo -e "${RED}[Missing] ${DS} seed=${SEED}${NC}"
            CKPT_MISS=$((CKPT_MISS+1))
        fi
    done
done
echo -e "${GREEN}Checkpoints: ${CKPT_OK} OK, ${CKPT_MISS} missing${NC}"
echo ""

if [ ${CKPT_MISS} -gt 0 ]; then
    echo -e "${RED}ERROR: missing teacher checkpoints. Aborting.${NC}"
    exit 1
fi

CURRENT=0
for DS in "${ALL_DATASETS[@]}"; do
    for W_TR3 in "${W_TR3_GRID[@]}"; do
        for W_FROB in "${W_FROB_GRID[@]}"; do
            for SEED in "${SEEDS[@]}"; do
                CURRENT=$((CURRENT+1))
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} w_tr3=${W_TR3} w_frob=${W_FROB}${NC}"
                run_one "${DS}" "${SEED}" "${W_TR3}" "${W_FROB}"
            done
        done
    done
done

echo ""
echo -e "${GREEN}Done. CSV: ${SUMMARY_FILE}${NC}"
