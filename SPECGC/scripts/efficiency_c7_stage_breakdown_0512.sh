#!/bin/bash
################################################################################
# efficiency_c7_stage_breakdown_0512.sh
#
# §H.6 (Appendix) Stage-별 timing 실측.
#
# Stage breakdown:
#   Stage_NodeSelect_Time    : node selection (spectral_importance: power iter,
#                              spectral_hetero: full-graph eigendecomposition)
#   Stage_EigenSubgraph_Time : eigendecomposition on the selected subgraph
#   Stage_TrainLoop_Time     : 1000-epoch gradient loop wall-clock
#   Stage_TrainLoop_PerEpoch_ms : average per-epoch cost
#
# Datasets (6): squirrel, chameleon, actor, wisconsin, cora, citeseer
# Seeds (1):    42  (representative; the timing is dominated by the algorithm,
#                    not seed-stochastic so single seed is sufficient)
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

SEEDS=(42)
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
RESULTS_DIR="logs/student_test_log/efficiency_c7_stage_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,n_nodes_orig,n_nodes_condensed,"\
"stage_node_select_sec,stage_eigen_subgraph_sec,stage_train_loop_sec,"\
"stage_train_loop_per_epoch_ms,condense_time_sec,student_train_sec,"\
"total_time_sec,peak_gpu_mem_mb,condenser_params,student_acc,status" \
> "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'

get_dataset_config() {
    case "$1" in
        cora)      echo "homo,2708,7,0.05";;
        citeseer)  echo "homo,3327,6,0.05";;
        squirrel)  echo "hetero,5201,5,0.05";;
        chameleon) echo "hetero,2277,5,0.05";;
        actor)     echo "hetero,7600,5,0.05";;
        wisconsin) echo "hetero,251,5,0.10";;
    esac
}

get_extra_split_args() {
    case "$1" in
        cora|citeseer) echo "--override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0";;
        *)             echo "--override_fixed_split 0 --cv_kfold 0";;
    esac
}

ALL_DATASETS=("squirrel" "chameleon" "actor" "wisconsin" "cora" "citeseer")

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
    local DS=$1 SEED=$2

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE N_ORIG N_CLS COMP_LEVEL <<< "${DS_CFG}"
    local SPLIT_ARGS; SPLIT_ARGS=$(get_extra_split_args "${DS}")

    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${COMP_LEVEL}" "${N_CLS}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local LOG="${RESULTS_DIR}/${DS}_s${SEED}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        ${SPLIT_ARGS} \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method spectral_importance \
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
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1 && ST=0 || ST=$?

    local SNS;  SNS=$(safe_grep  "Stage_NodeSelect_Time:\s*\K[0-9.]+"      "${LOG}")
    local SEIG; SEIG=$(safe_grep "Stage_EigenSubgraph_Time:\s*\K[0-9.]+"   "${LOG}")
    local STRL; STRL=$(safe_grep "Stage_TrainLoop_Time:\s*\K[0-9.]+"       "${LOG}")
    local SPEM; SPEM=$(safe_grep "Stage_TrainLoop_PerEpoch_ms:\s*\K[0-9.]+" "${LOG}")
    local CT;   CT=$(safe_grep   "Condensing Time:\s*\K[0-9.]+"            "${LOG}")
    local TT;   TT=$(safe_grep   "Student Train Time:\s*\K[0-9.]+"         "${LOG}")
    local TOT;  TOT=$(safe_grep  "Total Time:\s*\K[0-9.]+"                 "${LOG}")
    local PM;   PM=$(safe_grep   "Peak_GPU_Memory_MB:\s*\K[0-9.]+"         "${LOG}")
    local PC;   PC=$(safe_grep   "Condenser_Params:\s*\K[0-9]+"            "${LOG}")
    local NC2;  NC2=$(safe_grep  "N_nodes_condensed:\s*\K[0-9]+"           "${LOG}")
    local SA;   SA=$(safe_grep   "Best Test Accuracy:\s*\K[0-9.]+"         "${LOG}")
    if [ -n "${SA}" ] && [ "${SA}" != "N/A" ] && \
       (( $(awk "BEGIN {print (${SA}+0 < 1.0)}") )); then
        SA=$(awk "BEGIN {printf \"%.2f\", ${SA} * 100}")
    fi

    local STATUS_STR="SUCCESS"
    if [ ${ST} -ne 0 ]; then
        STATUS_STR="FAILED"
        if grep -qE "CUDA out of memory|OutOfMemoryError" "${LOG}" 2>/dev/null; then
            STATUS_STR="FAILED_OOM"
        fi
    fi

    echo "  -> NS=${SNS}s Eig=${SEIG}s Loop=${STRL}s per_ep=${SPEM}ms cond=${CT}s [${STATUS_STR}]"
    echo "efficiency_c7_stage,${DS},${SEED},${N_ORIG},${NC2},"\
"${SNS},${SEIG},${STRL},${SPEM},${CT},${TT},${TOT},${PM},${PC},${SA},${STATUS_STR}" \
>> "${SUMMARY_FILE}"
}

TOTAL=$(( ${#ALL_DATASETS[@]} * ${#SEEDS[@]} ))

echo ""
echo "============================================================"
echo " §H.6 Stage breakdown measurement"
echo "============================================================"
echo "Datasets: ${ALL_DATASETS[@]}"
echo "Seeds:    ${SEEDS[@]}"
echo "Total:    ${TOTAL} runs"
echo "Results:  ${RESULTS_DIR}/"
echo "============================================================"
echo ""

CURRENT=0
for DS in "${ALL_DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        CURRENT=$((CURRENT+1))
        echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} seed=${SEED}${NC}"
        run_one "${DS}" "${SEED}"
    done
done

echo ""
echo -e "${GREEN}Done. CSV: ${SUMMARY_FILE}${NC}"
