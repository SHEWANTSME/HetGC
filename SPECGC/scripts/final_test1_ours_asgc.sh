#!/bin/bash
################################################################################
# final_test1_ours_asgc.sh
#
# [Table 1 / Main Results — Ours + ASGC student, same grid as final_test1_ours_0421]
#
# Datasets (6):
#   homophily : cora, citeseer              (Planetoid fixed split)
#   heterophily: squirrel, actor, chameleon, wisconsin (geom-gcn split 0)
#
# Loss combos (5): raw_subgraph, dm_only, het_only, spec_only, spec_het
# Node methods(2): random, spectral_importance
# Seeds (5)     : 42, 100, 200, 300, 400
# Comp rates    :
#   regular   : 0.01, 0.05, 0.10
#   wisconsin : 0.05, 0.10, 0.20
#
# Total: (5 × 3 + 1 × 3) × 5 × 2 × 5 = 900 runs
#
# Note: GraphSlim Table-1 baseline currently supports --eval_model up to GPRGNN
# (config.py). Baseline+ASGC eval would need an ASGC evaluator in GraphSlim;
# use final_test1_baseline_0421.sh (GPRGNN) for baseline columns until then.
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

SEEDS=(42 100 200 300 400)
GPU_ID=1

COND_EPOCHS=1000
COND_LR=0.01
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
USE_SPARSE=1

STUDENT_MODEL_TYPE="asgc"
STUDENT_LR=0.01
STUDENT_WD=0.0005
STUDENT_LOOP=3000

GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/final_test1_ours_asgc_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,loss_combo,lambda_spec,lambda_het,lambda_kd,bypass_spectral,"\
"dataset_type,node_method,student_model_type,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,split_type,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'

get_dataset_config() {
    case "$1" in
        cora)      echo "homo,2708,7";;
        citeseer)  echo "homo,3327,6";;
        squirrel)  echo "hetero,5201,5";;
        actor)     echo "hetero,7600,5";;
        chameleon) echo "hetero,2277,5";;
        wisconsin) echo "hetero,251,5";;
    esac
}

get_comp_rates() {
    case "$1" in
        wisconsin) echo "0.05 0.10 0.20";;
        *)         echo "0.01 0.05 0.10";;
    esac
}

get_split_type() {
    case "$1" in
        cora|citeseer) echo "planetoid_fixed";;
        *)             echo "geomgcn_split0";;
    esac
}

NODE_METHODS=("random" "spectral_importance")

LOSS_CONFIGS=(
    "0.0 0.0 0.0 1 raw_subgraph"
    "0.0 0.0 0.0 0 dm_only"
    "0.0 1.0 0.0 0 het_only"
    "1.0 0.0 0.0 0 spec_only"
    "1.0 1.0 0.0 0 spec_het"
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
    local PHASE=$1 DS=$2 SEED=$3 COMP_LEVEL=$4 LSPEC=$5 LHET=$6 LKD=$7 BYPASS=$8 LLABEL=$9 NM=${10}

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE N_ORIG N_CLS <<< "${DS_CFG}"
    local SPLIT_T; SPLIT_T=$(get_split_type "${DS}")

    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${COMP_LEVEL}" "${N_CLS}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local LOG="${RESULTS_DIR}/${PHASE}_${DS}_s${SEED}_${LLABEL}_${NM}_c${COMP_LEVEL}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --override_fixed_split 0 --cv_kfold 0 \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --spectral_use_sparse_adj "${USE_SPARSE}" \
        --bypass_spectral_reconstruction "${BYPASS}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model GPRGNN \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_model_type "${STUDENT_MODEL_TYPE}" \
        --student_loop ${STUDENT_LOOP} \
        --student_lr ${STUDENT_LR} --student_wd ${STUDENT_WD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LKD} \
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

    echo "  -> T=${TA}% S=${SA}% gap=${GAP}pp [${STATUS_STR}]"
    echo "${PHASE},${DS},${SEED},${COMP_LEVEL},${LLABEL},${LSPEC},${LHET},${LKD},${BYPASS},"\
"${DSTYPE},${NM},${STUDENT_MODEL_TYPE},${STUDENT_LR},${STUDENT_WD},${NSEL},"\
"${USE_SPARSE},${SPLIT_T},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

DATASETS=("cora" "citeseer" "squirrel" "actor" "chameleon" "wisconsin")

TOTAL=0
for DS in "${DATASETS[@]}"; do
    RATES=$(get_comp_rates "${DS}")
    for RR in ${RATES}; do
        for LC in "${LOSS_CONFIGS[@]}"; do
            for NM in "${NODE_METHODS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    TOTAL=$((TOTAL+1))
                done
            done
        done
    done
done

echo ""
echo "============================================================"
echo " FINAL Test 1 — Ours + ASGC student (same grid as Table 1)"
echo "============================================================"
echo "Datasets:     ${DATASETS[@]}"
echo "Loss combos:  raw_subgraph, dm_only, het_only, spec_only, spec_het"
echo "Node methods: ${NODE_METHODS[@]}"
echo "Seeds:        ${SEEDS[@]}"
echo "Student:      ${STUDENT_MODEL_TYPE} (lr=${STUDENT_LR}, wd=${STUDENT_WD})"
echo "Total:        ${TOTAL} experiments"
echo "Results:      ${RESULTS_DIR}/"
echo "============================================================"

echo ""
echo " [Step 0] Teacher Checkpoint Verification"
CKPT_OK=0; CKPT_MISS=0
for DS in "${DATASETS[@]}"; do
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

CURRENT=0
for DS in "${DATASETS[@]}"; do
    RATES=$(get_comp_rates "${DS}")
    for CL in ${RATES}; do
        for LC in "${LOSS_CONFIGS[@]}"; do
            read -r LSPEC LHET LKD BYPASS LLABEL <<< "${LC}"
            for NM in "${NODE_METHODS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    CURRENT=$((CURRENT+1))
                    echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} c=${CL} s=${SEED} loss=${LLABEL} method=${NM}${NC}"
                    if [ ! -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
                        echo "  -> [SKIP] checkpoint missing"
                        continue
                    fi
                    run_one "M" "${DS}" "${SEED}" "${CL}" "${LSPEC}" "${LHET}" "${LKD}" "${BYPASS}" "${LLABEL}" "${NM}"
                done
            done
        done
    done
done

SUCCESS_CNT=$(grep -c ",SUCCESS$" "${SUMMARY_FILE}" || echo 0)
FAILED_CNT=$(grep -cE ",FAILED" "${SUMMARY_FILE}" || echo 0)

echo ""
echo "============================================================"
echo " FINAL Test 1 Ours (ASGC student) Complete"
echo "============================================================"
echo "Results CSV: ${SUMMARY_FILE}"
echo "  SUCCESS: ${SUCCESS_CNT}"
echo "  FAILED:  ${FAILED_CNT}"
