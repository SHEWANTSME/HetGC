#!/bin/bash
################################################################################
# final_test6_recent_baseline_gprgnn_0528.sh
#
# [Defense feedback: Recent GC baseline + GPRGNN eval]
#   - Adds SGDD (Yang 2023), SFGC (Zheng 2023), GCDM (Liu 2022) to Table 1.
#
# Datasets (6):
#   homophily  : cora, citeseer
#   heterophily: squirrel, actor, chameleon, wisconsin
#
# Methods (3): sgdd, sfgc, gcdm
# Seeds (5)  : 42, 100, 200, 300, 400
# Comp rates :
#   cora/citeseer/squirrel/actor/chameleon : 0.01, 0.05, 0.10
#   wisconsin (n=251, small)                : 0.05, 0.10, 0.20
#
# Total: (5 + 1) × 3 × 3 × 5 = 270 runs
################################################################################

set -e

GRAPHSLIM_DIR="/workspaces/SPEC_GC_KJH97/GraphSlim"
VENV="/workspaces/SPEC_GC_KJH97/graphslim_env"

source "${VENV}/bin/activate"
cd "${GRAPHSLIM_DIR}"

METHODS=("sgdd" "gcdm") # "sfgc" removed due to low performance
SEEDS=(42 100 200 300 400)
GPU_ID=0

HIDDEN=256
NLAYERS=2
LR=0.01
WD=0.0005
EPOCHS=500

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="/workspaces/SPEC_GC_KJH97/SPECGC/logs/student_test_log/final_test6_recent_baseline_gprgnn_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"
SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,method,reduction_rate,seed,n_nodes_reduced,test_acc_mean,test_acc_std,condense_time_sec,total_time_sec,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; CYAN='\033[0;36m'; NC='\033[0m'

get_comp_rates() {
    case "$1" in
        wisconsin) echo "0.05 0.10 0.20";;
        *)         echo "0.01 0.05 0.10";;
    esac
}

DATASETS=("actor" "chameleon" "wisconsin") # "squirrel"  "cora" "citeseer" removed -> done already

TOTAL=0
for DS in "${DATASETS[@]}"; do
    RATES=$(get_comp_rates "${DS}")
    for RR in ${RATES}; do
        for METHOD in "${METHODS[@]}"; do
            for SEED in "${SEEDS[@]}"; do
                TOTAL=$((TOTAL+1))
            done
        done
    done
done

echo ""
echo "============================================================"
echo " FINAL Test 6 — Recent Baselines (SGDD/SFGC/GCDM) + GPRGNN eval"
echo "============================================================"
echo "Datasets: ${DATASETS[@]}"
echo "Methods:  ${METHODS[@]}"
echo "Seeds:    ${SEEDS[@]}"
echo "Eval:     GPRGNN (hidden=${HIDDEN}, K=${NLAYERS})"
echo "Total:    ${TOTAL} runs"
echo "Results:  ${SUMMARY_FILE}"
echo "============================================================"

CURRENT=0
for DS in "${DATASETS[@]}"; do
    RATES=$(get_comp_rates "${DS}")
    for RR in ${RATES}; do
        for METHOD in "${METHODS[@]}"; do
            for SEED in "${SEEDS[@]}"; do
                CURRENT=$((CURRENT+1))
                LOG="${RESULTS_DIR}/${DS}_${METHOD}_r${RR}_s${SEED}.log"
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} ${METHOD} r=${RR} s=${SEED}${NC}"

                START_TIME=$(date +%s)
                python graphslim/train_all.py \
                    -D "${DS}" -M "${METHOD}" -R "${RR}" -S "${SEED}" \
                    -G "${GPU_ID}" -V \
                    --split fixed --eval_model GPRGNN \
                    --hidden ${HIDDEN} --nlayers ${NLAYERS} \
                    --lr ${LR} --weight_decay ${WD} --epochs ${EPOCHS} \
                    > "${LOG}" 2>&1
                ST=$?
                END_TIME=$(date +%s)
                TOTAL_TIME=$((END_TIME - START_TIME))

                ACC_LINE=$(grep -oP "Test Mean Accuracy:\s*\K[0-9.]+\s*\+/-\s*[0-9.]+" "${LOG}" 2>/dev/null | tail -1)
                ACC_MEAN=$(echo "${ACC_LINE}" | awk '{print $1}')
                ACC_STD=$(echo "${ACC_LINE}" | awk '{print $3}')
                N_REDUCED=$(grep -oP "actual reduced size:\K[0-9]+" "${LOG}" 2>/dev/null | tail -1)
                CONDENSE_TIME=$(grep -oP "^Function Time:\s*\K[0-9.]+(?= s$)" "${LOG}" 2>/dev/null | head -1)
                [ -z "${ACC_MEAN}" ] && ACC_MEAN="N/A"
                [ -z "${ACC_STD}" ] && ACC_STD="N/A"
                [ -z "${N_REDUCED}" ] && N_REDUCED="N/A"
                [ -z "${CONDENSE_TIME}" ] && CONDENSE_TIME="N/A"

                STATUS="SUCCESS"; [ ${ST} -ne 0 ] && STATUS="FAILED"
                echo "    -> acc=${ACC_MEAN}+/-${ACC_STD}% n=${N_REDUCED} cond=${CONDENSE_TIME}s [${STATUS}]"
                echo "${DS},${METHOD},${RR},${SEED},${N_REDUCED},${ACC_MEAN},${ACC_STD},${CONDENSE_TIME},${TOTAL_TIME},${STATUS}" >> "${SUMMARY_FILE}"
            done
        done
    done
done

echo ""
echo "============================================================"
echo " FINAL Test 6 (GPRGNN) Complete"
echo "============================================================"
SUCCESS_CNT=$(grep -c ",SUCCESS$" "${SUMMARY_FILE}" || echo 0)
FAILED_CNT=$(grep -c ",FAILED$" "${SUMMARY_FILE}" || echo 0)
echo -e "${GREEN}  SUCCESS: ${SUCCESS_CNT}${NC}"
echo "  FAILED:  ${FAILED_CNT}"
echo "  CSV:     ${SUMMARY_FILE}"
