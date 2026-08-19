#!/bin/bash
################################################################################
# run_graphslim_baseline_gcn_split.sh
#
# Purpose: GraphSlim baseline(Random/Herding/GCond/DosCond/SimGC)를
#          geom-gcn split 0(fixed) 기준으로 GCN eval로 실행.
#
# Grid: 3 datasets × 5 methods × 3 reduction rates × 5 seeds = 225 runs
#
# 실행:
#   bash scripts/run_graphslim_baseline_gcn_split.sh
################################################################################

set -e

GRAPHSLIM_DIR="/workspaces/SPEC_GC_KJH97/GraphSlim"
VENV="/workspaces/SPEC_GC_KJH97/graphslim_env"

source "${VENV}/bin/activate"
cd "${GRAPHSLIM_DIR}"

DATASETS=("squirrel" "actor" "chameleon")
METHODS=("random" "herding" "gcond" "doscond" "simgc")
REDUCTION_RATES=(0.01 0.05 0.10)
SEEDS=(42 100 200 300 400)
GPU_ID=1

# Ours와 비교를 위해 학습 하이퍼파라미터 통일
HIDDEN=256
NLAYERS=2
LR=0.01
WD=0.0005
EPOCHS=500

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="/workspaces/SPEC_GC_KJH97/SPECGC/logs/student_test_log/graphslim_baseline_gcn_split_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"
SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,method,reduction_rate,seed,n_nodes_reduced,test_acc_mean,test_acc_std,condense_time_sec,total_time_sec,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; CYAN='\033[0;36m'; NC='\033[0m'
TOTAL=$(( ${#DATASETS[@]} * ${#METHODS[@]} * ${#REDUCTION_RATES[@]} * ${#SEEDS[@]} ))

echo ""
echo "============================================================"
echo " GraphSlim Baseline — GCN eval (geom-gcn split)"
echo "============================================================"
echo "Datasets:        ${DATASETS[@]}"
echo "Methods:         ${METHODS[@]}"
echo "Reduction rates: ${REDUCTION_RATES[@]}"
echo "Seeds:           ${SEEDS[@]}"
echo "Eval model:      GCN (hidden=${HIDDEN}, K=${NLAYERS})"
echo "Split:           fixed (geom-gcn split 0)"
echo ""
echo "Total: ${TOTAL} runs"
echo "Results: ${SUMMARY_FILE}"
echo "============================================================"
echo ""

CURRENT=0
for DS in "${DATASETS[@]}"; do
    for METHOD in "${METHODS[@]}"; do
        for RR in "${REDUCTION_RATES[@]}"; do
            for SEED in "${SEEDS[@]}"; do
                CURRENT=$((CURRENT+1))
                LOG="${RESULTS_DIR}/${DS}_${METHOD}_r${RR}_s${SEED}.log"

                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} ${METHOD} r=${RR} s=${SEED}${NC}"

                START_TIME=$(date +%s)
                python graphslim/train_all.py \
                    -D "${DS}" \
                    -M "${METHOD}" \
                    -R "${RR}" \
                    -S "${SEED}" \
                    -G "${GPU_ID}" \
                    -V \
                    --split fixed \
                    --eval_model GCN \
                    --hidden ${HIDDEN} \
                    --nlayers ${NLAYERS} \
                    --lr ${LR} \
                    --weight_decay ${WD} \
                    --epochs ${EPOCHS} \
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

                STATUS="SUCCESS"
                [ ${ST} -ne 0 ] && STATUS="FAILED"

                echo "    -> acc=${ACC_MEAN}+/-${ACC_STD}% n=${N_REDUCED} cond=${CONDENSE_TIME}s total=${TOTAL_TIME}s [${STATUS}]"
                echo "${DS},${METHOD},${RR},${SEED},${N_REDUCED},${ACC_MEAN},${ACC_STD},${CONDENSE_TIME},${TOTAL_TIME},${STATUS}" >> "${SUMMARY_FILE}"
            done
        done
    done
done

echo ""
echo "============================================================"
echo " Complete"
echo "============================================================"
SUCCESS_CNT=$(grep -c ",SUCCESS$" "${SUMMARY_FILE}" || echo 0)
FAILED_CNT=$(grep -c ",FAILED$" "${SUMMARY_FILE}" || echo 0)
echo -e "${GREEN}  SUCCESS: ${SUCCESS_CNT}${NC}"
echo "  FAILED:  ${FAILED_CNT}"
echo "  CSV:     ${SUMMARY_FILE}"
echo ""
