#!/bin/bash
################################################################################
# run_graphslim_baseline.sh — GraphSlim baseline 실험 wrapper
#
# Purpose: GraphSlim의 baseline 방법(Random, Herding, GCond, DosCond, SimGC)을
#          squirrel/actor/chameleon에 대해 GPRGNN eval_model로 실행.
#
# SPECGC GPRGNN 기본 세팅과 동일:
#   hidden=256, alpha=0.1, nlayers=2, lr=0.01, weight_decay=0.0005
#
# Grid: 3 datasets × 5 methods × 3 reduction rates × 5 seeds = 225 실험
#
# CSV columns:
#   condense_time_sec : GraphSlim reduce() 함수 실행 시간 (순수 condensation)
#   total_time_sec    : condensation + evaluation 전체 runtime
#
# 실행:
#   bash scripts/run_graphslim_baseline.sh
################################################################################

set -e

GRAPHSLIM_DIR="/workspaces/SPEC_GC_KJH97/GraphSlim"
VENV="/workspaces/SPEC_GC_KJH97/graphslim_env"

source "${VENV}/bin/activate"
cd "${GRAPHSLIM_DIR}"

# ==== Grid ====
DATASETS=("squirrel" "actor" "chameleon")
METHODS=("random" "herding" "gcond" "doscond" "simgc")
REDUCTION_RATES=(0.01 0.05 0.10)
SEEDS=(42 100 200 300 400)
GPU_ID=1

# SPECGC GPRGNN defaults
HIDDEN=256
ALPHA=0.1
NLAYERS=2
LR=0.01
WD=0.0005
EPOCHS=500   # condensation epochs for GCond/DosCond

# ==== Output ====
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="/workspaces/SPEC_GC_KJH97/SPECGC/logs/student_test_log/graphslim_baseline_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"
SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,method,reduction_rate,seed,n_nodes_reduced,test_acc_mean,test_acc_std,condense_time_sec,total_time_sec,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'

# Count total
TOTAL=$(( ${#DATASETS[@]} * ${#METHODS[@]} * ${#REDUCTION_RATES[@]} * ${#SEEDS[@]} ))

echo ""
echo "============================================================"
echo " GraphSlim Baseline — GPRGNN eval"
echo "============================================================"
echo "Datasets:        ${DATASETS[@]}"
echo "Methods:         ${METHODS[@]}"
echo "Reduction rates: ${REDUCTION_RATES[@]}"
echo "Seeds:           ${SEEDS[@]}"
echo "Eval model:      GPRGNN (hidden=${HIDDEN}, alpha=${ALPHA}, K=${NLAYERS})"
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
                    --eval_model GPRGNN \
                    --hidden ${HIDDEN} \
                    --alpha ${ALPHA} \
                    --nlayers ${NLAYERS} \
                    --lr ${LR} \
                    --weight_decay ${WD} \
                    --epochs ${EPOCHS} \
                    > "${LOG}" 2>&1
                ST=$?
                END_TIME=$(date +%s)
                TOTAL_TIME=$((END_TIME - START_TIME))

                # Parse output
                ACC_LINE=$(grep -oP "Test Mean Accuracy:\s*\K[0-9.]+\s*\+/-\s*[0-9.]+" "${LOG}" 2>/dev/null | tail -1)
                ACC_MEAN=$(echo "${ACC_LINE}" | awk '{print $1}')
                ACC_STD=$(echo "${ACC_LINE}" | awk '{print $3}')
                N_REDUCED=$(grep -oP "actual reduced size:\K[0-9]+" "${LOG}" 2>/dev/null | tail -1)
                # Condense time from verbose decorator (first "Function Time" = reduce() call)
                CONDENSE_TIME=$(grep -oP "^Function Time:\s*\K[0-9.]+(?= s$)" "${LOG}" 2>/dev/null | head -1)
                [ -z "${ACC_MEAN}" ] && ACC_MEAN="N/A"
                [ -z "${ACC_STD}" ] && ACC_STD="N/A"
                [ -z "${N_REDUCED}" ] && N_REDUCED="N/A"
                [ -z "${CONDENSE_TIME}" ] && CONDENSE_TIME="N/A"

                STATUS="SUCCESS"
                [ ${ST} -ne 0 ] && STATUS="FAILED"

                echo "    → acc=${ACC_MEAN}±${ACC_STD}% n=${N_REDUCED} cond=${CONDENSE_TIME}s total=${TOTAL_TIME}s [${STATUS}]"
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
echo "  SUCCESS: ${SUCCESS_CNT}"
echo "  FAILED:  ${FAILED_CNT}"
echo "  CSV:     ${SUMMARY_FILE}"
echo ""
echo "분석 예시:"
echo "  df = pd.read_csv('${SUMMARY_FILE}')"
echo "  df = df[df['status']=='SUCCESS']"
echo "  df.groupby(['dataset','method','reduction_rate'])['test_acc_mean'].agg(['mean','std']).round(2)"
