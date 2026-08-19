#!/bin/bash
################################################################################
# compare_advanced_strategies19.sh — 논문용 통합 ablation 실험
#
# Phase A: Loss ablation (8 combos × 9 datasets × 5 seeds = 360 실험)
#   - dm_only, spec_only, het_only, kd_only, spec_het, spec_kd, het_kd, all_three
#   - comp=0.01 고정, dataset별 best node_method
#
# Phase B: Node selection (4 methods × 9 datasets × 5 seeds ≈ 170 실험)
#   - random, degree, spectral_importance, spectral_hetero
#   - spectral_hetero 제외: pubmed(19k), flickr(89k) — O(n²) 불가
#   - comp=0.01 고정, λ=(1,1,0) 고정
#
# Phase C: Compression sweep (6 levels × 9 datasets × 5 seeds = 270 실험)
#   - 소형(wisconsin,cornell): 0.05, 0.1, 0.15, 0.2, 0.3, 0.5
#   - 기타: 0.001, 0.003, 0.005, 0.01, 0.03, 0.05
#   - λ=(1,1,0) 고정, dataset별 best node_method
#
# Total: 800 실험 + teacher pretrain (missing만 자동)
#
# Teacher: GPRGNN_original (shared_v2 cache)
# Sparse: 1 (전 dataset)
# Seeds: 42, 100, 200, 300, 400
#
# 실행: bash scripts/compare_advanced_strategies19.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

ALL_DATASETS=("cora" "citeseer" "pubmed" "squirrel" "chameleon" "actor" "wisconsin" "cornell" "flickr")
SEEDS=(42 100 200 300 400)
GPU_ID=1

COND_EPOCHS=1000
COND_LR=0.01
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
USE_SPARSE=1

GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/ablation19_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,loss_combo,lambda_spec,lambda_het,lambda_kd,"\
"dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Dataset Config ========================

get_dataset_config() {
    # type,default_node_method,student_lr,student_wd,n_nodes,n_classes
    case "$1" in
        cora)       echo "homo,spectral_importance,0.01,0.0005,2708,7";;
        citeseer)   echo "homo,spectral_importance,0.01,0.0005,3327,6";;
        pubmed)     echo "homo,spectral_importance,0.01,0.0005,19717,3";;
        squirrel)   echo "hetero,spectral_hetero,0.01,0.0005,5201,5";;
        chameleon)  echo "hetero,spectral_hetero,0.01,0.0005,2277,5";;
        actor)      echo "hetero,spectral_importance,0.05,0.005,7600,5";;
        wisconsin)  echo "hetero,spectral_hetero,0.01,0.0005,251,5";;
        cornell)    echo "hetero,spectral_hetero,0.01,0.0005,183,5";;
        flickr)     echo "hetero_large,spectral_importance,0.01,0.0005,89250,7";;
    esac
}

get_comp_levels() {
    case "$1" in
        wisconsin|cornell) echo "0.05 0.1 0.15 0.2 0.3 0.5";;
        *)                 echo "0.001 0.003 0.005 0.01 0.03 0.05";;
    esac
}

get_n_selected() {
    local N_ORIG=$1 LEVEL=$2 N_CLS=$3
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Teacher Pretraining ========================

pretrain_gprgnn_orig() {
    local DS=$1 SEED=$2
    local CKPT_FILE="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"

    if [ -f "${CKPT_FILE}" ]; then
        echo -e "${GREEN}[Pretrain] Cached: ${DS} seed=${SEED}${NC}"
        return 0
    fi

    echo -e "${CYAN}[Pretrain] Training GPRorig ${DS} seed=${SEED} ...${NC}"
    local TLOG="${RESULTS_DIR}/pretrain_${DS}_s${SEED}.log"

    local ST
    python "${BASE_DIR}/SimGC_new.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --teacher_model GPRGNN \
        --gpr_variant original \
        --gpr_alpha 0.1 --gpr_init PPR --gpr_dprate 0.0 \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --teacher_model_loop 3000 \
        --lr_teacher_model 0.01 \
        --teacher_weight_decay 0.0005 \
        --gpu_id ${GPU_ID} \
        --force_retrain_teacher 0 \
        --save 1 --save_tag "sv2gpr" \
        --teacher_early_stop 1 --teacher_patience 100 --teacher_scheduler 1 \
        --override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0 --split_seed 42 \
        > "${TLOG}" 2>&1 && ST=0 || ST=$?

    if [ ${ST} -ne 0 ]; then
        echo -e "${RED}[Pretrain] FAILED: ${DS} seed=${SEED}. Log: ${TLOG}${NC}"
        return 1
    fi

    local TACC; TACC=$(grep -oP "Test@Best-Val = \K[0-9.]+" "${TLOG}" | tail -1)
    local CKPT_FROM_LOG; CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TLOG}" | tail -1)

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*${DS}*GPRGNN*sv2gpr*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi
    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*${DS}*GPRGNN*original*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}[Pretrain] Ckpt not found: ${DS} seed=${SEED}${NC}"
        return 1
    fi

    cp "${CKPT_FROM_LOG}" "${CKPT_FILE}"
    echo -e "${GREEN}[Pretrain] ${DS} seed=${SEED}: acc=${TACC}% → saved${NC}"
    return 0
}

# ======================== Run Function ========================

run_one() {
    local PHASE=$1 DS=$2 SEED=$3 COMP_LEVEL=$4 LSPEC=$5 LHET=$6 LKD=$7 LLABEL=$8 NM=$9

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE _DEFAULT_NM SLR SWD N_ORIG N_CLS <<< "${DS_CFG}"

    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${COMP_LEVEL}" "${N_CLS}")
    local TCKPT="${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
    local LOG="${RESULTS_DIR}/${PHASE}_${DS}_s${SEED}_${LLABEL}_${NM}_c${COMP_LEVEL}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --spectral_use_sparse_adj "${USE_SPARSE}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model GPRGNN \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop 3000 \
        --student_lr ${SLR} --student_wd ${SWD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LKD} \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1 && ST=0 || ST=$?

    local SA; SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+"          "${LOG}")
    local TA; TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+"       "${LOG}")
    local GAP; GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
    local CR;  CR=$(safe_grep  "Compression Ratio:\s*\K[0-9.]+"          "${LOG}")
    local NO;  NO=$(safe_grep  "N_nodes_orig:\s*\K[0-9]+"                "${LOG}")
    local NC2; NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+"           "${LOG}")

    for V in SA TA; do
        eval "_V=\${$V}"
        if [ -n "${_V}" ] && [ "${_V}" != "N/A" ] && \
           (( $(awk "BEGIN {print (${_V}+0 < 1.0)}") )); then
            eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
        fi
    done

    local STATUS_STR="SUCCESS"; [ ${ST} -ne 0 ] && STATUS_STR="FAILED"
    echo "    → T=${TA}% S=${SA}% gap=${GAP}pp [${STATUS_STR}]"
    echo "${PHASE},${DS},${SEED},${COMP_LEVEL},${LLABEL},${LSPEC},${LHET},${LKD},"\
"${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${USE_SPARSE},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

write_skip_row() {
    local PHASE=$1 DS=$2 SEED=$3 CL=$4 LLABEL=$5 LSPEC=$6 LHET=$7 LKD=$8 NM=$9
    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE _NM SLR SWD N_ORIG N_CLS <<< "${DS_CFG}"
    local NSEL; NSEL=$(get_n_selected "${N_ORIG}" "${CL}" "${N_CLS}")
    echo "${PHASE},${DS},${SEED},${CL},${LLABEL},${LSPEC},${LHET},${LKD},"\
"${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${USE_SPARSE},N/A,N/A,N/A,N/A,N/A,N/A,SKIP_NO_CKPT" >> "${SUMMARY_FILE}"
}

# ======================== Header ========================

TOTAL_A=$((7 * ${#ALL_DATASETS[@]} * ${#SEEDS[@]}))
# Phase B: spectral_hetero excluded for pubmed,flickr (n>10k)
TOTAL_B=$(( (4 * (${#ALL_DATASETS[@]} - 2) + 3 * 2) * ${#SEEDS[@]} ))
TOTAL_C=$((6 * ${#ALL_DATASETS[@]} * ${#SEEDS[@]}))
TOTAL=$((TOTAL_A + TOTAL_B + TOTAL_C))

echo ""
echo "============================================================"
echo " Strategy 19: 논문용 통합 ablation 실험"
echo "============================================================"
echo "Datasets:  ${ALL_DATASETS[@]} (9개)"
echo "Seeds:     ${SEEDS[@]} (5개)"
echo "Sparse:    ${USE_SPARSE} (전 dataset)"
echo "Teacher:   GPRGNN_original"
echo ""
echo "Phase A (Loss ablation):     ${TOTAL_A} 실험"
echo "Phase B (Node selection):    ${TOTAL_B} 실험"
echo "Phase C (Compression sweep): ${TOTAL_C} 실험"
echo "Total:                       ${TOTAL} 실험"
echo ""
echo "Results: ${RESULTS_DIR}/"
echo "============================================================"
echo ""

# ======================== Step 0: Pretrain ========================

echo "=========================================="
echo " [Step 0] Teacher Pretraining (missing only)"
echo "=========================================="

PRETRAIN_FAIL=0
for DS in "${ALL_DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        pretrain_gprgnn_orig "${DS}" "${SEED}" || PRETRAIN_FAIL=$((PRETRAIN_FAIL+1))
    done
done

if [ "${PRETRAIN_FAIL}" -gt 0 ]; then
    echo -e "${YELLOW}[WARNING] ${PRETRAIN_FAIL} pretrain FAILED — 해당 실험은 SKIP 처리됩니다.${NC}"
fi

# Verify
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

# ======================== Phase A: Loss Ablation ========================

echo "=========================================="
echo " [Phase A] Loss Ablation (${TOTAL_A} 실험)"
echo "  7 combos × 9 datasets × 5 seeds"
echo "  comp=0.01, dataset별 best node_method"
echo "=========================================="

# format: "lspec lhet lkd label"
LOSS_CONFIGS=(
    "0.0 0.0 0.0 dm_only"
    "1.0 0.0 0.0 spec_only"
    "0.0 1.0 0.0 het_only"
    "0.0 0.0 1.0 kd_only"
    "1.0 1.0 0.0 spec_het"
    "1.0 0.0 1.0 spec_kd"
    "0.0 1.0 1.0 het_kd"
    "1.0 1.0 1.0 all_three"
)
COMP_A="0.01"

CURRENT=0
for LC in "${LOSS_CONFIGS[@]}"; do
    read -r LSPEC LHET LKD LLABEL <<< "${LC}"
    for DS in "${ALL_DATASETS[@]}"; do
        DS_CFG=$(get_dataset_config "${DS}")
        IFS=',' read -r _T DEFAULT_NM _SLR _SWD _NO _NC <<< "${DS_CFG}"
        for SEED in "${SEEDS[@]}"; do
            CURRENT=$((CURRENT+1))
            echo -e "${CYAN}[A ${CURRENT}/${TOTAL_A}] ${DS} s=${SEED} loss=${LLABEL}${NC}"
            if [ ! -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
                echo "    → [SKIP] checkpoint missing"
                write_skip_row "A" "${DS}" "${SEED}" "${COMP_A}" "${LLABEL}" "${LSPEC}" "${LHET}" "${LKD}" "${DEFAULT_NM}"
                continue
            fi
            run_one "A" "${DS}" "${SEED}" "${COMP_A}" "${LSPEC}" "${LHET}" "${LKD}" "${LLABEL}" "${DEFAULT_NM}"
        done
    done
done

echo ""
echo -e "${GREEN}Phase A complete.${NC}"
echo ""

# ======================== Phase B: Node Selection ========================

echo "=========================================="
echo " [Phase B] Node Selection (${TOTAL_B} 실험)"
echo "  4 methods × 9 datasets × 5 seeds"
echo "  spectral_hetero 제외: pubmed, flickr (n>10k)"
echo "  comp=0.01, λ=(1,1,0) 고정"
echo "=========================================="

NODE_METHODS=("random" "degree" "spectral_importance" "spectral_hetero")
LSPEC_B="1.0"; LHET_B="1.0"; LKD_B="0.0"; LLABEL_B="spec_het"
COMP_B="0.01"

CURRENT=0
for NM in "${NODE_METHODS[@]}"; do
    for DS in "${ALL_DATASETS[@]}"; do
        # spectral_hetero: n > 10000이면 skip (O(n²) 불가)
        if [ "${NM}" = "spectral_hetero" ]; then
            DS_CFG=$(get_dataset_config "${DS}")
            IFS=',' read -r _T _NM _SLR _SWD N_ORIG _NC <<< "${DS_CFG}"
            if [ "${N_ORIG}" -gt 10000 ]; then
                echo -e "${YELLOW}[B] Skip ${DS} + spectral_hetero (n=${N_ORIG} > 10k)${NC}"
                continue
            fi
        fi
        for SEED in "${SEEDS[@]}"; do
            CURRENT=$((CURRENT+1))
            echo -e "${CYAN}[B ${CURRENT}/${TOTAL_B}] ${DS} s=${SEED} method=${NM}${NC}"
            if [ ! -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
                echo "    → [SKIP] checkpoint missing"
                write_skip_row "B" "${DS}" "${SEED}" "${COMP_B}" "${LLABEL_B}" "${LSPEC_B}" "${LHET_B}" "${LKD_B}" "${NM}"
                continue
            fi
            run_one "B" "${DS}" "${SEED}" "${COMP_B}" "${LSPEC_B}" "${LHET_B}" "${LKD_B}" "${LLABEL_B}" "${NM}"
        done
    done
done

echo ""
echo -e "${GREEN}Phase B complete.${NC}"
echo ""

# ======================== Phase C: Compression Sweep ========================

echo "=========================================="
echo " [Phase C] Compression Sweep (${TOTAL_C} 실험)"
echo "  6 levels × 9 datasets × 5 seeds"
echo "  λ=(1,1,0) 고정, dataset별 best node_method"
echo "=========================================="

LSPEC_C="1.0"; LHET_C="1.0"; LKD_C="0.0"; LLABEL_C="spec_het"

CURRENT=0
for DS in "${ALL_DATASETS[@]}"; do
    DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE DEFAULT_NM _SLR _SWD _NO _NC <<< "${DS_CFG}"

    COMP_LEVELS=$(get_comp_levels "${DS}")

    for CL in ${COMP_LEVELS}; do
        for SEED in "${SEEDS[@]}"; do
            CURRENT=$((CURRENT+1))
            echo -e "${CYAN}[C ${CURRENT}/${TOTAL_C}] ${DS} s=${SEED} comp=${CL}${NC}"
            if [ ! -f "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt" ]; then
                echo "    → [SKIP] checkpoint missing"
                write_skip_row "C" "${DS}" "${SEED}" "${CL}" "${LLABEL_C}" "${LSPEC_C}" "${LHET_C}" "${LKD_C}" "${DEFAULT_NM}"
                continue
            fi
            run_one "C" "${DS}" "${SEED}" "${CL}" "${LSPEC_C}" "${LHET_C}" "${LKD_C}" "${LLABEL_C}" "${DEFAULT_NM}"
        done
    done
done

echo ""
echo -e "${GREEN}Phase C complete.${NC}"
echo ""

# ======================== Final Summary ========================

SUCCESS_CNT=$(grep -c "SUCCESS" "${SUMMARY_FILE}" || echo 0)
FAILED_CNT=$(grep -c "FAILED" "${SUMMARY_FILE}" || echo 0)
SKIP_CNT=$(grep -c "SKIP" "${SUMMARY_FILE}" || echo 0)

echo "============================================================"
echo " 19 Complete — All Phases Done"
echo "============================================================"
echo "Results CSV: ${SUMMARY_FILE}"
echo ""
echo "  SUCCESS: ${SUCCESS_CNT}"
echo "  FAILED:  ${FAILED_CNT}"
echo "  SKIP:    ${SKIP_CNT}"
echo ""
echo "분석 포인트:"
echo "  Phase A: 어떤 loss 조합이 가장 효과적인가?"
echo "    → spec_het(L_spec+L_het)이 best, kd 추가 시 하락 예상"
echo "  Phase B: node selection method별 성능 차이?"
echo "    → spectral_hetero/importance vs random/degree 비교"
echo "  Phase C: 압축률별 성능 커브?"
echo "    → 각 dataset의 sweet spot 확인"
echo ""
echo "분석 예시:"
echo "  df = pd.read_csv('${SUMMARY_FILE}')"
echo "  # Phase A: df[df['phase']=='A'].groupby(['dataset','loss_combo'])['student_acc'].agg(['mean','std'])"
echo "  # Phase B: df[df['phase']=='B'].groupby(['dataset','node_method'])['student_acc'].agg(['mean','std'])"
echo "  # Phase C: df[df['phase']=='C'].groupby(['dataset','compression_level'])['student_acc'].agg(['mean','std'])"
echo ""
