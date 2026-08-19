#!/bin/bash
################################################################################
# compare_advanced_strategies18b.sh
#
# 18번 Series — hetero datasets (squirrel/chameleon/actor/flickr) 종합 비교
#
# 목적:
#   1. sparse=0 vs sparse=1: hetero datasets에서도 동일 결과인지 검증
#      (18a에서 homo 기준 확인 → 18b에서 hetero + flickr 확인)
#   2. λ_(spec,het,0) sweep: (1,1,0)~(5,5,0) 범위에서 hetero 특성 분석
#      → 18a에서 het 클수록 squirrel에 유리했는데 flickr도 동일한가?
#   3. Teacher 비교: GPRorig vs Hybrid
#      → flickr는 GPRorig 미학습이므로 이 스크립트 내 자동 사전학습
#
# 설계:
#   λ configs (spec, het, kd=0 고정):
#     (1,1,0) / (1,3,0) / (1,5,0) / (5,1,0) / (5,5,0)
#   sparse ∈ {0, 1}  ← flickr+sparse=0은 OOM FAIL 예상 (의도적 포함)
#   teacher ∈ {GPRorig, Hybrid}
#   compression_level = 0.01 (고정)
#
# Total: 5 λ × 2 sparse × 2 teacher × 4 datasets × 3 seeds = 240 실험
#   (flickr + sparse=0 → OOM FAIL 예상, 결과 CSV에 FAILED로 기록됨)
#   (flickr + GPRorig → 이 스크립트 내에서 자동 사전학습)
#
# 사전 조건:
#   shared_v1_teacher_ckpt/        (Hybrid, squirrel/chameleon/actor — 존재)
#   shared_v1_large_teacher_ckpt/  (Hybrid, flickr — 존재)
#   shared_v2_gprgnn_orig_teacher_ckpt/ (GPRorig, squirrel/chameleon/actor — 존재)
#   → flickr GPRorig: 이 스크립트에서 auto-train (shared_v2에 추가)
#
# 실행: bash scripts/compare_advanced_strategies18b.sh  (GPU 1)
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

DATASETS=("squirrel" "chameleon" "actor" "flickr")
SEEDS=(42 100 200)
GPU_ID=1

COMP_LEVEL="0.01"
COND_EPOCHS=1000
COND_LR=0.01

TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5

SMALL_CACHE="logs/teacher_checkpoints/shared_v1_teacher_ckpt"
LARGE_CACHE="logs/teacher_checkpoints/shared_v1_large_teacher_ckpt"
GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies18b_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,teacher_type,lambda_spec,lambda_het,lambda_kd,lambda_label,"\
"dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Lambda Configs ========================
# format: "lspec lhet label"
LAMBDA_CONFIGS=(
    "1.0 1.0 spec1_het1"
    "1.0 3.0 spec1_het3"
    "1.0 5.0 spec1_het5"
    "5.0 1.0 spec5_het1"
    "5.0 5.0 spec5_het5"
)
LAMBDA_KD="0.0"

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        squirrel) echo 5201;; chameleon) echo 2277;; actor) echo 7600;;
        flickr) echo 89250;; *) echo 0;;
    esac
}

get_n_classes() {
    case "$1" in
        squirrel|chameleon|actor) echo 5;; flickr) echo 7;; *) echo 2;;
    esac
}

get_n_selected() {
    local DS=$1 LEVEL=$2
    local N_ORIG; N_ORIG=$(get_n_nodes "${DS}")
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local N_CLS; N_CLS=$(get_n_classes "${DS}")
    local MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

# dataset-type별 node_method + student lr/wd
get_dataset_config() {
    case "$1" in
        squirrel|chameleon) echo "hetero,spectral_hetero,0.01,0.0005";;
        actor)              echo "hetero,spectral_importance,0.05,0.005";;
        flickr)             echo "hetero_large,spectral_importance,0.01,0.0005";;
        *)                  echo "unknown,spectral_importance,0.01,0.0005";;
    esac
}

# Teacher checkpoint 경로
get_teacher_ckpt() {
    local DS=$1 SEED=$2 TTYPE=$3
    case "${TTYPE}" in
        Hybrid)
            if [ "${DS}" = "flickr" ]; then
                echo "${LARGE_CACHE}/${DS}_Hybrid_seed${SEED}.pt"
            else
                echo "${SMALL_CACHE}/${DS}_Hybrid_seed${SEED}.pt"
            fi
            ;;
        GPRorig)
            echo "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt"
            ;;
    esac
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== flickr 자동 사전학습 (GPRorig + Hybrid) ========================

train_flickr_hybrid() {
    local SEED=$1
    local CKPT_FILE="${LARGE_CACHE}/flickr_Hybrid_seed${SEED}.pt"

    if [ -f "${CKPT_FILE}" ]; then
        echo -e "${GREEN}[Hybrid-flickr] Cached: seed=${SEED}${NC}"
        return 0
    fi

    echo -e "${CYAN}[Hybrid-flickr] Training flickr seed=${SEED} ...${NC}"
    local TLOG="${RESULTS_DIR}/flickr_s${SEED}_hybrid_pretrain.log"

    python "${BASE_DIR}/SimGC_new.py" \
        --dataset flickr \
        --seed "${SEED}" \
        --teacher_model Hybrid \
        --gpr_variant original \
        --nlayers ${TEACHER_NLAYERS} \
        --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --teacher_model_loop 3000 \
        --lr_teacher_model 0.01 \
        --teacher_weight_decay 0.0005 \
        --gpu_id ${GPU_ID} \
        --force_retrain_teacher 0 \
        --save 1 --save_tag "sv1large" \
        --gpr_alpha 0.1 --gpr_init PPR --gpr_dprate 0.0 \
        --hybrid_init_gpr_from_ckpt 1 \
        --hybrid_freeze_gpr_epochs 3000 \
        --hybrid_lr_gpr 0.0005 --hybrid_lr_asgc 0.003 \
        --hybrid_lr_mix 0.0005 --hybrid_w_scheduler adaptive \
        --use_class_weight 1 \
        --teacher_use_raw_adj 0 \
        --teacher_early_stop 1 --teacher_patience 100 --teacher_scheduler 1 \
        --override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0 --split_seed 42 \
        > "${TLOG}" 2>&1

    if [ $? -ne 0 ]; then
        echo -e "${RED}[Hybrid-flickr] FAILED seed=${SEED}. Log: ${TLOG}${NC}"
        return 1
    fi

    local TACC; TACC=$(grep -oP "Test@Best-Val = \K[0-9.]+" "${TLOG}" | tail -1)
    local CKPT_FROM_LOG; CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TLOG}" | tail -1)

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*flickr*Hybrid*sv1large*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi
    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*flickr*Hybrid*original*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}[Hybrid-flickr] Ckpt not found for seed=${SEED}${NC}"
        return 1
    fi

    cp "${CKPT_FROM_LOG}" "${CKPT_FILE}"
    echo -e "${GREEN}[Hybrid-flickr] seed=${SEED}: acc=${TACC}% → ${CKPT_FILE}${NC}"
    return 0
}

train_flickr_gprgnn_orig() {
    local SEED=$1
    local CKPT_FILE="${GPRGNN_CACHE}/flickr_GPRGNN_original_seed${SEED}.pt"

    if [ -f "${CKPT_FILE}" ]; then
        echo -e "${GREEN}[GPRorig-flickr] Cached: seed=${SEED}${NC}"
        return 0
    fi

    echo -e "${CYAN}[GPRorig-flickr] Training flickr seed=${SEED} ...${NC}"
    local TLOG="${RESULTS_DIR}/flickr_s${SEED}_gprgnn_pretrain.log"

    python "${BASE_DIR}/SimGC_new.py" \
        --dataset flickr \
        --seed "${SEED}" \
        --teacher_model GPRGNN \
        --gpr_variant original \
        --gpr_alpha 0.1 \
        --gpr_init PPR \
        --gpr_dprate 0.0 \
        --nlayers ${TEACHER_NLAYERS} \
        --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --teacher_model_loop 3000 \
        --lr_teacher_model 0.01 \
        --teacher_weight_decay 0.0005 \
        --gpu_id ${GPU_ID} \
        --force_retrain_teacher 0 \
        --save 1 \
        --save_tag "sv2gpr" \
        --teacher_early_stop 1 \
        --teacher_patience 100 \
        --teacher_scheduler 1 \
        --override_fixed_split 1 \
        --cv_kfold 10 --cv_fold_index 0 --split_seed 42 \
        > "${TLOG}" 2>&1

    if [ $? -ne 0 ]; then
        echo -e "${RED}[GPRorig-flickr] FAILED seed=${SEED}. Log: ${TLOG}${NC}"
        return 1
    fi

    local TACC; TACC=$(grep -oP "Test@Best-Val = \K[0-9.]+" "${TLOG}" | tail -1)
    local CKPT_FROM_LOG; CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TLOG}" | tail -1)

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*flickr*GPRGNN*sv2gpr*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi
    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "*flickr*GPRGNN*original*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}[GPRorig-flickr] Ckpt not found for seed=${SEED}${NC}"
        return 1
    fi

    cp "${CKPT_FROM_LOG}" "${CKPT_FILE}"
    echo -e "${GREEN}[GPRorig-flickr] seed=${SEED}: acc=${TACC}% → ${CKPT_FILE}${NC}"
    return 0
}

# ======================== 메인 루프 ========================

run_one() {
    local DS=$1 SEED=$2 TTYPE=$3 LSPEC=$4 LHET=$5 LLABEL=$6 SPARSE=$7
    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE NM SLR SWD <<< "${DS_CFG}"
    local NSEL; NSEL=$(get_n_selected "${DS}" "${COMP_LEVEL}")
    local TCKPT; TCKPT=$(get_teacher_ckpt "${DS}" "${SEED}" "${TTYPE}")
    local TMODEL; [ "${TTYPE}" = "GPRorig" ] && TMODEL="GPRGNN" || TMODEL="Hybrid"
    local LOG="${RESULTS_DIR}/${DS}_s${SEED}_${TTYPE}_${LLABEL}_sp${SPARSE}.log"

    local ST
    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --spectral_use_sparse_adj "${SPARSE}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model "${TMODEL}" \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop 3000 \
        --student_lr ${SLR} --student_wd ${SWD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LAMBDA_KD} \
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
    echo "${DS},${SEED},${COMP_LEVEL},${TTYPE},${LSPEC},${LHET},${LAMBDA_KD},${LLABEL},"\
"${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${SPARSE},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

# ======================== 헤더 출력 ========================

TOTAL=$(( ${#LAMBDA_CONFIGS[@]} * 2 * 2 * ${#DATASETS[@]} * ${#SEEDS[@]} ))

echo ""
echo "=========================================="
echo " Strategy 18b: hetero datasets 종합 비교"
echo "   sparse=0 vs 1 / λ sweep / GPRorig vs Hybrid"
echo "=========================================="
echo "Datasets:  ${DATASETS[@]}"
echo "Seeds:     ${SEEDS[@]}"
echo "λ configs: ${#LAMBDA_CONFIGS[@]}  (spec×het, kd=0 고정)"
echo "Sparse:    0, 1"
echo "Teachers:  GPRorig, Hybrid"
echo "Total:     ${TOTAL} experiments"
echo ""
echo "  ※ flickr + sparse=0 → OOM FAIL 예상 (의도적으로 포함, CSV에 FAILED 기록)"
echo "  ※ flickr + GPRorig → 체크포인트 없으면 자동 사전학습 후 진행"
echo ""

# ======================== flickr GPRorig 사전학습 ========================

echo "--- flickr teacher 사전학습 확인 (GPRorig + Hybrid) ---"
PRETRAIN_FAIL=0
for SEED in "${SEEDS[@]}"; do
    train_flickr_gprgnn_orig "${SEED}" || PRETRAIN_FAIL=$((PRETRAIN_FAIL+1))
    train_flickr_hybrid      "${SEED}" || PRETRAIN_FAIL=$((PRETRAIN_FAIL+1))
done

if [ "${PRETRAIN_FAIL}" -gt 0 ]; then
    echo -e "${YELLOW}[WARNING] flickr pretrain ${PRETRAIN_FAIL} FAILED — 해당 조합은 FAILED로 기록됩니다.${NC}"
fi
echo ""

# ======================== 기존 checkpoint 확인 ========================

CKPT_FAIL=0
for DS in squirrel chameleon actor; do
    for SEED in "${SEEDS[@]}"; do
        for TTYPE in GPRorig Hybrid; do
            CKPT=$(get_teacher_ckpt "${DS}" "${SEED}" "${TTYPE}")
            if [ ! -f "${CKPT}" ]; then
                echo -e "${RED}[Missing] ${CKPT}${NC}"
                CKPT_FAIL=$((CKPT_FAIL+1))
            fi
        done
    done
done

if [ "${CKPT_FAIL}" -gt 0 ]; then
    echo -e "${RED}ERROR: ${CKPT_FAIL} checkpoint(s) missing (squirrel/chameleon/actor). Aborting.${NC}"
    exit 1
fi
echo -e "${GREEN}All squirrel/chameleon/actor checkpoints verified.${NC}"
echo ""

# ======================== 메인 루프 ========================

CURRENT=0

for TTYPE in "GPRorig" "Hybrid"; do
    for SPARSE in 0 1; do
        for LC in "${LAMBDA_CONFIGS[@]}"; do
            read -r LSPEC LHET LLABEL <<< "${LC}"
            for DS in "${DATASETS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    CURRENT=$((CURRENT+1))
                    TCKPT=$(get_teacher_ckpt "${DS}" "${SEED}" "${TTYPE}")

                    echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} teacher=${TTYPE} sparse=${SPARSE} λ=(${LSPEC},${LHET},${LAMBDA_KD})${NC}"

                    # checkpoint 없으면 FAIL 기록
                    if [ ! -f "${TCKPT}" ]; then
                        echo "    → [SKIP] checkpoint not found: ${TCKPT}"
                        DS_CFG=$(get_dataset_config "${DS}")
                        IFS=',' read -r DSTYPE NM SLR SWD <<< "${DS_CFG}"
                        NSEL=$(get_n_selected "${DS}" "${COMP_LEVEL}")
                        echo "${DS},${SEED},${COMP_LEVEL},${TTYPE},${LSPEC},${LHET},${LAMBDA_KD},${LLABEL},"\
"${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${SPARSE},N/A,N/A,N/A,N/A,N/A,N/A,FAILED" >> "${SUMMARY_FILE}"
                        continue
                    fi

                    run_one "${DS}" "${SEED}" "${TTYPE}" "${LSPEC}" "${LHET}" "${LLABEL}" "${SPARSE}"
                done
            done
        done
    done
done

echo ""
echo "=========================================="
echo " 18b Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. hetero sparse=0 vs sparse=1: squirrel/chameleon/actor에서도 결과 동일한가?"
echo "  2. flickr sparse=0 vs sparse=1: FAIL vs SUCCESS 비교"
echo "  3. λ_het 증가 효과: 18a에서 squirrel +0.96pp — chameleon/actor/flickr도 같은가?"
echo "  4. Teacher 비교: GPRorig vs Hybrid — hetero에서도 GPRorig 우위인가?"
echo "     flickr에서는 GPRorig(약한 teacher)가 어떤 성능을 보이는가?"
echo ""
