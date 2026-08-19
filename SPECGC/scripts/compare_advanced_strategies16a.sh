#!/bin/bash
################################################################################
# compare_advanced_strategies16a.sh
#
# Phase 1: Teacher model 비교 ablation
#
# Teacher 종류 4가지를 비교한다:
#   A) GPRGNN_original  : GPR-GNN, init=PPR, variant=original (현재 기준)
#   B) GPRGNN_mix       : GPR-GNN, variant=mix (learnable mixing over hops)
#   C) Adaptive_SGC     : End-to-end feature-wise hop coefficients (new version)
#   D) Hybrid           : GPR + ASGC combined (기존 shared_v1 설정 재학습)
#
# ▸ teacher checkpoint는 임시 디렉토리에 저장 후 실험 종료 시 삭제
#   (CSV만 보존 → 추후 좋은 조합만 선택해 재실험)
# ▸ Phase 2 설정은 dataset-type별 15a best 고정
# ▸ 압축률: 0.01 단일 (대표값)
#
# Total: 4 teacher × 7 datasets × 3 seeds = 84 experiments
#
# 사전 조건: 없음 (teacher를 이 스크립트에서 직접 학습)
# 실행: bash scripts/compare_advanced_strategies16a.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 공통 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer" "pubmed" "flickr")
SEEDS=(42 100 200)
GPU_ID=0

COMP_LEVEL="0.01"

# Condensation (15a best)
COND_EPOCHS=1000
COND_LR=0.01

# Teacher 공통
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_LOOP=3000
TEACHER_LR=0.01
TEACHER_WD=0.0005

# 임시 checkpoint 저장 디렉토리 (실험 후 삭제)
TEMP_CKPT_DIR="/tmp/tgsc_teacher_16a_$$"
mkdir -p "${TEMP_CKPT_DIR}"

# 결과
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies16a_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,teacher_type,dataset_type,node_method,"\
"student_lr,student_wd,lambda_spec,lambda_het,lambda_kd,"\
"n_nodes_selected,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        squirrel) echo 5201;; chameleon) echo 2277;; actor) echo 7600;;
        cora) echo 2708;; citeseer) echo 3327;;
        pubmed) echo 19717;; flickr) echo 89250;; *) echo 0;;
    esac
}

get_n_classes() {
    case "$1" in
        squirrel|chameleon|actor) echo 5;; cora) echo 7;; citeseer) echo 6;;
        pubmed) echo 3;; flickr) echo 7;; *) echo 2;;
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

# Phase 2 dataset-type별 고정 설정 (15a best)
# pubmed  : homo (HOMO_DATASETS 기준)  → spectral_importance, λ=(1,1,1)
# flickr  : hetero-large (n=89k)       → spectral_importance (spectral_hetero는 O(n²) 불가)
#           λ=(5,2,1) hetero 설정 사용 (미검증, 16a에서 탐색)
get_dataset_config() {
    case "$1" in
        squirrel|chameleon) echo "hetero,spectral_hetero,5.0,2.0,1.0,0.01,0.0005";;
        actor)              echo "hetero,spectral_importance,5.0,2.0,1.0,0.05,0.005";;
        cora|citeseer|pubmed) echo "homo,spectral_importance,1.0,1.0,1.0,0.01,0.0005";;
        flickr)             echo "hetero_large,spectral_importance,5.0,2.0,1.0,0.01,0.0005";;
        *)                  echo "unknown,spectral_importance,1.0,1.0,1.0,0.01,0.0005";;
    esac
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Teacher 학습 설정 4종 ========================
# 형식: "teacher_model_arg gpr_variant_arg extra_simgc_args"
declare -A TEACHER_CONFIGS
TEACHER_CONFIGS["GPRGNN_original"]="GPRGNN original --gpr_alpha 0.1 --gpr_init PPR --gpr_dprate 0.0"
TEACHER_CONFIGS["GPRGNN_mix"]="GPRGNN mix"
TEACHER_CONFIGS["Adaptive_SGC"]="Adaptive_SGC original"
TEACHER_CONFIGS["Hybrid"]="Hybrid original --gpr_alpha 0.1 --gpr_init PPR --gpr_dprate 0.0 \
    --hybrid_init_gpr_from_ckpt 0 --hybrid_freeze_gpr_epochs 0 \
    --hybrid_lr_gpr 0.0005 --hybrid_lr_asgc 0.003 --hybrid_lr_mix 0.0005 \
    --hybrid_w_scheduler adaptive --use_class_weight 1"

TEACHER_TYPES=("GPRGNN_original" "GPRGNN_mix" "Adaptive_SGC" "Hybrid")

# ======================== Teacher 학습 함수 ========================

train_teacher_temp() {
    local DS=$1 SEED=$2 TTYPE=$3
    local TLOG="${RESULTS_DIR}/${DS}_s${SEED}_${TTYPE}_teacher.log"

    # teacher_model / gpr_variant 파싱
    local CFG="${TEACHER_CONFIGS[$TTYPE]}"
    local T_MODEL; T_MODEL=$(echo "${CFG}" | awk '{print $1}')
    local GPR_VAR; GPR_VAR=$(echo "${CFG}" | awk '{print $2}')
    local EXTRA_ARGS; EXTRA_ARGS=$(echo "${CFG}" | cut -d' ' -f3-)

    local TAG="tmp16a_${DS}_${SEED}_${TTYPE}"
    local CKPT_NAME

    # Adaptive_SGC는 gpr_variant 인자 없음
    if [ "${T_MODEL}" = "Adaptive_SGC" ]; then
        python "${BASE_DIR}/SimGC_new.py" \
            --dataset "${DS}" --seed "${SEED}" \
            --teacher_model "${T_MODEL}" \
            --nlayers "${TEACHER_NLAYERS}" --dropout "${TEACHER_DROPOUT}" \
            --teacher_hidden "${TEACHER_HIDDEN}" \
            --teacher_model_loop "${TEACHER_LOOP}" \
            --lr_teacher_model "${TEACHER_LR}" \
            --teacher_weight_decay "${TEACHER_WD}" \
            --gpu_id "${GPU_ID}" \
            --save 1 --save_tag "${TAG}" \
            --force_retrain_teacher 1 \
            --override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0 --split_seed 42 \
            --teacher_early_stop 1 --teacher_patience 100 --teacher_scheduler 1 \
            > "${TLOG}" 2>&1
    else
        python "${BASE_DIR}/SimGC_new.py" \
            --dataset "${DS}" --seed "${SEED}" \
            --teacher_model "${T_MODEL}" --gpr_variant "${GPR_VAR}" \
            --nlayers "${TEACHER_NLAYERS}" --dropout "${TEACHER_DROPOUT}" \
            --teacher_hidden "${TEACHER_HIDDEN}" \
            --teacher_model_loop "${TEACHER_LOOP}" \
            --lr_teacher_model "${TEACHER_LR}" \
            --teacher_weight_decay "${TEACHER_WD}" \
            --gpu_id "${GPU_ID}" \
            --save 1 --save_tag "${TAG}" \
            --force_retrain_teacher 1 \
            --override_fixed_split 1 --cv_kfold 10 --cv_fold_index 0 --split_seed 42 \
            --teacher_early_stop 1 --teacher_patience 100 --teacher_scheduler 1 \
            ${EXTRA_ARGS} \
            > "${TLOG}" 2>&1
    fi

    local STATUS=$?
    if [ ${STATUS} -ne 0 ]; then
        echo -e "${RED}  [Teacher FAIL] ${DS} s=${SEED} ${TTYPE}${NC}"
        return 1
    fi

    # 저장된 ckpt 경로 파싱 후 TEMP_CKPT_DIR로 복사
    local CKPT_FROM_LOG
    CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TLOG}" 2>/dev/null | tail -1)

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        # fallback: logs/teacher_checkpoints 아래에서 탐색
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f \
            -name "${DS}_${T_MODEL}*${TAG}*${SEED}*.pt" 2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}  [Teacher CKPT NOT FOUND] ${DS} s=${SEED} ${TTYPE}${NC}"
        return 1
    fi

    local TEMP_CKPT="${TEMP_CKPT_DIR}/${DS}_${SEED}_${TTYPE}.pt"
    cp "${CKPT_FROM_LOG}" "${TEMP_CKPT}"

    local TACC
    TACC=$(safe_grep "Test@Best-Val = \K[0-9.]+" "${TLOG}")
    echo -e "${GREEN}  [Teacher OK] ${DS} s=${SEED} ${TTYPE}: acc=${TACC}%${NC}"
    echo "${TEMP_CKPT}"  # ckpt 경로 반환
    return 0
}

# ======================== Condensation + Student ========================

run_and_append() {
    local DS=$1 SEED=$2 TTYPE=$3 TCKPT=$4
    local T_MODEL; T_MODEL=$(echo "${TEACHER_CONFIGS[$TTYPE]}" | awk '{print $1}')

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE NM LSPEC LHET LKD SLR SWD <<< "${DS_CFG}"
    local NSEL; NSEL=$(get_n_selected "${DS}" "${COMP_LEVEL}")

    local LOG="${RESULTS_DIR}/${DS}_s${SEED}_c${COMP_LEVEL}_${TTYPE}.log"
    local T0; T0=$(date +%s)

    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" --seed "${SEED}" \
        --spectral_enable_node_selection 1 \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model "${T_MODEL}" \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop 3000 \
        --student_lr ${SLR} --student_wd ${SWD} \
        --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
        --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LKD} \
        --device cuda:${GPU_ID} \
        > "${LOG}" 2>&1
    local STATUS=$?; local T1; T1=$(date +%s); local DT=$((T1-T0))

    local SA; SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    local TA; TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    local GAP; GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
    local CR; CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG}")
    local NO; NO=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG}")
    local NC; NC=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG}")

    # acc < 1.0 이면 % 환산
    for V in SA TA; do
        eval "local _V=\${$V}"
        if [ -n "${_V}" ] && (( $(awk "BEGIN {print (${_V} != \"N/A\" && ${_V}+0 < 1.0)}") )); then
            eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
        fi
    done

    local STATUS_STR="SUCCESS"; [ ${STATUS} -ne 0 ] && STATUS_STR="FAILED"
    echo -e "${GREEN}  T=${TA}% S=${SA}% gap=${GAP}pp [${DT}s]${NC}"
    echo "${DS},${SEED},${COMP_LEVEL},${TTYPE},${DSTYPE},${NM},${SLR},${SWD},"\
"${LSPEC},${LHET},${LKD},${NSEL},${TA},${SA},${GAP},${CR},${NO},${NC},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

TOTAL=$(( ${#TEACHER_TYPES[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} ))
echo ""
echo "=========================================="
echo " Strategy 16a: Teacher Model Comparison"
echo "=========================================="
echo "Teacher types: ${TEACHER_TYPES[@]}"
echo "Datasets:      ${DATASETS[@]}"
echo "Seeds:         ${SEEDS[@]}"
echo "Comp level:    ${COMP_LEVEL} (fixed)"
echo "Total:         ${TOTAL} experiments  (4 teachers × 7 datasets × 3 seeds)"
echo "  ※ pubmed/flickr: spectral_importance 고정 (spectral_hetero는 O(n²) 불가)"
echo "Temp ckpt dir: ${TEMP_CKPT_DIR}  (auto-deleted after run)"
echo "Results:       ${RESULTS_DIR}"
echo ""

CURRENT=0
FAIL=0

for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        for TTYPE in "${TEACHER_TYPES[@]}"; do
            CURRENT=$((CURRENT+1))
            echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} teacher=${TTYPE}${NC}"

            # Step 1: Teacher 학습 (temp ckpt)
            TEMP_CKPT=$(train_teacher_temp "${DS}" "${SEED}" "${TTYPE}" 2>&1)
            # 마지막 줄이 ckpt 경로
            TEMP_CKPT=$(echo "${TEMP_CKPT}" | tail -1)

            if [ ! -f "${TEMP_CKPT}" ]; then
                echo -e "${RED}  [SKIP] Teacher training failed${NC}"
                FAIL=$((FAIL+1))
                continue
            fi

            # Step 2: Condensation + Student
            run_and_append "${DS}" "${SEED}" "${TTYPE}" "${TEMP_CKPT}" || FAIL=$((FAIL+1))

            # Step 3: temp ckpt 삭제 (CSV만 보존)
            rm -f "${TEMP_CKPT}"
            echo -e "  [Ckpt deleted]"
        done
    done
done

# 임시 디렉토리 정리
rm -rf "${TEMP_CKPT_DIR}"

echo ""
echo "=========================================="
echo " 16a Complete  (failures: ${FAIL}/${TOTAL})"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. teacher_type별 teacher_acc 차이 (Phase 1 quality)"
echo "  2. teacher_acc → student_acc gap 전파 패턴"
echo "  3. hetero/homo dataset에서 각 teacher 우위 여부"
echo "  4. 좋은 조합은 추후 16a_rerun.sh에서 checkpoint 보존하여 재실험"
echo ""
