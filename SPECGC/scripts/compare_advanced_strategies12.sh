#!/bin/bash
################################################################################
# compare_advanced_strategies12.sh
#
# 핵심 변경: SimGC_new.py로 teacher 별도 학습 (warmstart, 분기별 lr, 동결 등)
#            → ckpt를 run_strategy_with_student.py에 전달
#
# 실험 설계:
#   극단적 압축률: 0.001(0.1%), 0.005(0.5%), 0.01(1%), 0.03(3%), 0.05(5%)
#   Node methods: spectral_hetero, spectral_importance, random
#   Single-stage only (operator는 이 구간에서 효과 없음)
#   데이터셋: squirrel, chameleon, actor, cora, citeseer (소규모 제외)
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 실험 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer")
SEEDS=(42 100 200)
GPU_ID=0

COMP_LEVELS=("0.001" "0.005" "0.01" "0.03" "0.05")
NODE_METHODS=("spectral_hetero" "spectral_importance" "random")

# ---- Data Split (teacher/student 동일) ----
OVERRIDE_FIXED_SPLIT=1
CV_KFOLD=10
CV_FOLD_INDEX=0
SPLIT_SEED=42

# ---- Teacher (SimGC_new.py 기본값 = 검증된 설정) ----
TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
TEACHER_LOOP=3000
TEACHER_LR=0.01 #0.003
TEACHER_WD=0.0005 #0.005

# ---- Spectral Subgraph ----
SPECTRAL_ENERGY_RETENTION=0.95
SPECTRAL_N_COMPONENTS=100
SPECTRAL_ENABLE_NODE_SELECTION=1

# ---- TGSC ----
COND_EPOCHS=500
COND_LR=0.01
LAMBDA_SPEC=5.0
LAMBDA_HET=1.0
LAMBDA_KD=1.0
ADJ_RECONSTRUCTION="raw"

# ---- Student ----
STUDENT_LOOP=3000
STUDENT_LR=0.05
STUDENT_WD=0.0005
STUDENT_HIDDEN=256
STUDENT_MODEL_TYPE="gprgnn"

# ---- 결과 ----
TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies12_a_${TIMESTAMP}"
TEACHER_CACHE_DIR="logs/teacher_checkpoints/compare_strategies12_a_teacher_ckpt"
mkdir -p "${RESULTS_DIR}" "${TEACHER_CACHE_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,node_method,n_nodes_selected,total_condensing_time,student_train_time,total_time,teacher_acc,student_acc,teacher_student_gap_pp,compression_ratio,n_nodes_original,n_nodes_condensed,class_dist_kl,homophily_orig,homophily_syn,homophily_diff,edge_density_orig,edge_density_syn,spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

# ======================== 색상 ========================
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        "squirrel") echo 5201;; "chameleon") echo 2277;; "actor") echo 7600;;
        "cora") echo 2708;; "citeseer") echo 3327;; *) echo 0;;
    esac
}

get_n_selected() {
    local N_ORIG; N_ORIG=$(get_n_nodes "$1")
    [ "${N_ORIG}" -eq 0 ] && echo 0 && return
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * $2}")
    [ "${N}" -lt 10 ] && N=10
    echo "${N}"
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo ""; }

is_heterophily() {
    case "$1" in "squirrel"|"chameleon"|"actor") return 0;; *) return 1;; esac
}

# ======================== Teacher Training via SimGC_new.py ========================

train_teacher_once() {
    local DATASET=$1
    local SEED=$2

    local CKPT_FILE="${TEACHER_CACHE_DIR}/${DATASET}_${TEACHER_MODEL}_seed${SEED}.pt"
    local TEACHER_LOG="${RESULTS_DIR}/${DATASET}_s${SEED}_teacher.log"

    # Already cached?
    if [ -f "${CKPT_FILE}" ]; then
        echo -e "${GREEN}[Teacher] Cached: ${CKPT_FILE}${NC}"
        return 0
    fi

    echo -e "${CYAN}[Teacher] Training ${DATASET} seed=${SEED} via SimGC_new.py ...${NC}"
    
    # --teacher_use_raw_adj 1 \   # <--- 이 줄을 반드시 추가해 주세요! 이거 추가한 다음에 실제로 어떻게 나오는지 확인해보자
    # 저게 문제가 아니고, SimGC_new.py에서 정의된 torch.stack([row,col]) 이걸 [col,row]로 바꾸면 된다.
    python "${BASE_DIR}/SimGC_new.py" \
        --dataset "${DATASET}" \
        --seed "${SEED}" \
        --teacher_model "${TEACHER_MODEL}" \
        --nlayers "${TEACHER_NLAYERS}" \
        --dropout "${TEACHER_DROPOUT}" \
        --teacher_hidden "${TEACHER_HIDDEN}" \
        --teacher_model_loop "${TEACHER_LOOP}" \
        --lr_teacher_model "${TEACHER_LR}" \
        --teacher_weight_decay "${TEACHER_WD}" \
        --gpu_id "${GPU_ID}" \
        --force_retrain_teacher 0 \
        --save 1 \
        --save_tag "s12" \
        --gpr_variant "original" \
        --gpr_alpha 0.1 \
        --gpr_init "PPR" \
        --gpr_dprate 0.0 \
        --hybrid_init_gpr_from_ckpt 1 \
        --hybrid_freeze_gpr_epochs 3000 \
        --hybrid_lr_gpr 0.0005 \
        --hybrid_lr_asgc 0.003 \
        --hybrid_lr_mix 0.0005 \
        --hybrid_w_scheduler "adaptive" \
        --use_class_weight 1 \
        --teacher_use_raw_adj 0 \
        --teacher_early_stop 1 \
        --teacher_patience 100 \
        --teacher_scheduler 1 \
        --override_fixed_split "${OVERRIDE_FIXED_SPLIT}" \
        --cv_kfold "${CV_KFOLD}" \
        --cv_fold_index "${CV_FOLD_INDEX}" \
        --split_seed "${SPLIT_SEED}" \
        > "${TEACHER_LOG}" 2>&1

    local STATUS=$?
    if [ ${STATUS} -ne 0 ]; then
        echo -e "${RED}[Teacher] FAILED for ${DATASET} seed=${SEED}${NC}"
        tail -5 "${TEACHER_LOG}" 2>/dev/null || true
        return 1
    fi

    # Extract teacher accuracy
    local TEACHER_ACC
    TEACHER_ACC=$(grep -oP "Test@Best-Val = \K[0-9.]+" "${TEACHER_LOG}" | tail -1)
    echo -e "${GREEN}[Teacher] ${DATASET} seed=${SEED}: ${TEACHER_ACC}%${NC}"

    # Find the saved ckpt (SimGC_new.py saves to complex path)
    local CKPT_FROM_LOG
    CKPT_FROM_LOG=$(grep -oP "ckpt=\K[^ ]+" "${TEACHER_LOG}" | tail -1)

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        # Fallback: search in teacher_checkpoints directory
        CKPT_FROM_LOG=$(find "${BASE_DIR}/logs/teacher_checkpoints" -type f -name "${DATASET}_Hybrid_original_n${TEACHER_NLAYERS}_k${CV_KFOLD}f${CV_FOLD_INDEX}_${SEED}.pt" 2>/dev/null | sort -r | head -1)
    fi

    if [ -z "${CKPT_FROM_LOG}" ] || [ ! -f "${CKPT_FROM_LOG}" ]; then
        echo -e "${RED}[Teacher] Ckpt not found for ${DATASET} seed=${SEED}${NC}"
        return 1
    fi

    cp "${CKPT_FROM_LOG}" "${CKPT_FILE}"
    echo -e "${GREEN}[Teacher] Saved to: ${CKPT_FILE}${NC}"
    return 0
}

# ======================== Condensation Runner ========================

run_condensation() {
    local DS=$1 SEED=$2 NM=$3 NSEL=$4 LOG=$5 TCKPT=$6

    python "${BASE_DIR}/run_strategy_with_student.py" \
        --dataset "${DS}" \
        --seed "${SEED}" \
        --strategy spectral_subgraph \
        --spectral_energy_retention ${SPECTRAL_ENERGY_RETENTION} \
        --spectral_n_components ${SPECTRAL_N_COMPONENTS} \
        --spectral_enable_node_selection ${SPECTRAL_ENABLE_NODE_SELECTION} \
        --spectral_n_selected_nodes "${NSEL}" \
        --spectral_node_selection_method "${NM}" \
        --adj_sparsify_knn 0 \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model "${TEACHER_MODEL}" \
        --nlayers ${TEACHER_NLAYERS} \
        --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --teacher_variant "original" \
        --teacher_alpha 0.1 \
        --teacher_init "PPR" \
        --teacher_dprate 0.0 \
        --student_loop ${STUDENT_LOOP} \
        --student_lr ${STUDENT_LR} \
        --student_wd ${STUDENT_WD} \
        --student_hidden ${STUDENT_HIDDEN} \
        --student_model_type ${STUDENT_MODEL_TYPE} \
        --cond_epochs ${COND_EPOCHS} \
        --cond_lr ${COND_LR} \
        --lambda_spec ${LAMBDA_SPEC} \
        --lambda_het ${LAMBDA_HET} \
        --lambda_kd ${LAMBDA_KD} \
        --adj_reconstruction ${ADJ_RECONSTRUCTION} \
        --device cuda:${GPU_ID} \
        --override_fixed_split ${OVERRIDE_FIXED_SPLIT} \
        --cv_kfold ${CV_KFOLD} \
        --cv_fold_index ${CV_FOLD_INDEX} \
        --split_seed ${SPLIT_SEED} \
        > "${LOG}" 2>&1

    return $?
}

# ======================== Log Parsing ========================

parse_and_append() {
    local DS=$1 SEED=$2 LEVEL=$3 NM=$4 NSEL=$5 LOG=$6 DT=$7 STATUS=$8

    local CT ST
    CT=$(safe_grep "Condensing Time:\s*\K[0-9.]+" "${LOG}")
    [ -z "${CT}" ] && CT=$(safe_grep "Condensation completed in\s+\K[0-9.]+" "${LOG}")
    [ -z "${CT}" ] && CT="N/A"
    ST=$(safe_grep "Student Train Time:\s*\K[0-9.]+" "${LOG}"); [ -z "${ST}" ] && ST="N/A"

    local SA TA GAP
    SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    if [ -n "${SA}" ] && [[ "${SA}" =~ ^[0-9]+\.?[0-9]*$ ]]; then
        (( $(awk "BEGIN {print (${SA} < 1.0)}") )) && SA=$(awk "BEGIN {printf \"%.2f\", ${SA} * 100}")
    else SA="N/A"; fi
    TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG}")
    if [ -n "${TA}" ] && [[ "${TA}" =~ ^[0-9]+\.?[0-9]*$ ]]; then
        (( $(awk "BEGIN {print (${TA} < 1.0)}") )) && TA=$(awk "BEGIN {printf \"%.2f\", ${TA} * 100}")
    else TA="N/A"; fi
    GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}"); [ -z "${GAP}" ] && GAP="N/A"

    local CR NO NC2
    CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG}"); [ -z "${CR}" ] && CR="N/A"
    NO=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG}"); [ -z "${NO}" ] && NO="N/A"
    NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG}"); [ -z "${NC2}" ] && NC2="N/A"

    local CKL HO HS HD EDO EDS SEO SES SED
    CKL=$(safe_grep "ClassDist_KL:\s*\K-?[0-9.]+" "${LOG}"); [ -z "${CKL}" ] && CKL="N/A"
    HO=$(safe_grep "Homophily_orig:\s*\K[0-9.]+" "${LOG}"); [ -z "${HO}" ] && HO="N/A"
    HS=$(safe_grep "Homophily_syn:\s*\K[0-9.]+" "${LOG}"); [ -z "${HS}" ] && HS="N/A"
    HD=$(safe_grep "Homophily_diff:\s*\K[0-9.]+" "${LOG}"); [ -z "${HD}" ] && HD="N/A"
    EDO=$(safe_grep "EdgeDensity_orig:\s*\K[0-9.]+" "${LOG}"); [ -z "${EDO}" ] && EDO="N/A"
    EDS=$(safe_grep "EdgeDensity_syn:\s*\K[0-9.]+" "${LOG}"); [ -z "${EDS}" ] && EDS="N/A"
    SEO=$(safe_grep "SpectralEnergy_orig:\s*\K-?[0-9.]+" "${LOG}"); [ -z "${SEO}" ] && SEO="N/A"
    SES=$(safe_grep "SpectralEnergy_syn:\s*\K-?[0-9.]+" "${LOG}"); [ -z "${SES}" ] && SES="N/A"
    SED=$(safe_grep "SpectralEnergy_diff:\s*\K-?[0-9.]+" "${LOG}"); [ -z "${SED}" ] && SED="N/A"

    echo -e "${GREEN}  T=${TA}% S=${SA}% Gap=${GAP} R=${CR}x (${NSEL} nodes)${NC}"
    echo "${DS},${SEED},${LEVEL},${NM},${NSEL},${CT},${ST},${DT},${TA},${SA},${GAP},${CR},${NO},${NC2},${CKL},${HO},${HS},${HD},${EDO},${EDS},${SEO},${SES},${SED},${STATUS}" >> "${SUMMARY_FILE}"
}

# ======================== 메인 루프 ========================

TOTAL=$((${#DATASETS[@]} * ${#SEEDS[@]} * ${#COMP_LEVELS[@]} * ${#NODE_METHODS[@]}))

echo ""
echo "=========================================="
echo " Strategy 12: SimGC_new.py teacher + extreme compression"
echo "=========================================="
echo "Teacher:     ${TEACHER_MODEL} via SimGC_new.py (warmstart, freeze, adaptive w)"
echo "             loop=${TEACHER_LOOP} lr=${TEACHER_LR} wd=${TEACHER_WD}"
echo "Compression: ${COMP_LEVELS[@]}"
echo "Node:        ${NODE_METHODS[@]}"
echo "Datasets:    ${DATASETS[@]}"
echo "Seeds:       ${SEEDS[@]}"
echo "Total:       ${TOTAL} condensation experiments (+teacher training)"
echo "Results:     ${RESULTS_DIR}"
echo "Teacher ckpt: ${TEACHER_CACHE_DIR}"
echo ""

# ===== Phase 1: Train all teachers =====
echo -e "${YELLOW}========== Phase 1: Teacher Training ==========${NC}"

TEACHER_FAIL=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        train_teacher_once "${DS}" "${SEED}" || {
            echo -e "${RED}[SKIP] Teacher failed for ${DS} seed=${SEED}${NC}"
            TEACHER_FAIL=$((TEACHER_FAIL + 1))
        }
    done
done

echo ""
if [ ${TEACHER_FAIL} -gt 0 ]; then
    echo -e "${RED}WARNING: ${TEACHER_FAIL} teacher(s) failed${NC}"
fi

# ===== Phase 2: Condensation experiments =====
echo -e "${YELLOW}========== Phase 2: Condensation Experiments ==========${NC}"

CURRENT=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        TCKPT="${TEACHER_CACHE_DIR}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt"
        if [ ! -f "${TCKPT}" ]; then
            echo -e "${RED}[SKIP] No teacher for ${DS} seed=${SEED}${NC}"
            # Write FAILED rows
            for LEVEL in "${COMP_LEVELS[@]}"; do
                for NM in "${NODE_METHODS[@]}"; do
                    CURRENT=$((CURRENT+1))
                    NSEL=$(get_n_selected "${DS}" "${LEVEL}")
                    echo "${DS},${SEED},${LEVEL},${NM},${NSEL},N/A,N/A,0,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,TEACHER_FAILED" >> "${SUMMARY_FILE}"
                done
            done
            continue
        fi

        for LEVEL in "${COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${DS}" "${LEVEL}")
            [ "${NSEL}" -le 0 ] && continue

            for NM in "${NODE_METHODS[@]}"; do
                CURRENT=$((CURRENT+1))
                echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} c=${LEVEL} n=${NM} (${NSEL} nodes)${NC}"

                LOG="${RESULTS_DIR}/${DS}_s${SEED}_${LEVEL}_${NM}.log"
                T0=$(date +%s)
                run_condensation "${DS}" "${SEED}" "${NM}" "${NSEL}" "${LOG}" "${TCKPT}"
                ST=$?; T1=$(date +%s); DT=$((T1-T0))

                if [ ${ST} -ne 0 ]; then
                    echo -e "${RED}[FAIL] ${LOG}${NC}"
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${NM}" "${NSEL}" "${LOG}" "${DT}" "FAILED"
                else
                    parse_and_append "${DS}" "${SEED}" "${LEVEL}" "${NM}" "${NSEL}" "${LOG}" "${DT}" "SUCCESS"
                fi
            done
        done
    done
done

echo ""
echo "=========================================="
echo " compare_advanced_strategies12.sh Complete"
echo "=========================================="
echo "CSV:          ${SUMMARY_FILE}"
echo "Teacher ckpt: ${TEACHER_CACHE_DIR}"
echo "Logs:         ${RESULTS_DIR}"
echo ""
echo "분석 포인트:"
echo "  1. Teacher accuracy 개선 여부 (SimGC_new.py의 warmstart/동결/분기별lr)"
echo "  2. 극단적 압축(0.1%~5%)에서 spectral_hetero > random 확인"
echo "  3. 0.1%(1000x)에서 10노드로 어떤 성능이 나오는지"
echo ""
