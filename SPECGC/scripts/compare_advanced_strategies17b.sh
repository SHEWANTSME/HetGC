#!/bin/bash
################################################################################
# compare_advanced_strategies17b.sh
#
# 17번 Series — λ_kd ablation: teacher quality vs KD strength
#
# 가설 검증: "약한 teacher(GPRGNN_original)의 KD loss는 uniform regularization
#            역할을 하여 L_spec+L_het가 condensation을 주도 → 더 좋은 그래프"
#
# 비교 설계:
#   (A) Hybrid     teacher + λ_kd=0.0  → KD 없음, spectral만
#   (B) Hybrid     teacher + λ_kd=0.5  │
#   (C) Hybrid     teacher + λ_kd=1.0  │ KD 강도별 효과
#   (D) Hybrid     teacher + λ_kd=2.0  │
#   (E) Hybrid     teacher + λ_kd=5.0  ↓ (16b에서 harmful 확인)
#   (F) GPRGNN_orig teacher + λ_kd=0.0 → KD 없음 + 약한 teacher
#   (G) GPRGNN_orig teacher + λ_kd=1.0 → 16a 조건 재현
#
# 해석 기준:
#   A ≈ G >> C  → teacher quality보다 KD 방향 중요 (uniform이든 0이든 similar)
#   G >> A ≈ C  → 약한 teacher의 soft label이 특별히 유용
#   A >> G ≈ C  → KD 자체가 없어야 최적 (pure spectral)
#
# ▸ λ_spec=10, λ_het=2 고정 (16b best, 모든 dataset)
# ▸ Datasets: squirrel(hetero), cora, citeseer, pubmed(homo) [actor/chameleon 제외: lambda 무관]
# ▸ compression_level=0.01 고정 (대표값)
#
# 사전 조건:
#   shared_v1_teacher_ckpt/     (Hybrid, 이미 존재)
#   shared_v2_gprgnn_orig_teacher_ckpt/  (GPRGNN_original)
#   bash scripts/pretrain_teachers_gprgnn_original.sh
#
# Total: 7 conditions × 4 datasets × 3 seeds = 84 experiments
# 실행: bash scripts/compare_advanced_strategies17b.sh   (GPU 1, 17a와 병렬 가능)
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

#DATASETS=("squirrel" "cora" "citeseer" "pubmed")
DATASETS=("chameleon")
SEEDS=(42 100 200)
GPU_ID=1

COMP_LEVEL="0.01"
COND_EPOCHS=1000
COND_LR=0.01

TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5

# λ_spec=10, λ_het=2 고정 (16b homo/hetero 공통 best base)
LSPEC="10.0"
LHET="2.0"

SMALL_CACHE="logs/teacher_checkpoints/shared_v1_teacher_ckpt"        # Hybrid
GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"  # GPRGNN_original

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies17b_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,teacher_type,lambda_spec,lambda_het,lambda_kd,"\
"condition_label,dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Conditions ========================
# format: "teacher_type teacher_model_arg lambda_kd condition_label"
CONDITIONS=(
    "Hybrid     Hybrid 0.0 Hybrid_kd0"
    "Hybrid     Hybrid 0.5 Hybrid_kd0.5"
    "Hybrid     Hybrid 1.0 Hybrid_kd1"
    "Hybrid     Hybrid 2.0 Hybrid_kd2"
    "Hybrid     Hybrid 5.0 Hybrid_kd5"
    "GPRGNN_orig GPRGNN 0.0 GPRorig_kd0"
    "GPRGNN_orig GPRGNN 1.0 GPRorig_kd1"
)

# ======================== Helpers ========================

get_n_nodes() {
    case "$1" in
        squirrel) echo 5201;; cora) echo 2708;;
        citeseer) echo 3327;; pubmed) echo 19717;; *) echo 0;;
    esac
}

get_n_classes() {
    case "$1" in
        squirrel) echo 5;; cora) echo 7;; citeseer) echo 6;; pubmed) echo 3;; *) echo 2;;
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
        squirrel) echo "hetero,spectral_hetero,0.01,0.0005";;
        cora|citeseer|pubmed) echo "homo,spectral_importance,0.01,0.0005";;
        *) echo "unknown,spectral_importance,0.01,0.0005";;
    esac
}

get_teacher_ckpt() {
    local DS=$1 SEED=$2 TTYPE=$3
    case "${TTYPE}" in
        Hybrid)     echo "${SMALL_CACHE}/${DS}_Hybrid_seed${SEED}.pt";;
        GPRGNN_orig) echo "${GPRGNN_CACHE}/${DS}_GPRGNN_original_seed${SEED}.pt";;
    esac
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Cache Check ========================

echo ""
echo "=========================================="
echo " Strategy 17b: λ_kd Ablation"
echo "             (Teacher Quality vs KD Strength)"
echo "=========================================="
echo "Datasets:    ${DATASETS[@]}"
echo "Seeds:       ${SEEDS[@]}"
echo "Comp:        ${COMP_LEVEL} (fixed)"
echo "Conditions:  ${#CONDITIONS[@]} (Hybrid×5 + GPRGNN_orig×2)"
echo "Total:       $(( ${#CONDITIONS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} )) experiments"
echo ""
echo "  A: Hybrid + λ_kd=0    → KD 없음, 순수 spectral"
echo "  C: Hybrid + λ_kd=1    → 기존 Hybrid (16b baseline)"
echo "  G: GPRGNN_orig + λ_kd=1 → 16a 조건 재현"
echo "  F: GPRGNN_orig + λ_kd=0 → KD 없음 + 약한 teacher"
echo ""

CACHE_FAIL=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        for COND in "${CONDITIONS[@]}"; do
            read -r TTYPE _TMODEL _LKD _CLBL <<< "${COND}"
            CKPT=$(get_teacher_ckpt "${DS}" "${SEED}" "${TTYPE}")
            if [ ! -f "${CKPT}" ]; then
                echo -e "${RED}[Missing] ${CKPT}${NC}"
                CACHE_FAIL=$((CACHE_FAIL+1))
            fi
        done
    done
done

# dedup message (같은 ckpt 여러 번 체크될 수 있음)
if [ "${CACHE_FAIL}" -gt 0 ]; then
    echo ""
    echo -e "${RED}ERROR: teacher checkpoint(s) missing.${NC}"
    echo "  Hybrid:       bash scripts/pretrain_teachers_shared.sh  (이미 있어야 함)"
    echo "  GPRGNN_orig:  bash scripts/pretrain_teachers_gprgnn_original.sh"
    exit 1
fi
echo -e "${GREEN}All teacher checkpoints found.${NC}"
echo ""

# ======================== 메인 루프 ========================

CURRENT=0
TOTAL=$(( ${#CONDITIONS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} ))

for DS in "${DATASETS[@]}"; do
    DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE NM SLR SWD <<< "${DS_CFG}"
    NSEL=$(get_n_selected "${DS}" "${COMP_LEVEL}")

    for SEED in "${SEEDS[@]}"; do
        for COND in "${CONDITIONS[@]}"; do
            read -r TTYPE TMODEL LKD CLBL <<< "${COND}"
            TCKPT=$(get_teacher_ckpt "${DS}" "${SEED}" "${TTYPE}")
            CURRENT=$((CURRENT+1))

            echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} s=${SEED} [${CLBL}] λ=(${LSPEC},${LHET},${LKD})${NC}"

            LOG="${RESULTS_DIR}/${DS}_s${SEED}_${CLBL}.log"
            T0=$(date +%s)

            python "${BASE_DIR}/run_strategy_with_student.py" \
                --dataset "${DS}" --seed "${SEED}" \
                --spectral_enable_node_selection 1 \
                --spectral_n_selected_nodes "${NSEL}" \
                --spectral_node_selection_method "${NM}" \
                --teacher_ckpt "${TCKPT}" \
                --teacher_model "${TMODEL}" \
                --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
                --teacher_hidden ${TEACHER_HIDDEN} \
                --student_loop 3000 \
                --student_lr ${SLR} --student_wd ${SWD} \
                --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
                --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LKD} \
                --device cuda:${GPU_ID} \
                > "${LOG}" 2>&1
            ST=$?; T1=$(date +%s); DT=$((T1-T0))

            SA=$(safe_grep  "Best Test Accuracy:\s*\K[0-9.]+"          "${LOG}")
            TA=$(safe_grep  "Teacher Test Accuracy:\s*\K[0-9.]+"       "${LOG}")
            GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
            CR=$(safe_grep  "Compression Ratio:\s*\K[0-9.]+"           "${LOG}")
            NO=$(safe_grep  "N_nodes_orig:\s*\K[0-9]+"                 "${LOG}")
            NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+"            "${LOG}")

            for V in SA TA; do
                eval "_V=\${$V}"
                if [ -n "${_V}" ] && [ "${_V}" != "N/A" ] && \
                   (( $(awk "BEGIN {print (${_V}+0 < 1.0)}") )); then
                    eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
                fi
            done

            STATUS_STR="SUCCESS"; [ ${ST} -ne 0 ] && STATUS_STR="FAILED"
            echo -e "${GREEN}  T=${TA}% S=${SA}% gap=${GAP}pp [${DT}s]${NC}"
            echo "${DS},${SEED},${COMP_LEVEL},${TTYPE},${LSPEC},${LHET},${LKD},"\
"${CLBL},${DSTYPE},${NM},${SLR},${SWD},${NSEL},"\
"${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
        done
    done
done

echo ""
echo "=========================================="
echo " 17b Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "해석 기준:"
echo "  A(Hybrid kd=0) ≈ G(GPRorig kd=1) >> C(Hybrid kd=1)"
echo "    → teacher quality보다 KD 강도 중요 (KD 없애거나 약하게 하면 동등)"
echo "  G >> A ≈ C"
echo "    → 약한 teacher의 soft label 자체가 특별히 유용"
echo "  A >> G ≈ C"
echo "    → KD 자체가 없어야 최적 (L_spec + L_het만으로 충분)"
echo ""
