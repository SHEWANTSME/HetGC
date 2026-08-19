#!/bin/bash
################################################################################
# compare_advanced_strategies22.sh — Focused Re-ablation after Strategy 21
#
# 21번 결과 반영:
#   - 가설 "극단 압축에서 L_spec/L_het 유의미" → 기각
#   - 새 관찰: actor/squirrel에서 comp≈0.03~0.05 구간에 spec_het 이득 (+5~+8pp)
#   - amazon-ratings는 역방향 (느슨해질수록 spec_het 해로움)
#   - chameleon/roman-empire/flickr/wisconsin/cornell 는 loss effect 없음 → 제외
#
# 22번 설계 (세션 21 논의 반영):
#   1. Dataset: actor, squirrel, amazon-ratings  (3개만)
#   2. Comp: 중간대 조밀화 (0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15)
#   3. Loss: dm_only, het_only, spec_only, spec_het + raw_subgraph (신규, bypass flag)
#   4. Node method: random, spectral_importance (2개만, deterministic vs stochastic 대조)
#   5. λ_kd=0 고정, teacher 로드 생략 (코드 수정 P6 적용 가정)
#   6. cond_epochs=1000, student_lr=0.01, student_wd=0.0005 (21번과 동일)
#
# Pre-flight 필요 (22번 실행 전 코드 수정):
#   (A) SpectralSubgraphSampler.forward() 에 --bypass_spectral_reconstruction 분기 추가
#   (B) λ_kd=0일 때 teacher 로드/forward/kd_classifier 생성 생략 (선택, 시간 절약용)
#   (C) student_acc < 5.0 시 FAILED_COLLAPSE 로 status 표기
#
# Grid:
#   3 datasets × 7 comps × 5 losses × 2 methods × 5 seeds = 1050 실험
#   (21번 3100개의 1/3, Teacher 생략 시 런타임도 훨씬 짧음)
#
# 실행: bash scripts/compare_advanced_strategies22.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== Core config ========================

ALL_DATASETS=("actor" "squirrel" "amazon-ratings")
SEEDS=(42 100 200 300 400)
GPU_ID=1

COND_EPOCHS=1000
COND_LR=0.01
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5
USE_SPARSE=1

STUDENT_LR=0.01
STUDENT_WD=0.0005

# Teacher ckpt는 λ_kd=0이라 load만 하거나 (Pre-flight B 미적용), 아예 생략 (Pre-flight B 적용)
# 여기선 기존 cache 경로 유지 — 코드 수정 여부에 따라 자동 처리됨
GPRGNN_CACHE="logs/teacher_checkpoints/shared_v2_gprgnn_orig_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/ablation22_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "phase,dataset,seed,compression_level,loss_combo,lambda_spec,lambda_het,lambda_kd,bypass_spectral,"\
"dataset_type,node_method,student_lr,student_wd,n_nodes_selected,"\
"use_sparse_adj,teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,status" > "${SUMMARY_FILE}"

GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Dataset config ========================

get_dataset_config() {
    # type,default_node_method,n_nodes,n_classes
    case "$1" in
        actor)          echo "hetero,spectral_importance,7600,5";;
        squirrel)       echo "hetero,spectral_importance,5201,5";;
        amazon-ratings) echo "hetero,spectral_importance,24492,5";;
    esac
}

# 중간대 조밀화: 21번에서 loss effect가 살아있던 0.03~0.05 전후를 샘플링
COMP_LEVELS=(0.01 0.02 0.03 0.05 0.08 0.10 0.15)

NODE_METHODS=("random" "spectral_importance")

get_n_selected() {
    local N_ORIG=$1 LEVEL=$2 N_CLS=$3
    local N; N=$(awk "BEGIN {printf \"%.0f\", ${N_ORIG} * ${LEVEL}}")
    local MIN_N=$(( N_CLS * 3 ))
    [ "${MIN_N}" -lt 10 ] && MIN_N=10
    [ "${N}" -lt "${MIN_N}" ] && N="${MIN_N}"
    echo "${N}"
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Loss configs ========================
#
# 5 combos: 4 from 21번 + raw_subgraph (spectral reconstruction bypass)
# format: "λ_spec λ_het λ_kd bypass label"
#
# raw_subgraph : condenser가 spectral reconstruction 건너뛰고 adj_orig_sub 그대로 사용
#                → dm_only와의 차이 = "spectral reconstruction (σ(1) initial coeff) 의 기여"
#                → spec_het와의 차이 = "spectral_coeffs 학습의 기여"

LOSS_CONFIGS=(
    "0.0 0.0 0.0 1 raw_subgraph"
    "0.0 0.0 0.0 0 dm_only"
    "0.0 1.0 0.0 0 het_only"
    "1.0 0.0 0.0 0 spec_only"
    "1.0 1.0 0.0 0 spec_het"
)

# ======================== Run function ========================

run_one() {
    local PHASE=$1 DS=$2 SEED=$3 COMP_LEVEL=$4 LSPEC=$5 LHET=$6 LKD=$7 BYPASS=$8 LLABEL=$9 NM=${10}

    local DS_CFG; DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE _DEFAULT_NM N_ORIG N_CLS <<< "${DS_CFG}"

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
        --bypass_spectral_reconstruction "${BYPASS}" \
        --teacher_ckpt "${TCKPT}" \
        --teacher_model GPRGNN \
        --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
        --teacher_hidden ${TEACHER_HIDDEN} \
        --student_loop 3000 \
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

    # Convert 0~1 format to percentage
    for V in SA TA; do
        eval "_V=\${$V}"
        if [ -n "${_V}" ] && [ "${_V}" != "N/A" ] && \
           (( $(awk "BEGIN {print (${_V}+0 < 1.0)}") )); then
            eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
        fi
    done

    # Status: SUCCESS / FAILED / FAILED_OOM / FAILED_COLLAPSE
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

    echo "  → T=${TA}% S=${SA}% gap=${GAP}pp [${STATUS_STR}]"
    echo "${PHASE},${DS},${SEED},${COMP_LEVEL},${LLABEL},${LSPEC},${LHET},${LKD},${BYPASS},"\
"${DSTYPE},${NM},${STUDENT_LR},${STUDENT_WD},${NSEL},"\
"${USE_SPARSE},${TA},${SA},${GAP},${CR},${NO},${NC2},${STATUS_STR}" >> "${SUMMARY_FILE}"
}

# ======================== Header ========================

TOTAL=0
for DS in "${ALL_DATASETS[@]}"; do
    TOTAL=$(( TOTAL + ${#LOSS_CONFIGS[@]} * ${#NODE_METHODS[@]} * ${#COMP_LEVELS[@]} * ${#SEEDS[@]} ))
done

echo ""
echo "============================================================"
echo " Strategy 22: Focused Re-ablation (post-21 findings)"
echo "============================================================"
echo "Datasets: ${ALL_DATASETS[@]} (3)"
echo "Loss combos: raw_subgraph, dm_only, het_only, spec_only, spec_het (λ_kd=0)"
echo "Node methods: ${NODE_METHODS[@]}"
echo "Comp levels: ${COMP_LEVELS[@]} (mid-range densification)"
echo "Seeds: ${SEEDS[@]}"
echo "Student: lr=${STUDENT_LR}, wd=${STUDENT_WD}"
echo ""
echo "Total: ${TOTAL} experiments"
echo "Results: ${RESULTS_DIR}/"
echo "============================================================"
echo ""

# ======================== Main grid ========================

CURRENT=0
for DS in "${ALL_DATASETS[@]}"; do
    for CL in "${COMP_LEVELS[@]}"; do
        for LC in "${LOSS_CONFIGS[@]}"; do
            read -r LSPEC LHET LKD BYPASS LLABEL <<< "${LC}"
            for NM in "${NODE_METHODS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    CURRENT=$((CURRENT+1))
                    echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} c=${CL} s=${SEED} loss=${LLABEL} method=${NM}${NC}"
                    run_one "M" "${DS}" "${SEED}" "${CL}" "${LSPEC}" "${LHET}" "${LKD}" "${BYPASS}" "${LLABEL}" "${NM}"
                done
            done
        done
    done
done

# ======================== Final summary ========================

SUCCESS_CNT=$(grep -c ",SUCCESS$" "${SUMMARY_FILE}" || echo 0)
FAILED_CNT=$(grep -cE ",FAILED(_OOM)?$" "${SUMMARY_FILE}" || echo 0)
COLLAPSE_CNT=$(grep -c ",FAILED_COLLAPSE$" "${SUMMARY_FILE}" || echo 0)

echo ""
echo "============================================================"
echo " 22 Complete — Focused Re-ablation"
echo "============================================================"
echo "Results CSV: ${SUMMARY_FILE}"
echo ""
echo "  SUCCESS:         ${SUCCESS_CNT}"
echo "  FAILED:          ${FAILED_CNT}"
echo "  FAILED_COLLAPSE: ${COLLAPSE_CNT}"
echo ""
echo "분석 포인트:"
echo "  1. actor/squirrel × comp=0.03~0.10 에서 spec_het vs dm_only gap 일관되는가?"
echo "     → 기준: 5 seeds mean gap > +3pp AND (mean - std) > 0"
echo ""
echo "  2. raw_subgraph vs dm_only 비교 (신규):"
echo "     → spectral reconstruction 초기값(σ(1) coeff)의 순수 기여"
echo "     → 0에 가까우면 논문에서 'subgraph_only'로 리네이밍 고려"
echo ""
echo "  3. raw_subgraph vs spec_het 비교 (신규):"
echo "     → spectral_coeffs 학습 자체의 기여"
echo "     → 이게 크면 '학습 가능한 spectral refinement' 가 contribution"
echo ""
echo "  4. amazon-ratings 의 역방향 현상: 느슨해질수록 spec_het가 왜 해로운가?"
echo "     → EdgeDensity_syn / SpectralEnergy_diff 와 correlation 보기"
echo ""
echo "분석 예시:"
echo "  df = pd.read_csv('${SUMMARY_FILE}')"
echo "  df = df[df['status']=='SUCCESS']"
echo "  piv = df.groupby(['dataset','compression_level','node_method','loss_combo'])['student_acc'].mean().unstack('loss_combo')"
echo "  piv['gap_sh'] = piv['spec_het'] - piv['dm_only']"
echo "  piv['gap_raw_dm'] = piv['dm_only'] - piv['raw_subgraph']"
echo "  piv['gap_raw_sh'] = piv['spec_het'] - piv['raw_subgraph']"
echo ""