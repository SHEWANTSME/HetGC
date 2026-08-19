#!/bin/bash
################################################################################
# generate_analysis.sh
#
# T-SNE 보완: 종합 Condensation 분석 시각화 + 정량 지표 생성
#
# 각 dataset × compression_level 조합마다 3×3 분석 figure 생성:
#   Row 0: Clustering Metrics Table | Spectral Embedding Orig | Spectral Embedding Cond
#   Row 1: Homophily Heatmap Orig   | Homophily Heatmap Cond  | Eigenvalue Distribution
#   Row 2: Class Distribution       | Feature Distance Orig   | Feature Distance Cond
#
# 정량 지표:
#   - Silhouette Score, Davies-Bouldin Index, Intra/Inter Distance Ratio
#   - Homophily diagonal, Transition MAE, Class Distribution KL
#
# 사전 조건: bash scripts/pretrain_teachers_shared.sh (teacher 캐시 필요)

# visualize_analysis.py는 없고, analysis_results.ipynb의 셀에 있음. 그거로 실행해보면 됨
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== pyenv 환경 활성화 ========================
export PATH="$HOME/.pyenv/bin:$PATH"
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"
pyenv activate myenv

# ======================== 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer")
SEED=42
GPU_ID=0

# 대표 압축률
COMP_LEVELS=("0.01" "0.05")

TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v1_teacher_ckpt"

# ---- 결과 ----
OUTPUT_DIR="logs/figures/analysis"
mkdir -p "${OUTPUT_DIR}"

# ======================== 색상 ========================
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Teacher Cache Check ========================

echo ""
echo "=========================================="
echo " Comprehensive Condensation Analysis"
echo "=========================================="
echo "Datasets: ${DATASETS[@]}"
echo "Compression levels: ${COMP_LEVELS[@]}"
echo "Seed:     ${SEED}"
echo "Output:   ${OUTPUT_DIR}"
echo ""

echo -e "${YELLOW}========== Teacher Cache Check ==========${NC}"
TEACHER_FAIL=0
for DS in "${DATASETS[@]}"; do
    CKPT_FILE="${TEACHER_CACHE_DIR}/${DS}_Hybrid_seed${SEED}.pt"
    if [ -f "${CKPT_FILE}" ]; then
        echo -e "${GREEN}[OK] ${CKPT_FILE}${NC}"
    else
        echo -e "${RED}[MISSING] ${CKPT_FILE}${NC}"
        TEACHER_FAIL=$((TEACHER_FAIL + 1))
    fi
done

if [ ${TEACHER_FAIL} -gt 0 ]; then
    echo ""
    echo -e "${RED}ERROR: ${TEACHER_FAIL} teacher checkpoint(s) not found.${NC}"
    echo -e "${RED}       먼저 실행: bash scripts/pretrain_teachers_shared.sh${NC}"
    exit 1
fi
echo ""

# ======================== 분석 실행 ========================

echo -e "${YELLOW}========== Running Analysis ==========${NC}"

TOTAL=$((${#DATASETS[@]} * ${#COMP_LEVELS[@]}))
CURRENT=0
FAIL_COUNT=0

for DS in "${DATASETS[@]}"; do
    for LEVEL in "${COMP_LEVELS[@]}"; do
        CURRENT=$((CURRENT + 1))
        echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} compression=${LEVEL}${NC}"

        T0=$(date +%s)
        python "${BASE_DIR}/visualize_analysis.py" \
            --dataset "${DS}" \
            --compression_level "${LEVEL}" \
            --seed "${SEED}" \
            --teacher_cache_dir "${TEACHER_CACHE_DIR}" \
            --output_dir "${OUTPUT_DIR}" \
            --device "cuda:${GPU_ID}"
        STATUS=$?
        T1=$(date +%s)
        DT=$((T1 - T0))

        if [ ${STATUS} -eq 0 ]; then
            echo -e "${GREEN}  [OK] ${DS} c=${LEVEL} (${DT}s)${NC}"
        else
            echo -e "${RED}  [FAIL] ${DS} c=${LEVEL}${NC}"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
        echo ""
    done
done

echo ""
echo "=========================================="
echo " Analysis Complete"
echo "=========================================="
echo "Output: ${OUTPUT_DIR}/"
echo "  Total:  ${TOTAL} analysis figures"
echo "  Failed: ${FAIL_COUNT}"
echo ""
echo "생성된 파일 목록:"
ls -la "${OUTPUT_DIR}/"*.png 2>/dev/null || true
echo ""
echo "분석 포인트:"
echo "  1. Silhouette: hetero에서 낮은 것이 정상 (클래스별 feature 분리 약함)"
echo "  2. Homophily heatmap: condensed가 original 패턴을 보존하는지 확인"
echo "  3. Spectral embedding: T-SNE와 달리 구조 정보 반영 — 다른 패턴 가능"
echo "  4. Eigenvalue distribution: 주파수 특성 보존 여부 확인"
echo "  5. Feature distance boxplot: intra vs inter 거리 겹침 정도 = 분류 난이도"
echo ""
