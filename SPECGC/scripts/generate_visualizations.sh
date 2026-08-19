#!/bin/bash
################################################################################
# generate_visualizations.sh
#
# 모델 프레임워크 구조도 + T-SNE 시각화 생성 스크립트
#
# [1] Framework Diagram
#   - TGSC 전체 파이프라인 구조도 (Phase 1/2/3) 생성
#   - 출력: logs/figures/framework_diagram.png
#
# [2] T-SNE: Original vs Condensed Graph
#   - 5개 dataset × 대표 압축률 조합으로 side-by-side T-SNE plot 생성
#   - 15a best 설정 사용 (dataset-type별 자동 선택)
#   - 출력: logs/figures/tsne/tsne_{dataset}_c{level}_s{seed}.png
#
# 사전 조건: bash scripts/pretrain_teachers_shared.sh (teacher 캐시 필요)

# visualize_tsne.py, visualize_framework.py는 없고, analysis_results.ipynb의 셀에 있음. 그거로 실행해보면 됨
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

# T-SNE 대표 압축률 (논문 figure용으로 2개 선택)
COMP_LEVELS=("0.01" "0.05")

TEACHER_CACHE_DIR="logs/teacher_checkpoints/shared_v1_teacher_ckpt"

# ---- 결과 ----
FIGURES_DIR="logs/figures"
TSNE_DIR="${FIGURES_DIR}/tsne"
mkdir -p "${FIGURES_DIR}" "${TSNE_DIR}"

# ======================== 색상 ========================
GREEN='\033[0;32m'; RED='\033[0;31m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

# ======================== Teacher Cache Check ========================

echo ""
echo "=========================================="
echo " Visualization Generation"
echo "=========================================="
echo "Datasets: ${DATASETS[@]}"
echo "T-SNE compression levels: ${COMP_LEVELS[@]}"
echo "Seed:     ${SEED}"
echo "Output:   ${FIGURES_DIR}"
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

# ======================== Part 1: Framework Diagram ========================

echo -e "${YELLOW}========== Part 1: Framework Diagram ==========${NC}"

python "${BASE_DIR}/visualize_framework.py" \
    --output "${FIGURES_DIR}/framework_diagram.png" \
    --dpi 200

if [ $? -eq 0 ]; then
    echo -e "${GREEN}[OK] Framework diagram generated${NC}"
else
    echo -e "${RED}[FAIL] Framework diagram generation failed${NC}"
fi
echo ""

# ======================== Part 2: T-SNE Visualizations ========================

echo -e "${YELLOW}========== Part 2: T-SNE Visualizations ==========${NC}"

TOTAL=$((${#DATASETS[@]} * ${#COMP_LEVELS[@]}))
CURRENT=0
FAIL_COUNT=0

for DS in "${DATASETS[@]}"; do
    for LEVEL in "${COMP_LEVELS[@]}"; do
        CURRENT=$((CURRENT + 1))
        echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS} compression=${LEVEL}${NC}"

        T0=$(date +%s)
        python "${BASE_DIR}/visualize_tsne.py" \
            --dataset "${DS}" \
            --compression_level "${LEVEL}" \
            --seed "${SEED}" \
            --teacher_cache_dir "${TEACHER_CACHE_DIR}" \
            --output_dir "${TSNE_DIR}" \
            --device "cuda:${GPU_ID}" \
            --perplexity 30 \
            --tsne_seed 42
        STATUS=$?
        T1=$(date +%s)
        DT=$((T1 - T0))

        if [ ${STATUS} -eq 0 ]; then
            echo -e "${GREEN}  [OK] ${DS} c=${LEVEL} (${DT}s)${NC}"
        else
            echo -e "${RED}  [FAIL] ${DS} c=${LEVEL}${NC}"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    done
done

echo ""
echo "=========================================="
echo " Visualization Complete"
echo "=========================================="
echo "Framework: ${FIGURES_DIR}/framework_diagram.png"
echo "T-SNE:     ${TSNE_DIR}/"
echo "  Total:   ${TOTAL} T-SNE plots"
echo "  Failed:  ${FAIL_COUNT}"
echo ""
echo "생성된 파일 목록:"
ls -la "${FIGURES_DIR}/framework_diagram.png" 2>/dev/null || true
ls -la "${TSNE_DIR}/"*.png 2>/dev/null || true
echo ""
