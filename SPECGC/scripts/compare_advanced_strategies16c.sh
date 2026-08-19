#!/bin/bash
################################################################################
# compare_advanced_strategies16c.sh
#
# Phase 2: 전 dataset 압축률 스위프 (pubmed/flickr 포함)
#
# 16a(teacher 비교) 결과 확인 전이므로 teacher는 Hybrid(shared_v1/large) 고정.
# lambda도 dataset-type best 고정 (15a 기준).
# 모든 7개 dataset × 6 압축률 × 3 seeds = 126 experiments
#
# ▸ squirrel~citeseer: shared_v1 캐시 재사용
# ▸ pubmed/flickr:     shared_v1_large 캐시 사용
# ▸ spectral_hetero: squirrel/chameleon만 (n<10k)
#   pubmed(19k)/flickr(89k): spectral_importance 강제 사용
#
# 사전 조건:
#   bash scripts/pretrain_teachers_shared.sh
#   bash scripts/pretrain_teachers_shared_large.sh
# 실행: bash scripts/compare_advanced_strategies16c.sh
################################################################################

set -e

BASE_DIR="/workspaces/SPEC_GC_KJH97/SPECGC"
cd "${BASE_DIR}"

# ======================== 설정 ========================

DATASETS=("squirrel" "chameleon" "actor" "cora" "citeseer" "pubmed" "flickr")
SEEDS=(42 100 200)
GPU_ID=0

COMP_LEVELS=("0.001" "0.003" "0.005" "0.01" "0.03" "0.05")

COND_EPOCHS=1000
COND_LR=0.01

TEACHER_MODEL="Hybrid"
TEACHER_NLAYERS=2
TEACHER_HIDDEN=64
TEACHER_DROPOUT=0.5

SMALL_CACHE="logs/teacher_checkpoints/shared_v1_teacher_ckpt"
LARGE_CACHE="logs/teacher_checkpoints/shared_v1_large_teacher_ckpt"

TIMESTAMP=$(date +%m%d_%H%M)
RESULTS_DIR="logs/student_test_log/compare_strategies16c_${TIMESTAMP}"
mkdir -p "${RESULTS_DIR}"

SUMMARY_FILE="${RESULTS_DIR}/results.csv"
echo "dataset,seed,compression_level,dataset_type,node_method,"\
"student_lr,student_wd,lambda_spec,lambda_het,lambda_kd,"\
"n_nodes_selected,n_nodes_min_policy,"\
"condensing_time,student_train_time,total_time,"\
"teacher_acc,student_acc,teacher_student_gap_pp,"\
"compression_ratio,n_nodes_original,n_nodes_condensed,"\
"class_dist_kl,homophily_orig,homophily_syn,homophily_diff,"\
"edge_density_orig,edge_density_syn,"\
"spectral_energy_orig,spectral_energy_syn,spectral_energy_diff,status" > "${SUMMARY_FILE}"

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

# dataset-type별 설정 (15a best + pubmed/flickr 초기 설정)
get_dataset_config() {
    case "$1" in
        squirrel|chameleon) echo "hetero,spectral_hetero,5.0,2.0,1.0,0.01,0.0005";;
        actor)              echo "hetero,spectral_importance,5.0,2.0,1.0,0.05,0.005";;
        cora|citeseer|pubmed) echo "homo,spectral_importance,1.0,1.0,1.0,0.01,0.0005";;
        flickr)             echo "hetero_large,spectral_importance,5.0,2.0,1.0,0.01,0.0005";;
        *)                  echo "unknown,spectral_importance,1.0,1.0,1.0,0.01,0.0005";;
    esac
}

get_teacher_ckpt() {
    local DS=$1 SEED=$2
    case "${DS}" in
        pubmed|flickr) echo "${LARGE_CACHE}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt";;
        *)             echo "${SMALL_CACHE}/${DS}_${TEACHER_MODEL}_seed${SEED}.pt";;
    esac
}

safe_grep() { grep -oP "$1" "$2" 2>/dev/null | tail -1 || echo "N/A"; }

# ======================== Cache Check ========================

echo ""
echo "=========================================="
echo " Strategy 16c: Full Compression Sweep"
echo "            (7 datasets incl. pubmed/flickr)"
echo "=========================================="
echo "Datasets: ${DATASETS[@]}"
echo "Seeds:    ${SEEDS[@]}"
echo "Comp:     ${COMP_LEVELS[@]}"
echo "Total:    $(( ${#DATASETS[@]} * ${#SEEDS[@]} * ${#COMP_LEVELS[@]} )) experiments"
echo ""
echo "  ※ pubmed(19k)/flickr(89k): spectral_importance 고정"
echo "  ※ squirrel/chameleon(n<10k): spectral_hetero 사용"
echo ""

CACHE_FAIL=0
for DS in "${DATASETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        CKPT=$(get_teacher_ckpt "${DS}" "${SEED}")
        if [ ! -f "${CKPT}" ]; then
            echo -e "${RED}[Missing] ${CKPT}${NC}"
            CACHE_FAIL=$((CACHE_FAIL+1))
        fi
    done
done

if [ "${CACHE_FAIL}" -gt 0 ]; then
    echo ""
    echo -e "${RED}ERROR: ${CACHE_FAIL} teacher checkpoint(s) missing.${NC}"
    echo "  소규모(squirrel~citeseer): bash scripts/pretrain_teachers_shared.sh"
    echo "  대규모(pubmed/flickr):     bash scripts/pretrain_teachers_shared_large.sh"
    exit 1
fi
echo -e "${GREEN}All teacher checkpoints found.${NC}"
echo ""

# ======================== 메인 루프 ========================

CURRENT=0
TOTAL=$(( ${#DATASETS[@]} * ${#SEEDS[@]} * ${#COMP_LEVELS[@]} ))

for DS in "${DATASETS[@]}"; do
    DS_CFG=$(get_dataset_config "${DS}")
    IFS=',' read -r DSTYPE NM LSPEC LHET LKD SLR SWD <<< "${DS_CFG}"
    N_CLS=$(get_n_classes "${DS}")
    MIN_POLICY=$(( N_CLS * 3 ))

    for SEED in "${SEEDS[@]}"; do
        TCKPT=$(get_teacher_ckpt "${DS}" "${SEED}")

        for LEVEL in "${COMP_LEVELS[@]}"; do
            NSEL=$(get_n_selected "${DS}" "${LEVEL}")
            CURRENT=$((CURRENT+1))

            echo -e "${CYAN}[${CURRENT}/${TOTAL}] ${DS}(${DSTYPE}) s=${SEED} c=${LEVEL} n=${NSEL} ${NM}${NC}"

            LOG="${RESULTS_DIR}/${DS}_s${SEED}_c${LEVEL}.log"
            T0=$(date +%s)

            python "${BASE_DIR}/run_strategy_with_student.py" \
                --dataset "${DS}" --seed "${SEED}" \
                --spectral_enable_node_selection 1 \
                --spectral_n_selected_nodes "${NSEL}" \
                --spectral_node_selection_method "${NM}" \
                --teacher_ckpt "${TCKPT}" \
                --teacher_model "${TEACHER_MODEL}" \
                --nlayers ${TEACHER_NLAYERS} --dropout ${TEACHER_DROPOUT} \
                --teacher_hidden ${TEACHER_HIDDEN} \
                --student_loop 3000 \
                --student_lr ${SLR} --student_wd ${SWD} \
                --cond_epochs ${COND_EPOCHS} --cond_lr ${COND_LR} \
                --lambda_spec ${LSPEC} --lambda_het ${LHET} --lambda_kd ${LKD} \
                --device cuda:${GPU_ID} \
                > "${LOG}" 2>&1
            ST=$?; T1=$(date +%s); DT=$((T1-T0))

            # Log parsing
            CT=$(safe_grep "Condensing Time:\s*\K[0-9.]+" "${LOG}")
            STT=$(safe_grep "Student Train Time:\s*\K[0-9.]+" "${LOG}")
            SA=$(safe_grep "Best Test Accuracy:\s*\K[0-9.]+" "${LOG}")
            TA=$(safe_grep "Teacher Test Accuracy:\s*\K[0-9.]+" "${LOG}")
            GAP=$(safe_grep "Teacher-Student Gap \(pp\):\s*\K-?[0-9.]+" "${LOG}")
            CR=$(safe_grep "Compression Ratio:\s*\K[0-9.]+" "${LOG}")
            NO=$(safe_grep "N_nodes_orig:\s*\K[0-9]+" "${LOG}")
            NC2=$(safe_grep "N_nodes_condensed:\s*\K[0-9]+" "${LOG}")
            CKL=$(safe_grep "ClassDist_KL:\s*\K-?[0-9.]+" "${LOG}")
            HO=$(safe_grep "Homophily_orig:\s*\K[0-9.]+" "${LOG}")
            HS=$(safe_grep "Homophily_syn:\s*\K[0-9.]+" "${LOG}")
            HD=$(safe_grep "Homophily_diff:\s*\K[0-9.]+" "${LOG}")
            EDO=$(safe_grep "EdgeDensity_orig:\s*\K[0-9.]+" "${LOG}")
            EDS=$(safe_grep "EdgeDensity_syn:\s*\K[0-9.]+" "${LOG}")
            SEO=$(safe_grep "SpectralEnergy_orig:\s*\K-?[0-9.]+" "${LOG}")
            SES=$(safe_grep "SpectralEnergy_syn:\s*\K-?[0-9.]+" "${LOG}")
            SED=$(safe_grep "SpectralEnergy_diff:\s*\K-?[0-9.]+" "${LOG}")

            for V in SA TA; do
                eval "_V=\${$V}"
                if [ -n "${_V}" ] && [ "${_V}" != "N/A" ] && \
                   (( $(awk "BEGIN {print (${_V}+0 < 1.0)}") )); then
                    eval "${V}=$(awk "BEGIN {printf \"%.2f\", ${_V} * 100}")"
                fi
            done

            STATUS_STR="SUCCESS"; [ ${ST} -ne 0 ] && STATUS_STR="FAILED"
            echo -e "${GREEN}  T=${TA}% S=${SA}% gap=${GAP}pp [${DT}s]${NC}"

            echo "${DS},${SEED},${LEVEL},${DSTYPE},${NM},"\
"${SLR},${SWD},${LSPEC},${LHET},${LKD},"\
"${NSEL},${MIN_POLICY},"\
"${CT},${STT},${DT},"\
"${TA},${SA},${GAP},"\
"${CR},${NO},${NC2},"\
"${CKL},${HO},${HS},${HD},"\
"${EDO},${EDS},"\
"${SEO},${SES},${SED},${STATUS_STR}" >> "${SUMMARY_FILE}"
        done
    done
done

echo ""
echo "=========================================="
echo " 16c Complete"
echo "=========================================="
echo "CSV: ${SUMMARY_FILE}"
echo ""
echo "분석 포인트:"
echo "  1. pubmed vs cora/citeseer: homo 대규모 그래프에서 압축률 패턴 비교"
echo "  2. flickr: hetero_large에서 압축률별 성능 커브 (첫 대규모 hetero 실험)"
echo "  3. min_nodes policy가 대규모 그래프에서도 잘 작동하는지"
echo "  4. condensing_time: flickr(89k) vs squirrel(5k) 속도 비교"
echo ""
