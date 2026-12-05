#!/bin/bash
# Multi-seed end-to-end ADNI experiment. Commands and shared settings are in
# multiseed_common.sh.
#
# For each seed, the ADNI subjects are split into sites with a different layout per
# condition (see COND_ARGS). The seed controls the data (site split, pooled subject
# hold-out), not model fitting (fixed MODEL_SEED for every model). Held-out test
# subjects are the same across conditions.
#
# Usage: run_adni_seeds.sh {setup-instances|prep|start-nodes|stop-nodes|fit|summarize|all} [SEED ...]
#        run_adni_seeds.sh {add-datasets-variants|fit-variants|variants} [SEED ...]
#        run_adni_seeds.sh forecast [SEED ...]
#
# DATASET picks the input data (see DATASETS): normative-model z-scores
# (adni_harmonized) or raw FreeSurfer values, with or without covariate adjustment.
#
# Environment overrides (besides the shared ones): DATASET, IDPS, CONFIG,
# COVARIATE_CONFIG, SCALING_CONFIG, ADNI_MERGE

# settings below are used by multiseed_common.sh
# shellcheck disable=SC2034
# shellcheck source=multiseed_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/multiseed_common.sh"

# ===== settings =====
DATASET=${DATASET:-adni_harmonized}
LOG_DIR=${LOG_DIR:-"${RESULTS_DIR}/${FL_PROG_DATE}/logs-${DATASET}"}
DPATH_CONFIGS="${ROOT_DIR}/data/_Marco_data/raw"
IDPS_HARMONIZED="${ROOT_DIR}/data/_harmonized_data/ADNI_freesurfer7p1p1-forSantiago.csv-10-CN-0.5-3791-HBR_Sb_ct_DK_lifespan_79K_100sites-HBR_Sb_sa_lifespan_DK_46K_59sites-HBR_Sb_sc_lifespan_79K_100sites/harmonized.csv"
IDPS_RAW="${DPATH_CONFIGS}/ADNI_freesurfer7p1p1-forSantiago.csv"
SCALING_DEFAULT="${DPATH_CONFIGS}/scaling-scaled_CN50_min.json"
# dataset -> "IDP file|covariate config (empty: no adjustment)|scaling config"
# (keep the names in sync with ADNI_DATASETS in fl_prog/utils/constants.py)
declare -A DATASETS=(
    [adni_harmonized]="${IDPS_HARMONIZED}||${SCALING_DEFAULT}"
    [adni_raw]="${IDPS_RAW}||${SCALING_DEFAULT}"
    [adni_raw_icv]="${IDPS_RAW}|${DPATH_CONFIGS}/covariates-icv_ratio.json|${SCALING_DEFAULT}"
    [adni_raw_reg]="${IDPS_RAW}|${DPATH_CONFIGS}/covariates-reg_CN.json|${SCALING_DEFAULT}"
)
[ -n "${DATASETS[$DATASET]:-}" ] || { echo "Unknown DATASET: ${DATASET}"; exit 1; }
IFS='|' read -r _idps _covariate_config _scaling_config <<<"${DATASETS[$DATASET]}"
IDPS=${IDPS:-$_idps}
COVARIATE_CONFIG=${COVARIATE_CONFIG:-$_covariate_config}
SCALING_CONFIG=${SCALING_CONFIG:-$_scaling_config}
CONFIG=${CONFIG:-"${DPATH_CONFIGS}/config.json"}
ADNI_MERGE=${ADNI_MERGE:-"/data/origami/nikhil/datasets/adni/derivatives/idp/experiment_data/ADNIMERGE.csv"}
# exported for final_tag in parallel jobs
SCALING_SUFFIX=$(jq -r .suffix "$SCALING_CONFIG") || exit 1
COVARIATE_SUFFIX=""
if [ -n "$COVARIATE_CONFIG" ]; then
    COVARIATE_SUFFIX=$(jq -r .suffix "$COVARIATE_CONFIG") || exit 1
fi
export SCALING_SUFFIX COVARIATE_SUFFIX

FBM_ARGS="${FBM_BASE_ARGS} ${FBM_EXTRA_ARGS:-}"

# condition -> get_adni_data.py args
DIAG="--non-iid --non-iid-strategy diagnosis"
declare -A COND_ARGS=(
    [iid]="--iid"
    # original sites with similar mean MRI measures grouped together
    [noniid_site]="--non-iid --non-iid-strategy site"
    # one site per diagnosis group
    [noniid_diag]="$DIAG"
    # one site with 1/5 of each group, plus one site per group
    [diag_full]="$DIAG --site all@1/5 --site CN --site SMC --site EMCI --site LMCI --site AD"
    [diag_cnad]="$DIAG --site CN+AD --site SMC --site EMCI --site LMCI"
    # CN split evenly across the 4 sites
    [diag_cnx]="$DIAG --site CN+SMC --site CN+EMCI --site CN+LMCI --site CN+AD"
    # same sites as iid, with only the first visit of node 5's training subjects
    [iid_cross]="--iid --cross-sectional-node 5"
)
CONDITIONS=${CONDITIONS:-"iid noniid_site noniid_diag diag_full diag_cnad diag_cnx iid_cross"}
VARIANT_CONDITIONS=${VARIANT_CONDITIONS:-noniid_site}

# condition for the centralized setup and baselines (DPMoSt, Leaspy)
CENTRAL_CONDITION=iid
BASELINE_JOBS=${BASELINE_JOBS:-2}       # seeds fitted at the same time per baseline
BASELINE_THREADS=${BASELINE_THREADS:-4} # threads per baseline job

FBM_POOL_DIR=${FBM_POOL_DIR:-"${ROOT_DIR}/fedbiomed-adni"}
N_CENTRAL=${N_CENTRAL:-2} # instances with only node-centralized
N_FED=${N_FED:-4}         # instances with node-1 to node-N_NODES
N_NODES=${N_NODES:-6}     # largest number of sites (diag_full)
# far from the ports used by other Fed-BioMed instances
PORT_BASE=${PORT_BASE:-50500}

final_tag() { echo "$(base_tag "$1" "$2")_heldout${TEST_PCT}pooled_seed${2}${COVARIATE_SUFFIX}${SCALING_SUFFIX}"; }

# ===== prep =====
prep_one() {
    local cond=$1 seed=$2
    local tag split_tag adjusted_tag final
    [ -n "${COND_ARGS[$cond]+x}" ] || { log "[ERROR] unknown condition ${cond}"; return 1; }
    tag=$(base_tag "$cond" "$seed")
    split_tag="${tag}_heldout${TEST_PCT}pooled_seed${seed}"
    adjusted_tag="${split_tag}${COVARIATE_SUFFIX}"
    final=$(final_tag "$cond" "$seed")

    if [ -f "${ROOT_DIR}/data/${FL_PROG_DATE}/${final}/${final}.json" ]; then
        log "Data for ${final} already exists, skipping prep"
        return 0
    fi
    # shellcheck disable=SC2086
    run "${SCRIPTS_DIR}/get_adni_data.py" --tag "$tag" ${COND_ARGS[$cond]} \
        --rng-seed "$seed" --idps "$IDPS" --config "$CONFIG" \
        --adni-merge "$ADNI_MERGE" || return 1
    run "${SCRIPTS_DIR}/split_train_test.py" --tag "$tag" --mode subject \
        --test-fraction "$TEST_FRACTION" --random-seed "$seed" --pooled \
        --overwrite || return 1
    run "${SCRIPTS_DIR}/merge_data.py" --tag "$split_tag" || return 1
    if [ -n "$COVARIATE_CONFIG" ]; then
        run "${SCRIPTS_DIR}/adjust_covariates.py" --tag "$split_tag" \
            --config "$COVARIATE_CONFIG" || return 1
    fi
    run "${SCRIPTS_DIR}/scale_adni_data.py" --tag "$adjusted_tag" \
        --config "$SCALING_CONFIG" || return 1
}

main "$@"
