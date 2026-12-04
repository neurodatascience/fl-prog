#!/bin/bash
# Multi-seed end-to-end experiment on ADNI-like synthetic data
# (synthetic counterpart of run_adni_seeds.sh). Commands and shared settings are in
# multiseed_common.sh.
#
# For each seed, one population of ADNI-like subjects is simulated (same subjects
# for every condition), then split into 5 sites by t0 with a different site layout
# per condition (see COND_SITES). The seed controls the data
# (population, site split, pooled subject hold-out), not model fitting (fixed
# MODEL_SEED for every model). Held-out test subjects are the same across conditions.
#
# Usage: run_synthetic_seeds.sh {setup-instances|prep|start-nodes|stop-nodes|fit|summarize|all} [SEED ...]
#        run_synthetic_seeds.sh {add-datasets-variants|fit-variants|variants} [SEED ...]
#        run_synthetic_seeds.sh forecast [SEED ...]
#
# Environment overrides (besides the shared ones): SIM_CONFIG, DATASET, T0_MAX

# settings below are used by multiseed_common.sh
# shellcheck disable=SC2034
# shellcheck source=multiseed_common.sh
source "$(dirname "${BASH_SOURCE[0]}")/multiseed_common.sh"

# ===== settings =====
# ADNI-like simulation with full disease coverage. DATASET is the tag prefix; change
# it with other settings, e.g. DATASET=synth_adnilike T0_MAX=2 for ADNI-like coverage.
DATASET=${DATASET:-synth_fullcov}
T0_MAX=${T0_MAX:-4.5} # true time shifts ~ U(0, T0_MAX), in model time (1 = 96 months)
SIM_CONFIG=${SIM_CONFIG:-"${ROOT_DIR}/data/_simulation_configs/adni_like.json"}
LOG_DIR=${LOG_DIR:-"${RESULTS_DIR}/${FL_PROG_DATE}/logs-${DATASET}"}
N_SUBJECTS=1735 # ADNI subjects (train + test)
SIM_ARGS="--config ${SIM_CONFIG} --n-subjects ${N_SUBJECTS} \
--t0-min 0 --t0-max ${T0_MAX} --acceleration-factor-std 0.5"

# full coverage recovers k, midpoints and time shifts better with weaker k
# regularization (see results/2026_11_23-alpha_penalty-fullcov*)
FBM_ARGS="${FBM_BASE_ARGS} --lambda-k-values 0.001 ${FBM_EXTRA_ARGS:-}"

# condition -> simulate_data.py --site spec of each of the 5 sites
declare -A COND_SITES=(
    [overlap100]="0-1 0-1 0-1 0-1 0-1"
    [overlap000]="0-1/5 1/5-2/5 2/5-3/5 3/5-4/5 4/5-1"
    # 4 non-overlapping sites plus one site with full coverage
    [chunks_full]="0-1/4 1/4-1/2 1/2-3/4 3/4-1 0-1"
    # 4 non-overlapping sites plus one early/late site sharing the outer windows.
    # These widths give every site the same size and a uniform t0 density.
    [chunks_earlylate]="0-3/10 3/10-1/2 1/2-7/10 7/10-1 0-3/10,7/10-1"
    # the early/late site takes the outer 10% at each end; the 4 others split the rest
    [chunks_earlylate_sep]="1/10-3/10 3/10-1/2 1/2-7/10 7/10-9/10 0-1/10,9/10-1"
    # one cross-sectional site; which one doesn't matter since all have full coverage
    [cross]="0-1 0-1 0-1 0-1 0-1:cross"
)
CONDITIONS=${CONDITIONS:-"overlap100 overlap000 chunks_full chunks_earlylate chunks_earlylate_sep cross"}
VARIANT_CONDITIONS=${VARIANT_CONDITIONS:-overlap000}

# condition for the centralized setup and baselines (DPMoSt, Leaspy)
CENTRAL_CONDITION=overlap100
BASELINE_JOBS=${BASELINE_JOBS:-10}      # seeds fitted at the same time per baseline
BASELINE_THREADS=${BASELINE_THREADS:-3} # threads per baseline job

FBM_POOL_DIR=${FBM_POOL_DIR:-"${ROOT_DIR}/fedbiomed-synth"}
N_CENTRAL=${N_CENTRAL:-6} # instances with only node-centralized
N_FED=${N_FED:-3}         # instances with node-1 to node-N_NODES
N_NODES=${N_NODES:-5}     # nodes in each federated instance
# far from the 5005x ports used by other Fed-BioMed instances
PORT_BASE=${PORT_BASE:-50200}

final_tag() { echo "$(base_tag "$1" "$2")_heldout${TEST_PCT}pooled_seed${2}"; }

# ===== prep =====
prep_one() {
    local cond=$1 seed=$2
    local tag final site_args=() site
    [ -n "${COND_SITES[$cond]+x}" ] || { log "[ERROR] unknown condition ${cond}"; return 1; }
    for site in ${COND_SITES[$cond]}; do site_args+=(--site "$site"); done
    tag=$(base_tag "$cond" "$seed")
    final=$(final_tag "$cond" "$seed")

    if [ -f "${ROOT_DIR}/data/${FL_PROG_DATE}/${final}/${final}.json" ]; then
        log "Data for ${final} already exists, skipping prep"
    else
        # shellcheck disable=SC2086
        run "${SCRIPTS_DIR}/simulate_data.py" --tag "$tag" $SIM_ARGS \
            "${site_args[@]}" --rng-seed "$seed" || return 1
        run "${SCRIPTS_DIR}/split_train_test.py" --tag "$tag" --mode subject \
            --test-fraction "$TEST_FRACTION" --random-seed "$seed" --pooled \
            --overwrite || return 1
        run "${SCRIPTS_DIR}/merge_data.py" --tag "$final" || return 1
        # training data as fitted
        run "${SCRIPTS_DIR}/plot_synthetic_ground_truth.py" --tag "$final" || return 1
    fi

}

main "$@"
