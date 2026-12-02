#!/bin/bash

set -eo pipefail

# Skala environment
unset PYTHONHOME
unset PYTHONPATH

export SKALA_ROOT=/apps/skala/skala_offline

source "$SKALA_ROOT/skala_clean/bin/activate"

# Model caches and offline execution
export HF_HOME="$SKALA_ROOT/hf_cache"
export TORCH_HOME="$SKALA_ROOT/torch_cache"
export HF_HUB_OFFLINE=1

# Computational resources
export NTHREADS=8

export OMP_NUM_THREADS="$NTHREADS"
export MKL_NUM_THREADS="$NTHREADS"
export OPENBLAS_NUM_THREADS="$NTHREADS"

ulimit -s unlimited

# Working directory and scratch
cd "$(dirname "$0")"

mkdir -p scratch

export PYSCF_TMPDIR="$PWD/scratch"
export TMPDIR="$PWD/scratch"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

# Run calculation
case "${1:-}" in

    pbe)
        python -u fo_skala.py PBE > FO-Skala@PBE.out 2>&1
        ;;

    skala)
        python -u fo_skala.py Skala > FO-Skala@Skala.out 2>&1
        ;;

    relaxed)
        python -u relaxed_skala.py > Skala-relaxed.out 2>&1
        ;;

    *)
        echo 'Usage: bash run.sh {pbe|skala|relaxed}' >&2
        exit 2
        ;;

esac
