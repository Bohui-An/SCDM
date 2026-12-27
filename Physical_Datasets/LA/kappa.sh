#!/bin/bash
set -u

BASE_DIR="runs_kappa_sweep_scdm_rla"
LOG_DIR="${BASE_DIR}_logs"
TRAIN_SCRIPT="SCDM_rla.py"

DATA="real_linear_a.txt"

LIFT_DIM=64
SUBSPACE_DIM=6
T=1000

EPOCHS=3000
BATCH=128
LR=1e-3
WD=1e-4
EMA_DECAY=0.995
N_GEN_EVAL=1000

EPS_TOL=1.0
HIDDEN=1024
TEMB_DIM=64

KAPPAS=(0.1 0.3 0.5 0.8 1.0 1.2 1.5 2.0 3.0)
SEEDS=(0 1 2 3 4)

NUM_GPUS=8
MAX_JOBS=8

mkdir -p "${BASE_DIR}"
mkdir -p "${LOG_DIR}"

JOB_ID=0

for KAPPA in "${KAPPAS[@]}"
do
  for SEED in "${SEEDS[@]}"
  do
    SAVE_DIR="${BASE_DIR}/kappa_${KAPPA}_seed${SEED}"
    LOG_FILE="${LOG_DIR}/kappa_${KAPPA}_seed${SEED}.log"

    if [ -f "${SAVE_DIR}/metrics.csv" ]; then
      echo "[Skip] ${SAVE_DIR}/metrics.csv already exists"
      continue
    fi

    GPU_ID=$((JOB_ID % NUM_GPUS))

    echo "============================================================"
    echo "Launching job ${JOB_ID}"
    echo "GPU: ${GPU_ID}"
    echo "kappa=${KAPPA}, seed=${SEED}"
    echo "Save dir: ${SAVE_DIR}"
    echo "Log file: ${LOG_FILE}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES=${GPU_ID} python3 "${TRAIN_SCRIPT}" \
      --data "${DATA}" \
      --save_dir "${SAVE_DIR}" \
      --device cuda \
      --seed "${SEED}" \
      --epochs "${EPOCHS}" \
      --batch "${BATCH}" \
      --lr "${LR}" \
      --wd "${WD}" \
      --ema_decay "${EMA_DECAY}" \
      --T "${T}" \
      --n_gen_eval "${N_GEN_EVAL}" \
      --lift_dim "${LIFT_DIM}" \
      --subspace_dim "${SUBSPACE_DIM}" \
      --kappa "${KAPPA}" \
      --eps_tol "${EPS_TOL}" \
      --hidden "${HIDDEN}" \
      --temb_dim "${TEMB_DIM}" \
      > "${LOG_FILE}" 2>&1 &

    JOB_ID=$((JOB_ID + 1))

    while [ "$(jobs -rp | wc -l)" -ge "${MAX_JOBS}" ]; do
      wait -n
    done

  done
done

wait

echo "All SCDM-RLA kappa sweep jobs finished."