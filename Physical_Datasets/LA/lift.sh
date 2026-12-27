#!/bin/bash
set -u

DATA="real_linear_a.txt"
PYFILE="SCDM_rla.py"

EPOCHS=3000
T=1000
BATCH=128
LR=5e-4
WD=1e-4
EMA=0.995
HIDDEN=1024
TEMB=64
KAPPA=1.0
EPS_TOL=1.0
N_GEN_EVAL=5000

# Robustness test for lifting dimension D
LIFT_DIMS=(32 64 128 256)

# Sensitivity test for subspace dimension u
SUBSPACE_DIMS=(6)

# Multiple random seeds for mean/std statistics
SEEDS=(0 1 2 3 4 5 6 7 8 9)

GPUS=(0 1 2 3 4 5 6 7)

RUN_ROOT="runs_scdm_rla_lift_robust"
LOG_ROOT="runs_scdm_rla_lift_robust_logs"
PID_FILE="${LOG_ROOT}/pids.txt"

mkdir -p "${RUN_ROOT}"
mkdir -p "${LOG_ROOT}"
: > "${PID_FILE}"

job_idx=0

for LIFT_DIM in "${LIFT_DIMS[@]}"
do
    for SUBSPACE_DIM in "${SUBSPACE_DIMS[@]}"
    do
        if (( SUBSPACE_DIM > LIFT_DIM )); then
            continue
        fi

        for SEED in "${SEEDS[@]}"
        do
            GPU=${GPUS[$((job_idx % ${#GPUS[@]}))]}

            RUN_NAME="scdm_D${LIFT_DIM}_u${SUBSPACE_DIM}_T${T}_seed${SEED}"
            SAVE_DIR="${RUN_ROOT}/${RUN_NAME}"
            LOG_FILE="${LOG_ROOT}/${RUN_NAME}.log"

            echo "Running SCDM-RLA: D=${LIFT_DIM}, u=${SUBSPACE_DIM}, seed=${SEED}, T=${T} on GPU ${GPU}"

            CUDA_VISIBLE_DEVICES=${GPU} nohup python3 "${PYFILE}" \
                --data "${DATA}" \
                --save_dir "${SAVE_DIR}" \
                --device cuda \
                --seed "${SEED}" \
                --epochs "${EPOCHS}" \
                --batch "${BATCH}" \
                --lr "${LR}" \
                --wd "${WD}" \
                --ema_decay "${EMA}" \
                --T "${T}" \
                --lift_dim "${LIFT_DIM}" \
                --subspace_dim "${SUBSPACE_DIM}" \
                --hidden "${HIDDEN}" \
                --temb_dim "${TEMB}" \
                --kappa "${KAPPA}" \
                --n_gen_eval "${N_GEN_EVAL}" \
                --eps_tol "${EPS_TOL}" \
                > "${LOG_FILE}" 2>&1 &

            PID=$!
            echo "${PID} ${RUN_NAME} GPU${GPU}" >> "${PID_FILE}"

            job_idx=$((job_idx + 1))

            if (( job_idx % ${#GPUS[@]} == 0 )); then
                wait
                echo "Finished one wave of ${#GPUS[@]} jobs."
            fi
        done
    done
done

wait
echo "All SCDM-RLA lifting robustness jobs finished."
echo "PID list saved to ${PID_FILE}"