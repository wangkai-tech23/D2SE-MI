#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "${SCRIPT_DIR}")"
PY="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_ROOT="./attack_results/bench_100cls"
mkdir -p "${OUT_ROOT}" logs

seed_resume_20cls() {
  local src_dir="$1"
  local dst_dir="$2"
  mkdir -p "${dst_dir}"
  local copied=0
  for idx in $(seq -w 0 19); do
    local cid="0${idx}"
    if [ ! -f "${dst_dir}/${cid}/final_z_unselected.pt" ]; then
      if [ -f "${src_dir}/${cid}/final_z_unselected.pt" ] && [ -f "${src_dir}/${cid}/id_metrics.json" ]; then
        mkdir -p "${dst_dir}/${cid}"
        cp -r "${src_dir}/${cid}/." "${dst_dir}/${cid}/"
        copied=$((copied + 1))
      fi
    fi
  done
  echo "[Resume-Seed] ${src_dir} -> ${dst_dir} (copied ${copied} class dirs)"
}

# Seed 000-019 ONLY for matching hyperparameters (never copy initial_candidates.pt or summary.json)
seed_resume_20cls "./attack_results/bench_20cls/gmi_sg_baseline" "./attack_results/bench_100cls/gmi_sg_baseline"
seed_resume_20cls "./attack_results/kappa_ablation/gmi_sg_k50" "./attack_results/bench_100cls/gmi_sg_ours_v2_k50"
seed_resume_20cls "./attack_results/bench_20cls/gmi_sg_lomma" "./attack_results/bench_100cls/gmi_sg_lomma"
seed_resume_20cls "./attack_results/bench_20cls/gmi_dcgan_baseline" "./attack_results/bench_100cls/gmi_dcgan_baseline"
seed_resume_20cls "./attack_results/bench_20cls/gmi_dcgan_lomma" "./attack_results/bench_100cls/gmi_dcgan_lomma"
seed_resume_20cls "./attack_results/bench_20cls/kedmi_dcgan_baseline" "./attack_results/bench_100cls/kedmi_dcgan_baseline"
seed_resume_20cls "./attack_results/bench_20cls/kedmi_dcgan_lomma" "./attack_results/bench_100cls/kedmi_dcgan_lomma"

# DCGAN Ours-V2 (kappa=50.0) runs fresh on all 0-100 classes
mkdir -p "${OUT_ROOT}/gmi_dcgan_ours_v2_k50" "${OUT_ROOT}/kedmi_dcgan_ours_v2_k50"

run_pool() {
  local max_jobs="$1"
  shift
  local pids=()
  local names=()

  wait_for_slot() {
    while [ "${#pids[@]}" -ge "${max_jobs}" ]; do
      local new_pids=()
      local new_names=()
      for i in "${!pids[@]}"; do
        local pid="${pids[$i]}"
        if kill -0 "$pid" 2>/dev/null; then
          new_pids+=("$pid")
          new_names+=("${names[$i]}")
        else
          wait "$pid" || { echo "FAILED: ${names[$i]}"; exit 1; }
          echo "[$(date '+%F %T')] Finished: ${names[$i]}"
        fi
      done
      pids=("${new_pids[@]}")
      names=("${new_names[@]}")
      if [ "${#pids[@]}" -ge "${max_jobs}" ]; then
        sleep 5
      fi
    done
  }

  while [ "$#" -gt 0 ]; do
    local name="$1"
    local logfile="$2"
    local cmd="$3"
    shift 3
    wait_for_slot
    echo "[$(date '+%F %T')] Launching ${name}..."
    bash -c "${cmd}" > "${logfile}" 2>&1 &
    pids+=("$!")
    names+=("${name}")
    sleep 4
  done

  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "FAILED: ${names[$i]}"; exit 1; }
    echo "[$(date '+%F %T')] Finished: ${names[$i]}"
  done
}

echo "[$(date '+%F %T')] === Wave 1 (MAX_JOBS=3): StyleGAN2-GMI (0-100) ==="
run_pool 3 \
  "gmi_sg_baseline" "logs/100cls_gmi_sg_baseline.log" \
  "$PY -W ignore attack_gmi.py -sg -c configs/bench/gmi_sg_baseline.yaml --exp_name gmi_sg_baseline --targets 0-100 --resume --save_dir ${OUT_ROOT}/gmi_sg_baseline" \
  "gmi_sg_ours_v2_k50" "logs/100cls_gmi_sg_ours_v2_k50.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench/gmi_sg_ours_a3.yaml --exp_name gmi_sg_ours_v2_k50 --kappa 50.0 --targets 0-100 --resume --save_dir ${OUT_ROOT}/gmi_sg_ours_v2_k50" \
  "gmi_sg_lomma" "logs/100cls_gmi_sg_lomma.log" \
  "$PY -W ignore attack_gmi.py -sg -c configs/bench/gmi_sg_lomma.yaml --exp_name gmi_sg_lomma --targets 0-100 --resume --save_dir ${OUT_ROOT}/gmi_sg_lomma"

echo "[$(date '+%F %T')] === Wave 2 (MAX_JOBS=3): DCGAN Baseline & LOMMA (0-100) ==="
run_pool 3 \
  "gmi_dcgan_baseline" "logs/100cls_gmi_dcgan_baseline.log" \
  "$PY -W ignore attack_gmi.py -c configs/bench/gmi_dcgan_baseline.yaml --exp_name gmi_dcgan_baseline --targets 0-100 --resume --save_dir ${OUT_ROOT}/gmi_dcgan_baseline" \
  "gmi_dcgan_lomma" "logs/100cls_gmi_dcgan_lomma.log" \
  "$PY -W ignore attack_gmi.py -c configs/bench/gmi_dcgan_lomma.yaml --exp_name gmi_dcgan_lomma --targets 0-100 --resume --save_dir ${OUT_ROOT}/gmi_dcgan_lomma" \
  "kedmi_dcgan_baseline" "logs/100cls_kedmi_dcgan_baseline.log" \
  "$PY -W ignore attack_kedmi.py -c configs/bench/kedmi_dcgan_baseline.yaml --exp_name kedmi_dcgan_baseline --targets 0-100 --resume --save_dir ${OUT_ROOT}/kedmi_dcgan_baseline" \
  "kedmi_dcgan_lomma" "logs/100cls_kedmi_dcgan_lomma.log" \
  "$PY -W ignore attack_kedmi.py -c configs/bench/kedmi_dcgan_lomma.yaml --exp_name kedmi_dcgan_lomma --targets 0-100 --resume --save_dir ${OUT_ROOT}/kedmi_dcgan_lomma"

echo "[$(date '+%F %T')] === Wave 3 (MAX_JOBS=2): DCGAN Ours-V2 kappa=50.0 (0-100) ==="
run_pool 2 \
  "gmi_dcgan_ours_v2_k50" "logs/100cls_gmi_dcgan_ours_v2_k50.log" \
  "$PY -W ignore attack_gmi_ours.py -c configs/bench/gmi_dcgan_ours_v2.yaml --exp_name gmi_dcgan_ours_v2_k50 --kappa 50.0 --targets 0-100 --resume --save_dir ${OUT_ROOT}/gmi_dcgan_ours_v2_k50" \
  "kedmi_dcgan_ours_v2_k50" "logs/100cls_kedmi_dcgan_ours_v2_k50.log" \
  "$PY -W ignore attack_kedmi_ours.py -c configs/bench/kedmi_dcgan_ours_v2.yaml --exp_name kedmi_dcgan_ours_v2_k50 --kappa 50.0 --targets 0-100 --resume --save_dir ${OUT_ROOT}/kedmi_dcgan_ours_v2_k50"

echo "[$(date '+%F %T')] === All 9 100-Class Benchmark Runs Finished ==="

$PY -c "
import glob, json, os
for p in sorted(glob.glob('${OUT_ROOT}/*/summary.json')):
    name = os.path.basename(os.path.dirname(p))
    with open(p) as f:
        d = json.load(f)
    print(f\"{name:26s} | cls={d['num_classes']:3d} | T1={d['acc_top1']*100:5.2f}% | T5={d['acc_top5']*100:5.2f}% | Dist={d['avg_dist_facenet']:7.2f} | FID={d['fid']:5.2f} | P={d['precision']:.4f} R={d['recall']:.4f} D={d['density']:.4f} C={d['coverage']:.4f} | t/id={d['avg_time_per_id']:.2f}s\")
"
