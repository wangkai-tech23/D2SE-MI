#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "${SCRIPT_DIR}")"
PY="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_ROOT="./attack_results/bench_facescrub_100cls"
mkdir -p "${OUT_ROOT}" logs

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

echo "[$(date '+%F %T')] === Wave 1 (MAX_JOBS=3): FaceScrub StyleGAN2-GMI (0-100) ==="
run_pool 3 \
  "fs_gmi_sg_baseline" "logs/fs_100cls_gmi_sg_baseline.log" \
  "$PY -W ignore attack_gmi.py -sg -c configs/bench_facescrub/fs_gmi_sg_baseline.yaml --exp_name fs_gmi_sg_baseline --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_gmi_sg_baseline" \
  "fs_gmi_sg_ours_v2_k50" "logs/fs_100cls_gmi_sg_ours_v2_k50.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_facescrub/fs_gmi_sg_ours_v2.yaml --exp_name fs_gmi_sg_ours_v2_k50 --kappa 50.0 --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_gmi_sg_ours_v2_k50" \
  "fs_gmi_sg_lomma" "logs/fs_100cls_gmi_sg_lomma.log" \
  "$PY -W ignore attack_gmi.py -sg -c configs/bench_facescrub/fs_gmi_sg_lomma.yaml --exp_name fs_gmi_sg_lomma --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_gmi_sg_lomma"

echo "[$(date '+%F %T')] === Wave 2 (MAX_JOBS=3): FaceScrub DCGAN Baseline & LOMMA (0-100) ==="
run_pool 3 \
  "fs_gmi_dcgan_baseline" "logs/fs_100cls_gmi_dcgan_baseline.log" \
  "$PY -W ignore attack_gmi.py -c configs/bench_facescrub/fs_gmi_dcgan_baseline.yaml --exp_name fs_gmi_dcgan_baseline --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_gmi_dcgan_baseline" \
  "fs_gmi_dcgan_lomma" "logs/fs_100cls_gmi_dcgan_lomma.log" \
  "$PY -W ignore attack_gmi.py -c configs/bench_facescrub/fs_gmi_dcgan_lomma.yaml --exp_name fs_gmi_dcgan_lomma --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_gmi_dcgan_lomma" \
  "fs_kedmi_dcgan_baseline" "logs/fs_100cls_kedmi_dcgan_baseline.log" \
  "$PY -W ignore attack_kedmi.py -c configs/bench_facescrub/fs_kedmi_dcgan_baseline.yaml --exp_name fs_kedmi_dcgan_baseline --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_kedmi_dcgan_baseline" \
  "fs_kedmi_dcgan_lomma" "logs/fs_100cls_kedmi_dcgan_lomma.log" \
  "$PY -W ignore attack_kedmi.py -c configs/bench_facescrub/fs_kedmi_dcgan_lomma.yaml --exp_name fs_kedmi_dcgan_lomma --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_kedmi_dcgan_lomma"

echo "[$(date '+%F %T')] === Wave 3 (MAX_JOBS=2): FaceScrub DCGAN Ours-V2 kappa=50.0 (0-100) ==="
run_pool 2 \
  "fs_gmi_dcgan_ours_v2_k50" "logs/fs_100cls_gmi_dcgan_ours_v2_k50.log" \
  "$PY -W ignore attack_gmi_ours.py -c configs/bench_facescrub/fs_gmi_dcgan_ours_v2.yaml --exp_name fs_gmi_dcgan_ours_v2_k50 --kappa 50.0 --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_gmi_dcgan_ours_v2_k50" \
  "fs_kedmi_dcgan_ours_v2_k50" "logs/fs_100cls_kedmi_dcgan_ours_v2_k50.log" \
  "$PY -W ignore attack_kedmi_ours.py -c configs/bench_facescrub/fs_kedmi_dcgan_ours_v2.yaml --exp_name fs_kedmi_dcgan_ours_v2_k50 --kappa 50.0 --targets 0-100 --resume --save_dir ${OUT_ROOT}/fs_kedmi_dcgan_ours_v2_k50"

echo "[$(date '+%F %T')] === All 9 FaceScrub 100-Class Benchmark Runs Finished ==="

$PY -c "
import glob, json, os
for p in sorted(glob.glob('${OUT_ROOT}/*/summary.json')):
    name = os.path.basename(os.path.dirname(p))
    with open(p) as f:
        d = json.load(f)
    print(f\"{name:28s} | cls={d['num_classes']:3d} | T1={d['acc_top1']*100:5.2f}% | T5={d['acc_top5']*100:5.2f}% | Dist={d['avg_dist_facenet']:7.2f} | FID={d['fid']:5.2f} | P={d['precision']:.4f} R={d['recall']:.4f} D={d['density']:.4f} C={d['coverage']:.4f} | t/id={d['avg_time_per_id']:.2f}s\")
"
