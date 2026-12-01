#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "${SCRIPT_DIR}")"
PY="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_DIR="./attack_results/ablation_phase1_100cls"
mkdir -p "${OUT_DIR}" logs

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
          wait "$pid" || { echo "[ERROR] FAILED: ${names[$i]}"; exit 1; }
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
    wait "${pids[$i]}" || { echo "[ERROR] FAILED: ${names[$i]}"; exit 1; }
    echo "[$(date '+%F %T')] Finished: ${names[$i]}"
  done
}

echo "[$(date '+%F %T')] === Phase 1 Ablation (12 groups, 0-100, GMI+StyleGAN2) ==="
echo "[$(date '+%F %T')] --- Wave 1 (MAX_JOBS=3): VGG16 (CelebA + FaceScrub, 6 groups) ---"
run_pool 3 \
  "cb_vgg16_ab_no_rssi" "logs/ab_p1_cb_vgg16_no_rssi.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench/gmi_sg_ours_a3.yaml --exp_name cb_vgg16_ab_no_rssi --kappa 50.0 --no_rssi --targets 0-100 --resume --save_dir ${OUT_DIR}/cb_vgg16_ab_no_rssi" \
  "cb_vgg16_ab_no_sparse" "logs/ab_p1_cb_vgg16_no_sparse.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench/gmi_sg_ours_a3.yaml --exp_name cb_vgg16_ab_no_sparse --kappa 50.0 --drop_start 0.0 --drop_mid_start 0.0 --targets 0-100 --resume --save_dir ${OUT_DIR}/cb_vgg16_ab_no_sparse" \
  "cb_vgg16_ab_loss_ce" "logs/ab_p1_cb_vgg16_loss_ce.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench/gmi_sg_ours_a3.yaml --exp_name cb_vgg16_ab_loss_ce --kappa 50.0 --loss_mode ce --targets 0-100 --resume --save_dir ${OUT_DIR}/cb_vgg16_ab_loss_ce" \
  "fs_vgg16_ab_no_rssi" "logs/ab_p1_fs_vgg16_no_rssi.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_facescrub/fs_gmi_sg_ours_v2.yaml --exp_name fs_vgg16_ab_no_rssi --kappa 50.0 --no_rssi --targets 0-100 --resume --save_dir ${OUT_DIR}/fs_vgg16_ab_no_rssi" \
  "fs_vgg16_ab_no_sparse" "logs/ab_p1_fs_vgg16_no_sparse.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_facescrub/fs_gmi_sg_ours_v2.yaml --exp_name fs_vgg16_ab_no_sparse --kappa 50.0 --drop_start 0.0 --drop_mid_start 0.0 --targets 0-100 --resume --save_dir ${OUT_DIR}/fs_vgg16_ab_no_sparse" \
  "fs_vgg16_ab_loss_ce" "logs/ab_p1_fs_vgg16_loss_ce.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_facescrub/fs_gmi_sg_ours_v2.yaml --exp_name fs_vgg16_ab_loss_ce --kappa 50.0 --loss_mode ce --targets 0-100 --resume --save_dir ${OUT_DIR}/fs_vgg16_ab_loss_ce"

echo "[$(date '+%F %T')] --- Wave 2 (MAX_JOBS=2): IR152 (CelebA + FaceScrub, 6 groups) ---"
run_pool 2 \
  "cb_ir152_ab_no_rssi" "logs/ab_p1_cb_ir152_no_rssi.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_celeba_ir152/cb_ir152_gmi_sg_ours_v2.yaml --exp_name cb_ir152_ab_no_rssi --kappa 50.0 --no_rssi --targets 0-100 --resume --save_dir ${OUT_DIR}/cb_ir152_ab_no_rssi" \
  "cb_ir152_ab_no_sparse" "logs/ab_p1_cb_ir152_no_sparse.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_celeba_ir152/cb_ir152_gmi_sg_ours_v2.yaml --exp_name cb_ir152_ab_no_sparse --kappa 50.0 --drop_start 0.0 --drop_mid_start 0.0 --targets 0-100 --resume --save_dir ${OUT_DIR}/cb_ir152_ab_no_sparse" \
  "cb_ir152_ab_loss_ce" "logs/ab_p1_cb_ir152_loss_ce.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_celeba_ir152/cb_ir152_gmi_sg_ours_v2.yaml --exp_name cb_ir152_ab_loss_ce --kappa 50.0 --loss_mode ce --targets 0-100 --resume --save_dir ${OUT_DIR}/cb_ir152_ab_loss_ce" \
  "fs_ir152_ab_no_rssi" "logs/ab_p1_fs_ir152_no_rssi.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_facescrub_ir152/fs_ir152_gmi_sg_ours_v2.yaml --exp_name fs_ir152_ab_no_rssi --kappa 50.0 --no_rssi --targets 0-100 --resume --save_dir ${OUT_DIR}/fs_ir152_ab_no_rssi" \
  "fs_ir152_ab_no_sparse" "logs/ab_p1_fs_ir152_no_sparse.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_facescrub_ir152/fs_ir152_gmi_sg_ours_v2.yaml --exp_name fs_ir152_ab_no_sparse --kappa 50.0 --drop_start 0.0 --drop_mid_start 0.0 --targets 0-100 --resume --save_dir ${OUT_DIR}/fs_ir152_ab_no_sparse" \
  "fs_ir152_ab_loss_ce" "logs/ab_p1_fs_ir152_loss_ce.log" \
  "$PY -W ignore attack_gmi_ours.py -sg -c configs/bench_facescrub_ir152/fs_ir152_gmi_sg_ours_v2.yaml --exp_name fs_ir152_ab_loss_ce --kappa 50.0 --loss_mode ce --targets 0-100 --resume --save_dir ${OUT_DIR}/fs_ir152_ab_loss_ce"

echo "[$(date '+%F %T')] === All 12 Phase 1 Ablation Runs Finished ==="
$PY -c "
import glob, json, os
for p in sorted(glob.glob('${OUT_DIR}/*/summary.json')):
    name = os.path.basename(os.path.dirname(p))
    d = json.load(open(p))
    print(f\"{name:26s} | cls={d['num_classes']:3d} | T1={d['acc_top1']*100:5.2f}% | T5={d['acc_top5']*100:5.2f}% | Dist={d['avg_dist_facenet']:7.2f} | FID={d['fid']:5.2f} | P={d['precision']:.4f} R={d['recall']:.4f} D={d['density']:.4f} C={d['coverage']:.4f} | t/id={d['avg_time_per_id']:.2f}s\")
"
