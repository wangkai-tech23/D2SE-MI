#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "${SCRIPT_DIR}")"
PY="${PYTHON_BIN:-python}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT_DIR="./attack_results/ablation_phase2_sens_20cls"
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

build_jobs() {
  local tag="$1"
  local cfg="$2"
  local jobs=()
  for k in 10 20 30 80; do
    local exp="${tag}_kappa_${k}"
    jobs+=("${exp}" "logs/ab_p2_${exp}.log" "$PY -W ignore attack_gmi_ours.py -sg -c ${cfg} --exp_name ${exp} --kappa ${k}.0 --targets 0-20 --resume --save_dir ${OUT_DIR}/${exp}")
  done
  for kv in 1 2 4 12; do
    local exp="${tag}_kviews_${kv}"
    jobs+=("${exp}" "logs/ab_p2_${exp}.log" "$PY -W ignore attack_gmi_ours.py -sg -c ${cfg} --exp_name ${exp} --kappa 50.0 --k_views ${kv} --targets 0-20 --resume --save_dir ${OUT_DIR}/${exp}")
  done
  for ds in 0.15 0.25 0.50; do
    local ds_tag="${ds/./}"
    local exp="${tag}_drop_${ds_tag}"
    jobs+=("${exp}" "logs/ab_p2_${exp}.log" "$PY -W ignore attack_gmi_ours.py -sg -c ${cfg} --exp_name ${exp} --kappa 50.0 --drop_start ${ds} --targets 0-20 --resume --save_dir ${OUT_DIR}/${exp}")
  done
  printf '%s\0' "${jobs[@]}"
}

echo "[$(date '+%F %T')] === Phase 2 Sensitivity Sweep (44 groups, 0-20, GMI+StyleGAN2) ==="

echo "[$(date '+%F %T')] --- Wave 1 (MAX_JOBS=3): VGG16 (CelebA + FaceScrub, 22 groups) ---"
VGG_JOBS=()
while IFS= read -r -d '' item; do VGG_JOBS+=("$item"); done < <(build_jobs "cb_vgg16" "configs/bench/gmi_sg_ours_a3.yaml")
while IFS= read -r -d '' item; do VGG_JOBS+=("$item"); done < <(build_jobs "fs_vgg16" "configs/bench_facescrub/fs_gmi_sg_ours_v2.yaml")
run_pool 3 "${VGG_JOBS[@]}"

echo "[$(date '+%F %T')] --- Wave 2 (MAX_JOBS=2): IR152 (CelebA + FaceScrub, 22 groups) ---"
IR_JOBS=()
while IFS= read -r -d '' item; do IR_JOBS+=("$item"); done < <(build_jobs "cb_ir152" "configs/bench_celeba_ir152/cb_ir152_gmi_sg_ours_v2.yaml")
while IFS= read -r -d '' item; do IR_JOBS+=("$item"); done < <(build_jobs "fs_ir152" "configs/bench_facescrub_ir152/fs_ir152_gmi_sg_ours_v2.yaml")
run_pool 2 "${IR_JOBS[@]}"

echo "[$(date '+%F %T')] --- Evaluating 4 Full Anchors on identical 0-20 subset ---"
$PY -W ignore scripts/eval_full_anchors_20cls.py

echo "[$(date '+%F %T')] === All 44 Phase 2 Sensitivity Runs Finished ==="
$PY -c "
import glob, json, os
for p in sorted(glob.glob('${OUT_DIR}/*/summary.json')):
    name = os.path.basename(os.path.dirname(p))
    d = json.load(open(p))
    print(f\"{name:24s} | cls={d['num_classes']:2d} | T1={d['acc_top1']*100:5.2f}% | T5={d['acc_top5']*100:5.2f}% | Dist={d['avg_dist_facenet']:7.2f} | FID={d['fid']:5.2f} | t/id={d['avg_time_per_id']:.2f}s\")
"
