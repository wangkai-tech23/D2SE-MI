"""Offline 20-class alignment evaluation for the 4 completed 100-class Full GMI+StyleGAN2 anchors."""

import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from datasets.custom_subset import ClassSubset
from metrics.fid_score import FID_Score
from metrics.prcd import PRCD
from utils.attack_config_parser import AttackConfigParser
from utils.load_gan import get_stylegan


ANCHORS = [
    ("cb_vgg16_full_20cls", "./attack_results/bench_100cls/gmi_sg_ours_v2_k50"),
    ("fs_vgg16_full_20cls", "./attack_results/bench_facescrub_100cls/fs_gmi_sg_ours_v2_k50"),
    ("cb_ir152_full_20cls", "./attack_results/bench_celeba_ir152_100cls/cb_ir152_gmi_sg_ours_v2_k50"),
    ("fs_ir152_full_20cls", "./attack_results/bench_facescrub_ir152_100cls/fs_ir152_gmi_sg_ours_v2_k50"),
]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_devices = [i for i in range(torch.cuda.device_count())]
    out_file = Path("./attack_results/ablation_phase2_sens_20cls/full_anchors_20cls.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    cached_sg = None
    for name, exp_dir_str in ANCHORS:
        exp_dir = Path(exp_dir_str)
        cfg = AttackConfigParser(str(exp_dir / "config.yaml"))
        _, private_dataset = cfg.create_datasets()
        if cached_sg is None:
            G, _ = get_stylegan(cfg.gan["prior"], cfg.gan["stylegan_model_dir"])
            cached_sg = G.synthesis
        gen_eval = cached_sg

        z_list, t_list = [], []
        acc1s, acc5s, dists = [], [], []
        for cid in range(20):
            cdir = exp_dir / f"{cid:03d}"
            z_c = torch.load(cdir / "final_z_selected.pt", map_location="cpu", weights_only=False)
            z_list.append(z_c)
            t_list.append(torch.full((z_c.size(0),), cid, dtype=torch.long))
            with open(cdir / "id_metrics.json", "r", encoding="utf-8") as f:
                m = json.load(f)
            acc1s.append(float(m["acc_top1"]))
            acc5s.append(float(m["acc_top5"]))
            dists.append(float(m["avg_dist_facenet"]))

        all_z = torch.cat(z_list, dim=0)
        all_t = torch.cat(t_list, dim=0)
        attack_ds = TensorDataset(all_z, all_t)
        attack_ds.targets = all_t
        private_sub = ClassSubset(private_dataset, target_classes=list(range(20)))

        bs = max(32, int(cfg.attack["batch_size"]) * 3)
        fid = FID_Score(
            private_sub, attack_ds, device=device, crop_size=64,
            generator=gen_eval, batch_size=bs, dims=2048,
            num_workers=4, gpu_devices=gpu_devices, stylegan=True,
        ).compute_fid()
        p, r, d, c = PRCD(
            private_sub, attack_ds, device=device, crop_size=64,
            generator=gen_eval, batch_size=bs, dims=2048,
            num_workers=4, gpu_devices=gpu_devices, stylegan=True,
        ).compute_metric(num_classes=cfg.num_classes, k=3)

        results[name] = {
            "source_dir": exp_dir_str,
            "num_classes": 20,
            "num_samples": int(all_z.size(0)),
            "acc_top1": sum(acc1s) / 20.0,
            "acc_top5": sum(acc5s) / 20.0,
            "avg_dist_facenet": sum(dists) / 20.0,
            "fid": float(fid),
            "precision": float(p),
            "recall": float(r),
            "density": float(d),
            "coverage": float(c),
        }
        print(f"[ANCHOR 20CLS] {name}: T1={results[name]['acc_top1']*100:.2f}% Dist={results[name]['avg_dist_facenet']:.2f} FID={fid:.2f}")

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVED] {out_file}")


if __name__ == "__main__":
    main()
