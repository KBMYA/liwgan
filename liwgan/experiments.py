"""Run the LiWGAN experiments with the lightweight-gan package and collect the timing and FID results.

LiWGAN uses the light-weight GAN of Liu et al. (ICLR 2021): a generator with skip-layer channel-wise
excitation (SLE) and a self-supervised discriminator, as implemented in the lightweight-gan package
(https://github.com/lucidrains/lightweight-gan, MIT licence). The functions below prepare the data,
call the package's command-line program for each experiment, time it and gather the results.
"""
import os
import glob
import random
import shutil
import subprocess
import time

import pandas as pd

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def list_images(folder):
    """All images in a folder (sorted, so the same seed always gives the same subset)."""
    return sorted(p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(IMAGE_EXTS))


def make_subset(src, dst, n, seed=42):
    """Copy n images chosen at random (with a fixed seed) from src to dst. Skipped if dst already has n images."""
    images = list_images(src)
    if len(images) < n:
        raise ValueError(f"{src} has only {len(images)} images; {n} were requested.")
    if os.path.isdir(dst) and len(list_images(dst)) == n:
        print(f"{dst}: already has {n} images; skipped")
        return dst
    os.makedirs(dst, exist_ok=True)
    for p in random.Random(seed).sample(images, n):
        shutil.copy2(p, os.path.join(dst, os.path.basename(p)))
    print(f"{dst}: {n} images")
    return dst


def build_command(data, name, out_dir, **options):
    """The lightweight_gan command for one experiment. Options use the program's own names,
    e.g. image_size=256, batch_size=8, num_train_steps=10000, calculate_fid_every=5000."""
    cmd = ["lightweight_gan", "--data", data, "--name", name,
           "--results_dir", os.path.join(out_dir, "results"), "--models_dir", os.path.join(out_dir, "models")]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            cmd.append(flag)
        elif value is not None and value is not False:
            cmd += [flag, str(value)]
    return cmd


def run(data, name, out_dir, dry_run=False, **options):
    """Train one model, time it, and add a row to <out_dir>/experiments.csv.

    Training saves a checkpoint every 1,000 steps; if Colab disconnects, run the same call again and the
    package continues from the last checkpoint (the time recorded is then only that of the last session).
    """
    cmd = build_command(data, name, out_dir, **options)
    print(" ".join(cmd))
    t0 = time.time()
    if not dry_run:
        subprocess.run(cmd, check=True)
    seconds = time.time() - t0
    steps = options.get("num_train_steps")
    row = {"name": name, "data": data, "images": len(list_images(data)), **options,
           "seconds": round(seconds, 1),
           "seconds_per_step": round(seconds / steps, 3) if steps else None,
           "dry_run": dry_run}
    path = os.path.join(out_dir, "experiments.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    new = pd.concat([old[old.name != name] if len(old) else old, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    new.to_csv(path, index=False)
    return row


def read_fid(out_dir, name):
    """FID scores written by the package during training: one row per evaluation (step, fid)."""
    path = os.path.join(out_dir, "results", name, "fid_scores.txt")
    if not os.path.exists(path):
        return pd.DataFrame(columns=["name", "step", "fid"])
    df = pd.read_csv(path, header=None, names=["step", "fid"])
    df.insert(0, "name", name)
    return df


def generate(name, out_dir, interpolation=False):
    """Generate sample images (or an interpolation sequence) with the last checkpoint of a model."""
    cmd = ["lightweight_gan", "--name", name,
           "--results_dir", os.path.join(out_dir, "results"), "--models_dir", os.path.join(out_dir, "models"),
           "--generate-interpolation" if interpolation else "--generate"]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
