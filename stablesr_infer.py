"""StableSR inference wrapper — runs the official repo script in the `stablesr` conda env.

Usage (from the notebook):
    python stablesr_infer.py <input.png> <output_dir>

Runs:  scripts/sr_val_ddpm_text_T_vqganfin_oldcanvas_tile.py
  - 20 DDPM steps, 4x upscale, 512px tiles, wavelet color fix
  - Checkpoints: weights/stablesr_000117.ckpt + weights/vqgan_cfw_00011.ckpt
"""
import subprocess
import sys
import os

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python stablesr_infer.py <input.png> <output_dir>")
        sys.exit(1)

    inp, outdir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    os.makedirs(outdir, exist_ok=True)

    base = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.join(base, "StableSR")
    ckpt = os.path.join(base, "weights", "stablesr_000117.ckpt")
    vqgan = os.path.join(base, "weights", "vqgan_cfw_00011.ckpt")

    # The script expects --init-img to be a DIRECTORY of images.
    # Create a temp dir OUTSIDE outdir (the script removes items that already exist in outdir).
    import shutil
    input_dir = os.path.join(base, "outputs", "_stablesr_input")
    os.makedirs(input_dir, exist_ok=True)
    for f in os.listdir(input_dir):
        os.remove(os.path.join(input_dir, f))
    shutil.copy2(inp, os.path.join(input_dir, os.path.basename(inp)))

    cmd = [
        sys.executable,
        os.path.join(repo, "scripts", "sr_val_ddpm_text_T_vqganfin_oldcanvas_tile.py"),
        "--init-img", input_dir,
        "--outdir", outdir,
        "--ddpm_steps", "20",
        "--dec_w", "0.5",
        "--seed", "42",
        "--n_samples", "1",
        "--config", os.path.join(repo, "configs", "stableSRNew", "v2-finetune_text_T_512.yaml"),
        "--ckpt", ckpt,
        "--vqgan_ckpt", vqgan,
        "--precision", "full",
        "--upscale", "4",
        "--colorfix_type", "wavelet",
        "--input_size", "512",
        "--tile_overlap", "32",
    ]
    print("Running:", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = repo + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"  # avoid inheriting Jupyter's inline backend
    result = subprocess.run(cmd, cwd=repo, env=env)
    sys.exit(result.returncode)
