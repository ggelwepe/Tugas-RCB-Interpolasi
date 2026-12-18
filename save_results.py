"""Save all upscaling result images to outputs/results/ (excluding StableSR)."""
import os, sys, types, time
import cv2
import numpy as np
import torch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

INPUT_FILES = ["input.png", "input2.png"]
scale_factor = 4
OUT_DIR = "outputs/results"
os.makedirs(OUT_DIR, exist_ok=True)

# --- Load images ---
images = {}
for fname in INPUT_FILES:
    hr = cv2.imread(fname)
    H, W = hr.shape[:2]
    lr = cv2.resize(hr, (W // scale_factor, H // scale_factor), interpolation=cv2.INTER_CUBIC)
    images[fname] = {"hr": hr, "lr": lr, "H": H, "W": W}

saved = []

# --- Classical interpolation ---
interpolations = {
    "Nearest-Neighbor": cv2.INTER_NEAREST,
    "Bilinear":         cv2.INTER_LINEAR,
    "Bicubic":          cv2.INTER_CUBIC,
    "Lanczos_4x4":      cv2.INTER_LANCZOS4,
}
for fname in INPUT_FILES:
    d = images[fname]
    lr, W, H = d["lr"], d["W"], d["H"]
    base = fname.replace(".png", "")
    for name, interp in interpolations.items():
        up = cv2.resize(lr, (W, H), interpolation=interp)
        out_path = f"{OUT_DIR}/{base}_{name}.png"
        cv2.imwrite(out_path, up)
        saved.append(out_path)
print(f"Classical: {len(saved)} images saved")

# --- Real-ESRGAN ---
if "torchvision.transforms.functional_tensor" not in sys.modules:
    import torchvision.transforms.functional as _F
    _mod = types.ModuleType("torchvision.transforms.functional_tensor")
    for _n in dir(_F):
        setattr(_mod, _n, getattr(_F, _n))
    sys.modules["torchvision.transforms.functional_tensor"] = _mod

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
upsampler = RealESRGANer(scale=4, model_path=url, model=model, tile=256, tile_pad=10, pre_pad=0, half=False)

for fname in INPUT_FILES:
    d = images[fname]
    lr, W, H = d["lr"], d["W"], d["H"]
    output, _ = upsampler.enhance(lr, outscale=4)
    if output.shape[:2] != (H, W):
        output = cv2.resize(output, (W, H), interpolation=cv2.INTER_CUBIC)
    base = fname.replace(".png", "")
    out_path = f"{OUT_DIR}/{base}_Real-ESRGAN.png"
    cv2.imwrite(out_path, output)
    saved.append(out_path)
print(f"Real-ESRGAN: done")

# --- SRCNN ---
import torch.nn as nn

class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 9, 9, padding=4);  self.r1 = nn.ReLU()
        self.c2 = nn.Conv2d(9, 16, 5, padding=2); self.r2 = nn.ReLU()
        self.c3 = nn.Conv2d(16, 3, 5, padding=2)
    def forward(self, x):
        return x + self.c3(self.r2(self.c2(self.r1(self.c1(x)))))

# Train on input.png patches
d0 = images[INPUT_FILES[0]]
hr0, H0, W0 = d0["hr"], d0["H"], d0["W"]
P, N = 48, 200
np.random.seed(42)
hr_patches, lr_patches = [], []
for _ in range(N):
    y = np.random.randint(0, H0 - P); x = np.random.randint(0, W0 - P)
    hp = hr0[y:y+P, x:x+P].astype(np.float32) / 255.0
    lp = cv2.resize(hp, (P//4, P//4), interpolation=cv2.INTER_CUBIC)
    lu = cv2.resize(lp, (P, P), interpolation=cv2.INTER_CUBIC)
    hr_patches.append(hp); lr_patches.append(lu)
hr_t = torch.from_numpy(np.stack(hr_patches)).permute(0, 3, 1, 2)
lr_t = torch.from_numpy(np.stack(lr_patches)).permute(0, 3, 1, 2)

net = SRCNN(); opt = torch.optim.Adam(net.parameters(), lr=1e-4); crit = nn.L1Loss()
net.train()
for ep in range(40):
    opt.zero_grad(); loss = crit(net(lr_t), hr_t); loss.backward(); opt.step()
print(f"SRCNN trained (final L1={loss.item():.4f})")

net.eval()
for fname in INPUT_FILES:
    d = images[fname]
    lr, W, H = d["lr"], d["W"], d["H"]
    lr_full_up = cv2.resize(lr, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    x_in = torch.from_numpy(lr_full_up).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        srcnn_out = net(x_in).clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()
    base = fname.replace(".png", "")
    out_path = f"{OUT_DIR}/{base}_SRCNN.png"
    cv2.imwrite(out_path, (srcnn_out * 255).astype(np.uint8))
    saved.append(out_path)
print(f"SRCNN: done")

# --- SupResDiffGAN ---
sys.path.insert(0, "SupResDiffGAN")
from diffusers import AutoencoderKL
from SupResDiffGAN.SupResDiffGAN import SupResDiffGAN
from SupResDiffGAN.modules.UNet import UNet as UNet_supresdiffgan
from SupResDiffGAN.modules.Diffusion import Diffusion as Diffusion_supresdiffgan
from SupResDiffGAN.modules.Discriminator import Discriminator as Discriminator_supresdiffgan

vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema")
unet = UNet_supresdiffgan(channels=[64, 96, 128, 512])
diffusion = Diffusion_supresdiffgan(timesteps=1000, beta_type="cosine", posterior_type="ddim")
diffusion.set_timesteps(100)
disc = Discriminator_supresdiffgan(in_channels=6, channels=[64, 128, 256, 512])

model_supres = SupResDiffGAN.load_from_checkpoint(
    "weights/SupResDiffGAN-imagenet.ckpt", map_location="cpu",
    ae=vae, discriminator=disc, unet=unet, diffusion=diffusion, learning_rate=1e-4,
)
model_supres.eval()

for fname in INPUT_FILES:
    d = images[fname]
    lr, W, H = d["lr"], d["W"], d["H"]
    pad_h = (128 - H % 128) % 128
    pad_w = (128 - W % 128) % 128
    lr_up = cv2.resize(lr, (W, H), interpolation=cv2.INTER_CUBIC)
    if pad_h or pad_w:
        lr_up = cv2.copyMakeBorder(lr_up, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    x = cv2.cvtColor(lr_up, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x_t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        out = model_supres(x_t)
    out_img = (out.squeeze(0).permute(1, 2, 0).numpy() * 0.5 + 0.5)
    out_img = (np.clip(out_img, 0, 1) * 255).astype(np.uint8)
    base = fname.replace(".png", "")
    out_path = f"{OUT_DIR}/{base}_SupResDiffGAN.png"
    cv2.imwrite(out_path, cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)[:H, :W])
    saved.append(out_path)
    print(f"SupResDiffGAN {fname}: done")

print(f"\n=== Total: {len(saved)} images saved to {OUT_DIR}/ ===")
for p in sorted(saved):
    print(f"  {p}")
