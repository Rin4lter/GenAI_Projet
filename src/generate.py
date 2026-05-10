import os
import torch
import torchvision.utils as vutils
import config
from src.model import AnimeUNet
from src.diffusion import GaussianDiffusion
from tqdm import tqdm


def generate(n_sample=16, output_dir="./output/images"):
    device = config.DEVICE
    os.makedirs(output_dir, exist_ok=True)

    model = AnimeUNet().to(device)

    if os.path.exists(config.CHECKPOINT_PATH):
        print(f"Loading weights from {config.CHECKPOINT_PATH}")
        ckpt = torch.load(config.CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        print("Error: No checkpoint found. Please train the model first.")
        return

    model.eval()

    diffusion = GaussianDiffusion(config.BETA1, config.BETA2, config.TIMESTEPS, device)

    print(f"Generating {n_sample} images...")
    with torch.no_grad():
        imgs = diffusion.sample_ddim(model, n_sample, n=25)

        vutils.save_image(imgs, os.path.join(output_dir, "batch_result.png"), nrow=8)
        for i, img in enumerate(imgs):
            vutils.save_image(img, os.path.join(output_dir, f"face_{i:04d}.png"))

    print(f"Images saved to {output_dir}")


def generate_fid(total_images=10000, batch_size=100, output_dir="./output/images_fid"):
    device = config.DEVICE
    os.makedirs(output_dir, exist_ok=True)

    model = AnimeUNet().to(device)

    if os.path.exists(config.CHECKPOINT_PATH):
        print(f"Loading weights from {config.CHECKPOINT_PATH}")
        ckpt = torch.load(config.CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        print("Error: No checkpoint found. Please train the model first.")
        return

    model.eval()

    diffusion = GaussianDiffusion(config.BETA1, config.BETA2, config.TIMESTEPS, device)

    print(f"Generating {total_images} images for FID...")
    print(f"Output dir: {output_dir}")

    num_batches = total_images // batch_size
    img_count = 0
    with torch.no_grad():
        for i in tqdm(range(num_batches), desc="Generation Progress"):
            samples = diffusion.sample_ddim(model, n_sample=batch_size, n=25)

            for j in range(batch_size):
                vutils.save_image(samples[j], os.path.join(output_dir, f"img_{img_count:05d}.png"))
                img_count += 1