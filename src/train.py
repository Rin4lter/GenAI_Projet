# train.py
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm

import config
from src.dataset import get_dataloader
from src.model import AnimeUNet
from src.diffusion import GaussianDiffusion

def train():
    device = config.DEVICE
    dataloader = get_dataloader()

    model = AnimeUNet().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=config.LRATE, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optim, start_factor=0.1, total_iters=config.WARMUP_EPOCHS
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=(config.EPOCH - config.WARMUP_EPOCHS), eta_min=2e-5
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optim, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[config.WARMUP_EPOCHS]
    )

    diffusion = GaussianDiffusion(
        beta_start=config.BETA1,
        beta_end=config.BETA2,
        timesteps=config.TIMESTEPS,
        device=device
    )

    start_epoch = 0

    if config.RESUME_TRAINING and os.path.exists(config.CHECKPOINT_PATH):
        print(f"Loading checkpoint from {config.CHECKPOINT_PATH}...")
        checkpoint = torch.load(config.CHECKPOINT_PATH, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint['model_state_dict'])
        optim.load_state_dict(checkpoint['optimizer_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        start_epoch = checkpoint['epoch'] + 1
        print(f"Successfully loaded. Resuming training from epoch {start_epoch}")
    else:
        if config.RESUME_TRAINING:
            print(f"Checkpoint {config.CHECKPOINT_PATH} not found. Starting from scratch...")
        else:
            print("Starting training from scratch...")

    if start_epoch < config.EPOCH:
        for ep in range(start_epoch, config.EPOCH):
            print(f'Epoch {ep}/{config.EPOCH}')
            model.train()

            pbar = tqdm(dataloader, mininterval=2)
            for x in pbar:
                optim.zero_grad()
                x = x.to(device)

                # perturb data
                noise = torch.randn_like(x)
                t = torch.randint(0, config.TIMESTEPS, (x.shape[0],)).to(device)
                x_pert = diffusion.perturb_input(x, t, noise)

                with torch.amp.autocast("cuda"):
                    # use network to recover noise
                    pred_noise = model(x_pert, t)
                    loss = F.mse_loss(pred_noise, noise)

                scaler.scale(loss).backward()

                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                scaler.step(optim)
                scaler.update()

                pbar.set_postfix(loss=f"{loss.item():.4f}")

            scheduler.step()

            # save model periodically
            if ep % 4 == 0 or ep == int(config.EPOCH - 1):
                if not os.path.exists(config.SAVE_DIR):
                    os.mkdir(config.SAVE_DIR)

                checkpoint = {
                    'epoch': ep,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optim.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict()
                }
                torch.save(checkpoint, config.SAVE_DIR + f"checkpoint_{ep}.pth")

                print('saved checkpoint at ' + config.SAVE_DIR + f"checkpoint_{ep}.pth")
    else:
        print("Model has already reached the target EPOCH. No training needed.")
