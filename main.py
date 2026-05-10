# main.py
import os
import torch
import argparse
import config
from src.train import train
from src.generate import generate, generate_fid
from src.evaluate import calculate_fid


def setup_environment():
    os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'
    os.environ['KMP_WARNINGS'] = '0'

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    print("=" * 30)
    print(f"Device: {config.DEVICE}")
    print(f"Total number of epochs: {config.EPOCH}")
    print(f"Learning rate: {config.LRATE}")
    print(f"Dataset path: {config.DATA_DIR}")
    print("=" * 30)


def main():
    setup_environment()

    print("Start training...")
    train()
    print("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'gen', 'gen_fid', 'eval'])
    parser.add_argument('--n_sample', type=int, default=64)
    args = parser.parse_args()

    if args.mode == 'train':
        train()
    elif args.mode == 'gen':
        generate(n_sample=args.n_sample)
    elif args.mode == 'gen_fid':
        generate_fid(total_images=10000, batch_size=100)
    elif args.mode == 'eval':
        calculate_fid("./output/images_fid")