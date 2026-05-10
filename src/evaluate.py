import os
from pytorch_fid import fid_score
import config


def calculate_fid(gen_dir, real_dir=None):
    if real_dir is None:
        real_dir = config.DATA_DIR

    device = config.DEVICE
    batch_size = 32

    print(f"Calculating FID score between:\nReal: {real_dir}\nGenerated: {gen_dir}")

    try:
        score = fid_score.calculate_fid_given_paths(
            [real_dir, gen_dir],
            batch_size=batch_size,
            device=device,
            dims=2048  # 使用 InceptionV3 的特征维度
        )
        print(f"FID Score: {score:.4f}")
        return score
    except Exception as e:
        print(f"Error calculating FID: {e}")
        return None


if __name__ == "__main__":
    calculate_fid("output/images_fid")