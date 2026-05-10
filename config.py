import torch

#   Hyperparameters
# diffusion hyperparameters
TIMESTEPS = 500
BETA1 = 1e-4
BETA2 = 0.02

# training hyperparameters
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else torch.device('cpu'))

BATCH_SIZE = 32
HEIGHT = 64
BASE_CHANNELS = 128
EPOCH = 300
LRATE = 2e-4
SAVE_DIR = './checkpoints/'
DATA_DIR = "E://Dataset/Anime Face Dataset/anime256"

WARMUP_EPOCHS = 20
WEIGHT_DECAY = 1e-4
START_FACTOR = 0.1
ETA_MIN = 2e-5

RESUME_TRAINING = True
RESUME_EPOCH_NUM = 299
CHECKPOINT_PATH = SAVE_DIR + f"checkpoint_{RESUME_EPOCH_NUM}.pth"