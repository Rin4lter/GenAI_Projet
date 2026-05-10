import os
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import config

class AnimeFaceDataset(Dataset):
    def __init__(self, root_dir, transform):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = sorted([
            f for f in os.listdir(root_dir)
            if f.endswith(('.png', '.jpg', '.jpeg'))
        ])
        self.images = []
        for f in tqdm(self.image_files, desc="Pre-loading & Transforming"):
            img_path = os.path.join(self.root_dir, f)
            img = Image.open(img_path).convert("RGB")
            if self.transform:
                img_tensor = self.transform(img)

            self.images.append(img_tensor)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        return self.images[idx]

def get_dataloader():
    transform = transforms.Compose([
        transforms.Resize((config.HEIGHT, config.HEIGHT)),
        transforms.ToTensor(),
        transforms.Normalize(0.5, 0.5)
    ])
    dataset = AnimeFaceDataset(root_dir=config.DATA_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True, pin_memory=True)
    return dataloader