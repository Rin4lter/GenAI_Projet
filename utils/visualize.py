import matplotlib.pyplot as plt

def plot_sample_images(loader):
    data_iter = iter(loader)
    images = next(data_iter)
    images = (images + 1.0) / 2.0
    images = images.clip(0, 1)

    plt.figure(figsize=(10, 5))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[i].permute(1, 2, 0).numpy())
        plt.axis("off")
    plt.tight_layout()
    plt.show()
