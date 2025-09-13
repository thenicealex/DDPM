from torchvision import transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader


def get_cifar10_dataloader(batch_size=128, data_dir="./data/cifar10", num_workers=4):
    """
    Create and return a DataLoader for the CIFAR-10 dataset.

    This function handles the following tasks:
    1. Define the data preprocessing pipeline: convert images to Tensor and normalize them to the range [-1, 1].
    This range is a common practice for training diffusion models.
    2. Download the CIFAR-10 dataset (if not available locally).
    3. Create a DataLoader for batch loading of data.
    """

    transform = transforms.Compose(
        [
            # 将 PIL Image 或 numpy.ndarray 转换为 torch.FloatTensor，形状为 (C, H, W)，
            # 并将像素值从 [0, 255] 缩放到 [0.0, 1.0]
            transforms.ToTensor(),
            # 对图像进行随机水平翻转，这是一种常见的数据增强手段，可以提高模型泛化能力
            transforms.RandomHorizontalFlip(),
            # 将 [0.0, 1.0] 范围的像素值归一化到 [-1.0, 1.0] 范围
            # Normalize(mean, std) 的计算公式是: output = (input - mean) / std
            # 要将 [0, 1] 映射到 [-1, 1]，可以令 output = 2 * input - 1
            # 这等价于 (input - 0.5) / 0.5，所以 mean 和 std 都是 0.5
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    dataset = CIFAR10(root=data_dir, train=True, download=True, transform=transform)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    return dataloader


if __name__ == "__main__":
    cifar_loader = get_cifar10_dataloader(batch_size=4)

    images, labels = next(iter(cifar_loader))

    print(f"Batch of images shape: {images.shape}")  # (4, 3, 32, 32)
    print(f"Batch of labels shape: {labels.shape}")  # (4,)
    print(f"Image pixel value min: {images.min()}")  # -1.0
    print(f"Image pixel value max: {images.max()}")  # 1.0
    print(f"Labels in the batch: {labels}")
