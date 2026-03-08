import torchvision.transforms as T

ssl_augment = T.Compose([
    T.RandomResizedCrop(16),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.4, 0.4, 0.4, 0.1),
    T.GaussianBlur(3),
    T.ToTensor()
])
