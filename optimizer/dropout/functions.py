from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
def load_data():


    transform = transforms.ToTensor()

    def to_binary(label):
        return 1 if label == 3 else 0

    train_data = datasets.CIFAR10(root="data", train=True, download=True,
                                transform=transform, target_transform=to_binary)
    test_data = datasets.CIFAR10(root="data", train=False, download=True,
                                transform=transform, target_transform=to_binary)

    def cat_dog_indices(data):
        return [i for i, label in enumerate(data.targets) if label in (3, 5)]

    train_set = Subset(train_data, cat_dog_indices(train_data)[:2000])
    test_set = Subset(test_data, cat_dog_indices(test_data))

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=64)

    images, labels = next(iter(train_loader))
    print(images.shape, labels[:10])