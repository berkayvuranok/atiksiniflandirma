from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ORT = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

egitim_donusum = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(ORT, STD),
])

test_donusum = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(ORT, STD),
])

train_set = datasets.ImageFolder('data/split/train', transform=egitim_donusum)
val_set = datasets.ImageFolder('data/split/val', transform=test_donusum)
test_set = datasets.ImageFolder('data/split/test', transform=test_donusum)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=32)
test_loader = DataLoader(test_set, batch_size=32)

if __name__ == '__main__':
    print(train_set.classes)
    print(len(train_set), len(val_set), len(test_set))
    resimler, etiketler = next(iter(train_loader))
    print(resimler.shape)
    print(etiketler)