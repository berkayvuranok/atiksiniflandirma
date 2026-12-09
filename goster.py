import torch
import matplotlib.pyplot as plt
from veri import train_loader, train_set, ORT, STD

resimler, etiketler = next(iter(train_loader))

fig, eksenler = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(eksenler.flat):
    resim = resimler[i].permute(1, 2, 0)
    resim = resim * torch.tensor(STD) + torch.tensor(ORT)
    ax.imshow(resim.clamp(0, 1))
    ax.set_title(train_set.classes[etiketler[i]])
    ax.axis('off')
plt.show()