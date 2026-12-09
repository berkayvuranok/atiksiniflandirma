import torch, torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models
from veri import test_loader, test_set

cihaz = 'cuda'
siniflar = test_set.classes

model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 6)
model.load_state_dict(torch.load('model_finetune.pt'))
model = model.to(cihaz).eval()

olasiliklar = []
with torch.no_grad():
    for x, _ in test_loader:
        olasiliklar.append(torch.softmax(model(x.to(cihaz)), 1).cpu())
olasiliklar = torch.cat(olasiliklar)
guven, tahmin = olasiliklar.max(1)

hatalar = [(yol, gercek, tahmin[i].item(), guven[i].item())
           for i, (yol, gercek) in enumerate(test_set.samples)
           if tahmin[i].item() != gercek]
hatalar.sort(key=lambda h: -h[3])
print('Toplam hata:', len(hatalar), '/', len(test_set))

fig, eksenler = plt.subplots(3, 4, figsize=(13, 10))
for ax, (yol, g, t, p) in zip(eksenler.flat, hatalar[:12]):
    ax.imshow(Image.open(yol).convert('RGB'))
    ax.set_title(f'Gerçek: {siniflar[g]}\nTahmin: {siniflar[t]} (%{p*100:.0f})', fontsize=10)
for ax in eksenler.flat:
    ax.axis('off')
plt.tight_layout()
plt.savefig('rapor_gorselleri/hatalar_finetune.png', dpi=150, bbox_inches='tight')
plt.show()