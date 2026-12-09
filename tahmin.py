import os, math, torch, torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from torchvision import models
from veri import test_donusum, test_set

klasor = 'kendi_fotograflarim_beyaz'
cihaz = 'cuda'
siniflar = test_set.classes

model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 6)
model.load_state_dict(torch.load('model_finetune.pt'))
model = model.to(cihaz).eval()

dosyalar = sorted(f for f in os.listdir(klasor) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
sutun = 4
satir = math.ceil(len(dosyalar) / sutun)
fig, eksenler = plt.subplots(satir, sutun, figsize=(13, 3.6 * satir), squeeze=False)
for ax in eksenler.flat:
    ax.axis('off')

with torch.no_grad():
    for ax, f in zip(eksenler.flat, dosyalar):
        resim = ImageOps.exif_transpose(Image.open(os.path.join(klasor, f))).convert('RGB')
        x = test_donusum(resim).unsqueeze(0).to(cihaz)
        olasilik = torch.softmax(model(x), 1)[0].cpu()
        ilk3 = olasilik.topk(3)
        yazi = '\n'.join(f'{siniflar[i]} %{p*100:.0f}' for p, i in zip(ilk3.values, ilk3.indices))
        print(f, '→', yazi.replace('\n', ', '))
        ax.imshow(resim)
        ax.set_title(f'{f}\n{yazi}', fontsize=9)

plt.tight_layout()
plt.savefig('rapor_gorselleri/demo_beyaz_d2.png', dpi=150, bbox_inches='tight')
plt.show()