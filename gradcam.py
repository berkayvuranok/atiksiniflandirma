import os, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from torchvision import models
from veri import test_donusum, test_set

cihaz = 'cuda'
siniflar = test_set.classes

model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 6)
model.load_state_dict(torch.load('model_finetune.pt'))
model = model.to(cihaz).eval()

kayit = {}
def ileri_kanca(modul, girdi, cikti):
    kayit['harita'] = cikti
    def geri_kanca(grad):
        kayit['gradyan'] = grad
    cikti.register_hook(geri_kanca)
model.layer4.register_forward_hook(ileri_kanca)

def gradcam(resim):
    x = test_donusum(resim).unsqueeze(0).to(cihaz)
    cikti = model(x)
    sinif = cikti.argmax(1).item()
    guven = torch.softmax(cikti, 1)[0, sinif].item()
    model.zero_grad()
    cikti[0, sinif].backward()
    agirlik = kayit['gradyan'].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((agirlik * kayit['harita']).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu(), sinif, guven

ciftler = [
    ('kendi_fotograflarim/metal_dolap.jpeg', 'kendi_fotograflarim_beyaz/metal_beyaz.jpeg'),
    ('kendi_fotograflarim/kagit_dolap.jpeg', 'kendi_fotograflarim_beyaz/kagit2_beyaz.jpeg'),
    ('kendi_fotograflarim/plastik_dolap_duvar.jpeg', 'kendi_fotograflarim_beyaz/plastik_beyaz.jpeg'),
]

fig, eksenler = plt.subplots(len(ciftler), 4, figsize=(14, 3.6 * len(ciftler)))
for satir, cift in zip(eksenler, ciftler):
    for j, yol in enumerate(cift):
        resim = ImageOps.exif_transpose(Image.open(yol)).convert('RGB')
        cam, sinif, guven = gradcam(resim)
        kucuk = resim.resize((224, 224))
        satir[2*j].imshow(kucuk)
        satir[2*j].set_title(os.path.basename(yol), fontsize=9)
        satir[2*j+1].imshow(kucuk)
        satir[2*j+1].imshow(cam, cmap='jet', alpha=0.5)
        satir[2*j+1].set_title(f'Tahmin: {siniflar[sinif]} %{guven*100:.0f}', fontsize=9)
for ax in eksenler.flat:
    ax.axis('off')
plt.tight_layout()
plt.savefig('rapor_gorselleri/gradcam.png', dpi=150, bbox_inches='tight')
plt.show()