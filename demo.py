import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
import matplotlib
import gradio as gr
from PIL import Image, ImageOps
from torchvision import models
from veri import test_donusum, test_set

cihaz = 'cuda' if torch.cuda.is_available() else 'cpu'
siniflar = test_set.classes

model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 6)
model.load_state_dict(torch.load('model_finetune.pt', map_location=cihaz))
model = model.to(cihaz).eval()

# Grad-CAM için kancalar (gradcam.py ile aynı)
kayit = {}
def ileri_kanca(modul, girdi, cikti):
    kayit['harita'] = cikti
    def geri_kanca(grad):
        kayit['gradyan'] = grad
    cikti.register_hook(geri_kanca)
model.layer4.register_forward_hook(ileri_kanca)

def tahmin_et(resim):
    resim = ImageOps.exif_transpose(resim).convert('RGB')
    x = test_donusum(resim).unsqueeze(0).to(cihaz)

    # tahmin
    cikti = model(x)
    olasilik = torch.softmax(cikti, 1)[0].detach().cpu()
    sinif = cikti.argmax(1).item()

    # Grad-CAM
    model.zero_grad()
    cikti[0, sinif].backward()
    agirlik = kayit['gradyan'].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((agirlik * kayit['harita']).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = cam.detach().cpu().numpy()

    # ısı haritasını resmin üzerine bindir
    kucuk = np.array(resim.resize((224, 224))) / 255.0
    renkli = matplotlib.colormaps['jet'](cam)[:, :, :3]
    karisim = 0.5 * kucuk + 0.5 * renkli
    karisim = Image.fromarray((karisim * 255).astype(np.uint8)).resize((448, 448))

    sonuc = {siniflar[i]: float(olasilik[i]) for i in range(6)}
    return sonuc, karisim

arayuz = gr.Interface(
    fn=tahmin_et,
    inputs=gr.Image(type='pil', sources=['upload'], label='Atık fotoğrafı'),
    outputs=[gr.Label(num_top_classes=3, label='Tahmin'),
             gr.Image(label='Grad-CAM: modelin baktığı bölgeler')],
    title='Atık Sınıflandırma (ResNet18 fine-tune)',
    flagging_mode='never',
)
arayuz.launch()