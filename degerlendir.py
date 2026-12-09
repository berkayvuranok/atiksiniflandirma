import torch, torch.nn as nn, json, os
import matplotlib.pyplot as plt
from torchvision import models
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from veri import test_loader, test_set

cihaz = 'cuda'
siniflar = test_set.classes
os.makedirs('rapor_gorselleri', exist_ok=True)

def yukle(dosya):
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 6)
    model.load_state_dict(torch.load(dosya))
    return model.to(cihaz).eval()

def tahmin_et(model):
    gercek, tahmin = [], []
    with torch.no_grad():
        for x, y in test_loader:
            cikti = model(x.to(cihaz))
            tahmin += cikti.argmax(1).cpu().tolist()
            gercek += y.tolist()
    return gercek, tahmin

for mod in ['feature', 'finetune']:
    gercek, tahmin = tahmin_et(yukle(f'model_{mod}.pt'))
    print(f'===== {mod} =====')
    print(classification_report(gercek, tahmin, target_names=siniflar, digits=3))

    cm = confusion_matrix(gercek, tahmin)
    ConfusionMatrixDisplay(cm, display_labels=siniflar).plot(cmap='Blues')
    plt.title(f'Confusion matrix ({mod})')
    plt.savefig(f'rapor_gorselleri/cm_{mod}.png', dpi=150, bbox_inches='tight')
    plt.close()

    g = json.load(open(f'gecmis_{mod}.json'))
    ep = range(1, len(g['train_loss']) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, g['train_loss'], label='train'); a1.plot(ep, g['val_loss'], label='val')
    a1.set_title('Loss'); a1.set_xlabel('Epoch'); a1.legend()
    a2.plot(ep, g['train_acc'], label='train'); a2.plot(ep, g['val_acc'], label='val')
    a2.set_title('Accuracy'); a2.set_xlabel('Epoch'); a2.legend()
    plt.savefig(f'rapor_gorselleri/egri_{mod}.png', dpi=150, bbox_inches='tight')
    plt.close()