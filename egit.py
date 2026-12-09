import torch, torch.nn as nn, json, time
from torchvision import models
from veri import train_loader, val_loader

MOD = 'finetune'   # 'feature' = Deney 1, 'finetune' = Deney 2
EPOCH = 10
cihaz = 'cuda'

if MOD == 'feature':
    model = models.resnet18(weights='IMAGENET1K_V1')
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 6)
    lr = 0.001
else:
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 6)
    model.load_state_dict(torch.load('model_feature.pt'))
    lr = 0.0001

model = model.to(cihaz)
kayip_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

def tur(loader, egitim):
    model.train(egitim)
    toplam_kayip, dogru, adet = 0, 0, 0
    with torch.set_grad_enabled(egitim):
        for x, y in loader:
            x, y = x.to(cihaz), y.to(cihaz)
            cikti = model(x)
            kayip = kayip_fn(cikti, y)
            if egitim:
                optimizer.zero_grad()
                kayip.backward()
                optimizer.step()
            toplam_kayip += kayip.item() * len(y)
            dogru += (cikti.argmax(1) == y).sum().item()
            adet += len(y)
    return toplam_kayip / adet, dogru / adet

gecmis = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
en_iyi = 0
for epoch in range(1, EPOCH + 1):
    bas = time.time()
    tl, ta = tur(train_loader, True)
    vl, va = tur(val_loader, False)
    for k, v in zip(gecmis, (tl, ta, vl, va)):
        gecmis[k].append(v)
    if va > en_iyi:
        en_iyi = va
        torch.save(model.state_dict(), f'model_{MOD}.pt')
    print(f'Epoch {epoch}: train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f} | {time.time()-bas:.0f} sn')

with open(f'gecmis_{MOD}.json', 'w') as f:
    json.dump(gecmis, f)
print('En iyi val acc:', en_iyi)