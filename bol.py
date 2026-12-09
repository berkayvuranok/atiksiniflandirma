import os, random, shutil

kaynak = 'data/dataset-resized'
hedef = 'data/split'
random.seed(42)

for sinif in sorted(os.listdir(kaynak)):
    klasor = os.path.join(kaynak, sinif)
    if not os.path.isdir(klasor):
        continue
    resimler = sorted(f for f in os.listdir(klasor) if f.endswith('.jpg'))
    random.shuffle(resimler)

    n = len(resimler)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    parcalar = {
        'train': resimler[:n_train],
        'val':   resimler[n_train:n_train + n_val],
        'test':  resimler[n_train + n_val:],
    }

    for set_adi, dosyalar in parcalar.items():
        hedef_klasor = os.path.join(hedef, set_adi, sinif)
        os.makedirs(hedef_klasor, exist_ok=True)
        for f in dosyalar:
            shutil.copy(os.path.join(klasor, f), hedef_klasor)

    print(sinif, len(parcalar['train']), len(parcalar['val']), len(parcalar['test']))