import os
yol = 'data/dataset-resized'
for sinif in sorted(os.listdir(yol)):
    klasor = os.path.join(yol, sinif)
    if os.path.isdir(klasor):
        resimler = [f for f in os.listdir(klasor) if f.endswith('.jpg')]
        print(sinif, len(resimler))