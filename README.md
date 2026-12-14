# Atık Sınıflandırma Projesi – Kurulum ve Çalıştırma Rehberi

Bu rehber, projeyi başka bir Windows bilgisayarda sıfırdan çalıştırmak için gereken adımları sırasıyla anlatır. Bir yapay zeka aracıyla birlikte kullanılacaksa, bu dosyanın tamamını araca verip adım adım ilerlemesi istenebilir.

---

## 1. Proje özeti

- **Amaç:** Bir atık fotoğrafını 6 sınıftan birine ayırmak: `cardboard` (karton), `glass` (cam), `metal`, `paper` (kağıt), `plastic` (plastik), `trash` (çöp).
- **Veri seti:** TrashNet, `dataset-resized` sürümü (2527 resim).
- **Model:** ImageNet üzerinde önceden eğitilmiş ResNet18 (PyTorch / torchvision).
- **İki deney:**
  - **Deney 1 – feature extraction:** Bütün katmanlar dondurulur, sadece son katman (6 çıkış) eğitilir. Learning rate 0.001.
  - **Deney 2 – fine-tune:** Deney 1'in modelinden devam edilir, bütün katmanlar açılır. Learning rate 0.0001.
- **Ek analizler:** yanlış tahmin örnekleri, kendi çekilmiş fotoğraflarla test (normal zemin ve beyaz zemin), Grad-CAM.
- **Demo:** `app.py` + `static/` (ana web arayüzü, sunumda kullanılacak) ve `demo.py` (Gradio, yedek arayüz).

---

## 2. Klasör yapısı

```
atik-proje/
├── say.py                 # sınıf başına resim sayısı
├── bol.py                 # train/val/test bölme (seed=42, %70/%15/%15)
├── veri.py                # dönüşümler + ImageFolder + DataLoader
├── goster.py              # bir eğitim batch'ini ekranda gösterir
├── egit.py                # eğitim (MOD = 'feature' veya 'finetune')
├── degerlendir.py         # test sonuçları, confusion matrix, eğitim eğrileri
├── hatalar.py             # yanlış tahmin örnekleri
├── tahmin.py              # klasördeki kendi fotoğraflar için tahmin
├── gradcam.py             # Grad-CAM ısı haritaları
├── app.py                 # ana demo arayüzünün sunucusu (FastAPI)
├── static/                # ana demo arayüzünün web sayfası (index.html, styles.css, app.js)
├── demo.py                # yedek demo arayüzü (Gradio)
├── model_feature.pt       # Deney 1'in eğitilmiş modeli
├── model_finetune.pt      # Deney 2'nin eğitilmiş modeli
├── gecmis_feature.json    # Deney 1'in epoch bazlı loss/accuracy değerleri
├── gecmis_finetune.json   # Deney 2'nin epoch bazlı loss/accuracy değerleri
├── rapor_gorselleri/      # rapor için üretilen bütün görseller
├── kendi_fotograflarim/        # normal ortamda çekilmiş test fotoğrafları
├── kendi_fotograflarim_beyaz/  # beyaz zeminde çekilmiş test fotoğrafları
└── data/                  # veri seti
    ├── dataset-resized/   # orijinal TrashNet resimleri
    └── split/{train,val,test}/<sınıf>/
```

`venv` klasörü repoda **yoktur**, her bilgisayarda yeniden kurulmalıdır.

---

## 3. Kurulum

### 3.1. Ön koşullar
- Windows 10 veya 11
- Python 3.10–3.13 (`python --version` ile kontrol edilir)
- NVIDIA ekran kartı varsa güncel sürücü (`nvidia-smi` komutu çalışmalı). Ekran kartı yoksa proje CPU'da da çalışır, bkz. Bölüm 4.

### 3.2. Projeyi indirme
GitHub sayfasında **Code → Download ZIP** ile projeyi indirin (ya da `git clone https://github.com/berkayvuranok/atiksiniflandirma.git`). Klasörü Türkçe karakter ve boşluk içermeyen bir yola çıkarın ve adını `atik-proje` yapın, örneğin `C:\atik-proje`. Aşağıdaki komutlar bu yolu varsayar.

### 3.3. Sanal ortam
**cmd** kullanın. PowerShell, `activate` komutunu güvenlik nedeniyle engelleyebilir.

```
cd C:\atik-proje
python -m venv venv
venv\Scripts\activate
```

Satırın başında `(venv)` görünmelidir. Terminal her yeniden açıldığında son iki komut (`cd` ve `activate`) tekrar çalıştırılmalıdır.

### 3.4. Paketler
1. **PyTorch:** https://pytorch.org/get-started/locally/ sayfasında **Stable → Windows → Pip → Python** seçilir.
   - NVIDIA ekran kartı varsa: listedeki en yüksek **CUDA** sürümü seçilir ve verilen komut çalıştırılır.
   - Yoksa: **CPU** seçilir ve verilen komut çalıştırılır.
2. Diğer paketler (PyTorch'tan **sonra** kurulmalıdır, böylece CUDA'lı PyTorch korunur):
   ```
   pip install -r requirements.txt
   ```

### 3.5. Kontrol
```
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
NVIDIA ekran kartında ikinci değer `True` olmalıdır. CPU kurulumunda `False` çıkması normaldir.

---

## 4. Ekran kartı yoksa (CPU) yapılacak değişiklik

Kodlar `cihaz = 'cuda'` olarak yazılmıştır. CPU'da çalıştırmak için şu dosyalarda iki değişiklik yapılmalıdır: `egit.py`, `degerlendir.py`, `hatalar.py`, `tahmin.py`, `gradcam.py`.

1. Şu satır:
   ```python
   cihaz = 'cuda'
   ```
   şununla değiştirilir:
   ```python
   cihaz = 'cuda' if torch.cuda.is_available() else 'cpu'
   ```
2. Bütün `torch.load(...)` çağrılarına `map_location=cihaz` eklenir:
   ```python
   torch.load('model_finetune.pt', map_location=cihaz)
   ```

`app.py` ve `demo.py` bu değişikliği gerektirmez, cihazı kendileri seçer.

Bu değişiklik GPU'lu bilgisayarlarda da sorunsuz çalışır. Eğitim CPU'da çok daha yavaştır. Değerlendirme, hata analizi, tahmin ve Grad-CAM ise kabul edilebilir sürede çalışır.

---

## 5. Veri seti

**`data/split` klasörü projede varsa bu adım atlanır.**

Yoksa:
1. https://huggingface.co/datasets/garythung/trashnet/tree/main adresinden `dataset-resized.zip` indirilir (yaklaşık 43 MB).
2. Proje klasöründe `data` klasörü oluşturulur ve zip oraya çıkarılır:
   ```
   mkdir data
   tar -xf "%USERPROFILE%\Downloads\dataset-resized.zip" -C data
   ```
3. Varsa `data\__MACOSX` klasörü silinir. Mac'e ait gereksiz dosyalar içerir.
4. Bölme yapılır:
   ```
   python bol.py
   ```

`bol.py` sabit bir seed (42) kullanır, bu yüzden her bilgisayarda **aynı bölmeyi** üretir.

---

## 6. Dosyaları çalıştırma sırası ve beklenen çıktılar

Her dosya, proje klasöründe ve `(venv)` açıkken `python dosya_adi.py` ile çalıştırılır. Beklenen çıktılar, kurulumun doğru yapılıp yapılmadığını kontrol etmek içindir.

| Sıra | Dosya | Beklenen çıktı |
|---|---|---|
| 1 | `say.py` | cardboard 403, glass 501, metal 410, paper 594, plastic 482, trash 137 (toplam 2527) |
| 2 | `veri.py` | `['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']`, `1766 377 384`, `torch.Size([32, 3, 224, 224])` |
| 3 | `goster.py` | 8 eğitim resmini etiketleriyle gösteren bir pencere |
| 4 | `degerlendir.py` | feature accuracy **0.781**, finetune accuracy **0.901**. `rapor_gorselleri` içine `cm_*.png` ve `egri_*.png` kaydedilir. |
| 5 | `hatalar.py` | `Toplam hata: 38 / 384` ve `rapor_gorselleri/hatalar_finetune.png` |
| 6 | `tahmin.py` | Koddaki `klasor` değişkenindeki fotoğrafların ilk 3 tahmini ve bir görsel |
| 7 | `gradcam.py` | 3 nesne çifti için ısı haritaları, `rapor_gorselleri/gradcam.png` |
| 8 | `app.py` | Terminalde sunucunun açıldığı yazar. Tarayıcıda **http://127.0.0.1:8000** açılır: fotoğraf yükleme, model karşılaştırma, galeri, Grad-CAM ve grafikler. Kapatmak için terminalde `Ctrl+C`. |
| 9 | `demo.py` | Terminalde bir adres yazar (genelde http://127.0.0.1:7860). Tarayıcıda açılır; fotoğraf yüklenince ilk 3 tahmin ve Grad-CAM görünür. |

Modeller repoda hazır olduğu için **eğitimi tekrar yapmaya gerek yoktur.** 4. ve 5. adımdaki sayılar yukarıdakilerle birebir aynı çıkmalıdır, aynı model ve aynı test seti kullanılıyor.

### Demo hakkında notlar
- Sunumda **`app.py`** kullanılacak; `demo.py` yalnızca yedektir.
- `app.py` çalışırken terminal kapatılmamalıdır; terminal kapanınca sayfa da çalışmaz.
- `demo.py`, `veri.py` üzerinden test setini okuduğu için `data/split` klasörüne ihtiyaç duyar. `app.py` buna ihtiyaç duymaz.
- `app.py` galeri için `kendi_fotograflarim` ve `kendi_fotograflarim_beyaz`, grafikler için `gecmis_*.json` ve `rapor_gorselleri` klasörlerini kullanır; bunlar repoda mevcuttur.

### `egit.py` hakkında önemli uyarı
`egit.py` çalıştırılırsa `model_*.pt` ve `gecmis_*.json` dosyalarının **üzerine yazılır**. Eğitimdeki rastgelelik nedeniyle yeni sonuçlar rapordaki sayılardan biraz farklı çıkar. Gerçekten yeniden eğitim yapılmak istenmiyorsa bu dosya **çalıştırılmamalıdır**. Yapılacaksa önce mevcut `.pt` ve `.json` dosyalarının yedeği alınmalıdır.

Kullanımı:
- Dosyanın başında `MOD = 'feature'` → Deney 1
- `MOD = 'finetune'` → Deney 2. Deney 1'in `model_feature.pt` dosyasını kullandığı için **Deney 1'den sonra** çalıştırılmalıdır.

---

## 7. Sonuçların özeti

| | Deney 1 (feature extraction) | Deney 2 (fine-tune) |
|---|---|---|
| En iyi validation accuracy | %78,8 (9. epoch) | %93,6 (3. epoch) |
| **Test accuracy** | **%78,1** | **%90,1** |
| Macro F1 | 0,767 | 0,895 |

- **En sık karışıklık:** cam → metal (9 resim). Parlak ve yansıtıcı yüzeylerden kaynaklanıyor.
- **Fine-tune'da 3. epoch'tan sonra hafif overfitting var.** Validation sonucu en iyi olan epoch'un modeli kaydedildi.
- **Kendi fotoğraflarla test:**
  - Ahşap ve renkli zeminde 8 fotoğrafın sadece 1'i doğru, 7'sine "cardboard" dendi.
  - Beyaz zeminde çöp dışındaki 5 sınıfın 10 fotoğrafının hepsi doğru. Çöp: 3 fotoğrafta 0 doğru (metalize ambalajlar metal sanılıyor).
- **Grad-CAM:** Ahşap zeminde model nesneye değil **zemine** bakıyor, beyaz zeminde ise nesneye. Bunun nedeni, TrashNet'teki bütün resimlerin beyaz zeminde çekilmiş olması ve modelin "kahverengi = karton" kısayolunu öğrenmesi (shortcut learning / domain shift).

---

## 8. Sık karşılaşılan sorunlar

| Sorun | Çözüm |
|---|---|
| `venv\Scripts\activate` PowerShell'de hata veriyor | `cmd` yazıp cmd'ye geçin ya da VS Code'un ▷ Run düğmesini kullanın |
| `FileNotFoundError` | Terminalin proje klasöründe olduğundan emin olun (`cd C:\atik-proje`). Koddaki dosya ve klasör adlarının birebir aynı olduğunu kontrol edin, özellikle Türkçe karakterleri (ı/i, ğ/g). |
| `.DS_Store` ile ilgili hata | Mac'e ait gizli dosyalar. Silinebilir, kodlar zaten bunları atlıyor. |
| `CUDA out of memory` | `veri.py` içinde train_loader için `batch_size=32` değerini `16` yapın |
| Model yüklenirken CUDA hatası (ekran kartı olmayan bilgisayarda) | Bölüm 4'teki değişikliği yapın |
| `app.py` açılırken "address already in use" / 8000 portu hatası | Başka bir `app.py` zaten açık olabilir. Diğer terminali kapatın ya da `Ctrl+C` ile durdurun. |
| `import cv2` / `PIL` / `fastapi` / `gradio` vb. modül bulunamadı | `(venv)` açık mı kontrol edin, gerekirse paketi `pip install` ile kurun |
