# S2GFormer (Huang vd., IEEE TGRS 2024, c. 62, s. 1–14) — Replikasyon Notları

DOI: 10.1109/TGRS.2024.3488202
Repo: github.com/DY-HYX/S2GFormer-Exploring-Relationship-Between-Transformer-and-Graph-Convolution-for-Hyperspectral-Image- (tek dal `main`, son commit `92932f3`, 14 Temmuz 2024; README yalnızca başlık, lisans/requirements yok).

## Kod incelemesi (13 Kasım 2026)
- **Graphormer bileşenleri kapalı:** `Graphormer.py` `Attention.forward` içinde uzaklık (`spatial_pos_encoder`) ve kenar (`edge_dis_encoder`) kodlamaları hesaplanıyor ama attention'a ekleyen satırlar (99–100) yorumda. Derece kodlaması da kapalı. `GET_A2` komşuluk matrisi modele verilmiyor, `GCNLayer` kullanılmıyor. Çalışan model = SpectralFormer-CAF tarzı düz transformer (81 token, konum gömmesi, merkez-token çıktısı).
- **Patchwise spectral embedding yok:** gömme tek `nn.Linear`; `neigh_Conv` yalnızca kullanılmayan `vit_pytorch.py` içinde.
- **Kod olduğu gibi GPU'da çalışmıyor:** `Main` içinde `tr_net = tr_net` (model GPU'ya taşınmıyor). Veri yolları `/home/tsing/...` (GTFN ile aynı laboratuvar).
- **Protokol:** sınıf başına 30 eğitim pikseli (≤60 örnekli sınıfta 15), doğrulama kümesi yok. Bölme döngü dışında bir kez → `num_run` tekrarları aynı bölmeyi kullanıyor (std yalnızca init varyansı). PCA (whiten) + StandardScaler tüm görüntüye fit. Test OA'sı epoch 191 ve 200'de ölçülüp iyisi raporlanıyor (dar test sızıntısı). `--epoches` < 20 ise hiç değerlendirme yapılmıyor ve `run_results` NameError.
- `code_acc.py` yazar notu: Indian OA 92,87 (aynı ayarlar), 93,14 (patch 11, 300 epoch, wd 5e-3).

## Fork değişiklikleri (algoritmayı değiştirmeyen)
1. `functions.py`: `/home/tsing/data/datasets/` → `data/`
2. `Main` satır 98: `tr_net = tr_net` → `tr_net = tr_net.to(device)`
Çalıştırma: VS Code + Colab T4, `run_colab.ipynb`. Log: Drive `hsi-gnn-PHD/results/S2GFormer_orig/`.

## S1 — Orijinal replikasyon, Indian Pines (1 Aralık 2026)
Varsayılanlar: 200 epoch, patch 9, PCA 70, lr 5e-4, batch 64, seed 0, num_run 3 (aynı bölme), 435 eğitim / 9814 test pikseli.

| Tekrar | OA | AA | κ |
|---|---|---|---|
| 1 | 92,40 | 96,36 | 91,35 |
| 2 | 93,02 | 96,33 | 92,05 |
| 3 | 92,28 | 95,69 | 91,20 |
| **Ortalama ± std** | **92,57 ± 0,33** | **96,13 ± 0,31** | **91,53 ± 0,37** |

- Yazar notu (92,87) ile tutarlı. Makaledeki değer henüz kontrol edilmedi (PDF bekleniyor).
- Eğitim doğruluğu ~15. epoch'ta %100; kalan epoch'larda kayıp ~1e-3'e iniyor.
- En zayıf sınıflar: 11 (Soybean-mintill, 84,7), 12 (Soybean-clean, 89,1), 2 (Corn-notill, 91,2).

## Sonraki adımlar
1. Makale PDF'inden veri setleri, hiperparametreler ve raporlanan OA/AA/κ.
2. Seed 0–9 (her seed farklı bölme) ile orijinal protokol.
3. Sızıntısız seçim (GTFN E002 düzeni), ortak `splits/`.
4. Graphormer kodlamaları açık varyant ile yayımlanan kod karşılaştırması.
