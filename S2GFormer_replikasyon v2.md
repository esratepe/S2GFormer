# S2GFormer (Huang vd., IEEE TGRS 2024, c. 62, Art. 5537514) — Replikasyon Notları

DOI: 10.1109/TGRS.2024.3488202
Repo: github.com/DY-HYX/S2GFormer-Exploring-Relationship-Between-Transformer-and-Graph-Convolution-for-Hyperspectral-Image- (tek dal `main`, son commit `92932f3`, 14 Temmuz 2024; README yalnızca başlık, lisans/requirements yok).

## Kod incelemesi (13 Kasım 2026)
- **Graphormer bileşenleri kapalı:** `Graphormer.py` `Attention.forward` içinde uzaklık (`spatial_pos_encoder`) ve kenar (`edge_dis_encoder`) kodlamaları hesaplanıyor ama attention'a ekleyen satırlar (99–100) yorumda. Derece kodlaması da kapalı. `GET_A2` komşuluk matrisi modele verilmiyor, `GCNLayer` kullanılmıyor. Çalışan model = SpectralFormer kod tabanından türemiş düz transformer (81 piksel-token, konum gömmesi, merkez-token çıktısı).
- **Patchwise spectral embedding yok:** gömme tek `nn.Linear`; `neigh_Conv` yalnızca kullanılmayan `vit_pytorch.py` içinde.
- **Kod olduğu gibi GPU'da çalışmıyor:** `Main` içinde `tr_net = tr_net` (model GPU'ya taşınmıyor). Veri yolları `/home/tsing/...` (GTFN ile aynı laboratuvar).
- **Protokol:** sınıf başına 30 eğitim pikseli (≤60 örnekli sınıfta 15), doğrulama kümesi yok. Bölme döngü dışında bir kez → `num_run` tekrarları aynı bölmeyi kullanıyor (std yalnızca init varyansı). Bölme `--seed`'e bağlı. PCA (whiten) + StandardScaler tüm görüntüye fit. Test OA'sı epoch 191 ve 200'de ölçülüp iyisi raporlanıyor (dar test sızıntısı). `--epoches` < 20 ise hiç değerlendirme yapılmıyor ve `run_results` NameError.
- `code_acc.py` yazar notu: Indian OA 92,87 (aynı ayarlar), 93,14 (patch 11, 300 epoch, wd 5e-3).

## Makale ile kod karşılaştırması (PDF, 1 Aralık 2026)
**Makalenin protokolü:** IP, Salinas, UH2013. Sınıf başına 30 eğitim pikseli (IP'de sınıf 1, 7, 9 için 15) — kodla aynı (Tablo I). Tablo II, üç veri seti için aynı: T = 200, patch 9×9, lr 5×10⁻⁴, derinlik V_d = 3, head V_h = 4. Adam + cross-entropy. "Rastgele eğitim örneği seçimiyle 10 kez" çalıştırılmış. Batch boyutu, PCA, dropout, doğrulama/epoch seçimi belirtilmemiş.

**Makalede raporlanan S2GFormer (Tablo III–V):**

| Veri | OA | AA | κ |
|---|---|---|---|
| IP | 93,55 ± 0,47 | 96,56 ± 0,35 | 92,62 ± 0,53 |
| Salinas | 96,92 ± 0,36 | 98,23 ± 0,07 | 95,62 ± 0,31 |
| UH2013 | 94,12 ± 0,82 | 95,07 ± 0,55 | 94,66 ± 0,56 |

**Tablo VI (graf residual bloğu ablasyonu, OA):** hiçbir encoder'da graf bloğu yok → IP 92,18 / SA 93,81 / UH 92,10; üçünde de var → 93,55 / 95,62 / 94,66.

**Şekil 13 (bileşen ablasyonu, OA):**

| Varyant | IP | Salinas | UH2013 |
|---|---|---|---|
| S2GFormer (tam) | 93,55 | 96,92 | 94,12 |
| V1: follow patch yok | 88,71 | 91,29 | 88,23 |
| V2: spektral gömme yerine ortalama | 91,64 | 95,15 | 93,67 |
| V3: Graphormer yerine düz Transformer | 86,37 | 92,73 | 90,24 |
| V4: residual blok yok | 92,18 | 94,70 | 93,05 |

**Makale–kod ve makale içi tutarsızlıklar:**
1. Derinlik: Tablo II = 3, Şekil 1 ve Bölüm III-D metni = 4 blok, kod (`Main`) = `depth=5` (sabit).
2. PCA: makalede yok; kod PCA 70 kullanıyor (yorum: Salinas 70, Houston 100).
3. Tekrarlar: makale 10 rastgele bölme; kod `num_run=3` ve tek bölme.
4. Graf residual bloğu, komşuluk konvolüsyonu ve Graphormer kodlamaları makalede var; yayımlanan kodda kapalı veya kullanılmıyor.
5. UH2013 Tablo V'te κ (94,66) > OA (94,12). Bu matematiksel olarak imkânsız (κ ≤ OA her zaman); OA ile κ yer değiştirmiş olabilir.
6. Tablo VI "tam model" satırı: IP 93,55 = Tablo III OA, ama Salinas 95,62 = Tablo IV **κ** (Şekil 13'te OA 96,92), UH 94,66 = Tablo V κ sütunu.
7. Tablo VI "residual yok" satırı ile Şekil 13 V4 IP'de uyumlu (92,18) ama Salinas (93,81 vs 94,70) ve UH2013'te (92,10 vs 93,05) farklı.
8. Denklemler: (6)'da y_p koşulunda x_c yazılmış (y_c olmalı); (5)'te üst sınır x_p = W−m−1 ve (7)'de x_q = W−1 → pencere m+1 genişliğinde (W−m olmalı); (10)'da da m = N−k−1 aynı türden bir-fazla hatası. Kod (`gain_neighborhood_pixel`) doğru: W−patch.
9. Grafın komşuluk matrisi Ā'nın nasıl kurulduğu makalede tanımlanmamış (kodda `GET_A2`, RBF, σ=10).
10. Küçük: Tablo I'de IP sınıf 1 "Asphalt" yazılmış (Alfalfa olmalı).

## Derinlemesine inceleme notları (1 Aralık 2026)
- **En kritik bulgu:** Şekil 13'e göre Graphormer yerine düz Transformer (V3) IP'de 86,37 OA veriyor. Yayımlanan kod fiilen düz bir Transformer (graf yok, komşuluk konvolüsyonu yok) ve S2'de 10 bölmede 92,62 veriyor — V3'ün ~6 puan üstünde, tam modelin ~1 puan altında. Salinas'ta da 95,12 (V3: 92,73). Ya makaledeki sayılar yayımlanan koddan üretilmedi ya da V3 başka (zayıf) ayarlarla koşuldu. Grafın katkısı makalede ~7 (IP) / ~4 (SA) puan görünürken bizim ölçümümüzde en fazla ~1 / ~1,8 puan.
- **Hiperparametre seçimi:** T, L, P_n, V_h "OA ile grid search" ile seçilmiş; doğrulama kümesi yok → test kümesiyle model seçimi (GTFN'deki sızıntının daha geniş biçimi).
- **Baseline'lar:** SF (SpectralFormer) IP'de 65,24, miniGCN 68,73. Baseline ayarları (patch, epoch, lr) belirtilmemiş; aynı kod tabanından türemiş bir piksel-token transformer'ın 92,6 vermesi baseline'ların zayıf ayarlandığını düşündürüyor. GLGAT-CFSL [40] ve birçok referans sorumlu yazarın (Y. Ding) kendi çalışması.
- **Yenilik değerlendirmesi:** follow patch = kenarda pencereyi görüntü içine kaydırma (padding yerine), bilinen bir uygulama; komşuluk konvolüsyonu SpectralFormer'ın grup-spektral gömmesine (GSE) çok yakın; graf residual blok = attention sonrası 9×9 piksel grafı üzerinde GCN. Asıl yeni iddia "Transformer içine GCN gömmek".
- **Etiket oranı deneyi (Şekil 10):** IP'de %3 rastgele etiketle S2GFormer ≈97 OA, ana deneyde ~%4,2 (435 piksel, sınıf-dengeli) ile 93,55. Örnekleme şekli farklı (oransal vs sınıf başına sabit) ama yorum gerektiriyor.
- **Tez için katkı fırsatları:** (a) graf residual bloğu + komşuluk konvolüsyonunun sadık yeniden uygulanması; (b) dürüst protokolle (doğrulama kümesi, 10 bölme, ortak splits) ablasyon: düz Transformer vs +graf vs +komşuluk konv.; (c) Ā kurulumunun (RBF σ, k) duyarlılığı; (d) baseline'ları eşit ayarla yeniden koşma; (e) tutarsızlıkların raporlanması.

## Follow patch — teorik analiz (1 Aralık 2026)
- **Kapalı form:** r = (m−1)/2; x_p = min(max(x_c − r, 0), W − m), x_q = x_p + m − 1 (y için aynısı, H ile). Hedefin patch içindeki konumu u = x_c − x_p ∈ {0, …, m−1}; iç bölgede u = r (merkez). Makalenin (5)–(8) denklemleri bunun bir-fazla hatalı hali; kod doğru.
- **Yalnızca kenar bandını etkiliyor:** padding'li patch ile follow patch yalnızca kenardan r pikselden yakın hedeflerde farklı. Etiketli piksellerin kenar bandındaki payı (m = 9): IP %3,81 (390/10249), Salinas %2,97 (1606/54129); UH2013 tüm piksellerin %2,70'i (etiketli pay bilinmiyor). IP'de kenar bandına düşenler sınıf 3 (%13,5), 5 (%9,3) ve 15'te (%24,9) yoğun.
- **V1 ablasyonu ile çelişki:** V1'in OA kaybı IP 4,84, Salinas 5,63, UH2013 5,89 puan. V1 "follow patch yerine padding" ise, iç bölgedeki test piksellerinin girdisi aynı kalır; OA kaybı üst sınırı ≈ kenar bandı payı (IP ~3,8, Salinas ~3,0, UH ~2,7 puan, kenar piksellerinin hepsi yanlış olsa bile). Raporlanan kayıplar bu sınırları aşıyor → V1 başka bir şey (piksel girdisi veya ViT ızgara patch'i) olmalı; makale V1'i tanımlamıyor.
- **Karmaşıklık iddiası:** follow patch padding'li patch ile aynı sayıda (m²) token üretir; maliyet düşürmez. "Daha az graf düğümü" yalnızca tüm görüntüyü graf yapan yöntemlere (S2GCN gibi) göre geçerli, her patch yöntemi için doğru.
- **Asıl teorik fayda (makalede söylenmiyor):** patch içi graf için. Sıfır padding → tüm dolgu düğümleri özdeş (RBF ağırlığı 1 olan sahte bir klik, gerçek piksellere bağlantı exp(−‖x‖²/σ²)); ayna padding → yansıyan piksel ile aslı arasında ağırlığı 1 olan sahte kenarlar. Follow patch'te her düğüm gerçek ve farklı bir piksel. Köşe pikselde 9×9 sıfır padding'de 81 tokenın 25'i gerçek; ayna padding'de 81 tokenda 25 farklı piksel; follow patch'te 81 farklı gerçek piksel.
- **Bedeli:** bağlam asimetrik (köşede hedefin tüm bağlamı tek çeyrekte); hedef merkezde değil → çıktı hedef tokendan okunmalı (kod `center_pos` ile yapıyor; makale okuma yöntemini anlatmıyor). Merkez varsayan CNN'ler veya global havuzlama ile kullanılırsa etiket–özellik uyumu bozulur. Öğrenilmiş konum gömmesi her konum için aynı olduğundan model "hedef kenarda" bilgisini yalnızca u üzerinden alıyor.
- **Değişmeyen:** eğitim–test patch örtüşmesi (spatial leakage) follow patch'ten bağımsız; rastgele piksel örneklemede test pikselleri eğitim patch'lerinin içinde.
- **Önerilen deney:** follow / sıfır / ayna padding (kodda `mirror_hsi` hazır) × aynı 10 bölme; OA'yı ayrıca yalnızca kenar bandı ve iç bölge için raporla.

## Fork değişiklikleri ve çalıştırma düzeni
1. `functions.py`: `/home/tsing/data/datasets/` → `data/`
2. `Main`: `tr_net = tr_net` → `tr_net = tr_net.to(device)`
3. Commit `2aa7515`: `scripts/run_seeds.py` (Main'e dokunmadan her veri seti × seed için `python Main --num_run 1 --seed s` çalıştırır; Drive'a `config.json`, `metrics.json`, `history.csv`, `run.log`; W&B `hsi-s2gformer`; sonda `summary.md/csv`), `run_s2gformer_colab.ipynb`, `.gitignore`.
- Drive: `hsi-gnn-PHD/results/S2GFormer_orig/<veri>/seedNN_2aa7515/`. VS Code + Colab T4.
- Determinizm doğrulandı: 20 epoch'luk deneme iki ayrı oturumda birebir aynı (OA 90,70 / AA 95,46 / κ 89,42); S2 Indian seed 0 = S1 tekrar 1 (OA 92,40).
- Süre (T4, seed başına): Indian ~1,3 dk, Salinas ~2,1 dk.
- Houston: Drive'a eklenen dosya UH2013 değil (`ori_data` 210×954×48, `map` 210×954, v7.3 HDF5 — muhtemelen cross-scene Houston13/18 alt kesiti). Doğru UH2013 (349×1905×144, 15 sınıf, 15.029/15.011 etiketli piksel) bekleniyor.

## S1 — Orijinal kod varsayılanları, Indian Pines, tek bölme (1 Aralık 2026)
200 epoch, patch 9, PCA 70, lr 5e-4, batch 64, depth 5, heads 4, seed 0, num_run 3 (aynı bölme), 435 eğitim / 9814 test pikseli.

| Tekrar | OA | AA | κ |
|---|---|---|---|
| 1 | 92,40 | 96,36 | 91,35 |
| 2 | 93,02 | 96,33 | 92,05 |
| 3 | 92,28 | 95,69 | 91,20 |
| **Ortalama ± std** | **92,57 ± 0,33** | **96,13 ± 0,31** | **91,53 ± 0,37** |

## S2 — Orijinal kod, 10 rastgele bölme (seed 0–9), Indian + Salinas (2–3 Aralık 2026)
Kod varsayılanları (depth 5, PCA 70), her seed ayrı bölme, `--num_run 1`, orijinal (sızıntılı) epoch seçimi. Commit `2aa7515`. W&B `hsi-s2gformer`.

| Veri | OA | AA | κ | Makale OA | Fark (OA) | Welch p |
|---|---|---|---|---|---|---|
| Indian | 92,62 ± 0,70 | 96,22 ± 0,51 | 91,59 ± 0,79 | 93,55 ± 0,47 | −0,93 | 0,003 |
| Salinas | 95,12 ± 0,77 | 97,80 ± 0,39 | 94,58 ± 0,86 | 96,92 ± 0,36 | −1,80 | 2×10⁻⁵ |

Seed bazında OA — Indian: 92,40 / 92,02 / 92,97 / 92,71 / 91,56 / 93,03 / 93,93 / 93,11 / 91,86 / 92,58 (min 91,56, max 93,93; yalnızca 1/10 seed makale ortalamasının üstünde). Salinas: 95,35 / 95,38 / 94,91 / 95,84 / 94,48 / 93,73 / 95,91 / 95,87 / 94,16 / 95,62 (min 93,73, max 95,91; 0/10 seed makale ortalamasına ulaşıyor).

**Yorum:**
- Yayımlanan kod makaledeki değerleri iki veri setinde de istatistiksel olarak anlamlı biçimde üretmiyor. Fark, makalenin kendi std'sinin 2–5 katı.
- Sonuçlar makalenin "graf bloğu yok" ablasyonuna yakın (Tablo VI: IP 92,18, SA 93,81; Şekil 13 V4: SA 94,70), "düz Transformer" ablasyonunun (V3: IP 86,37, SA 92,73) çok üstünde. Yayımlanan kodun graf bileşenleri kapalı olduğu bulgusuyla tutarlı.
- Salinas'ta açık daha büyük (−1,8). Makalenin std'si (0,36) bizimkinin (0,77) yarısı; makalenin 10 koşusunun ayrı bölmeler mi yoksa tek bölme mi olduğu belirsiz.
- Makale protokolünden kalan farklar: derinlik 5 (Tablo II: 3), PCA 70 (makalede yok).

## Sonraki adımlar
1. UH2013'ün doğru sürümünü bul ve S2'yi Houston için tamamla.
2. Derinlik 3 (Tablo II) varyantı: `--depth` argümanı (varsayılan 5 korunur).
3. Sızıntısız seçim (GTFN E002 düzeni), ortak `splits/`.
4. Graphormer kodlamaları ve graf residual bloğu açık varyant ile yayımlanan kod karşılaştırması.
5. Follow patch vs sıfır/ayna padding deneyi (kenar bandı / iç bölge ayrı OA).
