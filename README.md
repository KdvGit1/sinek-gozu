# Sinek Gözü: Drosophila konnektomu topolojili drone insan tespiti

Drone görüntülerinde (termal ve RGB) insan arayan, **yinelemeli ağırlık topolojisi gerçek bir sinek beyninden
alınmış** bir sinir ağı. Ağın iskeleti FlyWire v783 yetişkin *Drosophila* konnektomundan gelir: iki optik lob
ve onlardan girdi alan merkez beyin nöronları, **100.473 nöron ve 1.693.309 gerçek bağlantı**. Bağlantıların varlığı,
yönü ve işareti (uyarıcı / baskılayıcı) sabittir. Öğrenilen yalnız hücre tipi düzeyindeki ölçekler, zaman sabitleri,
küçük bir kodlayıcı ve küçük bir okuma başlığıdır. Omurgada evrişimli ağ (CNN) yoktur.

**v1.1.0'daki termal son model (`M_t3_bud`) “büyüyen çok ölçekli beyin”dir:** bu sinek beyninin beş kopyası. Eğitim tek
kopyayla başlar; doğrulama başarımı her durakladığında öğrenme oranı düşürülmek yerine sıfırdan başlatılan yeni bir kopya
eklenir ve eski kopyalar dondurulur. Kopyalardan biri görüntüye iki kat uzaktan bakar (aynı merkezli, iki kat geniş alan,
yarıya küçültülmüş); kopyaların çıktıları öğrenilen kapılarla birleşir. Toplam **204.519 öğrenilen parametre** (YOLOv8n ~3,1
milyon). Her kopyada görüntü altıgen kolon ızgarasıyla (göz başına 796 kolon, kolon başına 4×4 piksel) iki göze ayrılır,
lamina ve fotoreseptörlere girer, sinyal konnektom üzerinde 10 zaman adımı yayılır ve her kolonda "burada insan var mı,
kutu nerede" okunur.

> **English summary.** A person detector for drone imagery whose recurrent weight graph is the FlyWire v783 *Drosophila*
> connectome (both optic lobes plus downstream central-brain neurons: 100,473 neurons, 1.69 M connections). Connectivity,
> direction and sign are fixed; only cell-type-level gains, time constants, a small encoder and a small readout are
> trained (no CNN backbone). The v1.1.0 thermal model is a *growing multi-scale brain*: five copies of this brain, added one
> at a time during training whenever validation performance plateaued, one of them looking at the scene from twice the
> distance; outputs are merged by learned gates (204,519 learned parameters). It reaches 0.083 test mAP50 (95% CI
> 0.074–0.094) versus 0.465 for YOLOv8n. With the same recipes, degree-preserving random topologies score ~0: the fly
> wiring is decisive. Code comments and docs are in Turkish; `§` numbers refer to the project's research log (not included).

## Sonuçlar

Aynı ölçüm koduyla (`tools/final_eval.py`), mAP50 (IoU ≥ 0,5). Val kümesi model seçimi için kullanıldı; test kümesi
hiçbir ayar kararında kullanılmadı, yalnız aday son modeller ölçüldü.

| Model | Modalite | Val mAP50 | Test mAP50 [%95 aralık] | Öğrenilen parametre |
|---|---|---|---|---|
| **Sinek gözü `M_t3_bud`** (5 kopya, çok ölçekli) | termal | 0,245 | **0,083** [0,074; 0,094] | 204.519 |
| Sinek gözü `uzun_75` (v1.0.0, tek kopya) | termal | 0,124 | 0,055 [0,048; 0,063] | 43.975 |
| YOLOv8n (COCO ön eğitimli, aynı train kümesi) | termal | 0,558 | 0,465 [0,448; 0,481] | ~3,1 M |
| Rastgele topoloji (aynı tarifler, dört farklı eğitim) | termal | ~0,00 | ~0,00 | aynı |
| **Sinek gözü `uzun_80_rgb`** (tek kopya, termalden aktarım) | RGB (uzun kenar 640) | 0,165 | 0,034 | 52.167 |
| YOLOv8n (aynı RGB train kümesi) | RGB (uzun kenar 640) | 0,500 | 0,178 | ~3,1 M |

Termal test, set başına (mAP50): BIRDSAI 0,010 (YOLO 0,079), HIT-UAV 0,526 (0,879), WiSARD 0,061 (0,612). Gevşek ölçütte
(AP@IoU 0,3) termal test 0,220 (YOLO 0,627); sıkı ölçütte (AP@0,5:0,95) 0,025 (0,247): model insanların yerini çoğu zaman
buluyor, kutuyu oturtmakta zorlanıyor. Aralıklar test görüntülerinin bootstrap'ıyladır, eğitim tohumu belirsizliğini içermez.

**Dürüst özet:** sinek gözü termal testte YOLOv8n'in %18'i düzeyinde. Güçlü yanı, ~15 kat az öğrenilen parametreyle ve sabit
biyolojik kablolamayla bu düzeye çıkması ve aynı tariflerle rastgele kablolamanın hiç öğrenememesi. Zayıf yanları: kutu
yerleştirme, 48 pikselden büyük insanlar (hiç bulunmuyor), hız (RTX 3060'ta görüntü başına ~1,1 sn; YOLOv8n ~0,03 sn).
Tek tohum; val mAP50'de tohumlar arası gürültü yaklaşık ±0,02.

## Depo içeriği

```
flybrain/            model: konnektom yükleme, altıgen göz, sinek RNN'i, tespit / kod çözme, video çekirdeği,
                     kopya yapısı (buyume.py) ve ölçek görünümleri (olcek.py)
tools/
  tespit.py          görüntü / klasör üzerinde tespit (sıkıştırılmış ağırlıkla)
  agirlik.py         sıkıştırılmış ağırlık: dışa aktar, yükle, doğrula
  train_flybrain.py  eğitim (tek kopya ve büyüyen çok ölçekli beyin)
  kopya_buda_111.py  eğitimden sonra kopya budaması (eğitimsiz, val'de geri doğru eleme)
  final_eval.py      val / test değerlendirmesi (sinek ve YOLO aynı ölçümle)
  train_baseline.py  YOLOv8n karşılaştırma modeli
  convert_to_yolo.py, rgb640_hazirla.py           veri setlerini ortak YOLO biçimine çevirme
  download_connectome.py, build_connectome.py, build_bilateral.py   konnektomu FlyWire'dan baştan kurma
  train_video.py, video_bolme.py, visdrone_vid_hazirla.py, video_val_yolo.py   video uyum eğitimi (deneysel)
  olcum_95_son_model.py   tek kopyalı modelin iç ölçümleri (etkinlik dalgası, ablasyon, adım taraması, hız)
tests/               birim ve eşdeğerlik testleri (betik olarak çalışır)
configs/datasets.yaml        veri dönüştürme ayarları (sınıf eşleme, bölme, lisans politikası)
configs/olcek_plani_termal.json   termal train kümesinin insan boyu dağılımından hesaplanan kopya yerleşimi
configs/tavan_rtx3060.json        bellek tavanı ölçümü (RTX 3060 12 GB; büyüme kuralı bunu aşmaz)
data/connectome/processed/   işlenmiş konnektom (bi_ol_merkez_thr5: son modeller; right_ol_thr5: tek lob, testler)
agirliklar/          sıkıştırılmış ağırlıklar (M_t3_bud_termal.pt: termal son model; uzun_75_termal.pt; uzun_80_rgb.pt)
veri_setlerini_indir.bat     veri setlerini indirip açan Windows betiği
```

## Kurulum

Python 3.10+ (geliştirme: Python 3.12, PyTorch 2.6 + CUDA 12.4, RTX 3060 12 GB, Windows 11).

```bash
pip install -r requirements.txt
```

PyTorch'u GPU'nuza uygun komutla https://pytorch.org adresinden kurun. Çıkarım CPU'da da çalışır (yavaş).

## Hızlı başlangıç: tespit

Eğitim verisi gerekmez; işlenmiş konnektom depoda hazır.

```bash
py -3 tools/tespit.py agirliklar/M_t3_bud_termal.pt termal_goruntu.jpg --cikis tespitler --esik 0.46
py -3 tools/tespit.py agirliklar/uzun_80_rgb.pt rgb_klasoru/ --cikis tespitler
```

Her görüntü için kutuları çizilmiş bir `.jpg` ve YOLO biçiminde `.txt` (`0 xc yc w h skor`) yazılır. 0,46 eşiği, termal
test kümesinde görüntü başına ortalama bir yanlış alarm veren eşiktir. Termal model gri tonlu termal görüntü bekler; RGB
modeli uzun kenarı 640 piksele küçültülmüş görüntülerle eğitildiği için büyük görüntüler 640'a küçültülerek işlenir.

Python'dan:

```python
from tools.agirlik import yukle
model = yukle("agirliklar/M_t3_bud_termal.pt", "cuda")    # değerlendirme kipinde model (5 kopyalı KopyaBeyin)
```

### Sıkıştırılmış ağırlıklar

Eğitim kontrol noktası (`best.pt`) konnektomdan türetilen sabit tamponlar yüzünden kopya başına ~111 MB'tır.
`agirliklar/*.pt` yalnız öğrenilen parametreleri ve eğitim ayarlarını tutar (termal son model 0,8 MB); tamponlar
yüklemede işlenmiş konnektomdan yeniden kurulur. İki yolla kurulan modelin çıktıları birebir aynıdır:

```bash
py -3 tools/agirlik.py disa-aktar results/flybrain/<koşu>/best.pt agirliklar/<ad>.pt
py -3 tools/agirlik.py dogrula agirliklar/<ad>.pt results/flybrain/<koşu>/best.pt     # en büyük çıktı farkı: 0
```

## Veri

| Set | Modalite | Lisans | Rol |
|---|---|---|---|
| [WiSARD](https://sites.google.com/uw.edu/wisard/) | RGB + termal | MIT | eğitim / val / test |
| [RGBTDronePerson](https://nnnnerd.github.io/RGBTDronePerson/) | RGB + termal | CC BY 4.0 | eğitim / val / test |
| [HIT-UAV](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) | termal | CC0 1.0 | eğitim / val / test |
| [BIRDSAI](https://lila.science/datasets/conservationdrones) | termal | CDLA-Permissive 1.0 | eğitim / val / test |
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) | RGB | CC BY-NC-SA 3.0 | yalnız RGB test |

Veri setleri depoda yoktur. İndirme ve dönüştürme:

```bash
veri_setlerini_indir.bat                                   # data/raw/<set> (~50 GB; Windows)
py -3 tools/convert_to_yolo.py convert                     # data/yolo/thermal, data/yolo/rgb
py -3 tools/convert_to_yolo.py convert --only visdrone --allow-any-license   # (isteğe bağlı) RGB test
py -3 tools/rgb640_hazirla.py                              # data/yolo/rgb640 (uzun kenar 640)
```

Bölme kaynak set, uçuş ya da video bazındadır (aynı uçuştan kareler iki kümeye düşmez); ayrıntılar
`configs/datasets.yaml` içinde. Bilinen veri sorunları da orada not edilmiştir (ör. BIRDSAI'de bir test videosunda 87
karelik etiket kayması düzeltilir).

## Değerlendirme

```bash
py -3 tools/final_eval.py --fly agirliklar/M_t3_bud_termal.pt --yolo thermal --tag son_termal
py -3 tools/final_eval.py --modality rgb640 --yolo rgb640 --fly agirliklar/uzun_80_rgb.pt --tag son_rgb
```

Çıktı `results/rapor/<tag>.{md,json,png}`: mAP50, AP@IoU 0,3 ve görüntü başına 0,1 / 0,5 / 1 yanlış alarmdaki
duyarlılık (R@FPPI), toplam ve set bazında. YOLO karşılaştırması için önce
`py -3 tools/train_baseline.py --modality thermal rgb640` (ağırlıklar `results/baseline/yolov8n_<modalite>/`); YOLO'suz
değerlendirme için `--yolo ""`. Standart kod çözme ayarı (`FLYBRAIN_DECODE=merkez7p2`, `FLYBRAIN_OVERLAP=0.5`)
`final_eval.py` ve `tespit.py` içinde varsayılandır.

## Eğitim

Termal son model (`M_t3_bud`): sıfırdan, büyüyen çok ölçekli beyin, 45 saatlik eğitim süresi bütçesi (RTX 3060), ardından
eğitimsiz kopya budaması.

```bash
py -3 tools/train_flybrain.py --modality thermal --patch 4 --threshold 5 --readout voltage --reg-mode center \
  --pad replicate --adapt column --photo-aug --hard-neg 0.2 --bridge 0 --head-hidden 0 --merkez \
  --okuma-fotoreseptorsuz --lamina-girisi --agirlik-norm l2 --aktivasyon sat --init-gain 2.0 \
  --iki-lob --gorus A --superpozisyon --mikrosakkad 4 --modulator --stp --head-context hex7d --set-us 0.5 \
  --lr 3e-4 --warmup 1000 --alpha-lr-mult 3 --plato 3 --plato-taban 0.0625 --ema 0.9995 \
  --olcek-duzey 1:1 --pos-frac 0.35 --eval-every 8000 --eval-images 800 --mine-every 5000 --workers 3 \
  --olcek-plani configs/olcek_plani_termal.json --sifirdan-kopya --kopya-sigma 0 --buyume-dongu \
  --dongu-kural sabir --dongu-sabir 3 --dondur-en-iyi --olcek-kapi sigmoid \
  --iters 1000000000 --toplam-saat 45 --final-splits= --seed 3 --name M_t3
py -3 tools/kopya_buda_111.py --kosu M_t3 --cikti M_t3_bud    # val'de geri doğru eleme (1/3 ölçekli kopya söküldü)
```

Büyüme kuralı: her 8.000 iterasyonda val800 ölçülür; son üç ölçümde yeni en iyi yoksa planın sıradaki ölçeğinde (1/1, 1/2,
1/3, ardından 1/1'ler) sıfırdan bir kopya eklenir, eski kopyalar o yapının en iyi ağırlıklarında donar. Henüz onu görecek göz
yokken büyük insanlar (1,5 · 16 · en büyük ölçek pikselinden büyükler) kayıpta yok sayılır. Kopya eklemek bellek tavanına
bağlıdır: eğitim kodu ölçülmüş bir tavan dosyası bekler (varsayılan `results/flybrain/h101/tavan.json`; yoksa kopya eklenmez).
Geliştirmede RTX 3060 12 GB için ölçülen dosya `configs/tavan_rtx3060.json`'dur; kullanmak için ortamda
`FLYBRAIN_TAVAN=configs/tavan_rtx3060.json` verin (başka bir GPU'da tavanı yeniden ölçmeniz önerilir).

Tek kopyalı v1.0.0 termal modeli (`uzun_75`) aynı tarifin `--patch 8`, `--pos-frac` varsayılanı, büyümesiz ve 9,75 saatlik
hâlidir; RGB son modeli (`uzun_80_rgb`) onun `--modality rgb640 --init-from agirliklar/uzun_75_termal.pt` ile sürdürülmüş
hâlidir (termal kodlayıcının ilk katmanı üç kanala /3 ile genişletilir).

Kayıtlar `results/flybrain/<ad>/` altına yazılır (`egitim.log`, `log.csv`, `olaylar.csv`, `best.pt`, `last.pt`); kesintide
aynı komut `--resume` ile kaldığı yerden sürer. Rastgele topoloji kontrolü için `--topology random`.

Bayrakların kısa anlamı: `--iki-lob --gorus A` iki optik lob ve iki göz; `--superpozisyon` R1–6 fotoreseptörlerinin
nöral süperpozisyonu; `--lamina-girisi` FlyWire'da eksik kalan retina → lamina sinapslarının yerine kodlayıcının L1–L3'e
de girmesi; `--stp` işaretli kısa süreli sinaptik plastisite; `--modulator` modülatör nöronlar; `--head-context hex7d`
okumada altıgen komşu kolonlar; `--set-us 0.5` veri setleri arası örnekleme dengesi; `--pos-frac 0.35` insanlı karo oranı;
`--olcek-plani … --buyume-dongu` büyüyen çok ölçekli beyin.

## Testler

```bash
py -3 tests/test_model.py
py -3 tests/test_eye.py
py -3 tests/test_bilateral.py
py -3 tests/test_faz1.py
py -3 tests/test_stp.py
py -3 tests/test_rgb79.py
py -3 tests/test_son_model.py
```

Veri seti gerektirmezler (işlenmiş konnektom ve `agirliklar/` yeterli).

## Konnektomu baştan kurmak (isteğe bağlı)

`data/connectome/processed/` depoda hazırdır. Baştan üretmek için:

```bash
py -3 tools/download_connectome.py                 # FlyWire v783 (Codex) tabloları, data/connectome/flywire_783/
py -3 tools/build_connectome.py --thresholds 5     # right_ol_thr5 (tek optik lob)
py -3 tools/build_bilateral.py --thresholds 5      # bi_ol_merkez_thr5 (iki optik lob + merkez beyin; son modeller)
```

Sinaps eşiği 5; ağırlıklar hücre tipi çifti başına paylaşılan tek bir ölçekle (α) öğrenilir, işaret hücre tipinin
çoğunluk nörotransmiterinden (Dale ilkesi) gelir.

## Lisans ve atıf

- **Kod:** MIT (`LICENSE`).
- **İşlenmiş konnektom** (`data/connectome/processed/`): FlyWire v783'ten türetilmiştir, **CC BY 4.0**
  ([Zenodo 10676866](https://zenodo.org/records/10676866)). Kullanırken FlyWire'a atıf yapın:
  - S. Dorkenwald et al., "Neuronal wiring diagram of an adult brain," *Nature* 634, 2024.
  - P. Schlegel et al., "Whole-brain annotation and multi-connectome cell typing of *Drosophila*," *Nature* 634, 2024.
  - A. Matsliah et al., "Neuronal parts list and wiring diagram for a visual system," *Nature* 634, 2024.
- **Model ağırlıkları** (`agirliklar/`) yalnız ticari kullanıma da izin veren lisanslı verilerle (MIT, CC BY 4.0, CC0,
  CDLA-Permissive) eğitildi; eğitim verilerinin atıf koşulları geçerlidir:
  - D. Broyles, C. R. Hayner, K. Leung, "WiSARD: A Labeled Visual and Thermal Image Dataset for Wilderness Search and
    Rescue," IEEE/RSJ IROS, 2022.
  - Y. Zhang et al., "Drone-based RGBT tiny person detection," *ISPRS J. Photogramm. Remote Sens.* 204, 2023.
  - J. Suo et al., "HIT-UAV: A high-altitude infrared thermal dataset for Unmanned Aerial Vehicle-based object
    detection," *Scientific Data* 10, 227, 2023.
  - E. Bondi et al., "BIRDSAI: A Dataset for Detection and Tracking in Aerial Thermal Infrared Videos," WACV, 2020.
- VisDrone yalnız test için kullanıldı (CC BY-NC-SA 3.0, akademik kullanım). Video uyum eğitimi VisDrone-VID'i de
  kullandığı için video modelinin ağırlıkları bu sürüme konmadı.

Bu çalışma Erciyes Üniversitesi Bilgisayar Mühendisliği Design Project kapsamında yapılmıştır.
