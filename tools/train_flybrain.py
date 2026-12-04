#!/usr/bin/env python3
"""
Sinek beyni modelini (FlyEyeDetector) gerçek veriyle eğitir (TASARIM.md Bölüm 6, madde 5).

Veri: tools/convert_to_yolo.py çıktısı (data/yolo/<modalite>/images|labels/<split>).
Görüntü asla küçültülmez:
  * Eğitim: her görüntüden göz boyutunda karolar kesilir. Karoların bir kısmı rastgele bir insanı
    içine alacak şekilde seçilir (insanlar karonun küçük bir bölümünde olduğu için), kalanı rastgele konumdan.
  * Değerlendirme: tam görüntü Tiler ile karolara bölünür, tespitler birleştirilir (NMS),
    mAP@0.5 YOLO baseline ile aynı yöntemle (101 noktalı AP) hesaplanır.

Deney değişkenleri (TASARIM.md): --patch (p), --threshold (sinaps eşiği), --reservoir, --bridge.
Nöron başına kanal d = 1 (ana model); d > 1 henüz modelde yok.

Kullanım:
  python tools/train_flybrain.py --modality thermal                     # ana deney (p=4, eşik 5)
  python tools/train_flybrain.py --modality thermal --iters 200 --name deneme   # hızlı deneme
  python tools/train_flybrain.py --modality thermal --resume            # kaldığı yerden devam
  python tools/train_flybrain.py --eval-only results/flybrain/<ad>/best.pt

Çıktı: results/flybrain/<ad>/ (last.pt, best.pt, log.csv, config.json, sonuclar.json)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flybrain.detection import (BilateralTargets, TargetBuilder, average_precision, box_iou, decode, decode_cpu,  # noqa: E402
                                detection_loss, match, match_flags, merge_tiles, merge_top, yumusak_isi)
from flybrain.eye import Tiler  # noqa: E402
from flybrain.model import HIZ75, FlyEyeDetector, ModelConfig  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA = ROOT / "data" / "yolo"
OUT = ROOT / "results" / "flybrain"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ veri
def list_images(modality: str, split: str) -> list[Path]:
    d = DATA / modality / "images" / split
    if not d.is_dir():
        sys.exit(f"{d} yok. Önce: python tools/convert_to_yolo.py convert")
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    if "images" not in parts:                                     # §105: ham etiketsiz kare (ör. WiSARD klasörü) → etiket yok
        return img.with_suffix(".etiket_yok")
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_image(path: Path, channels: int) -> torch.Tensor:
    """[C, H, W], 0–1. Termal görüntüler (RGB olarak kaydedilmiş olsa da) tek kanala çevrilir.
    16-bit görüntüler kendi aralığına göre ölçeklenir."""
    with Image.open(path) as im:
        if channels == 1:
            if im.mode.startswith("I;16") or im.mode in ("I", "F"):
                a = np.asarray(im, dtype=np.float32)
                lo, hi = np.percentile(a, (0.5, 99.5))
                a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
                return torch.from_numpy(a)[None]
            a = np.asarray(im.convert("L"), dtype=np.float32)[None]
        else:
            a = np.asarray(im.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(a)) / 255.0


def load_image_boxes(path: Path, channels: int):
    img = load_image(path, channels)
    return img, load_boxes(path, img.shape[1], img.shape[2])


def load_boxes(img: Path, H: int, W: int) -> torch.Tensor:
    """YOLO etiketi → [M, 4] (y, x, h, w) piksel."""
    lp = label_path(img)
    rows = []
    if lp.is_file():
        for line in lp.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) >= 5:
                xc, yc, w, h = map(float, v[1:5])
                rows.append(((yc - h / 2) * H, (xc - w / 2) * W, h * H, w * W))
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 4)


def crop(img: torch.Tensor, oy: int, ox: int, eh: int, ew: int, pad_mode: str = "zero") -> torch.Tensor:
    """[C, eh, ew] keser; görüntü dışı Tiler.extract ile aynı şekilde doldurulur:
    "zero" = 0 ile (ilk eğitim), "replicate" = kenar pikseli uzatılır."""
    C, H, W = img.shape
    if oy >= 0 and ox >= 0 and oy + eh <= H and ox + ew <= W:      # §46: tamamen içeride → dilim (aynı pikseller)
        return img[:, oy:oy + eh, ox:ox + ew].clone()
    if pad_mode == "replicate":
        ys = torch.arange(oy, oy + eh).clamp(0, H - 1)
        xs = torch.arange(ox, ox + ew).clamp(0, W - 1)
        return img[:, ys][:, :, xs]
    out = torch.zeros((C, eh, ew), dtype=img.dtype)
    y0, x0 = max(0, oy), max(0, ox)
    y1, x1 = min(H, oy + eh), min(W, ox + ew)
    if y1 > y0 and x1 > x0:
        out[:, y0 - oy:y1 - oy, x0 - ox:x1 - ox] = img[:, y0:y1, x0:x1]
    return out


class TileDataset(torch.utils.data.Dataset):
    """Her öğe: bir görüntüden `per_image` karo ve karo koordinatındaki kutular.
    targets (TargetBuilder) verilirse ısı/ofset hedefleri de burada, yani veri yükleyici işçisinde üretilir;
    ana süreç GPU'yu beslemekle meşgul kalır."""

    def __init__(self, images: list[Path], channels: int, eye_hw, inscribed, per_image: int, pos_frac: float,
                 seed: int, pad_mode: str = "zero", targets: TargetBuilder | None = None,
                 scale_aug: tuple[float, float] | None = None, size_balance: bool = False, photo_aug: bool = False,
                 hard_pool: str | None = None, hard_frac: float = 0.0, olcek_duzey=None, tatli=None, ust_kural="yoksay",
                 kopya_p: float = 0.0, kopya_setler_arasi: bool = False, ogretmen: str | None = None,
                 kd_min_skor: float = 0.0, olcekler=None, kapsam_dosya: str | None = None, olcek_u: float = 16.0,
                 kapsam_kat: float = 1.5):
        """scale_aug (H1): görüntü karo kesilmeden önce rastgele s ∈ [lo, hi] (log-düzgün) ile ölçeklenir.
        size_balance (H1): pozitif karo için insan, boyutun kareköküyle orantılı olasılıkla seçilir (büyükler daha sık).
        photo_aug (H2): karo başına rastgele gama / kontrast / parlaklık.
        hard_pool / hard_frac (H5): zor negatif havuzu dosyası (ana süreç yazar); karoların hard_frac'ı oradan.
        olcek_duzey / tatli / ust_kural (§102 H78, SNIP): görüntü olasılıkla s ∈ düzeyler'e alan ortalamasıyla küçültülür;
        küçültülmüş pikselde √(h·w) ∈ tatli = [lo, hi] olan insanlar pozitif, lo altı "yok say", hi üstü ust_kural
        ("yoksay" ya da "negatif": kutu silinir, insanın parçası bu ölçekte insan değildir)."""
        self.images, self.channels, self.pad_mode = images, channels, pad_mode
        self.scale_aug, self.size_balance, self.photo_aug = scale_aug, size_balance, photo_aug
        self.hard_pool, self.hard_frac = hard_pool, hard_frac
        self._pool, self._pool_mtime = None, None
        self.eh, self.ew = eye_hw
        self.ry, self.rx, self.rh, self.rw = inscribed
        self.per_image, self.pos_frac, self.seed = per_image, pos_frac, seed
        self.targets = targets
        self._rng = None
        self.olcek_duzey, self.tatli, self.ust_kural = olcek_duzey, tatli, ust_kural
        self.kopya_p, self.kopya_setler_arasi = kopya_p, kopya_setler_arasi      # §105 H87
        self._set_idx = None
        self.kd_min_skor = kd_min_skor                                            # §107: etiketli karede öğretmen skoru alt sınırı
        self.ogretmen, self._ogr = ogretmen, None                                 # §105 H88: öğretmen dosyası (işçide yüklenir)
        # §111 çok ölçek: karo = ana karo + aynı merkezli ölçek görünümleri (kanal boyunca). Hedef: bütün boylar ana ızgarada; henüz onu görecek göz
        # yokken büyük insanlar "yok say" (eğitime özgü, kullanıcı 20.11): boy > kapsam_kat · u · (var olan en büyük k) → yok say. En büyük k'yi ana
        # süreç kapsam_dosya'ya yazar (büyümede değişir; kalıcı işçiler dosyanın değiştiğini görünce yeniden okur).
        self.olcekler = [int(k) for k in olcekler] if olcekler else []
        self.kapsam_dosya, self.olcek_u, self.kapsam_kat = kapsam_dosya, olcek_u, kapsam_kat
        self._kapsam, self._kapsam_mtime = 1, None
        if self.olcekler and kopya_p > 0:
            raise ValueError("§111 çok ölçekte yapıştırma (kopya_p) kapalı olmalı: yapıştırılan insan uzak görünümlerde olmazdı")

    def __len__(self):
        return len(self.images)

    def _kapsam_px(self) -> float:
        """§111: var olan en büyük bakış ölçeği k (kapsam_dosya; yoksa 1) → bu boydan büyük insanlar yok sayılır."""
        f = getattr(self, "kapsam_dosya", None)
        if f:
            try:
                mt = os.stat(f).st_mtime
                if mt != self._kapsam_mtime:
                    self._kapsam = int(json.loads(Path(f).read_text(encoding="utf-8"))["kmax"])
                    self._kapsam_mtime = mt
            except (OSError, ValueError, KeyError):
                pass
        return self.kapsam_kat * self.olcek_u * self._kapsam

    def _kes(self, img, oy, ox):
        """Karo (§111: + ölçek görünümleri, kanal boyunca)."""
        if getattr(self, "olcekler", None):
            from flybrain.olcek import olcek_gorunumleri
            return olcek_gorunumleri(img, oy, ox, self.eh, self.ew, self.olcekler, self.pad_mode)
        return crop(img, oy, ox, self.eh, self.ew, self.pad_mode)

    def rng(self) -> random.Random:
        """Süreç başına tek üreteç: kalıcı işçilerde de her epoch farklı karolar kesilir."""
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            self._rng = random.Random(hash((self.seed, info.seed if info else torch.initial_seed())))
        return self._rng

    def _tatli_ayir(self, boxes):
        """§102 H78: (pozitif kutular, yok say kutuları)."""
        lo, hi = self.tatli
        if not len(boxes):
            return boxes, boxes
        sz = torch.sqrt(boxes[:, 2] * boxes[:, 3])
        poz = (sz >= lo) & (sz <= hi)
        ign = (sz < lo) | ((sz > hi) & (self.ust_kural == "yoksay"))
        return boxes[poz], boxes[ign]

    def _ogr_tespit(self, path):
        """§105 H88: (öğretmen tespitleri [K, 5] görüntü koordinatında, etiketsiz mi)."""
        if self._ogr is None:
            d = torch.load(self.ogretmen, weights_only=False)
            self._ogr = (d["tespit"], set(d["etiketsiz"]))
        k = str(Path(path).relative_to(ROOT)).replace("\\", "/")
        t = self._ogr[0].get(k)
        return (t.float() if t is not None else torch.zeros(0, 5)), k in self._ogr[1]

    def _kopya_kaynak(self, i, img, boxes, rng):
        """§105 H87: yapıştırılacak bir insan kesiti (görüntü, kutu). Önce aynı görüntü, yoksa aynı set (ya da her set)."""
        if len(boxes) and rng.random() < 0.5:
            return img, boxes[rng.randrange(len(boxes))]
        if self._set_idx is None:
            self._set_idx = {}
            for j, q in enumerate(self.images):
                self._set_idx.setdefault(dataset_of(q), []).append(j)
        havuz = range(len(self.images)) if self.kopya_setler_arasi else self._set_idx[dataset_of(self.images[i])]
        for _ in range(4):
            j = havuz[rng.randrange(len(havuz))]
            im2, bx2 = load_image_boxes(self.images[j], self.channels)
            if len(bx2):
                return im2, bx2[rng.randrange(len(bx2))]
        return None, None

    def _yapistir(self, t, b, i, img, boxes, rng):
        """§105 H87: karoya 1–3 insan kesiti (kutu + 2 px pay, kenarı yumuşatılmış; kenar ortalaması hedef konuma
        eşitlenir) çakışmayan rastgele konumlara yapıştırılır; kutular b'ye eklenir. t, b karo koordinatında."""
        t = t.clone()
        yeni = []
        for _ in range(rng.randint(1, 3)):
            src, kutu = self._kopya_kaynak(i, img, boxes, rng)
            if src is None:
                break
            y, x, h, w = kutu.tolist()
            if h < 3 or w < 3:
                continue
            _, H_, W_ = src.shape
            y0, x0 = max(0, int(y) - 2), max(0, int(x) - 2)
            y1, x1 = min(H_, int(math.ceil(y + h)) + 2), min(W_, int(math.ceil(x + w)) + 2)
            ph, pw = y1 - y0, x1 - x0
            if ph < 5 or pw < 5 or ph >= self.eh or pw >= self.ew:
                continue
            yama = src[:, y0:y1, x0:x1]
            for _d in range(5):
                ty, tx = rng.randint(0, self.eh - ph), rng.randint(0, self.ew - pw)
                aday = torch.tensor([[ty + (y - y0), tx + (x - x0), h, w]])
                mevcut = torch.cat([b] + yeni) if (len(b) or yeni) else torch.zeros(0, 4)
                if not len(mevcut) or float(box_iou(aday, mevcut).max()) < 0.05:
                    break
            else:
                continue
            yy = torch.arange(ph, dtype=torch.float32)
            xx = torch.arange(pw, dtype=torch.float32)
            kenar = torch.minimum(torch.minimum(yy, ph - 1 - yy)[:, None], torch.minimum(xx, pw - 1 - xx)[None])
            a = (kenar / 2).clamp(max=1)                                  # 2 px yumuşak kenar
            hedef = t[:, ty:ty + ph, tx:tx + pw]
            kb = a < 1
            fark_ = (hedef[:, kb].mean(1) - yama[:, kb].mean(1))[:, None, None] if kb.any() else 0
            t[:, ty:ty + ph, tx:tx + pw] = a * (yama + fark_).clamp(0, 1) + (1 - a) * hedef
            yeni.append(aday)
        if yeni:
            b = torch.cat([b] + yeni) if len(b) else torch.cat(yeni)
        return t, b

    def _load(self, i, rng):
        img = load_image(self.images[i], self.channels)
        _, H, W = img.shape
        boxes = load_boxes(self.images[i], H, W)
        if getattr(self, "olcek_duzey", None):                     # §102 H78: ayrık ölçek düzeyi
            s = rng.choices([d for d, _ in self.olcek_duzey], weights=[w for _, w in self.olcek_duzey])[0]
            if s != 1:
                nh, nw = max(8, round(H * s)), max(8, round(W * s))
                img = torch.nn.functional.interpolate(img[None], size=(nh, nw), mode="area")[0]
                boxes = boxes * torch.tensor([nh / H, nw / W, nh / H, nw / W])
            return img, boxes
        sa = getattr(self, "scale_aug", None)
        if sa:
            s = math.exp(rng.uniform(math.log(sa[0]), math.log(sa[1])))
            nh, nw = max(8, round(H * s)), max(8, round(W * s))
            img = torch.nn.functional.interpolate(img[None], size=(nh, nw), mode="bilinear", align_corners=False,
                                                  antialias=s < 1)[0].clamp(0, 1)
            boxes = boxes * torch.tensor([nh / H, nw / W, nh / H, nw / W])
        sr = getattr(self, "size_range", None)
        if sr and len(boxes):                                       # H12: bu göz yalnız bu boyuttaki insanlardan sorumlu
            sz = torch.sqrt(boxes[:, 2] * boxes[:, 3])
            boxes = boxes[(sz >= sr[0]) & (sz < sr[1])]
        return img, boxes

    def _hard_entries(self):
        """Zor negatif havuzu: ana süreç dosyayı yeniledikçe yeniden okunur. [(görüntü indeksi, cy, cx), ...]"""
        f = getattr(self, "hard_pool", None)
        if not f or getattr(self, "hard_frac", 0) <= 0:
            return None
        try:
            mt = os.stat(f).st_mtime
        except OSError:
            return None
        if mt != getattr(self, "_pool_mtime", None):
            try:
                self._pool, self._pool_mtime = torch.load(f, weights_only=False), mt
            except Exception:                                       # yazılırken okunduysa sonraki çağrıda
                return getattr(self, "_pool", None)
        return self._pool

    def __getitem__(self, i):
        rng = self.rng()
        img, boxes = self._load(i, rng)
        if getattr(self, "olcekler", None):                         # §111: kapsam = yok say sınırı (alt sınır yok)
            self.tatli, self.ust_kural = (0.0, self._kapsam_px()), "yoksay"
        tat = getattr(self, "tatli", None)
        ign = None
        if tat:                                                       # §102 H78
            boxes, ign = self._tatli_ayir(boxes)
        ogr = getattr(self, "ogretmen", None)
        od = None
        if ogr:                                                       # §105 H88
            od, etk = self._ogr_tespit(self.images[i])
            if etk:                                                   # etiketsiz kare: öğretmen ≥ 0,5 pozitif, 0,2–0,5 yok say
                boxes = od[od[:, 4] >= 0.5][:, :4]
                ign = od[(od[:, 4] >= 0.2) & (od[:, 4] < 0.5)][:, :4]
                od = torch.zeros(0, 5)                                # etiketsizde yumuşak hedef ayrıca yok
            elif getattr(self, "kd_min_skor", 0.0) > 0 and len(od):       # §107: düşük skorlu öğretmen tespitleri yumuşak hedefe girmez
                od = od[od[:, 4] >= self.kd_min_skor]
                if ign is None:
                    ign = torch.zeros(0, 4)
            elif ign is None:
                ign = torch.zeros(0, 4)
        tat = tat or ogr                                              # yok say yolu (H78 ya da öğretmen) açık
        _, H, W = img.shape
        tiles, tboxes, tign, tsoft = [], [], [], []
        pool = self._hard_entries()
        for _ in range(self.per_image):
            src_img, src_boxes, src_ign, src_od = img, boxes, ign, od
            if pool and rng.random() < self.hard_frac:              # H5: zor negatifin etrafından karo
                j, cy, cx = pool[rng.randrange(len(pool))]
                src_img, src_boxes = load_image_boxes(self.images[j], self.channels)   # havuz orijinal koordinatta
                if getattr(self, "tatli", None):
                    src_boxes, src_ign = self._tatli_ayir(src_boxes)
                elif ogr:
                    src_ign = torch.zeros(0, 4)
                if ogr:
                    src_od = self._ogr_tespit(self.images[j])[0]
                    if getattr(self, "kd_min_skor", 0.0) > 0 and len(src_od):
                        src_od = src_od[src_od[:, 4] >= self.kd_min_skor]
                oy = int(cy - self.ry - rng.uniform(0, self.rh))
                ox = int(cx - self.rx - rng.uniform(0, self.rw))
            elif len(boxes) and rng.random() < self.pos_frac:
                if getattr(self, "size_balance", False):
                    wts = torch.sqrt(boxes[:, 2] * boxes[:, 3]).tolist()
                    k = rng.choices(range(len(boxes)), weights=wts)[0]
                else:
                    k = rng.randrange(len(boxes))
                y, x, h, w = boxes[k].tolist()
                oy = int(y + h / 2 - self.ry - rng.uniform(0, self.rh))
                ox = int(x + w / 2 - self.rx - rng.uniform(0, self.rw))
            else:
                oy = rng.randint(-self.ry, max(-self.ry, H - self.ry - self.rh))
                ox = rng.randint(-self.rx, max(-self.rx, W - self.rx - self.rw))
            t = self._kes(src_img, oy, ox)
            if getattr(self, "photo_aug", False):                      # H2: gama / kontrast / parlaklık
                t = t.clamp(0, 1) ** math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
                m = t.mean()
                t = ((t - m) * rng.uniform(0.6, 1.4) + m + rng.uniform(-0.2, 0.2)).clamp(0, 1)
            b = src_boxes.clone()
            g = src_ign.clone() if tat else None
            for x_ in ((b, g) if tat else (b,)):
                if len(x_):
                    x_[:, 0] -= oy
                    x_[:, 1] -= ox
            if getattr(self, "kopya_p", 0) > 0 and rng.random() < self.kopya_p:     # §105 H87
                t, b = self._yapistir(t, b, i, img, boxes, rng)
            q = None
            if ogr:                                                   # öğretmen kutuları karo koordinatına
                q = src_od.clone()
                if len(q):
                    q[:, 0] -= oy
                    q[:, 1] -= ox
            dondur = [b, g] if tat else [b]
            if q is not None:
                dondur.append(q)
            if rng.random() < 0.5:                                       # yatay çevirme
                t = t.flip(-1)
                for x_ in dondur:
                    if len(x_):
                        x_[:, 1] = self.ew - x_[:, 1] - x_[:, 3]
            if rng.random() < 0.5:                                       # dikey çevirme (yukarıdan bakış)
                t = t.flip(-2)
                for x_ in dondur:
                    if len(x_):
                        x_[:, 0] = self.eh - x_[:, 0] - x_[:, 2]
            tiles.append(t)
            tboxes.append(b)
            tign.append(g)
            tsoft.append(q)
        if self.targets is not None:
            if ogr:                                                   # §105 H88: 4. öğe öğretmen yumuşak ısısı
                yk = [(x_[:, :4], x_[:, 4]) for x_ in tsoft]
                ys = self.targets.yumusak(yk) if hasattr(self.targets, "yumusak") else yumusak_isi(self.targets, yk)
                return torch.stack(tiles), tboxes, self.targets(tboxes, tign), ys
            if tat:
                return torch.stack(tiles), tboxes, self.targets(tboxes, tign)
            return torch.stack(tiles), tboxes, self.targets(tboxes)
        return torch.stack(tiles), tboxes


def collate(batch):
    tiles, boxes = torch.cat([b[0] for b in batch]), [x for b in batch for x in b[1]]
    if len(batch[0]) >= 3:                                     # hedefler işçide üretildiyse
        tg = tuple(torch.cat([b[2][k] for b in batch]) for k in range(len(batch[0][2])))
        if len(batch[0]) == 4:                                 # §105 H88: öğretmen yumuşak ısısı
            return tiles, boxes, tg, torch.cat([b[3] for b in batch])
        return tiles, boxes, tg
    return tiles, boxes


# ============================================================================ değerlendirme
def dataset_of(path: Path) -> str:
    m = re.match(r"^(.+?)_[0-9a-f]{10}_", path.name)
    return m.group(1) if m else "?"


EVAL_OVERLAP = float(os.environ.get("FLYBRAIN_OVERLAP", "0.25"))   # §52: değerlendirmede karo bindirmesi (0,5 önerilen)


def tiler_for(model: FlyEyeDetector, pad_mode: str) -> Tiler:
    t = Tiler(model.eye, overlap=EVAL_OVERLAP, pad_mode="replicate" if pad_mode == "replicate" else "constant")
    gor = getattr(getattr(model, "yapi", None), "gorunum", None)
    if gor:                                                              # §111: aynı merkezli ölçek görünümleri kanal boyunca
        from flybrain.olcek import OlcekTiler
        return OlcekTiler(t, gor)
    return t


def drop_outside(dets: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Merkezi görüntünün dışında (dolgu bölgesinde) kalan tespitleri atar; orada gerçek insan olamaz."""
    if not len(dets):
        return dets
    cy, cx = dets[:, 0] + dets[:, 2] / 2, dets[:, 1] + dets[:, 3] / 2
    return dets[(cy >= 0) & (cy < H) & (cx >= 0) & (cx < W)]


def parse_scales(spec: str) -> list[tuple[float, float, float]]:
    """H30 (günlük §49) çok ölçekli bakış: "s:min:max,..." → [(ölçek, en küçük boyut, en büyük boyut)], boyutlar
    özgün görüntü pikselinde (√(h·w)); o ölçekteki tespitlerden yalnız bu aralıktakiler tutulur. Boş = tek ölçek."""
    out = []
    for part in [p for p in spec.split(",") if p.strip()]:
        f = [float(x) for x in part.split(":")]
        out.append((f[0], f[1] if len(f) > 1 else 0.0, f[2] if len(f) > 2 else 1e9))
    return out


def parse_scale_weights(spec: str) -> dict[float, float]:
    """Ölçek başına skor çarpanı: "0.5=0.6,0.25=0.4" (verilmeyen ölçek 1). Ana süreçte uygulanır (işçiler bilmez)."""
    out = {}
    for part in [p for p in spec.split(",") if p.strip()]:
        k, v = part.split("=")
        out[float(k)] = float(v)
    return out


EVAL_SCALES = parse_scales(os.environ.get("FLYBRAIN_MS", ""))   # ör. "1:0:40,0.5:24" — varsayılan tek ölçek
# §110 H101 A3: değerlendirme / zor negatif toplama yığını (karo). Karolar bağımsız → sonuç aynı, tepe bellek düşer. Eski değer 256;
# 18.11 ölçümü: 64'te mAP birebir, süre aynı, tepe ayrılmış 4,9 → 1,4 GB → kullanıcı kararıyla varsayılan 64.
EVAL_CHUNK = int(os.environ.get("FLYBRAIN_EVAL_CHUNK", "64"))
EVAL_SCALE_W = parse_scale_weights(os.environ.get("FLYBRAIN_MS_W", ""))


class _EvalImages(torch.utils.data.Dataset):
    """Değerlendirme: görüntü okuma + karolama veri yükleyici işçilerinde yapılır.
    scales verilirse görüntü her ölçekte ayrıca karolanır (aynı sinek gözü, görüntü küçültülerek; "uzaktan bakış")."""

    def __init__(self, images: list[Path], channels: int, tiler: Tiler, scales=None):
        self.images, self.channels, self.tiler, self.scales = images, channels, tiler, scales or []

    def __len__(self):
        return len(self.images)

    def __getitem__(self, k):
        img = load_image(self.images[k], self.channels)
        _, H, W = img.shape
        if not self.scales:
            tiles, org = self.tiler.extract(img)
            return k, tiles, org, H, W, load_boxes(self.images[k], H, W)
        all_t, all_o = [], []
        for s, lo, hi in self.scales:
            im_s = img if s == 1.0 else torch.nn.functional.interpolate(
                img[None], scale_factor=s, mode="bilinear", antialias=True, align_corners=False)[0]
            t, o = self.tiler.extract(im_s)
            all_t.append(t)
            all_o += [(oy, ox, s, lo, hi) for oy, ox in o]
        return k, torch.cat(all_t), all_o, H, W, load_boxes(self.images[k], H, W)


@torch.no_grad()
def evaluate(model: FlyEyeDetector, images: list[Path], channels: int, device, chunk: int | None = None,
             conf_thr: float = 0.3, pad_mode: str = "zero", outside: bool = True, workers: int = 3,
             scales=None, scale_weights=None) -> dict:
    """Tam görüntü karolama + mAP@0.5 (toplam ve kaynak set bazında) + conf_thr'de kesinlik/duyarlılık.
    outside=True: merkezi görüntü dışında kalan tespitler atılır.
    Hız için birkaç görüntünün karoları tek yığında işlenir (karolar birbirinden bağımsız; sonuç aynı).
    chunk None → EVAL_CHUNK (§110 A3; FLYBRAIN_EVAL_CHUNK, varsayılan 64; eskisi 256)."""
    chunk = EVAL_CHUNK if chunk is None else chunk
    model.eval()
    flags, n_gt = {}, {}
    TP = FP = FN = 0
    t0 = time.time()
    scales = EVAL_SCALES if scales is None else scales
    scale_weights = EVAL_SCALE_W if scale_weights is None else scale_weights
    loader = torch.utils.data.DataLoader(_EvalImages(images, channels, tiler_for(model, pad_mode), scales),
                                         batch_size=None, num_workers=workers)
    pending, n_tiles, done = [], 0, 0

    def flush():
        nonlocal TP, FP, FN, done
        tiles = torch.cat([it[1] for it in pending]).to(device, non_blocking=True)
        dets = []
        for i in range(0, len(tiles), chunk):
            o = model(tiles[i:i + chunk])
            dets += (decode_cpu(o, model.eye, score_thr=0.01, max_det=100) if HIZ75 else    # §75: aynı sonuç, hızlı
                     [d.cpu() for d in decode(o, model.eye, score_thr=0.01, max_det=100)])
        s = 0
        for k, t, org, H, W, gts in pending:
            td = dets[s:s + len(t)]
            if org and len(org[0]) == 5:                                  # çok ölçekli: özgün koordinata taşı + süz
                moved = []
                for d, (oy, ox, sc, lo, hi) in zip(td, org):
                    if len(d):
                        d = d.clone()
                        d[:, :4] /= sc
                        sz = (d[:, 2] * d[:, 3]).clamp(min=0).sqrt()
                        d = d[(sz >= lo) & (sz < hi)]
                        d[:, 4] *= scale_weights.get(sc, 1.0)
                    moved.append(d)
                td, org = moved, [(oy / sc, ox / sc) for oy, ox, sc, _, _ in org]
            s += len(t)
            if HIZ75:                                                     # §75: önek NMS, aynı sonuç
                merged = merge_top(td, org, H, W, 0.5, 300, outside)
            else:
                merged = merge_tiles(td, org, 0.5)
                if outside:
                    merged = drop_outside(merged, H, W)
                merged = merged[merged[:, 4].argsort(descending=True)][:300] if len(merged) else merged
            ds = dataset_of(images[k])
            flags.setdefault(ds, []).extend(match_flags(merged, gts, 0.5))
            n_gt[ds] = n_gt.get(ds, 0) + len(gts)
            tp, fp, fn = match(merged[merged[:, 4] >= conf_thr] if len(merged) else merged, gts, 0.5)
            TP, FP, FN = TP + tp, FP + fp, FN + fn
            done += 1
            if done % 500 == 0:
                log(f"    değerlendirme {done}/{len(images)} ({time.time() - t0:.0f} sn)")
        pending.clear()

    for item in loader:
        pending.append(item)
        n_tiles += len(item[1])
        if n_tiles >= chunk:
            flush()
            n_tiles = 0
    if pending:
        flush()
    model.train()
    all_flags = [f for v in flags.values() for f in v]
    res = {"images": len(images), "mAP50": average_precision(all_flags, sum(n_gt.values())),
           f"precision@{conf_thr}": TP / max(TP + FP, 1), f"recall@{conf_thr}": TP / max(TP + FN, 1),
           "by_dataset": {ds: {"gt": n_gt[ds], "mAP50": average_precision(flags[ds], n_gt[ds])}
                          for ds in sorted(flags)},
           "seconds": round(time.time() - t0, 1)}
    return res


def ileri_geri(model, tiles, tg, soft, args, nb, pos_ema, K_: int):
    """Bir yığının ileri geçişi + kaybı + geri yayılımı (gradyan .grad'a eklenir). Döner (L, pos_ema).
    §110 H101 A2 (--mikro-yigin M, 0 < M < yığın): yığın M karoluk parçalarla geçer; kayıp normalleştiricileri (pozitif, kutu,
    kalite, damıtma) yığının TAMAMINDAN → toplam gradyan tek parça ile birebir (yalnız toplama sırası farkı); tepe bellek ~M / yığın.
    Karolar bağımsız (LayerNorm örnek başına, modülatör karo başına). H90 (maskeli kolon) ile birlikte kullanılamaz."""
    M = getattr(args, "mikro_yigin", 0)
    heat, reg, pos = (t.to(**nb) for t in tg[:3])
    pnorm = None
    if getattr(args, "pozitif_ema", 0) > 0:                    # §105 H89c: pozitif sayısının üstel ortalaması
        ps_ = pos.sum().float().clamp(min=1)
        pos_ema = ps_ if pos_ema is None else args.pozitif_ema * pos_ema + (1 - args.pozitif_ema) * ps_
        pnorm = pos_ema.detach()
    regm = tg[3].to(**nb) if len(tg) > 3 else None
    qreg = tg[4].to(**nb) if len(tg) > 5 else None
    qm = tg[5].to(**nb) if len(tg) > 5 else None
    if M <= 0 or M >= len(tiles):                              # eski yol (birebir)
        outp = model(tiles.to(**nb))
        L = detection_loss(outp, heat, reg, pos, regm=regm, w_giou=args.giou, w_size=args.w_size, qreg=qreg, qm=qm,
                           pos_norm=pnorm)
        if soft is not None and args.kd_lambda > 0:            # §105 H88: öğretmen damıtması
            sm = soft.to(**nb)
            mk = (~pos) & (sm > 0.05)
            if mk.any():
                L["total"] = L["total"] + args.kd_lambda * torch.nn.functional.binary_cross_entropy_with_logits(
                    outp["heat"][mk], sm[mk], reduction="sum") / pos.sum().clamp(min=1)
        ek = model.ek_kayip() if hasattr(model, "ek_kayip") else None
        if ek is not None:                                     # §103 H82: δ L2
            L["total"] = L["total"] + ek
        (L["total"] / K_ if K_ > 1 else L["total"]).backward()   # §105 H89a: K yığın biriktir, it = güncelleme
        return L, pos_ema
    if getattr(args, "maskeli_kolon", 0) > 0:
        raise ValueError("--mikro-yigin H90 (--maskeli-kolon) ile kullanılamaz (yardımcı kayıp parça başına ortalama)")
    pn = pnorm if pnorm is not None else pos.sum().clamp(min=1)
    rn = (pos if regm is None else regm).sum().clamp(min=1)
    qn = qm.sum().clamp(min=1) if qm is not None else None
    kn = pos.sum().clamp(min=1)
    sm_all = soft.to(**nb) if soft is not None and args.kd_lambda > 0 else None
    top = {}
    for i in range(0, len(tiles), M):
        s = slice(i, i + M)
        outp = model(tiles[s].to(**nb))
        Lp = detection_loss(outp, heat[s], reg[s], pos[s], regm=regm[s] if regm is not None else None, w_giou=args.giou,
                            w_size=args.w_size, qreg=qreg[s] if qreg is not None else None,
                            qm=qm[s] if qm is not None else None, pos_norm=pn, reg_norm=rn, q_norm=qn)
        if sm_all is not None:
            mk = (~pos[s]) & (sm_all[s] > 0.05)
            if mk.any():
                Lp["total"] = Lp["total"] + args.kd_lambda * torch.nn.functional.binary_cross_entropy_with_logits(
                    outp["heat"][mk], sm_all[s][mk], reduction="sum") / kn
        ek = model.ek_kayip() if hasattr(model, "ek_kayip") else None
        if ek is not None and i == 0:                          # parametre cezası yığın başına bir kez
            Lp["total"] = Lp["total"] + ek
        (Lp["total"] / K_ if K_ > 1 else Lp["total"]).backward()
        for k_, v_ in Lp.items():
            top[k_] = v_.detach() if k_ not in top else top[k_] + v_.detach()
    return top, pos_ema


@torch.no_grad()
def mine_hard_negatives(model, train_imgs, channels, device, args, path: Path, chunk: int | None = None,
                        score_thr: float = 0.2, cap: int = 4000) -> int:
    """H5: rastgele train görüntülerinde tespit çalıştırır; hiçbir insana değmeyen (IoU < 0,1) yüksek skorlu
    tespitlerin merkezlerini havuza yazar: [(görüntü indeksi, cy, cx)]. Dosya atomik olarak değiştirilir;
    veri işçileri değişikliği görüp yeniden okur."""
    chunk = EVAL_CHUNK if chunk is None else chunk                       # §110 A3
    rng = random.Random(len(train_imgs) + int(time.time()))
    idx = rng.sample(range(len(train_imgs)), min(args.mine_images, len(train_imgs)))
    model.eval()
    tiler = tiler_for(model, args.pad)
    found = []
    pending, n = [], 0

    def flush():
        tiles = torch.cat([t for _, t, _, _ in pending]).to(device)
        dets = []
        for a in range(0, len(tiles), chunk):
            o = model(tiles[a:a + chunk])
            dets += (decode_cpu(o, model.eye, score_thr=score_thr, max_det=50) if HIZ75 else    # §75: aynı sonuç
                     [d.cpu() for d in decode(o, model.eye, score_thr=score_thr, max_det=50)])
        s = 0
        for k, t, org, gts in pending:
            m = merge_tiles(dets[s:s + len(t)], org, 0.5)
            s += len(t)
            if not len(m):
                continue
            if len(gts):
                m = m[box_iou(m[:, :4], gts).max(1).values < 0.1]
            for y, x, h, w, sc in m.tolist():
                found.append((sc, idx[k], y + h / 2, x + w / 2))
        pending.clear()

    for k, i in enumerate(idx):
        img = load_image(train_imgs[i], channels)
        tiles, org = tiler.extract(img)
        pending.append((k, tiles, org, load_boxes(train_imgs[i], img.shape[1], img.shape[2])))
        n += len(tiles)
        if n >= chunk:
            flush()
            n = 0
    if pending:
        flush()
    model.train()
    found.sort(key=lambda f: -f[0])
    pool = [(i, cy, cx) for _, i, cy, cx in found[:cap]]
    tmp = path.with_suffix(".tmp")
    torch.save(pool, tmp)
    os.replace(tmp, path)
    return len(pool)


# ============================================================================ eğitim
def build(args, device) -> FlyEyeDetector:
    net = "right_ol_merkez" if getattr(args, "merkez", False) else "right_ol"     # §41: optik lob + merkez beyin
    if getattr(args, "iki_lob", False):                                         # H35 (§56): sağ + sol optik lob + merkez
        net = "bi_ol_merkez"
    cfg = ModelConfig(processed_dir=str(ROOT / "data" / "connectome" / "processed" / f"{net}_thr{args.threshold}"),
                      in_channels=1 if args.modality == "thermal" else 3, patch=args.patch, steps=args.steps,
                      train_connectome=not args.reservoir, bridge_dim=args.bridge,
                      readout=getattr(args, "readout", "relu"), core=not getattr(args, "no_core", False),
                      topology=getattr(args, "topology", "fly"), topology_seed=getattr(args, "topology_seed", 0),
                      head_context=getattr(args, "head_context", "none"),
                      adapt=getattr(args, "adapt", "none"), quality=getattr(args, "quality", False),
                      channels=getattr(args, "channels", 1), bridge_drop=getattr(args, "bridge_drop", 0.0),
                      head_hidden=getattr(args, "head_hidden", 64),
                      readout_photo=not getattr(args, "okuma_fotoreseptorsuz", False),
                      readout_norm=getattr(args, "okuma_norm", "layer"), type_gain=getattr(args, "tip_kazanci", False),
                      encoder_act="none" if getattr(args, "kodlayici_dogrusal", False) else "relu",
                      init_gain=getattr(args, "init_gain", 0.8),
                      weight_norm=getattr(args, "agirlik_norm", "in_syn"), activation=getattr(args, "aktivasyon", "relu"),
                      init_bias=getattr(args, "init_bias", 0.1), input_lamina=getattr(args, "lamina_girisi", False),
                      view=getattr(args, "gorus", "A"), view_overlap=getattr(args, "gorus_ortak", 0.2),
                      homeostasis=getattr(args, "homeostaz", "kapali") != "kapali",
                      microsaccade=getattr(args, "mikrosakkad", 0), act_soft=getattr(args, "yumusak", False),
                      noise_sigma=getattr(args, "gurultu", 0.0), fatigue=getattr(args, "yorulma", False),
                      shunt=getattr(args, "sant", False), shunt_e_inh=getattr(args, "sant_e_inh", 0.0),
                      modulators=getattr(args, "modulator", False), superposition=getattr(args, "superpozisyon", False),
                      microsaccade_views=getattr(args, "mikrosakkad_gorus", False),
                      lamina_weights=getattr(args, "lamina_agirlik", False),
                      stp=getattr(args, "stp", False), readout_sets=getattr(args, "okuma_kume", "kv"),
                      readout_i_depth=getattr(args, "okuma_i_derinlik", 1),
                      readout_i_power=getattr(args, "okuma_i_us", 1.0),
                      readout_steps=getattr(args, "okuma_adimlari", ""),
                      surrogate_gamma=getattr(args, "vekil_gradyan", 0.0), divisive=getattr(args, "bolucu", False),
                      dir_synapse=getattr(args, "yon_sinaps", False), phase_input=getattr(args, "faz_giris", 0),
                      glut_sign=getattr(args, "glut_isaret", False), masked_aux=getattr(args, "maskeli_kolon", 0.0))
    m = FlyEyeDetector(cfg).to(device)
    if getattr(args, "kopya_yapi", ""):                                         # §110 H101: çok kopyalı beyin (yapı JSON'u)
        import pandas as pd
        from flybrain.buyume import KopyaBeyin, Yapi
        m = KopyaBeyin(m, Yapi.oku(args.kopya_yapi), pd.read_csv(Path(cfg.processed_dir) / "nodes.csv", low_memory=False))
    return m


TAVAN_DOSYA = Path(os.environ.get("FLYBRAIN_TAVAN", str(ROOT / "results" / "flybrain" / "h101" / "tavan.json")))


def tavan_kontrol(K: int, dondurulmus, args, d: dict, eval_chunk: int, kopru: bool = False, olcek: bool = False) -> str | None:
    """§110 H101 Aşama 2: K kopyalı eğitim ölçülmüş tavanın içinde mi? Sorun varsa açıklama, yoksa None (kullanıcının önceliği: büyüme
    tavanı asla aşmaz, eğitim bellek hatasıyla bitmez). Kip: en çok bir kopya eğitiliyorsa "yalniz_yeni", yoksa "hepsi".
    Tavan uzun_108 tarifiyle (yığın, adım sayısı, değerlendirme parçası) ölçüldü → daha ağır bir ayar da reddedilir."""
    if K <= 1:
        return None
    egitilen = [k for k in range(1, K + 1) if k not in set(dondurulmus)]
    kip = "yalniz_yeni" if len(egitilen) <= 1 else "hepsi"
    if olcek:                                                       # §111: çok ölçekli yapı (görünümler girdide) ayrı ölçülür
        kip = "olcek"
        if kopru:                                                   # §112: çok ölçekli + köprülü (bölge budaması) ayrı ölçülür
            kip = "olcek_kopru"
        elif len(egitilen) > 1:                                     # §112: çok ölçekli, birden çok kopya eğitiliyor (M_t3 hep yalnız en yenisini)
            kip = "olcek_hepsi"
    elif kopru:                                                     # §110 Aşama 4 K5: budanmış (köprülü) yapı ortak çekirdekte koşar → ayrı ölçülür
        kip = "kopru"
    kmax = d.get("k_max", {}).get(kip, 0)
    if K > kmax:
        return f"K = {K} ({kip}) tavanın üstünde (k_max {kmax})" + ("; bu kip ölçülmemiş" if kip not in d.get("k_max", {}) else "")
    gerek = d.get("gerekli", {}).get(kip, {}).get(str(K))
    if gerek is None:
        return f"K = {K} ({kip}) için tavan kaydı yok"
    if gerek.startswith("mikro"):                                   # §112: yalnız mikro yığınla sığıyor (kontrol noktası gerekmez)
        n_ = int(gerek[len("mikro"):])
        mk_ = getattr(args, "mikro_yigin", 0) or 0
        if not 0 < mk_ <= n_:
            return f"K = {K} ({kip}) yalnız --mikro-yigin ≤ {n_} ile sığıyor (verilen {mk_})"
    if kopru and gerek == "yedek":
        return f"K = {K} köprülü yapı yalnız yedek seçenekle sığıyor; ortak çekirdekte kontrol noktası yok"
    if gerek == "yedek":
        y = d["yedek"]
        mk, kn = getattr(args, "mikro_yigin", 0) or 0, getattr(args, "kontrol_noktasi", 0) or 0
        if not (0 < mk <= y["mikro_yigin"]) or kn != y["kontrol_noktasi"]:
            return (f"K = {K} ({kip}) yalnız bellek tasarrufuyla sığıyor: --mikro-yigin ≤ {y['mikro_yigin']} ve --kontrol-noktasi "
                    f"{y['kontrol_noktasi']} gerekli (verilen {mk} / {kn})")
    tr = d["tarif"]
    if args.batch > tr["batch"] or args.steps > tr["steps"]:
        return f"yığın {args.batch} / adım {args.steps} tavanın ölçüldüğü {tr['batch']} / {tr['steps']}'den büyük"
    if eval_chunk > d["chunk"]:
        return f"değerlendirme parçası {eval_chunk} tavanın ölçüldüğü {d['chunk']}'ten büyük (FLYBRAIN_EVAL_CHUNK)"
    return None


def tavan_denetle(model, args, log=print):
    from flybrain.buyume import KopyaBeyin
    if not isinstance(model, KopyaBeyin) or model.yapi.K <= 1:
        return
    if getattr(args, "tavan_yoksay", False):                       # yalnız tools/tavan_h101.py (tavanı ölçerken)
        log(f"  tavan denetimi atlandı (--tavan-yoksay; K = {model.yapi.K})")
        return
    if not TAVAN_DOSYA.is_file():
        raise SystemExit(f"§110 tavan: {TAVAN_DOSYA} yok → K > 1 eğitim başlatılmaz (önce tools/tavan_h101.py)")
    d = json.loads(TAVAN_DOSYA.read_text(encoding="utf-8"))
    sorun = tavan_kontrol(model.yapi.K, model.yapi.dondurulmus, args, d, EVAL_CHUNK, bool(model.yapi.sokulen), bool(model.yapi.gorunum))
    if sorun:
        raise SystemExit(f"§110 tavan: {sorun} → eğitim başlatılmadı ({TAVAN_DOSYA})")
    log(f"  tavan denetimi: K = {model.yapi.K} uygun ({TAVAN_DOSYA.name}, {d.get('zaman', '')})")


def yeni_opt(model, args):
    """Adam; G2: α (ve §103 δ) ayrı öğrenme oranı grubu. §110: KopyaBeyin'de bütün kopyaların α'ları (tek modelde eskisiyle aynı gruplar)."""
    params = [p for p in model.parameters() if p.requires_grad]
    alpha_mult = getattr(args, "alpha_lr_mult", 1.0)
    dirs = getattr(model.cfg, "dir_synapse", False)
    ag = [p for n, p in model.named_parameters() if p.requires_grad and (n.split(".")[-1] == "alpha_raw"
                                                                        or (dirs and n.split(".")[-1] == "dir_delta"))]
    if alpha_mult != 1.0 and ag:
        others = [p for p in params if all(p is not q for q in ag)]
        return params, torch.optim.Adam([{"params": others, "mult": 1.0}, {"params": ag, "mult": alpha_mult}], args.lr)
    return params, torch.optim.Adam(params, args.lr)


def type_input_coverage(model, names) -> torch.Tensor:
    """Tip başına ortalama girdi kapsamı: modeldeki (≥ eşik sinapslı, modeldeki nöronlardan) girdi / FlyWire'daki bütün
    girdi (saturation_audit ile aynı tanım). Önbellek results/flybrain/_cache/."""
    import pandas as pd
    cdir = OUT / "_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    f = cdir / f"kapsam_{Path(model.cfg.processed_dir).name}.npy"
    if f.is_file():
        cov = np.load(f)
    else:
        from tools.build_connectome import read_edges
        nodes = pd.read_csv(Path(model.cfg.processed_dir) / "nodes.csv", low_memory=False)
        tot = read_edges().groupby("post_root_id").syn_count.sum()
        cov = (nodes.in_syn.to_numpy() / tot.reindex(nodes.root_id).fillna(0).clip(lower=1).to_numpy()).clip(0, 1)
        np.save(f, cov)
    tid = model.type_id.cpu()
    nt = len(names)
    c = torch.zeros(nt).index_add_(0, tid, torch.as_tensor(cov, dtype=torch.float32))
    return c / torch.bincount(tid, minlength=nt).clamp(min=1).float()


def setup_homeostasis_v2(model, args, kf: Path, names, tiles, device) -> dict:
    """§71 H41c: hedef ölüler = gerçek girdide aktif oranı < %1 + girdi kapsamı ≥ %50 + uyaranı mevcut (hareket / renk /
    polarizasyon / saat tipi değil); gerçek doygun adaylar = ort. r > 0,9 ve karolar arası std < 0,05."""
    from flybrain.homeostasis import FUNCTION_PATTERNS, H41C, type_stats
    P0, m0, s0 = type_stats(model, tiles)
    cov = type_input_coverage(model, names).to(device)
    pats = list(FUNCTION_PATTERNS.values()) + [r"(LNv|^DN1|^DN3|^LPN)"]
    excl = torch.tensor([any(re.search(p, n) for p in pats) for n in names], device=device)
    dead = (P0 < 0.01) & (cov >= 0.5) & ~excl
    sat = (m0 > H41C["sat_r"]) & (s0 < H41C["sat_std"])
    nt = len(names)
    st = {"cfg": dict(H41C), "dead": dead, "sat": sat, "frozen": torch.zeros(nt, dtype=torch.bool, device=device),
          "push_n": torch.zeros(nt, dtype=torch.long, device=device), "P_start": torch.zeros(nt, device=device)}
    info = {"varyant": "v2 (H41c)", "olu_gercek_girdi": int((P0 < 0.01).sum()), "olu_yapisal_disari": int(((P0 < 0.01) & (cov < 0.5)).sum()),
            "olu_uyaransiz_disari": int(((P0 < 0.01) & (cov >= 0.5) & excl).sum()), "hedef_olu": int(dead.sum()),
            "gercek_doygun": int(sat.sum()), "kurallar": H41C,
            "hedef_tipler": [n for n, d in zip(names, dead.tolist()) if d], "doygun_tipler": [n for n, x in zip(names, sat.tolist()) if x]}
    kf.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"homeostaz v2 (H41c): uyku karosu {len(tiles)}, gerçek girdide ölü tip {info['olu_gercek_girdi']} → yapısal dışarı "
        f"{info['olu_yapisal_disari']}, uyaransız dışarı {info['olu_uyaransiz_disari']}, hedef {info['hedef_olu']}; gerçek doygun {info['gercek_doygun']}")
    return {"tiles": tiles, "v2": st}


def setup_homeostasis(model, args, out: Path, device) -> dict:
    """H41b: uyku karoları (etiketsiz train), başlangıçta ölü (< %1) ve doygun (> %90) tip kümeleri. Kümeler dosyaya
    yazılır; kesintiden devamda aynı kümeler okunur."""
    from flybrain.connectome import Connectome
    from flybrain.homeostasis import FUNCTION_PATTERNS, type_active_fraction, type_names
    t = Tiler(model.eye, overlap=0.25, pad_mode="replicate" if args.pad == "replicate" else "constant")
    tiles = torch.cat([t.extract(load_image(p, model.cfg.in_channels))[0]
                       for p in random.Random(7).sample(list_images(args.modality, "train"), args.uyku_goruntu)])
    kf = out / "homeostaz_kume.json"
    names = type_names(Connectome.load(model.cfg.processed_dir))
    if args.homeostaz == "v2":                                          # §71 H41c
        return setup_homeostasis_v2(model, args, kf, names, tiles, device)
    if kf.is_file():
        k = json.loads(kf.read_text(encoding="utf-8"))
        dead = torch.tensor([n in set(k["olu"]) for n in names], device=device)
        sat = torch.tensor([n in set(k["doygun"]) for n in names], device=device)
        log(f"homeostaz kümeleri dosyadan: ölü {int(dead.sum())}, doygun {int(sat.sum())}")
        return {"tiles": tiles, "dead": dead, "sat": sat}
    P0 = type_active_fraction(model, tiles)
    dead, sat = P0 < 0.01, P0 > 0.90
    info = {"varyant": args.homeostaz, "olu_baslangic": int(dead.sum()), "doygun_sayi": int(sat.sum())}
    if args.homeostaz == "uyaransiz_haric":
        excl = torch.tensor([any(re.search(p, n) for p in FUNCTION_PATTERNS.values()) for n in names], device=device)
        ck = torch.load(OUT / args.homeo_ref / "best.pt", map_location="cpu", weights_only=False)
        ref = build(argparse.Namespace(**ck["args"]), device)
        ref.load_state_dict(ck["model"])
        Pr = type_active_fraction(ref, tiles)
        rn = type_names(Connectome.load(ref.cfg.processed_dir))
        alive = {n for n, pr in zip(rn, Pr.tolist()) if pr >= 0.01}
        del ref
        torch.cuda.empty_cache()
        keep = torch.tensor([n in alive for n in names], device=device)          # 12 sa'da canlı, iki lobda ölü
        info.update({"disari_uyaransiz": int((dead & excl & ~keep).sum()),
                     "12sa_canli_iki_lobda_olu_uyaransiz": [n for n, d, e, kk in zip(names, dead.tolist(), excl.tolist(),
                                                                                      keep.tolist()) if d and e and kk]})
        dead = dead & ~(excl & ~keep)
    info.update({"olu": [n for n, d in zip(names, dead.tolist()) if d], "doygun": [n for n, x in zip(names, sat.tolist()) if x],
                 "olu_uygulanan": int(dead.sum())})
    kf.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"homeostaz ({args.homeostaz}): uyku karosu {len(tiles)}, ölü tip {info['olu_baslangic']} → uygulanan "
        f"{info['olu_uygulanan']}, doygun tip {info['doygun_sayi']}")
    return {"tiles": tiles, "dead": dead, "sat": sat}


def keep_awake():
    """Windows: eğitim sürerken bilgisayarın uyku moduna geçmesini engeller. Sistem ayarını DEĞİŞTİRMEZ;
    yalnızca bu süreç çalıştığı sürece geçerli bir istek (video oynatıcıların yaptığı gibi), süreç bitince kalkar."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def progress(it: int, train_sec: float, args) -> float:
    """Eğitimin ilerlemesi [0, 1]. --hours verilmişse geçen EĞİTİM süresine göre (değerlendirme süresi hariç;
    bilgisayar başka işle yavaşlasa da plan kaymaz), yoksa iterasyona göre."""
    if args.hours > 0:
        if getattr(args, "lr_dongu_saat", 0) > 0:                       # süresiz: döngü sayısı (sınırsız)
            return train_sec / (args.hours * 3600)
        return min(1.0, train_sec / (args.hours * 3600))
    return min(1.0, it / max(1, args.iters))


def lr_at(it: int, args, prog: float | None = None) -> float:
    """Isınma (iterasyonla) + kosinüs (ilerlemeyle), en düşük %5."""
    if it < args.warmup:
        return args.lr * (it + 1) / args.warmup
    if prog is None:                                                    # iterasyon tabanlı (eski davranış)
        t = (it - args.warmup) / max(1, args.iters - args.warmup)
    else:
        t = prog
    if getattr(args, "lr_dongu_saat", 0) > 0 and prog is not None:      # süresiz eğitim: her döngüde kosinüs yeniden
        t = prog % 1.0
    return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def load_init(model, path: str, haric: tuple = (), kaynak: str = "model") -> list[str]:
    """--init-from: başka bir eğitimin ağırlıklarıyla başla (iyileştirici ve plan sıfırdan). Yeni eklenen parçalar
    (ör. kalite dalı: başlığın son katmanı 5 → 6 çıktı) için örtüşen kısım kopyalanır, gerisi kendi başlangıcında kalır.
    kaynak "ema" (§110): last.pt'deki EMA ağırlıkları (o adımda değerlendirilen model); yoksa "model"."""
    ck_ = torch.load(path, map_location="cpu", weights_only=False)
    if kaynak != "model" and kaynak not in ck_:
        raise SystemExit(f"--init-agirlik {kaynak}: {path} içinde '{kaynak}' yok")
    src = ck_[kaynak] if kaynak in ck_ else ck_["parametreler"]     # best.pt ya da sıkıştırılmış ağırlık (tools/agirlik.py)
    own, notes = model.state_dict(), []
    for k, v in own.items():
        if any(k.startswith(h) for h in haric):                      # §104 H80: ör. kodlayıcı ve başlık sıfırdan
            notes.append(f"{k}: hariç tutuldu (kendi başlangıcı)")
            continue
        if k not in src:
            notes.append(f"{k}: kaynakta yok (yeni)")
            continue
        s = src[k]
        if s.shape == v.shape:
            own[k] = s
        elif k == "encoder.0.weight" and s.dim() == 2 and s.shape[0] == v.shape[0] and v.shape[1] == 3 * s.shape[1]:
            # §79 termal (1 kanal) → RGB (3 kanal): yama düzeni [ham kanallar..., z kanalları...] × p²; her blok üç
            # kanala /3 ile dağıtılır → R = G = B olan (gri) bir görüntü başlangıçta termaldeki gibi işlenir
            pp = model.cfg.patch * model.cfg.patch
            nb = s.shape[1] // pp
            own[k] = v.clone()
            for j in range(nb):
                for c in range(3):
                    own[k][:, (j * 3 + c) * pp:(j * 3 + c + 1) * pp] = s[:, j * pp:(j + 1) * pp] / 3
            notes.append(f"{k}: {tuple(s.shape)} → {tuple(v.shape)} (termal → RGB, kanal başına /3)")
        elif s.dim() == v.dim() and s.shape[1:] == v.shape[1:]:
            n = min(s.shape[0], v.shape[0])
            own[k] = v.clone()
            own[k][:n] = s[:n]
            notes.append(f"{k}: {tuple(s.shape)} → {tuple(v.shape)} (ilk {n} satır kopyalandı)")
        else:
            notes.append(f"{k}: biçim uyuşmuyor {tuple(s.shape)} / {tuple(v.shape)} (atlandı)")
    model.load_state_dict(own)
    return notes


def save(path: Path, model, opt, it, best, args, train_sec: float = 0.0, **extra):
    """extra (§67): ema (EMA durum sözlüğü), lr_olcek, plato_kotu, ema_agirlik (bu dosyadaki model EMA mı)."""
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt is not None else None, "iter": it, "best": best,
                "train_sec": train_sec, "args": vars(args), "config": model.cfg.to_dict(), **extra}, path)


def make_parser() -> argparse.ArgumentParser:
    """Eğitim seçenekleri (araçlar da kullanır: speed_profile.py)."""
    ap = argparse.ArgumentParser(description="Sinek beyni modelini gerçek veriyle eğit")
    ap.add_argument("--modality", default="thermal", choices=["thermal", "rgb", "rgb640", "rgb640v"],
                    help="rgb640 (§79): RGB, uzun kenar 640'a küçültülmüş kopya (data/yolo/rgb640); "
                         "rgb640v (§108): rgb640 + VisDrone-VID train kareleri (5'te 1, yalnız train)")
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--threshold", type=int, default=5, choices=[1, 2, 5])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--reservoir", action="store_true", help="konnektom sabit, sadece kodlayıcı + başlık")
    ap.add_argument("--bridge", type=int, default=0, help="ince ayrıntı köprüsü boyutu (0 = kapalı)")
    ap.add_argument("--pad", default="replicate", choices=["replicate", "zero"],
                    help="görüntü dışı dolgu; zero = ilk eğitimdeki (kenarda sahte tespit yapıyordu)")
    ap.add_argument("--readout", default="relu", choices=["relu", "voltage"],
                    help="okuma: relu(v) etkinliği ya da zar gerilimi v")
    ap.add_argument("--no-core", action="store_true",
                    help="çekirdeksiz kontrol: köprü → doğrudan başlık (--bridge > 0 gerekir)")
    ap.add_argument("--topology", default="fly", choices=["fly", "random"],
                    help="random: rastgele topoloji kontrolü (derece ve α grupları korunur)")
    ap.add_argument("--topology-seed", type=int, default=0)
    ap.add_argument("--scale-aug", default="", help="H1: eğitimde rastgele ölçek aralığı, ör. 0.5,2 (boş = kapalı)")
    ap.add_argument("--size-balance", action="store_true", help="H1: pozitif karoda büyük insanlar daha sık")
    ap.add_argument("--photo-aug", action="store_true", help="H2: karo başına gama/kontrast/parlaklık artırma")
    ap.add_argument("--adapt", default="none", choices=["none", "local", "column"],
                    help="H2: fotoreseptör adaptasyonu (local: ~4 kolonluk pencere, column: yalnız kolonun kendi yaması)")
    ap.add_argument("--giou", type=float, default=0.0, help="H3: GIoU kutu kaybı ağırlığı (0 = kapalı)")
    ap.add_argument("--w-size", type=float, default=0.5, help="H22: boyut (log h, log w) kaybının ağırlığı")
    ap.add_argument("--okuma-fotoreseptorsuz", action="store_true",
                    help="§44: fotoreseptörleri okuma (konnektomu atlayan gizli köprü)")
    ap.add_argument("--okuma-norm", default="layer", choices=["layer", "batch"],
                    help="G1: batch = okumada özellik başına sabit standartlaştırma")
    ap.add_argument("--tip-kazanci", action="store_true", help="G4: hücre tipi başına öğrenilen kazanç")
    ap.add_argument("--init-gain", type=float, default=0.8, help="G3: başlangıç kazancı (|girdi ağırlıkları| toplamı)")
    ap.add_argument("--alpha-lr-mult", type=float, default=1.0, help="G2: α (konnektom ağırlıkları) öğrenme oranı çarpanı")
    ap.add_argument("--agirlik-norm", default="in_syn", choices=["in_syn", "l2"],
                    help="G6: l2 = her nöronun Σw² = 1 (Xavier benzeri; sinyal derinlikte sönmez)")
    ap.add_argument("--aktivasyon", default="relu", choices=["relu", "sat", "sat_iki", "sat_tavan", "nr", "sat_bol"],
                    help="G6: sat = tanh(relu(v)), doymalı. §98: sat_iki (işaretli, κ), sat_tavan (ρ·tanh(r/ρ)), "
                         "nr (Naka–Rushton), sat_bol (bölmeli normalizasyon); parametreler tip başına")
    ap.add_argument("--okuma-kume", default="kv",
                    help="§98: başlığın okuduğu yerler: k kolonsal, v VPN, m merkez beyin; §101 H75: i iç tipler "
                         "(ör. kv, kvm, kvi, m, v, k)")
    ap.add_argument("--okuma-i-derinlik", type=int, default=1,
                    help="§101 H75 sıkı varyant: 2 → girdi nöronlarından tek sinapsla beslenen iç nöronlar okunmaz")
    ap.add_argument("--okuma-i-us", type=float, default=1.0, help="§101 H75: iç okuma alanı keskinleştirme üssü γ")
    ap.add_argument("--okuma-adimlari", default="",
                    help="§101 H76: ek okuma adımları, ör. 4,7 (kolonsal tipler, ayrı kol, sıfırdan)")
    ap.add_argument("--olcek-duzey", default="",
                    help="§102 H78: ayrık ölçek düzeyleri ve olasılıkları, ör. 1:0.6,0.5:0.3,0.25:0.1 (alan ortalamasıyla küçültme)")
    ap.add_argument("--tatli", default="", help="§102 H78: tatlı aralık lo,hi (küçültülmüş pikselde √(h·w)), ör. 6,22")
    ap.add_argument("--ust-kural", default="yoksay", choices=["yoksay", "negatif"],
                    help="§102 H78: tatlı aralığın üstündeki insanlar: yok say ya da negatif")
    ap.add_argument("--vekil-gradyan", type=float, default=0.0,
                    help="§103 H84: relu geri geçişinde v ≤ 0 için γ/(1+|v|)² (ileri geçiş aynı; son %%20'de γ → 0)")
    ap.add_argument("--bolucu", action="store_true", help="§103 H83: bölücü baskılama (ρ post tip başına, başta 0)")
    ap.add_argument("--yon-sinaps", action="store_true",
                    help="§103 H82: sinaps gücü × exp(δ[tip çifti, yön kutusu]) (9 kutu, δ başta 0, L2 1e-4)")
    ap.add_argument("--kopya", type=float, default=0.0,
                    help="§105 H87: karo başına kopyala-yapıştır olasılığı (1–3 insan kesiti, aynı görüntü / aynı set)")
    ap.add_argument("--kopya-setler-arasi", action="store_true", help="§105 H87: kesitler bütün setlerden")
    ap.add_argument("--ogretmen", default="",
                    help="§105 H88: öğretmen tespit dosyası (tools/ogretmen_105.py tara); etiketsiz kareler eğitime katılır")
    ap.add_argument("--kd-lambda", type=float, default=1.0, help="§105 H88: damıtma kaybı ağırlığı")
    ap.add_argument("--kd-min-skor", type=float, default=0.0,
                    help="§107: etiketli karelerde yumuşak hedefe giren öğretmen tespitinin en düşük skoru (0 = hepsi, §105 davranışı)")
    ap.add_argument("--rastgele-adim", default="",
                    help="§106 H85: eğitimde yığın başına okuma adımı T ~ U{lo..hi}, ör. 8,13 (değerlendirme T = --steps)")
    ap.add_argument("--glut-isaret", action="store_true", help="§106 H86: GLUT tip çiftlerinin işareti öğrenilebilir")
    ap.add_argument("--maskeli-kolon", type=float, default=0.0,
                    help="§106 H90: maskeli kolon tahmini yardımcı kayıp ağırlığı (ör. 0.2); 0 = kapalı")
    ap.add_argument("--olcum-cik", type=int, default=0,
                    help="§110 ölçüm: 10 ısınma + N iterasyon sonra hız ve tepe bellek olcum.json'a, çık (0 = kapalı)")
    ap.add_argument("--kopya-yapi", default="",
                    help="§110 H101: çok kopyalı beyin yapısı (JSON; kontrol noktasına yazılır, araçlar modeli bundan kurar)")
    ap.add_argument("--olcek-plani", default="", help="§111: tools/olcek_yerlesim.py çıktısı (.json): u, büyüme sırası (kopya başına bakış "
                    "ölçeği); verilirse model baştan çok ölçekli girdi alır, büyümede sıradaki ölçekte kopya eklenir")
    ap.add_argument("--olcek-kapsam-kat", type=float, default=1.5, help="§111: boy > kat · u · (var olan en büyük k) olan insanlar eğitimde yok sayılır")
    ap.add_argument("--sifirdan-kopya", action="store_true", help="§111 (kullanıcı): büyümede yeni kopya sıfırdan (kopya 1'in ağırlıkları değil)")
    ap.add_argument("--buyume-dongu", action="store_true", help="§110 H101 Aşama 4: platoda kopya ekle (tavan içinde), her --budama-her "
                    "büyümede / tavanda budama turu; lr düşürmek yalnız ikisi de olmazsa")
    ap.add_argument("--dongu-ilk", type=int, default=32000, help="ilk büyüme / budama en erken bu adımda")
    ap.add_argument("--dongu-aralik", type=int, default=32000, help="iki olay arasında en az adım (yeni kola zaman; kullanıcı)")
    ap.add_argument("--dongu-pencere", type=int, default=3, help="plato: son bu kadar değerlendirmenin kayan ortalaması")
    ap.add_argument("--dongu-kural", default="ortalama", choices=["ortalama", "sabir"],
                    help="§111 kurtarma (#23): plato kuralı. ortalama (eski): kayan ortalama yeni rekor değilse — tek düşüş tetikler; "
                         "sabir: son --dongu-sabir değerlendirmede (son olaydan beri) yeni en iyi yoksa")
    ap.add_argument("--dongu-sabir", type=int, default=3, help="sabir kuralında beklenen değerlendirme sayısı")
    ap.add_argument("--dondur-en-iyi", action="store_true",
                    help="§111 kurtarma (#23, kullanıcı): her yapının en iyi EMA'sı saklanır (yapi_en_iyi.pt); büyümede o dondurulur "
                         "(yoksa o anki EMA). Her büyümede donan model buyume_K<K>.pt olarak da saklanır")
    ap.add_argument("--olcek-kapi", default="sigmoid", choices=["sigmoid", "kirp"],
                    help="§111 kurtarma (#22): YENİ çok ölçekli modelde ölçek grubu kapısı a = σ(z), z₀ = logit(a₀) (sigmoid) ya da eski "
                         "[0, 1] kırpma, 0'dan (kirp). Devamda yapı kontrol noktasından gelir")
    ap.add_argument("--olcek-kapi-a0", type=float, default=0.1, help="sigmoid kapının başlangıç değeri a₀")
    ap.add_argument("--budama-her", type=int, default=2, help="bu kadar büyümeden sonra platoda budama turu")
    ap.add_argument("--budama-bekle", type=int, default=32000, help="büyümeden sonra budamadan önce en az adım (kullanıcı)")
    ap.add_argument("--budama-esik", type=float, default=0.003, help="parça ortalamayla değişince val800 düşüşü bunun altındaysa sökülebilir")
    ap.add_argument("--budama-ince", type=int, default=8000, help="budamadan sonra ince ayar adımı (sonra tut / geri al)")
    ap.add_argument("--budama-kisa", type=int, default=200, help="önem ön elemesi: val800'ün ilk bu kadar görüntüsü")
    ap.add_argument("--dongu-test", default="", choices=["", "plato", "plato_geri"],
                    help="YALNIZ TEST (tests/test_110_dongu.py): plato hep var sayılır; plato_geri: budama ince ayar sonunda geri alınır")
    ap.add_argument("--budama-aday", type=int, default=4, help="ön elemeden en önemsiz bu kadar parça tam val800'de ölçülür")
    ap.add_argument("--olcum-deg", type=int, default=0, help="§110 tavan: --olcum-cik sonunda aynı süreçte bu kadar val800 görüntüsüyle "
                                                              "değerlendirme (bellek tepesi eğitim + değerlendirme)")
    ap.add_argument("--init-agirlik", default="model", choices=["model", "ema"],
                    help="§110: --init-from dosyasından hangi ağırlıklar (ema: last.pt'deki EMA = o adımda değerlendirilen model)")
    ap.add_argument("--kopya-sigma", type=float, default=0.3,
                    help="§110 H101: kopya anahtarlarının log-normal σ'sı (0 = anahtarsız kopya kontrolü)")
    ap.add_argument("--tavan-yoksay", action="store_true", help="§110: tavan denetimini atla (YALNIZ tools/tavan_h101.py ölçerken)")
    ap.add_argument("--buyut", type=int, default=0, help="§110 H101: başlangıç ağırlıklarından sonra bu kadar kopya ekle (kapı 0)")
    ap.add_argument("--dondur-eski", action="store_true", help="§110 H101 B2: büyümede en son eklenen dışındaki bütün kopyalar donar")
    ap.add_argument("--kontrol-noktasi", type=int, default=0,
                    help="§110 H101 A1: çekirdek döngüsünde k adımda bir kayıt, arası geri geçişte yeniden hesap (0 = kapalı)")
    ap.add_argument("--bf16-durum", action="store_true",
                    help="§110 H101 B1: geri yayılım için saklanan nöron durumları bf16 (ileri geçiş fp32)")
    ap.add_argument("--mikro-yigin", type=int, default=0,
                    help="§110 H101 A2: yığın bu kadar karoluk parçalarla geçer, gradyan birebir aynı (0 = kapalı)")
    ap.add_argument("--grad-birik", type=int, default=1,
                    help="§105 H89a: K yığın gradyan biriktirme (etkin yığın ×K); --iters güncelleme sayısıdır")
    ap.add_argument("--kirpma", type=float, default=5.0, help="§105 H89b: gradyan normu kırpma eşiği (eski 5)")
    ap.add_argument("--kirpma-grup", action="store_true", help="§105 H89b: α / çekirdek / kodlayıcı / başlık ayrı kırpılır")
    ap.add_argument("--pozitif-ema", type=float, default=0.0,
                    help="§105 H89c: odak kaybı pozitif sayısının üstel ortalamasına bölünür (ör. 0.99); 0 = yığının sayısı")
    ap.add_argument("--yalniz-yeni-kol", type=int, default=0,
                    help="§101: --init-from ile, ilk N iterasyonda yalnız başlangıçta olmayan (yeni) parametreler güncellenir")
    ap.add_argument("--lamina-girisi", action="store_true",
                    help="G8: kodlayıcı L1–L3'e de girdi verir (FlyWire'da eksik R→L sinapslarının vekili)")
    ap.add_argument("--init-bias", type=float, default=0.1,
                    help="G7: nöron dinlenme etkinliği (tonik salım); yüksek değer relu'nun kesmediği doğrusal bölge")
    ap.add_argument("--kodlayici-dogrusal", action="store_true", help="kodlayıcıda ReLU yok (mercek + fotoreseptör)")
    ap.add_argument("--merkez", action="store_true",
                    help="optik lob + merkez beyin modülü (2.781 nöron, ileri + geri besleme; günlük §41)")
    ap.add_argument("--head-hidden", type=int, default=64,
                    help="başlık gizli birim sayısı; 0 + --head-context none = doğrusal okuma (B5)")
    ap.add_argument("--bridge-drop", type=float, default=0.0, help="H16: eğitimde köprüyü karo bazında kapatma olasılığı")
    ap.add_argument("--channels", type=int, default=1, help="H14: nöron başına kanal d (1 = biyolojik)")
    ap.add_argument("--quality", action="store_true", help="H4: kalite dalı (skor = ısı × kalite)")
    ap.add_argument("--hard-neg", type=float, default=0.0, help="H5: zor negatif karo oranı (0 = kapalı)")
    ap.add_argument("--mine-every", type=int, default=1000, help="H5: kaç iterasyonda bir zor negatif toplanır")
    ap.add_argument("--mine-images", type=int, default=300, help="H5: her toplamada taranan train görüntüsü")
    ap.add_argument("--head-context", default="none", choices=["none", "hex7", "hex19", "hex7d", "hex19d"],
                    help="hex7: başlık kolonun 6 altıgen komşusunu da görür")
    ap.add_argument("--reg-mode", default="center", choices=["center", "box", "yakin"],
                    help="box: boyut/ofset kutunun içindeki bütün kolonlarda eğitilir (tepe komşu kolondan çıksa da doğru)")
    ap.add_argument("--final-splits", default="val,test",
                    help="eğitim sonunda tam değerlendirilecek kümeler; pilotlarda 'val' (test son modele saklanır)")
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--hours", type=float, default=0,
                    help="süre tabanlı eğitim: bu kadar saat EĞİTİM (değerlendirme hariç); --iters yok sayılır")
    ap.add_argument("--eval-minutes", type=float, default=0,
                    help="> 0 ise ara değerlendirme bu kadar dakikalık eğitimde bir (--eval-every yerine)")
    ap.add_argument("--batch", type=int, default=32, help="karo sayısı / iterasyon")
    ap.add_argument("--per-image", type=int, default=4, help="bir görüntüden kesilen karo")
    ap.add_argument("--pos-frac", type=float, default=0.7, help="insan içeren karo oranı (hedef)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-images", type=int, default=400, help="ara değerlendirmede val görüntü sayısı")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-haric", default="",
                    help="§104 H80: --init-from'da alınmayacak parametre adı önekleri, ör. encoder,to_photo,head,adapt_c")
    ap.add_argument("--faz-giris", type=int, default=0,
                    help="§104 H79: faz kodlu giriş, S faz (ör. 3: adım pencereleri {1–3}, {4–6}, {7–10}); taban + Δ_k, Δ sıfırdan")
    ap.add_argument("--init-from", default=None,
                    help="bu kontrol noktasının ağırlıklarıyla başla (ince ayar pilotu / eğitimi sürdürme); plan sıfırdan")
    ap.add_argument("--iki-lob", action="store_true",
                    help="H35: iki optik loblu konnektom (sağ + sol + merkez); sol göz aynalanmış karoyu görür")
    ap.add_argument("--gorus", default="A", choices=["A", "B"],
                    help="H35 görüş alanı: A iki göz de bütün karo, B her göz kendi yarısı + ortak şerit")
    ap.add_argument("--gorus-ortak", type=float, default=0.2, help="H35 B: ortak şeridin karo genişliğine oranı")
    ap.add_argument("--homeostaz", default="kapali", choices=["kapali", "hepsi", "uyaransiz_haric", "v2"],
                    help="H41b: ölü bant homeostazı (eşik + kazanç, gradyansız). hepsi: bütün ölü tipler; "
                         "uyaransiz_haric: hareket/renk/polarizasyon tipleri dışarıda (12 sa modelinde canlı olanlar hariç)")
    ap.add_argument("--uyku-her", type=int, default=500, help="H41b: kaç iterasyonda bir uyku evresi")
    ap.add_argument("--mikrosakkad", type=int, default=0, help="H51: titreşim genliği (px), eğitim + değerlendirme")
    ap.add_argument("--lamina-agirlik", action="store_true",
                    help="§71 H57: yön koruyan lamina girişi (L1–L3 altı bakışı öğrenilen ağırlıklarla toplar)")
    ap.add_argument("--mikrosakkad-gorus", action="store_true",
                    help="§71 hata #8: süperpozisyonla birlikte mikrosakkad (her adımda kaydırılmış 7 bakış). Verilmezse "
                         "süperpozisyon açıkken mikrosakkad uygulanmaz (eski davranış)")
    ap.add_argument("--yumusak", action="store_true", help="H52: tip başına keskinliği öğrenilen softplus aktarımı")
    ap.add_argument("--gurultu", type=float, default=0.0, help="H43: eğitimde gerilim gürültüsü σ")
    ap.add_argument("--yorulma", action="store_true", help="H40: sinaptik yorgunluk + nöron adaptasyonu (özdeşlik başı)")
    ap.add_argument("--sant", action="store_true", help="H42: iletkenlik tabanlı (şant) sinaps")
    ap.add_argument("--sant-e-inh", type=float, default=0.0, help="H42: baskılayıcı denge potansiyeli")
    ap.add_argument("--modulator", action="store_true", help="H45: içsel modülatör (DA/SER/OCT), özdeşlik başı")
    ap.add_argument("--superpozisyon", action="store_true", help="H44: nöral süperpozisyon girişi (6 bakış)")
    ap.add_argument("--stp", action="store_true", help="H53: işaretli kısa süreli plastisite (kolaylaşma/yorulma, tip başına)")
    ap.add_argument("--uyku-goruntu", type=int, default=20, help="H41b: uyku karoları için etiketsiz train görüntüsü")
    ap.add_argument("--homeo-ref", default="uzun12s_sinek", help="H41b-2: 'canlı mı' listesi için tek gözlü referans")
    ap.add_argument("--init-opt", action="store_true", help="--init-from ile iyileştiricinin (Adam) durumunu da al")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="§67: ağırlıkların üstel ortalaması (ör. 0.999); ara değerlendirme ve best.pt EMA modeliyle")
    ap.add_argument("--ema-ikisi", action="store_true", help="§67: EMA açıkken ham modeli de değerlendir (teşhis)")
    ap.add_argument("--plato", type=int, default=0,
                    help="§67: dinamik öğrenme oranı: ısınmadan sonra sabit lr; val bu kadar değerlendirme boyunca "
                         "iyileşmezse lr yarıya (0 = eski kosinüs planı)")
    ap.add_argument("--plato-min", type=float, default=0.0625,
                    help="§67: lr ölçeği bunun altına inince eğitim biter (varsayılan 1/16)")
    ap.add_argument("--plato-taban", type=float, default=0.0,
                    help="§75: > 0 ise plato yarılaması bu ölçekte durur ve eğitim plato yüzünden HİÇ erken bitmez "
                         "(süre --toplam-saat ile dolar); 0 = eski davranış (--plato-min'de durur)")
    ap.add_argument("--set-us", type=float, default=0.0,
                    help="§67 (H17): set dengeli örnekleme; görüntü ağırlığı = (setin görüntü sayısı)^-us "
                         "(0 = düzgün, 0.5 = karekök, 1 = her set eşit)")
    ap.add_argument("--toplam-saat", type=float, default=0,
                    help="§65: döngülü eğitimde (--lr-dongu-saat) toplam eğitim süresi sınırı (saat); 0 = süresiz")
    ap.add_argument("--lr-dongu-saat", type=float, default=0,
                    help="süresiz eğitim: öğrenme oranı her bu kadar saatte kosinüsle yeniden başlar; durdurulana kadar sürer")
    ap.add_argument("--ckpt-minutes", type=float, default=30, help="bu kadar dakikada bir last.pt kaydet")
    ap.add_argument("--eval-only", default=None, help="kontrol noktası yolu: sadece val + test değerlendir")
    return ap


def main(argv=None) -> int:
    ap = make_parser()
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
        for k in ("modality", "patch", "threshold", "steps", "reservoir", "bridge"):
            setattr(args, k, ck["args"][k])
        args.readout = ck["args"].get("readout", "relu")
        args.no_core = ck["args"].get("no_core", False)
        args.topology = ck["args"].get("topology", "fly")
        args.topology_seed = ck["args"].get("topology_seed", 0)
        args.head_context = ck["args"].get("head_context", "none")
        args.pad = ck["args"].get("pad", "zero")                   # --pad eklenmeden önceki modeller: zero
        model = build(args, device)
        model.load_state_dict(ck["model"])
        ch = model.cfg.in_channels
        res = {s: evaluate(model, list_images(args.modality, s), ch, device, pad_mode=args.pad)
               for s in ("val", "test")}
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    name = args.name or (f"{args.modality}_p{args.patch}_thr{args.threshold}"
                         f"{'_rezervuar' if args.reservoir else ''}{f'_kopru{args.bridge}' if args.bridge else ''}")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)

    if args.resume and (out / "last.pt").is_file():                     # §110 H101: değişken mimari kontrol noktasından
        _a = torch.load(out / "last.pt", map_location="cpu", weights_only=False)["args"]
        if _a.get("kopya_yapi"):
            args.kopya_yapi, args.buyut = _a["kopya_yapi"], 0
        del _a
    model = build(args, device)
    model.kn_adim = getattr(args, "kontrol_noktasi", 0)                # §110 A1 (işlevi değiştirmez; yapılandırmaya girmez)
    model.bf16_durum = getattr(args, "bf16_durum", False)              # §110 B1
    ch = model.cfg.in_channels
    params, opt = yeni_opt(model, args)
    start, best, train_sec0 = 0, -1.0, 0.0
    if args.init_from and not (args.resume and (out / "last.pt").is_file()):
        ck0 = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if Path(ck0["config"]["processed_dir"]).name != Path(model.cfg.processed_dir).name:
            # başka konnektom (ör. sağ lob → iki lob): parametreler hücre tipi / tip çifti / özellik ADLARIYLA taşınır
            from flybrain.connectome import Connectome
            from flybrain.transfer import transfer_by_names
            src = build(argparse.Namespace(**ck0["args"]), torch.device("cpu"))
            src.load_state_dict(ck0["model"])
            rep = transfer_by_names(model, src.to(device), Connectome.load(model.cfg.processed_dir),
                                    Connectome.load(src.cfg.processed_dir))
            log(f"  adla aktarım ({Path(src.cfg.processed_dir).name} → {Path(model.cfg.processed_dir).name}): {rep}")
            del src
            args.init_opt = False                                             # iyileştirici durumu taşınamaz
        else:
            for note in load_init(model, args.init_from,
                                  tuple(x for x in getattr(args, "init_haric", "").split(",") if x),
                                  getattr(args, "init_agirlik", "model")):
                log(f"  başlangıç ağırlıkları: {note}")
        if args.init_opt:
            try:
                opt.load_state_dict(torch.load(args.init_from, map_location="cpu", weights_only=False)["opt"])
                log("  iyileştirici durumu da alındı")
            except (ValueError, KeyError) as e:
                log(f"  iyileştirici durumu alınamadı ({e}); sıfırdan")
        log(f"başlangıç: {args.init_from}")
    eski_adlar = set()                                                    # §101 --yalniz-yeni-kol
    if args.init_from and getattr(args, "yalniz_yeni_kol", 0) > 0:
        _ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        _src = _ck["model"] if "model" in _ck else _ck["parametreler"]
        eski_adlar = {n for n, p_ in model.named_parameters() if n in _src and _src[n].shape == p_.shape}
        log(f"  ilk {args.yalniz_yeni_kol} it yalnız yeni parametreler: "
            f"{sorted(n for n, _ in model.named_parameters() if n not in eski_adlar)}")
        del _ck, _src
    if getattr(args, "buyut", 0) > 0 and not (args.resume and (out / "last.pt").is_file()):   # §110 H101 tek büyüme
        import pandas as pd
        from flybrain.buyume import KopyaBeyin, Yapi
        if not isinstance(model, KopyaBeyin):
            model = KopyaBeyin(model, Yapi(K=1, sigma=getattr(args, "kopya_sigma", 0.3)),
                               pd.read_csv(Path(model.cfg.processed_dir) / "nodes.csv", low_memory=False))
        K0 = model.yapi.K
        for _ in range(args.buyut):
            model.kopya_ekle()
        if getattr(args, "dondur_eski", False):                          # B2: eski kopyalar donar, yalnız EN SON eklenen öğrenir
            # (18.11 düzeltmesi: eskiden yalnız büyümeden önceki kopyalar donuyordu → --buyut 2'de iki yeni kopya birden eğitiliyordu;
            #  tavanın "yalnız yeni" kipi K ≥ 3'te bu yüzden daha ağır yapıyı ölçtü. --buyut 1'de sonuç aynı.)
            model.yapi.dondurulmus = sorted(set(model.yapi.dondurulmus) | set(range(1, model.yapi.K)))
            model.kurulum()
        args.kopya_yapi = model.yapi.json()
        model.kn_adim = getattr(args, "kontrol_noktasi", 0)
        model.bf16_durum = getattr(args, "bf16_durum", False)
        params, opt = yeni_opt(model, args)
        log(f"  büyüme: {K0} → {model.yapi.K} kopya, donuk {model.yapi.dondurulmus}; eğitilen parametre "
            f"{sum(p.numel() for p in params):,}; yapı {args.kopya_yapi}")
    plan = None
    if getattr(args, "olcek_plani", ""):                                 # §111 çok ölçek
        plan = json.loads(Path(args.olcek_plani).read_text(encoding="utf-8"))
        gor = sorted({int(k) for k in plan["buyume_sirasi"]} - {1})
        from flybrain.buyume import KopyaBeyin, Yapi
        if not isinstance(model, KopyaBeyin):                          # baştan (devamda yapı kontrol noktasından kurulmuştur)
            import pandas as pd
            model = KopyaBeyin(model, Yapi(K=1, sigma=getattr(args, "kopya_sigma", 0.3), gorunum=gor,
                                           kapi_tur=getattr(args, "olcek_kapi", "kirp"), kapi_a0=getattr(args, "olcek_kapi_a0", 0.1)),
                               pd.read_csv(Path(model.cfg.processed_dir) / "nodes.csv", low_memory=False))
            args.kopya_yapi = model.yapi.json()
            model.kn_adim = getattr(args, "kontrol_noktasi", 0)
            model.bf16_durum = getattr(args, "bf16_durum", False)
            params, opt = yeni_opt(model, args)
        if [int(k) for k in model.yapi.gorunum] != gor:
            raise SystemExit(f"§111: modelin görünümleri {model.yapi.gorunum} ≠ plan {gor}")
        log(f"  §111 çok ölçek: plan {args.olcek_plani} (u {plan['u']} px, büyüme sırası {plan['buyume_sirasi']}), görünümler {gor}, "
            f"yapı {model.yapi.json()}")
    kapsam_f = out / "olcek_kapsam.json"

    def kapsam_yaz():
        if plan is not None:
            kmax = max(model.yapi.olcek_of(c) for c in range(1, model.yapi.K + 1))
            kapsam_f.write_text(json.dumps({"kmax": kmax}), encoding="utf-8")
    kapsam_yaz()
    tavan_denetle(model, args, log)                                      # §110 Aşama 2: K > 1 ise tavan dosyasına uymalı
    if args.resume and (out / "last.pt").is_file():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        else:                                                           # §111 kurtarma aracı iyileştirici durumunu siler (yapı değişti)
            log("devam: kontrol noktasında iyileştirici durumu yok → sıfırdan")
        start, best, train_sec0 = ck["iter"], ck["best"], ck.get("train_sec", 0.0)
        log(f"devam: iterasyon {start}, eğitim süresi {train_sec0 / 3600:.2f} sa, en iyi val mAP50 {best:.4f}")
    ema, lr_scale, bad, stop_flag = None, 1.0, 0, [False]
    # §110 H101 Aşama 4: büyüme döngüsü durumu (kontrol noktasına yazılır; kesintide kaldığı yerden)
    dd = {"hist": [], "son_olay": 0, "son_buyume": None, "buyume_sayisi": 0, "isinma_bas": 0, "budama": None,
          "yapi_en_iyi": None, "hemen_buyu": False}                      # §111 kurtarma: yapının en iyisi; kurtarma aracı → ilk adımda büyü
    if args.ema > 0:                                                     # §67: EMA modeli (başlangıçta modelin kopyası)
        import copy
        ema = copy.deepcopy(model).eval()
        for q in ema.parameters():
            q.requires_grad_(False)
    if args.resume and (out / "last.pt").is_file():
        ckr = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if ema is not None and "ema" in ckr:
            ema.load_state_dict(ckr["ema"])
        lr_scale, bad = ckr.get("lr_olcek", 1.0), ckr.get("plato_kotu", 0)
        if ckr.get("dongu"):
            dd.update(ckr["dongu"])
        del ckr
    ema_pairs = list(zip(ema.parameters(), model.parameters())) if ema is not None else []
    st = lambda: dict(ema=ema.state_dict() if ema is not None else None, lr_olcek=lr_scale, plato_kotu=bad, dongu=dd)

    # ------------------------------------------------------------------ §110 H101 Aşama 4: büyüme döngüsü (plan 110_A4_plani.md)
    def olay(ad_, skor_=None, **ayr):
        from flybrain.buyume import KopyaBeyin
        kb_ = isinstance(model, KopyaBeyin)
        yeni_ = not (out / "olaylar.csv").is_file()
        with (out / "olaylar.csv").open("a", encoding="utf-8", newline="") as f_:
            w_ = csv.writer(f_)
            if yeni_:
                w_.writerow(["zaman", "iter", "olay", "K", "val800", "yapi", "ayrinti"])
            w_.writerow([time.strftime("%d.%m %H:%M"), it, ad_, model.yapi.K if kb_ else 1, "" if skor_ is None else f"{skor_:.4f}",
                         model.yapi.json() if kb_ else "", json.dumps(ayr, ensure_ascii=False)])
        log(f"  DÖNGÜ {ad_} (it {it}, K {model.yapi.K if kb_ else 1}" + ("" if skor_ is None else f", val800 {skor_:.4f}") + ") "
            + json.dumps(ayr, ensure_ascii=False)[:400])

    def _yeniden_kur():
        """Yapı değişince: çalışma seçenekleri, iyileştirici (yeni parametreler), EMA (değerlendirilen model = şimdiki), ısınma."""
        nonlocal params, opt, ema, ema_pairs
        model.kn_adim = getattr(args, "kontrol_noktasi", 0)
        model.bf16_durum = getattr(args, "bf16_durum", False)
        args.kopya_yapi = model.yapi.json()
        params, opt = yeni_opt(model, args)
        if args.ema > 0:
            import copy as _cp
            ema = _cp.deepcopy(model).eval()
            for q_ in ema.parameters():
                q_.requires_grad_(False)
            ema_pairs = list(zip(ema.parameters(), model.parameters()))
        dd["isinma_bas"] = it
        dd["yapi_en_iyi"] = None                                         # §111 kurtarma: yeni yapının en iyisi baştan

    def _ema_modele():
        """Dondurulacak / budanacak ağırlıklar değerlendirilen (EMA) ağırlıklar olsun (Aşama 3 dallanmasıyla aynı)."""
        if ema is not None:
            model.load_state_dict(ema.state_dict())

    def _tavan(K_, don_, kopru_, olcek_=False):
        if not TAVAN_DOSYA.is_file():
            return f"{TAVAN_DOSYA} yok"
        return tavan_kontrol(K_, don_, args, json.loads(TAVAN_DOSYA.read_text(encoding="utf-8")), EVAL_CHUNK, kopru_, olcek_)

    def buyu(skor_) -> bool:
        nonlocal model
        import pandas as pd
        from flybrain.buyume import KopyaBeyin, Yapi
        kb_ = isinstance(model, KopyaBeyin)
        K_ = model.yapi.K if kb_ else 1
        sorun_ = _tavan(K_ + 1, list(range(1, K_ + 1)), bool(model.yapi.sokulen) if kb_ else False, plan is not None)
        if not sorun_ and plan is not None and K_ >= len(plan["buyume_sirasi"]):
            sorun_ = f"§111 yerleşim planı {len(plan['buyume_sirasi'])} kopyada bitti"
        if sorun_:
            olay("buyume_yok", skor_, neden=sorun_)
            return False
        donan_ = {"kaynak": "o anki EMA"}
        yd_ = out / "yapi_en_iyi.pt"
        if getattr(args, "dondur_en_iyi", False) and dd.get("yapi_en_iyi") and yd_.is_file():   # §111 kurtarma (#23, kullanıcı)
            ck_y = torch.load(yd_, map_location="cpu", weights_only=False)
            if ck_y.get("yapi", "") == (model.yapi.json() if kb_ else ""):
                model.load_state_dict(ck_y["model"])
                if ema is not None:
                    ema.load_state_dict(ck_y["model"])
                donan_ = {"kaynak": "yapının en iyisi", "it": ck_y["iter"], "val800": round(ck_y["skor"], 4)}
            else:
                _ema_modele()
                donan_["not"] = "yapi_en_iyi.pt başka yapıya ait"
            del ck_y
        else:
            _ema_modele()
        if getattr(args, "dondur_en_iyi", False):                       # her büyümede donan model (aşama aşama tam val için)
            import copy as _cp3
            a_s = _cp3.copy(args)
            a_s.kopya_yapi = model.yapi.json() if kb_ else ""
            save(out / f"buyume_K{K_}.pt", model, None, it, best, a_s, train_sec(), ema_agirlik=True, donan=donan_)
        if not kb_:
            model = KopyaBeyin(model, Yapi(K=1, sigma=getattr(args, "kopya_sigma", 0.3)),
                               pd.read_csv(Path(model.cfg.processed_dir) / "nodes.csv", low_memory=False))
        k_yeni = int(plan["buyume_sirasi"][K_]) if plan is not None else 1    # §111: yerleşim sırasındaki bakış ölçeği
        yeni_m = None
        if getattr(args, "sifirdan_kopya", False):                     # §111 (kullanıcı): yeni kopya sıfırdan
            import copy as _cp2
            a_ = _cp2.copy(args)
            a_.kopya_yapi = ""
            yeni_m = build(a_, device)
        model.kopya_ekle(olcek=k_yeni, yeni=yeni_m)                       # kapı 0 → çıktı değişmez
        model.yapi.dondurulmus = list(range(1, model.yapi.K))            # yalnız en yeni kopya eğitilir (kullanıcı)
        model.kurulum()
        _yeniden_kur()
        dd.update(son_olay=it, son_buyume=it, hist=[], buyume_sayisi=dd["buyume_sayisi"] + 1)
        kapsam_yaz()
        dd["hemen_buyu"] = False
        olay("buyume", skor_, egitilen=sum(p_.numel() for p_ in params), donuk=model.yapi.dondurulmus,
             olcek=model.yapi.olcek_of(model.yapi.K), sifirdan=yeni_m is not None, donan=donan_,
             kapilar=[(c_, t_, round(v_, 4)) for c_, t_, v_ in model.kapi_degerleri()])
        save(out / "last.pt", model, opt, it, best, args, train_sec(), **st())
        return True

    def buda(skor_) -> bool:
        """Budama turu (109 §5.6, kullanıcı 18.11): sökülebilir her parça ortalamayla değiştirilip önce kısa kümede (val800'ün ilk n'i), en
        önemsiz --budama-aday tanesi tam val800'de ölçülür; düşüşü eşiğin altındaki en önemsiz parça sökülür + köprülenir; ince ayar sonunda
        düşüş eşiği aşarsa geri alınır (budama_sonu)."""
        from flybrain.buyume import BOLGE_ADLARI, KopyaBeyin
        if not isinstance(model, KopyaBeyin) or model.yapi.K < 2:
            return False
        adaylar_ = model.sokulebilir()
        if not adaylar_:
            olay("budama_yok", skor_, neden="sökülebilir parça yok")
            return False
        t_b = time.time()
        m_ev = ema if ema is not None else model
        if ema is not None:
            with torch.no_grad():
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        m_ev.eval()
        kisa_ = val_sub[:args.budama_kisa]
        m_ev.ortalama_kaydi_ac()
        r0k = evaluate(m_ev, kisa_, ch, device, pad_mode=args.pad)["mAP50"]
        ort_ = m_ev.ortalama_kaydi_kapat()
        ad_ = lambda q: f"{BOLGE_ADLARI[q[0]]}{q[1]}"
        kisa = {}
        for p_ in adaylar_:
            m_ev.ablasyon_kur(*p_, ort_)
            kisa[p_] = r0k - evaluate(m_ev, kisa_, ch, device, pad_mode=args.pad)["mAP50"]
        m_ev.ablasyon_kaldir()
        tam = {}
        for p_ in sorted(adaylar_, key=lambda q: kisa[q])[:args.budama_aday]:
            m_ev.ablasyon_kur(*p_, ort_)
            tam[p_] = skor_ - evaluate(m_ev, val_sub, ch, device, pad_mode=args.pad)["mAP50"]
        m_ev.ablasyon_kaldir()
        if ema is not None:
            ema.eval()
        en_ = min(tam, key=tam.get)
        ayr = dict(kisa={ad_(q): round(v, 4) for q, v in sorted(kisa.items(), key=lambda kv: kv[1])},
                   tam={ad_(q): round(v, 4) for q, v in tam.items()}, olcum_dk=round((time.time() - t_b) / 60, 1))
        if tam[en_] >= args.budama_esik:
            olay("budama_yok", skor_, neden=f"en önemsiz {ad_(en_)} düşüşü {tam[en_]:.4f} ≥ eşik {args.budama_esik}", **ayr)
            return False
        sorun_ = _tavan(model.yapi.K, model.yapi.dondurulmus, True)
        if sorun_:
            olay("budama_yok", skor_, neden=f"köprülü yapı tavana uymuyor: {sorun_}", **ayr)
            return False
        _ema_modele()
        dosya_ = out / "budama_oncesi.pt"
        torch.save({"model": model.state_dict(), "yapi": model.yapi.json(), "iter": it}, dosya_)
        model.parca_sok(*en_)
        _yeniden_kur()
        dd.update(son_olay=it, hist=[], buyume_sayisi=0,
                  budama={"bas": it, "skor0": skor_, "parca": list(en_), "dosya": str(dosya_)})
        olay("budama", skor_, parca=ad_(en_), dusus=round(tam[en_], 4), kopru=len(model.kopruler), **ayr)
        save(out / "last.pt", model, opt, it, best, args, train_sec(), **st())
        return True

    def budama_sonu(skor_):
        from flybrain.buyume import BOLGE_ADLARI, Yapi
        b_ = dd["budama"]
        kayip_ = b_["skor0"] - skor_
        pad_ = f"{BOLGE_ADLARI[b_['parca'][0]]}{b_['parca'][1]}"
        if kayip_ > args.budama_esik or getattr(args, "dongu_test", "") == "plato_geri":
            ck_ = torch.load(b_["dosya"], map_location="cpu", weights_only=False)
            model.yapi = Yapi.oku(ck_["yapi"])
            model.kurulum()
            model.load_state_dict(ck_["model"])
            _yeniden_kur()
            olay("budama_geri_alindi", skor_, parca=pad_, kayip=round(kayip_, 4))
        else:
            olay("budama_kaldi", skor_, parca=pad_, kayip=round(kayip_, 4))
        dd.update(budama=None, son_olay=it, hist=[])
        save(out / "last.pt", model, opt, it, best, args, train_sec(), **st())

    def dongu_adimi(skor_):
        """Her ara değerlendirmeden sonra: bekleyen budama ince ayarı bittiyse karar; değilse plato (son --dongu-pencere değerlendirmenin
        kayan ortalaması öncekilerin en iyisini geçmiyor; olaylar arası ≥ --dongu-aralik, ilk olay ≥ --dongu-ilk) → büyüme / budama / lr yarı."""
        nonlocal lr_scale
        from flybrain.buyume import KopyaBeyin
        dd["hist"].append(skor_)
        if dd["budama"] is not None:
            if it - dd["budama"]["bas"] >= args.budama_ince:
                budama_sonu(skor_)
            return
        h_, w_ = dd["hist"], args.dongu_pencere
        if it < args.dongu_ilk or it - dd["son_olay"] < args.dongu_aralik:
            return
        if getattr(args, "dongu_kural", "ortalama") == "sabir":            # §111 kurtarma (#23): tek düşüş tetiklemez
            P_ = args.dongu_sabir
            if len(h_) < P_ + 1:
                return
            if max(h_[-P_:]) > max(h_[:-P_]) and not getattr(args, "dongu_test", ""):
                return
            ayr_ = dict(kural=f"sabir {P_}", en_iyi=round(max(h_), 4), en_iyi_once=len(h_) - 1 - h_.index(max(h_)),
                        son=[round(x, 4) for x in h_[-P_:]])
        else:
            if len(h_) < w_ + 1:
                return
            ma_ = [sum(h_[i - w_ + 1:i + 1]) / w_ for i in range(w_ - 1, len(h_))]
            if ma_[-1] > max(ma_[:-1]) and not getattr(args, "dongu_test", ""):
                return
            ayr_ = dict(kayan_ort=[round(x, 4) for x in ma_[-3:]])
        K_ = model.yapi.K if isinstance(model, KopyaBeyin) else 1
        zaman_ = dd["buyume_sayisi"] >= args.budama_her and plan is None
        olay("plato", skor_, budama_zamani=zaman_, **ayr_)
        if not zaman_ and buyu(skor_):
            return
        if plan is None and K_ >= 2 and (dd["son_buyume"] is None or it - dd["son_buyume"] >= args.budama_bekle) and buda(skor_):
            return                                                      # §111 (kullanıcı): çok ölçekte eğitim sırasında budama yok
        if zaman_ and buyu(skor_):
            return
        taban_ = getattr(args, "plato_taban", 0.0)
        lr_scale = max(lr_scale * 0.5, taban_) if taban_ > 0 else lr_scale * 0.5
        dd.update(son_olay=it, hist=[])
        olay("lr_yarim", skor_, lr_olcek=lr_scale)
    if args.lr_dongu_saat > 0:                                           # süresiz eğitim: döngü uzunluğu = hours
        args.hours = args.lr_dongu_saat
    if args.hours > 0:
        args.iters = 10 ** 12                                            # durma koşulu süre
    (out / "config.json").write_text(json.dumps({"args": vars(args), "model": model.cfg.to_dict(),
                                                 "parametreler": model.n_parameters(), "cihaz": str(device)},
                                                ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"{name}: {model.n_parameters()}  cihaz {device}  göz {model.eye.height}x{model.eye.width} px")

    train_imgs = list_images(args.modality, "train")
    etiketsiz = set()
    if getattr(args, "ogretmen", ""):                                # §105 H88: öğretmen dosyasındaki etiketsiz kareler de
        etiketsiz = {ROOT / x for x in torch.load(args.ogretmen, weights_only=False)["etiketsiz"]}
        train_imgs = train_imgs + sorted(etiketsiz)
        log(f"öğretmen {args.ogretmen}: + {len(etiketsiz)} etiketsiz kare, damıtma λ {args.kd_lambda}")
    val_imgs = list_images(args.modality, "val")
    val_sub = random.Random(0).sample(val_imgs, min(args.eval_images, len(val_imgs)))
    tiler = Tiler(model.eye)
    tb = TargetBuilder(model.eye, reg_mode=args.reg_mode, quality=args.quality)
    scale_aug = tuple(float(v) for v in args.scale_aug.split(",")) if args.scale_aug else None
    hard_pool = str(out / "zor_negatif.pt") if args.hard_neg > 0 else None
    ds = TileDataset(train_imgs, ch, (model.eye.height, model.eye.width),
                     (tiler.ry, tiler.rx, tiler.rh, tiler.rw), args.per_image, args.pos_frac, args.seed,
                     args.pad, targets=(tb if model.n_eyes == 1 else BilateralTargets(
                         tb, model.eye.width, None if model.eye_visible is None
                         else model.eye_visible[:model.n_eye_columns].cpu())),
                     scale_aug=scale_aug, size_balance=args.size_balance,
                     photo_aug=args.photo_aug, hard_pool=hard_pool, hard_frac=args.hard_neg,
                     olcek_duzey=[tuple(float(v) for v in x.split(":")) for x in args.olcek_duzey.split(",") if x]
                     if getattr(args, "olcek_duzey", "") else None,
                     tatli=tuple(float(v) for v in args.tatli.split(",")) if getattr(args, "tatli", "") else None,
                     ust_kural=getattr(args, "ust_kural", "yoksay"),
                     kopya_p=getattr(args, "kopya", 0.0), kopya_setler_arasi=getattr(args, "kopya_setler_arasi", False),
                     ogretmen=getattr(args, "ogretmen", "") or None, kd_min_skor=getattr(args, "kd_min_skor", 0.0),
                     olcekler=[int(k) for k in model.yapi.gorunum] if plan is not None else None,
                     kapsam_dosya=str(kapsam_f) if plan is not None else None,
                     olcek_u=float(plan["u"]) if plan is not None else 16.0, kapsam_kat=getattr(args, "olcek_kapsam_kat", 1.5))
    sampler = None
    if args.set_us > 0:                                                  # §67 (H17): set dengeli örnekleme
        from collections import Counter
        cnt = Counter(dataset_of(q) for q in train_imgs)
        wts = torch.tensor([cnt[dataset_of(q)] ** (-args.set_us) for q in train_imgs], dtype=torch.double)
        sampler = torch.utils.data.WeightedRandomSampler(wts, num_samples=len(train_imgs), replacement=True,
                                                         generator=torch.Generator().manual_seed(args.seed))
        tot = sum(c ** (1 - args.set_us) for c in cnt.values())
        log(f"set dengeli örnekleme (us {args.set_us}): "
            + ", ".join(f"{k} %{100 * cnt[k] ** (1 - args.set_us) / tot:.0f}" for k in sorted(cnt)))
    loader_kw = dict(batch_size=max(1, args.batch // args.per_image), shuffle=sampler is None, sampler=sampler,
                     collate_fn=collate, num_workers=args.workers, drop_last=True, pin_memory=device.type == "cuda")
    if args.workers > 0:
        # Kalıcı işçiler: Windows'ta her epoch işçileri yeniden başlatmak ~10 sn sürüyordu. Rastgelelik
        # işçi başına üreteçten geldiği için her epoch yine farklı karolar kesilir.
        loader_kw.update(persistent_workers=True, prefetch_factor=4)
    loader = torch.utils.data.DataLoader(ds, **loader_kw)
    log(f"train {len(train_imgs)} görüntü, val {len(val_imgs)} (ara değerlendirme {len(val_sub)})")

    log_path = out / "log.csv"
    new_log = not (args.resume and log_path.is_file())
    logf = log_path.open("w" if new_log else "a", newline="", encoding="utf-8")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["iter", "lr", "loss", "heat", "offset", "size", "val_mAP50", "sn", "val_ham"])

    homeo = None
    if args.homeostaz != "kapali":                                        # H41b (§62): ölü bant homeostazı
        homeo = setup_homeostasis(model, args, out, device)
    keep_awake()
    it, t0 = start, time.time()
    t_win, it_win, t_ckpt = t0, it, t0
    eval_spent = 0.0                                                     # değerlendirme/kayıt süresi (eğitim sayılmaz)
    train_sec = lambda: train_sec0 + (time.time() - t0) - eval_spent
    gn_kayit = []                                                        # §111 kurtarma: en yeni kopyanın gradyan normu (100 adımda bir)
    if getattr(args, "buyume_dongu", False) and dd.get("hemen_buyu"):    # §111 kurtarma aracı: devamın ilk adımında büyü
        log("  §111 kurtarma: kontrol noktası 'hemen büyü' istiyor → plan sırasındaki ölçekte kopya ekleniyor")
        if not buyu(None):
            dd["hemen_buyu"] = False
    last_eval_sec = train_sec0
    use_prog = args.hours > 0
    run_sum, run_n = torch.zeros(4, device=device), 0
    birik, pos_ema = 0, None                                             # §105 H89
    adim_rng = random.Random(args.seed + 1060)                           # §106 H85
    kirp_gruplar = None
    if getattr(args, "kirpma_grup", False):                              # α · diğer çekirdek · kodlayıcı · başlık
        adl = dict(model.named_parameters())
        sec = lambda f: [p_ for n_, p_ in adl.items() if p_.requires_grad and f(n_)]
        kod = lambda n_: n_.startswith(("encoder", "to_photo", "adapt_c", "faz_delta", "bridge"))
        bas = lambda n_: n_.startswith("head")
        kirp_gruplar = [g_ for g_ in (sec(lambda n_: n_ == "alpha_raw"), sec(kod), sec(bas),
                                      sec(lambda n_: n_ != "alpha_raw" and not kod(n_) and not bas(n_))) if g_]
    model.train()
    finished = lambda: it >= args.iters or (use_prog and args.lr_dongu_saat <= 0
                                            and progress(it, train_sec(), args) >= 1.0)         or (getattr(args, "toplam_saat", 0) > 0 and train_sec() >= args.toplam_saat * 3600) or stop_flag[0]
    while not finished():
        for item in loader:
            tiles, boxes, tg = item[0], item[1], item[2]
            soft = item[3] if len(item) > 3 else None                  # §105 H88
            if finished():
                break
            if getattr(args, "buyume_dongu", False):                    # §110 Aşama 4: her yapı değişikliğinden sonra yeniden ısınma
                lr_now = args.lr * min(1.0, (it - dd["isinma_bas"] + 1) / max(1, args.warmup)) * lr_scale
            elif args.plato > 0:                                       # §67: ısınma + sabit × plato ölçeği
                lr_now = (args.lr * (it + 1) / args.warmup if it < args.warmup else args.lr) * lr_scale
            else:
                lr_now = lr_at(it, args, progress(it, train_sec(), args) if use_prog else None)
            for g in opt.param_groups:
                g["lr"] = lr_now * g.get("mult", 1.0)
            nb = dict(device=device, non_blocking=True)
            if getattr(args, "rastgele_adim", ""):                     # §106 H85: yığın başına T
                lo_, hi_ = (int(x) for x in args.rastgele_adim.split(","))
                model.adim_override = adim_rng.randint(lo_, hi_)
            if getattr(args, "vekil_gradyan", 0) > 0:                  # §103 H84: son %20'de γ → 0 (yanlı gradyanı temizle)
                model.vekil_carpan = 1.0 if it < 0.8 * args.iters else 0.0
            K_ = max(1, getattr(args, "grad_birik", 1))
            if birik == 0:
                opt.zero_grad(set_to_none=True)
            L, pos_ema = ileri_geri(model, tiles, tg, soft, args, nb, pos_ema, K_)   # §110 A2: mikro yığın seçeneği
            birik += 1
            if birik < K_:
                continue
            birik = 0
            if eski_adlar and it < args.yalniz_yeni_kol:                 # §101: önce yalnız yeni kol öğrenir
                for n_, p_ in model.named_parameters():
                    if n_ in eski_adlar:
                        p_.grad = None
            if kirp_gruplar:                                           # §105 H89b: grup başına kırpma
                for grp in kirp_gruplar:
                    torch.nn.utils.clip_grad_norm_(grp, getattr(args, "kirpma", 5.0))
            else:
                torch.nn.utils.clip_grad_norm_(params, getattr(args, "kirpma", 5.0))
            opt.step()
            model.adim_override = None                                 # §106 H85: değerlendirme hep --steps ile
            if ema_pairs:                                              # §67: EMA ← d·EMA + (1 − d)·model
                with torch.no_grad():
                    torch._foreach_mul_([e for e, _ in ema_pairs], args.ema)
                    torch._foreach_add_([e for e, _ in ema_pairs], [m_.detach() for _, m_ in ema_pairs],
                                        alpha=1 - args.ema)
            it += 1
            if getattr(args, "olcum_cik", 0) > 0:                       # §110 ölçüm: ısınmadan sonra hız, sonunda bellek → çık
                if it - start == 10:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    olc_t0 = time.time()
                if it - start >= args.olcum_cik + 10:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    sn = (time.time() - olc_t0) / args.olcum_cik
                    tepe_egitim = torch.cuda.max_memory_reserved() / 2 ** 30 if device.type == "cuda" else None
                    deg_ek = {}
                    if getattr(args, "olcum_deg", 0) > 0:               # §110 tavan: değerlendirme AYNI süreçte, eğitim belleği tutulurken
                        t_d = time.time()
                        if ema is not None:
                            with torch.no_grad():
                                for be, bm in zip(ema.buffers(), model.buffers()):
                                    be.copy_(bm)
                            r_d = evaluate(ema, val_sub[:args.olcum_deg], ch, device, pad_mode=args.pad)
                        else:
                            r_d = evaluate(model, val_sub[:args.olcum_deg], ch, device, pad_mode=args.pad)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        deg_ek = {"deg_goruntu": args.olcum_deg, "deg_sn": round(time.time() - t_d, 1), "deg_mAP50": r_d["mAP50"],
                                  "deg_chunk": EVAL_CHUNK}
                    olc = {"it_s": 1 / sn, "sn_it": sn, "olcum_it": args.olcum_cik, "yigin": args.batch, **deg_ek,
                           "mikro_yigin": getattr(args, "mikro_yigin", 0), "kontrol_noktasi": getattr(args, "kontrol_noktasi", 0),
                           "bf16_durum": getattr(args, "bf16_durum", False), "kopya_yapi": getattr(args, "kopya_yapi", ""),
                           "max_reserved_gb": tepe_egitim,
                           "max_reserved_toplam_gb": torch.cuda.max_memory_reserved() / 2 ** 30 if device.type == "cuda" else None,
                           "max_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None}
                    (out / "olcum.json").write_text(json.dumps(olc, ensure_ascii=False, indent=1), encoding="utf-8")
                    log(f"ölçüm: {olc}")
                    return 0
            # Kayıplar GPU'da biriktirilir; her iterasyonda .item()/isfinite ile GPU'yu beklemek CPU ile GPU'nun
            # üst üste çalışmasını engelliyordu. NaN kontrolü 100 iterasyonda bir yapılır.
            run_sum += torch.stack([L["total"].detach(), L["heat"], L["offset"], L["size"]])
            run_n += 1

            if ((it % 100 == 0 or (args.eval_every > 0 and it % args.eval_every == 0))          # §111 kurtarma (#22)
                    and getattr(model, "kopyalar", None) is not None and model.yapi.K > 1):
                with torch.no_grad():
                    g2_ = [p_.grad.float().pow(2).sum() for p_ in model.kopyalar[-1].parameters() if p_.grad is not None]
                    gn_kayit.append(float(torch.stack(g2_).sum().sqrt()) if g2_ else 0.0)
            if it % 100 == 0:
                m = (run_sum / run_n).tolist()
                run_sum.zero_()
                run_n = 0
                now = time.time()
                speed = (it - it_win) / (now - t_win)                    # son pencerenin hızı (başlangıç hariç)
                t_win, it_win = now, it
                if not all(math.isfinite(x) for x in m):
                    if not (out / "last.pt").is_file():
                        sys.exit(f"! iterasyon {it}: kayıp NaN/sonsuz ve geri dönülecek kontrol noktası yok")
                    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
                    model.load_state_dict(ck["model"])
                    opt.load_state_dict(ck["opt"])
                    log(f"! iterasyon {it}: kayıp NaN/sonsuz → son kontrol noktasına (it {ck['iter']}) dönüldü")
                    continue
                if use_prog and args.lr_dongu_saat > 0:
                    left = f"döngü {int(progress(it, train_sec(), args)) + 1}, süresiz ({train_sec() / 3600:.1f} sa)"
                    total = "∞"
                elif use_prog:
                    left = f"kalan ~{(args.hours * 3600 - train_sec()) / 3600:.1f} sa (süre tabanlı)"
                    total = "∞"
                else:
                    left = f"kalan ~{(args.iters - it) / speed / 3600:.1f} sa"
                    total = str(args.iters)
                log(f"it {it}/{total}  kayıp {m[0]:.3f} (ısı {m[1]:.3f}, ofset {m[2]:.3f}, boyut {m[3]:.3f})"
                    f"  lr {lr_now:.2e}  {speed:.1f} it/s ({speed * args.batch:.0f} karo/sn)  {left}")
                logw.writerow([it, f"{lr_now:.3e}", *[f"{x:.4f}" for x in m], "", round(now - t0)])
                logf.flush()
                if now - t_ckpt > args.ckpt_minutes * 60:                # uzun eğitimde zamanlı kontrol noktası
                    t_s = time.time()
                    save(out / "last.pt", model, opt, it, best, args, train_sec(), **st())
                    eval_spent += time.time() - t_s
                    t_ckpt = now
            if homeo is not None and it % args.uyku_her == 0:              # H41b: uyku evresi (gradyansız)
                t_h = time.time()
                if "v2" in homeo:                                       # §71 H41c
                    from flybrain.homeostasis import homeo_step_v2, type_stats
                    P, mr, sr = type_stats(model, homeo["tiles"])
                    rep = homeo_step_v2(model, homeo["v2"], P, mr, sr)
                else:
                    from flybrain.homeostasis import homeo_step, type_active_fraction
                    P = type_active_fraction(model, homeo["tiles"])
                    rep = homeo_step(model, P, homeo["dead"], homeo["sat"])
                log(f"  uyku evresi: {rep}")
                with (out / "homeostaz.csv").open("a", encoding="utf-8") as hf:
                    hf.write(f"{it}," + ",".join(f"{v}" for v in rep.values()) + chr(10))
                eval_spent += time.time() - t_h
            if args.hard_neg > 0 and it % args.mine_every == 0:          # H5: zor negatif havuzunu yenile
                t_m = time.time()
                n_pool = mine_hard_negatives(model, [q_ for q_ in train_imgs if q_ not in etiketsiz], ch, device, args,
                                             out / "zor_negatif.pt")       # §105: etiketsiz kareler zor negatif olmaz
                log(f"  zor negatif havuzu: {n_pool} konum ({time.time() - t_m:.0f} sn)")
                eval_spent += time.time() - t_m
            if args.eval_minutes > 0:
                do_eval = train_sec() - last_eval_sec >= args.eval_minutes * 60 or finished()
            else:
                do_eval = it % args.eval_every == 0 or it == args.iters
            if do_eval:
                t_e = time.time()
                last_eval_sec = train_sec()
                if ema is not None:                                    # §67: tamponlar (homeostaz vb.) modelden
                    with torch.no_grad():
                        for be, bm in zip(ema.buffers(), model.buffers()):
                            be.copy_(bm)
                    r = evaluate(ema, val_sub, ch, device, pad_mode=args.pad)
                    rh = evaluate(model, val_sub, ch, device, pad_mode=args.pad) if args.ema_ikisi else None
                    ema.eval()
                else:
                    r, rh = evaluate(model, val_sub, ch, device, pad_mode=args.pad), None
                log(f"  val({len(val_sub)}) mAP50 {r['mAP50']:.4f}{' (EMA)' if ema is not None else ''}  "
                    + "  ".join(f"{k}:{v['mAP50']:.3f}" for k, v in r["by_dataset"].items())
                    + (f"  | ham {rh['mAP50']:.4f}  " + "  ".join(f"{k}:{v['mAP50']:.3f}"
                                                               for k, v in rh["by_dataset"].items()) if rh else ""))
                logw.writerow([it, "", "", "", "", "", f"{r['mAP50']:.4f}", round(time.time() - t0),
                               f"{rh['mAP50']:.4f}" if rh else ""])
                logf.flush()
                improved = r["mAP50"] > best
                if improved:
                    best = r["mAP50"]
                    save(out / "best.pt", ema if ema is not None else model, opt, it, best, args, last_eval_sec,
                         ema_agirlik=ema is not None)
                from flybrain.buyume import KopyaBeyin as _KB
                if getattr(args, "dondur_en_iyi", False) and getattr(args, "buyume_dongu", False):   # §111 kurtarma: yapının en iyisi
                    ye_ = dd.get("yapi_en_iyi")
                    if ye_ is None or r["mAP50"] > ye_["skor"]:
                        m_y = ema if ema is not None else model
                        torch.save({"model": m_y.state_dict(), "iter": it, "skor": r["mAP50"],
                                    "yapi": model.yapi.json() if isinstance(model, _KB) else ""}, out / "yapi_en_iyi.pt")
                        dd["yapi_en_iyi"] = {"skor": r["mAP50"], "it": it}
                if isinstance(model, _KB) and model.yapi.K > 1:              # §111 kurtarma (#22): kapılar + en yeni kopyanın gradyanı
                    kp_ = model.kapi_degerleri()
                    son_ = model.yapi.K
                    gn_ = gn_kayit[:]
                    gn_kayit.clear()
                    log("  kapılar: " + ", ".join(f"k{c_} {v_:.3f} ({t_})" for c_, t_, v_ in kp_)
                        + (f" · kopya {son_} gradyan normu ort {sum(gn_) / len(gn_):.2e} (en küçük {min(gn_):.1e}, {len(gn_)} ölçüm)"
                           if gn_ else ""))
                    if son_ not in model.yapi.dondurulmus:
                        if gn_ and max(gn_) == 0:
                            log(f"  UYARI: en yeni kopya {son_} gradyan almıyor (son {len(gn_)} ölçümde 0)")
                        kg_ = [v_ for c_, t_, v_ in kp_ if c_ == son_ and t_ == "grup"]
                        if kg_ and kg_[0] < 0.01:
                            log(f"  UYARI: en yeni kopya {son_}'ün grup kapısı kapanıyor (a = {kg_[0]:.4f})")
                if getattr(args, "buyume_dongu", False):                  # §110 Aşama 4: plato → büyüme / budama (lr düşürmek yerine)
                    dongu_adimi(r["mAP50"])
                elif args.plato > 0 and it >= args.warmup:                # §67: dinamik öğrenme oranı
                    bad = 0 if improved else bad + 1
                    if bad >= args.plato:
                        taban = getattr(args, "plato_taban", 0.0)                # §75: tabanda kalır, erken durma yok
                        lr_scale, bad = (max(lr_scale * 0.5, taban) if taban > 0 else lr_scale * 0.5), 0
                        log(f"  plato: {args.plato} değerlendirmedir iyileşme yok → lr ölçeği {lr_scale:.4f} "
                            f"(lr {args.lr * lr_scale:.2e})" + (" [taban]" if taban > 0 and lr_scale <= taban else ""))
                        if taban <= 0 and lr_scale < args.plato_min:
                            stop_flag[0] = True
                            log(f"  plato: lr ölçeği {args.plato_min} altına indi → eğitim bitiyor")
                save(out / "last.pt", model, opt, it, best, args, last_eval_sec, **st())
                eval_spent += time.time() - t_e
    # Süre dolduğunda döngü veri beklerken de çıkabilir: son durum her zaman kaydedilir; hiç değerlendirme
    # yapılmadıysa (çok kısa eğitim) bir tane yapılır ki best.pt olsun.
    if not (out / "best.pt").is_file():
        mb = ema if ema is not None else model
        r = evaluate(mb, val_sub, ch, device, pad_mode=args.pad)
        best = r["mAP50"]
        save(out / "best.pt", mb, opt, it, best, args, train_sec(), ema_agirlik=ema is not None)
    save(out / "last.pt", model, opt, it, best, args, train_sec(), **st())
    log(f"eğitim bitti: iterasyon {it}, eğitim süresi {train_sec() / 3600:.2f} sa")
    logf.close()

    splits = [s for s in args.final_splits.split(",") if s]
    log(f"son değerlendirme (en iyi model, tam {' + '.join(splits)})")
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    if ck["args"].get("kopya_yapi", "") != getattr(args, "kopya_yapi", ""):   # §110 Aşama 4: en iyi model başka yapıda (büyüme / budamadan önce)
        model = build(argparse.Namespace(**ck["args"]), device)
        log(f"  en iyi model başka yapıda (it {ck['iter']}): {ck['args'].get('kopya_yapi') or 'tek kopya'}")
    model.load_state_dict(ck["model"])
    res = {"name": name, "best_iter": ck["iter"], "parametreler": model.n_parameters(),
           **{s: evaluate(model, val_imgs if s == "val" else list_images(args.modality, s), ch, device,
                          pad_mode=args.pad) for s in splits}}
    (out / "sonuclar.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"✓ {name}: " + ", ".join(f"{s} mAP50 {res[s]['mAP50']:.4f}" for s in splits) + f"  → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
