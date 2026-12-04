"""§111 çok ölçekli göz geometrisi (genel; veri setine özel sayı yok). Tasarım: results/rapor/111_cok_olcekli_tasarim.md §1–§2.

Ana karo görüntüde (oy, ox) köşesinde H × W (göz sınırlayıcı kutusu). Ölçek-k görünümü (k ≥ 1 tam sayı) AYNI MERKEZLİ k·H × k·W bölgenin k × k ortalama
havuzlanmış hâlidir (alan ortalaması, tam sayı katsayıda kesin). Sürekli koordinatlar (piksel i = [i, i + 1)):
    ana karo u  ↔  ölçek-k karo v :   u = δ + k · v ,   δ = (H/2)(1 − k), (W/2)(1 − k)      (merkez merkeze gider)
H ve W çift olmalı (δ tam sayı → kırpma kesin ve yatay / dikey aynalama her iki karoda kendi merkezinden yapılınca ilişki aynen korunur; iki gözün
sol gözü aynalı karoyu gördüğünden aynı δ geçerli).

OlcekHizalama(eye, k): ana kolon j'nin merkezi c_j → ölçek-k karoda (c_j − δ)/k → onu içeren kolon m(j). Kopyanın kendi ızgarasındaki tahmini
(ısı, ofset [p birimi], log boyut [log(boy / p)]) ana kolonlara geometrik olarak tam taşınır: tahmin edilen merkez M = c_m + o_m · p (kopya karosu) →
ana karo δ + k · M → ana kolon j'ye göre ofset (δ + k · M − c_j) / p; log boyut + log k; ısı aynen. Aynı uzak kolona düşen ana kolonlar aynı görüntü
noktasını gösterir."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .detection import column_map
from .eye import HexEye


def delta(H: int, W: int, k: int) -> tuple[int, int]:
    """Ana karo koordinatı u = δ + k · v (ölçek-k karo koordinatı v)."""
    if H % 2 or W % 2:
        raise ValueError(f"§111 çok ölçek: göz karosu {H} × {W}, kenarlar çift olmalı (merkez hizası kesin olsun)")
    return (H // 2) * (1 - k), (W // 2) * (1 - k)


def _kirp(img: torch.Tensor, oy: int, ox: int, eh: int, ew: int, pad_mode: str) -> torch.Tensor:
    """train_flybrain.crop ile aynı kural: "zero" / "constant" = 0 ile, "replicate" = kenar pikseli uzatılır."""
    C, H, W = img.shape
    if oy >= 0 and ox >= 0 and oy + eh <= H and ox + ew <= W:
        return img[:, oy:oy + eh, ox:ox + ew].clone()
    if pad_mode == "replicate":
        ys = torch.arange(oy, oy + eh, device=img.device).clamp(0, H - 1)
        xs = torch.arange(ox, ox + ew, device=img.device).clamp(0, W - 1)
        return img[:, ys][:, :, xs]
    out = torch.zeros((C, eh, ew), dtype=img.dtype, device=img.device)
    y0, x0 = max(0, oy), max(0, ox)
    y1, x1 = min(H, oy + eh), min(W, ox + ew)
    if y1 > y0 and x1 > x0:
        out[:, y0 - oy:y1 - oy, x0 - ox:x1 - ox] = img[:, y0:y1, x0:x1]
    return out


def olcek_gorunumu(img: torch.Tensor, oy: int, ox: int, H: int, W: int, k: int, pad_mode: str = "replicate") -> torch.Tensor:
    """img [C, Hi, Wi]; ana karo köşesi (oy, ox) → ölçek-k görünümü [C, H, W] (k = 1: ana karonun kendisi)."""
    if k == 1:
        return _kirp(img, oy, ox, H, W, pad_mode)
    dy, dx = delta(H, W, k)
    buyuk = _kirp(img, oy + dy, ox + dx, k * H, k * W, pad_mode)
    return F.avg_pool2d(buyuk[None], k)[0]


def olcek_gorunumleri(img: torch.Tensor, oy: int, ox: int, H: int, W: int, olcekler, pad_mode: str = "replicate") -> torch.Tensor:
    """Ana karo + her ölçek görünümü kanal boyunca yığılmış [C · (1 + len(olcekler)), H, W] (olcekler: k > 1 listesi, sıralı)."""
    return torch.cat([_kirp(img, oy, ox, H, W, pad_mode)] + [olcek_gorunumu(img, oy, ox, H, W, k, pad_mode) for k in olcekler], 0)


class OlcekHizalama:
    """Ölçek-k kopyasının çıktısını ana göz ızgarasına taşır (tek göz için C kolon; iki gözde her yarıya aynı indeks)."""

    def __init__(self, eye: HexEye, k: int):
        self.k, self.p = int(k), eye.patch
        H, W = eye.height, eye.width
        self.d = np.array(delta(H, W, self.k), dtype=np.float64)
        c = eye.centers().astype(np.float64)                         # [C, 2] (y, x)
        v = (c - self.d) / self.k                                    # ana kolon merkezlerinin ölçek-k karodaki yeri
        cm = column_map(eye)
        iy, ix = np.floor(v[:, 0]).astype(int), np.floor(v[:, 1]).astype(int)
        icinde = (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        m = np.full(len(c), -1, np.int64)
        m[icinde] = cm[iy[icinde], ix[icinde]]
        bos = m < 0                                                  # göz ayak izinin dışı (altıgen kenar): en yakın kolon merkezi
        if bos.any():
            d2 = ((v[bos, None, :] - c[None, :, :]) ** 2).sum(-1)
            m[bos] = d2.argmin(1)
        self.idx = torch.as_tensor(m)
        self.c = torch.as_tensor(c, dtype=torch.float32)
        self.dt = torch.as_tensor(self.d, dtype=torch.float32)

    def tasi(self, heat: torch.Tensor, offset: torch.Tensor, logsize: torch.Tensor, n_goz: int = 1):
        """heat [B, n_goz·C], offset / logsize [B, n_goz·C, 2] (kopyanın kendi ızgarası) → ana ızgara (aynı biçim)."""
        C = len(self.idx)
        dev = heat.device
        idx = self.idx.to(dev)
        if n_goz == 2:
            idx = torch.cat([idx, idx + C])
        c = self.c.to(dev, offset.dtype)
        cc = torch.cat([c, c]) if n_goz == 2 else c                  # kolon merkezleri her gözde aynı (sol göz aynalı çerçevesinde)
        h, o, l = heat[:, idx], offset[:, idx], logsize[:, idx]
        M = cc[idx][None] + o * self.p                               # kopya karosunda tahmin edilen merkez
        U = self.dt.to(dev, offset.dtype) + self.k * M               # ana karoda
        return h, (U - cc[None]) / self.p, l + math.log(self.k)


class OlcekTiler:
    """§111 değerlendirme karolayıcısı: her ana karo (Tiler.extract, değişmeden) + aynı merkezli ölçek görünümleri kanal boyunca yığılı (eğitimle aynı
    `olcek_gorunumu`). Yalnız extract kullanılır; değerlendirme / zor negatif / final_eval çağrıları değişmez."""

    def __init__(self, tiler, olcekler):
        self.tiler, self.olcekler = tiler, [int(k) for k in olcekler]
        self.eye = tiler.eye
        self.pad = "replicate" if tiler.pad_mode == "replicate" else "zero"
        self.ry, self.rx, self.rh, self.rw = tiler.ry, tiler.rx, tiler.rh, tiler.rw

    def origins(self, H: int, W: int):
        return self.tiler.origins(H, W)

    def extract(self, img: torch.Tensor):
        tiles, org = self.tiler.extract(img)
        H, W = self.eye.height, self.eye.width
        v = [torch.stack([olcek_gorunumu(img, oy, ox, H, W, k, self.pad) for oy, ox in org]) for k in self.olcekler]
        return torch.cat([tiles] + v, 1), org
