"""
§110 H101 büyüyen beyin: bölge kopyaları, anahtarlar, sökme ve köprüleme (tasarım: results/rapor/109_H101_buyuyen_beyin_ve_bellek.md §5,
rehber 109b; kullanıcı kararları 18.11, günlük §110).

Adlar
  bölge  : 0 göz (kodlayıcı), 1 retina, 2 lamina, 3 medulla, 4 plaka (lobula plakası), 5 lobula, 6 merkez. Nöronun bölgesi FlyWire `family`
           alanından (AILE_BOLGE); eşleşmeyenler merkeze (kullanıcı kararı).
  kopya  : 1, 2, ... Kopya 1 = temel model (ör. uzun_108). Her kopya iki lobu ve merkezi içerir (zincirin tamamı, göz dahil).
  parça  : (bölge, kopya). Kimlik = bölge × 100 + kopya.
  bağ    : bir parçadan bir parçaya giden sinaps demeti; içi her zaman özgün bölge çifti (r_kay → r_hed) sinapslarının listesi; değişen yalnız uçların
           hangi kopyada olduğu, anahtar ve kapı. Göz → retina / lamina bağı = kodlayıcı sürüşünün girdi nöronlarına verilmesi.
  anahtar: bağın kaynak tarafı (presinaptik tip / göz türü) ve hedef tarafı (postsinaptik tip) başına sabit, pozitif çarpan (log-normal, ortanca 1,
           σ = ANAHTAR_SIGMA); tohum = kaynak parça kimliği × 1000 + hedef parça kimliği. Kenar çarpanı = k_kay[tip(pre)] · k_hed[tip(post)].
           Kopya 1'in bağları ve bütün kopyaların parça İÇİ bağları (aynı bölge) anahtarsız (kopya 1 = temel modelin birebir aynısı).
           Nöron başına anahtar yok (ağırlıklar kolonlar arasında ortak; 109b Aşama 1).
  kapı   : kopya k ≥ 2'nin başlık çıkışı kapı_k ile çarpılıp toplanır (kapı 0'dan, başlık kolu = temelin başlığının kopyası → ReZero kalıbı:
           eklendiği an çıktı değişmez, ∂/∂kapı ≠ 0). Köprü kapısı: yetim kalan parçaya giren köprü 1 / n (kalan kaynakların ortalaması),
           yetim parçadan kalanlara giden köprü 0 (alıcının çıktısı değişmesin).

Sökme ve köprüleme (kullanıcı kararı "hepsi taşınsın"): parça X = (R, k) sökülünce
  - X'e giren her bağ (ileri, atlayan, geri besleme) kalan her (R, j) parçasına girer (kapı 0),
  - X'ten çıkan her bağ kalan her (R, j) parçasından çıkar (kapı = eski kapı / n, n = kalan (R, ·) sayısı),
  - X'in kendi içindeki bağlar silinir; X'e değen KÖPRÜLER (önceki sökmelerden) silinir, taşınmaz (109 §5.4: "lamina2 sökülmüş, sonra medulla2
    sökülürse lamina1 → medulla2 silinir"); aynı (kaynak, hedef, bölge çifti) iki kez oluşursa eskisi kalır.
  Kural her seferinde o anki yapıya uygulanır (sökme sırası önemli). Her bölgede en az bir parça kalır.
"""
from __future__ import annotations

import copy as _copy
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

BOLGE_ADLARI = ["göz", "retina", "lamina", "medulla", "plaka", "lobula", "merkez"]
GOZ, RETINA, LAMINA, MEDULLA, PLAKA, LOBULA, MERKEZ = range(7)
ANAHTAR_SIGMA = 0.3

AILE_BOLGE = {
    "Photo Receptors": RETINA,
    **{f: LAMINA for f in ("Lamina Monopolar", "Centrifugal", "T1 Neuron", "Lamina Wide Field", "Lamina Intrinsic",
                           "Lamina Tangential")},
    **{f: MEDULLA for f in ("Transmedullary", "Medulla Intrinsic", "Distal Medulla", "Transmedullary Y", "Serpentine Medulla",
                            "Proximal Medulla", "MeTu", "MT", "aMe", "MeMe", "Distal Medulla Dorsal Rim Area",
                            "Proximal Distal Medulla Tangential", "cM", "MC", "Medulla Lobula Tangential")},
    **{f: PLAKA for f in ("T4 Neuron", "T5 Neuron", "Lobula Plate Intrinsic", "LPC", "LPT", "VS", "HS", "H", "Translobula Plate",
                          "cLP", "LLPC", "LPLC", "Lobula Lobula Plate Tangential", "MeLp")},
    **{f: LOBULA for f in ("LC", "Lobula Intrinsic", "T2 Neuron", "T3 Neuron", "Y Neuron", "LT", "Lobula Medulla Amacrine",
                           "Lobula Medulla Tangential", "cL", "cLM", "cML", "cLLP", "cLLPM", "cMLLP",
                           "Medulla Lobula Lobula Plate Amacrine")},
    "central": MERKEZ,
}


def noron_bolgeleri(nodes) -> np.ndarray:
    """[N] bölge numarası (1–6); eşleşmeyen aileler merkez (6)."""
    fam = nodes.family.fillna("NA").astype(str).to_numpy()
    return np.array([AILE_BOLGE.get(f, MERKEZ) for f in fam], dtype=np.int64)


def parca_id(r: int, k: int) -> int:
    return r * 100 + k


@dataclass(frozen=True)
class Bag:
    r_kay: int
    k_kay: int
    r_hed: int
    k_hed: int
    sahip: int            # parametreleri (α) kullanılan kopya: bağın ilk ait olduğu kopya
    kopru: bool = False
    kapi0: float = 1.0    # köprü kapısının başlangıcı (iç bağlarda 1, kapı parametresi yok)

    @property
    def kaynak(self):
        return (self.r_kay, self.k_kay)

    @property
    def hedef(self):
        return (self.r_hed, self.k_hed)

    def tohum(self) -> int:
        return parca_id(self.r_kay, self.k_kay) * 1000 + parca_id(self.r_hed, self.k_hed)

    def anahtarsiz(self) -> bool:
        return not self.kopru and (self.sahip == 1 or self.r_kay == self.r_hed)

    def ad(self) -> str:
        return f"{BOLGE_ADLARI[self.r_kay]}{self.k_kay}→{BOLGE_ADLARI[self.r_hed]}{self.k_hed}"


def ilk_baglar(K: int, bolge_ciftleri) -> list[Bag]:
    return [Bag(r1, k, r2, k, k) for k in range(1, K + 1) for r1, r2 in sorted(bolge_ciftleri)]


def sok(baglar: list[Bag], parca: tuple, canli: set, grup: set | None = None) -> list[Bag]:
    """parca = (R, k) sökülür; canli = sökmeden ÖNCEKİ canlı parçalar. Döner: yeni bağ listesi.
    §112: grup = köprü kurulabilecek kopyalar (k'nin ölçek grubu; aynı görünüm → kolonlar aynı yere bakar). None = hepsi (eski davranış)."""
    R, k = parca
    kalan = sorted(j for (r, j) in canli if r == R and j != k and (grup is None or j in grup))
    if not kalan:
        raise ValueError(f"{BOLGE_ADLARI[R]} bölgesinin {'ölçek grubundaki ' if grup is not None else ''}tek parçası sökülemez")
    n = len(kalan)
    yeni, gorulen = [], set()

    def ekle(b: Bag):
        anahtar = (b.kaynak, b.hedef, b.r_kay, b.r_hed)
        if anahtar not in gorulen:
            gorulen.add(anahtar)
            yeni.append(b)

    for b in baglar:                                        # önce dokunulmayanlar (eski bağlar öncelikli)
        if b.kaynak != parca and b.hedef != parca:
            ekle(b)
    for b in baglar:
        if b.kaynak == parca and b.hedef == parca:
            continue                                        # parçanın kendi içi
        if b.kopru and (b.hedef == parca or b.kaynak == parca):
            continue                                        # 109 §5.4: sökülen parçaya değen köprüler silinir (taşınmaz)
        if b.hedef == parca:                                # giren → kalan (R, j)'lere, kapı 0
            for j in kalan:
                ekle(Bag(b.r_kay, b.k_kay, R, j, b.sahip, True, 0.0))
        elif b.kaynak == parca:                             # çıkan → kalan (R, j)'lerden, kapı / n
            for j in kalan:
                ekle(Bag(R, j, b.r_hed, b.k_hed, b.sahip, True, b.kapi0 / n))
    return yeni


@dataclass
class Yapi:
    """Kontrol noktasına yazılan değişken mimari (JSON). sokulen sırası önemli."""
    K: int = 1
    sokulen: list = field(default_factory=list)             # [(bölge, kopya), ...] sırayla
    dondurulmus: list = field(default_factory=list)         # kopya numaraları (1'den)
    sigma: float = ANAHTAR_SIGMA
    olcek: list = field(default_factory=list)               # §111: kopya başına bakış ölçeği k (1/k); boş = hepsi 1
    gorunum: list = field(default_factory=list)             # §111: girdide ana karodan sonra yığılı ölçek görünümleri (k > 1, kanal sırası)
    # §111 kurtarma (22.11, HATA_KAYDI #22): ölçek grubu kapısının biçimi. "kirp": a = [0, 1]'e kırpılmış ham değer, 0'dan başlar (eski; ilk
    # adımda negatife düşen kapı kopyayı gradyansız bırakıyordu). "sigmoid": a = σ(z), z₀ = logit(kapi_a0) → a hiç 0 / negatif olmaz.
    # Eski kontrol noktalarında alan yok → "kirp" (davranış birebir).
    kapi_tur: str = "kirp"
    kapi_a0: float = 0.1

    def olcek_of(self, k: int) -> int:
        return int(self.olcek[k - 1]) if self.olcek else 1

    def grup(self, k: int) -> set:
        """§112: kopya k'nin ölçek grubu (aynı bakış ölçeğindeki kopyalar; köprüler yalnız bunların arasında). Ölçeksiz yapıda hepsi."""
        return {j for j in range(1, self.K + 1) if self.olcek_of(j) == self.olcek_of(k)}

    def canli(self) -> set:
        s = {(r, k) for r in range(7) for k in range(1, self.K + 1)}
        return s - {tuple(p) for p in self.sokulen}

    def baglar(self, bolge_ciftleri) -> list[Bag]:
        b = ilk_baglar(self.K, bolge_ciftleri)
        s = {(r, k) for r in range(7) for k in range(1, self.K + 1)}
        for p in self.sokulen:
            p = tuple(p)
            b = sok(b, p, s, self.grup(p[1]))
            s = s - {p}
        return b

    def json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def oku(s: str | dict) -> "Yapi":
        d = json.loads(s) if isinstance(s, str) else dict(s)
        d["sokulen"] = [tuple(p) for p in d.get("sokulen", [])]
        return Yapi(**d)


def _lognormal(tohum: int, n: int, sigma: float) -> np.ndarray:
    return np.exp(sigma * np.random.default_rng(tohum).standard_normal(n)).astype(np.float32)


class KopyaBeyin(nn.Module):
    """K kopyalı beyin. kopyalar[0] = temel model (FlyEyeDetector). Kopyalar birbirine bağlı değilse her biri kendi çekirdeğiyle ayrı koşar
    (dondurulmuş kopya gradyansız → durumları saklanmaz, B2); köprüyle bağlı kopyalar ortak çekirdekte birlikte koşar.
    Çıktı: başlık(kopya 1) + Σ_k kapı_k · başlık(kopya k) (ısı, ofset, log boyut toplanır)."""

    def __init__(self, temel: nn.Module, yapi: Yapi, nodes, kopyala: bool = True):
        super().__init__()
        self.yapi = yapi
        m0 = temel
        self.reg = noron_bolgeleri(nodes)                                        # [N]
        tip = nodes.type.astype(str).to_numpy()
        self._tip_bolge = {}
        for t_, r_ in zip(tip, self.reg):
            self._tip_bolge.setdefault(t_, r_)
        pre, post = m0.pre.cpu().numpy(), m0.post.cpu().numpy()
        self._rp, self._rq = self.reg[pre], self.reg[post]                       # kenarın kaynak / hedef bölgesi
        prr = self.reg[m0.pr_idx.cpu().numpy()]                                  # girdi nöronlarının bölgesi (retina / lamina)
        self._pr_reg = prr
        self.bolge_ciftleri = sorted(set(zip(self._rp.tolist(), self._rq.tolist())) | {(GOZ, int(r)) for r in np.unique(prr)})
        self._ntip = int(m0.type_id.max()) + 1
        ortak = {id(getattr(m0, ad)): getattr(m0, ad) for ad, _ in m0.named_buffers() if ad != "wbase"}
        kop = [m0]
        for k in range(2, yapi.K + 1):
            m = _copy.deepcopy(m0, memo=dict(ortak)) if kopyala else m0
            kop.append(m)
        self.kopyalar = nn.ModuleList(kop)
        self.kapi = nn.Parameter(torch.zeros(max(0, yapi.K - 1)))
        for ad in ("readout_steps_ek", "maske_kod", "faz_delta"):
            if getattr(m0, ad, None):
                raise NotImplementedError(f"KopyaBeyin {ad} desteklemiyor")
        for k in range(2, yapi.K + 1):
            self._anahtarla(k)
        self.kurulum()

    @property
    def _wbase0(self) -> torch.Tensor:
        return self.kopyalar[0].wbase                                           # anahtarsız temel (kopya 1)

    # ---------------------------------------------------------------- anahtarlar
    def _kenar_anahtari(self, b: Bag, idx: np.ndarray | None = None) -> torch.Tensor:
        """Bağın kenarlarına (özgün kenar indeksleri idx) çarpan [len(idx)]; göz bağında girdi nöronlarına çarpan [len(sec)]."""
        m0 = self.kopyalar[0]
        ko = _lognormal(b.tohum(), self._ntip, self.yapi.sigma)
        kh = _lognormal(b.tohum() + 7, self._ntip, self.yapi.sigma)
        tid = m0.type_id.cpu().numpy()
        if b.r_kay == GOZ:
            sec = np.flatnonzero(self._pr_reg == b.r_hed)
            kk = _lognormal(b.tohum() + 13, m0.n_in_kinds, self.yapi.sigma)
            v = kk[m0.pr_kind.cpu().numpy()[sec]] * kh[tid[m0.pr_idx.cpu().numpy()[sec]]]
            return torch.as_tensor(v)
        pre, post = m0.pre.cpu().numpy()[idx], m0.post.cpu().numpy()[idx]
        return torch.as_tensor(ko[tid[pre]] * kh[tid[post]])

    def bag_kenarlari(self, b: Bag) -> np.ndarray:
        if b.r_kay == GOZ:
            return np.flatnonzero(self._pr_reg == b.r_hed)                       # girdi nöronu sıraları (pr_idx içinde)
        return np.flatnonzero((self._rp == b.r_kay) & (self._rq == b.r_hed))

    def _anahtarla(self, k: int):
        """Kopya k'nin bölgeler arası iç bağlarına anahtar: wbase_k = wbase_0 · çarpan; göz bağları pr_anahtar."""
        m = self.kopyalar[k - 1]
        w = self._wbase0.detach().cpu().clone()
        pa = torch.ones(len(m.pr_idx))
        for r1, r2 in self.bolge_ciftleri:
            b = Bag(r1, k, r2, k, k)
            if b.anahtarsiz():
                continue
            e = self.bag_kenarlari(b)
            if r1 == GOZ:
                pa[e] = self._kenar_anahtari(b)
            else:
                w[e] = w[e] * self._kenar_anahtari(b, e)
        m.register_buffer("wbase", w.to(self._wbase0.device))
        if hasattr(m, "pr_anahtar") and "pr_anahtar" not in dict(m.named_buffers()):
            delattr(m, "pr_anahtar")
        m.register_buffer("pr_anahtar", pa.to(self._wbase0.device))

    # ---------------------------------------------------------------- yapı → bileşenler, köprü kapıları, okuma maskeleri
    def kurulum(self):
        """Yapıdan: bağ listesi, köprü kapıları (ParameterDict; var olanların değeri korunur), kopyaların bileşenleri, okuma maskeleri."""
        self.baglar = self.yapi.baglar(self.bolge_ciftleri)
        self.kopruler = [b for b in self.baglar if b.kopru]
        eski = getattr(self, "kopru_kapi", None)
        kk = nn.ParameterDict()
        for b in self.kopruler:
            ad = f"k{b.tohum()}"
            if eski is not None and ad in eski:
                kk[ad] = eski[ad]
            else:
                kk[ad] = nn.Parameter(torch.tensor(float(b.kapi0), device=self._wbase0.device))
        self.kopru_kapi = kk
        ata = list(range(self.yapi.K + 1))                                       # birleşim–bul: köprüyle bağlı kopyalar
        bul = lambda x: x if ata[x] == x else bul(ata[x])
        for b in self.kopruler:
            ata[bul(b.k_kay)] = bul(b.k_hed)
        gr = {}
        for k in range(1, self.yapi.K + 1):
            gr.setdefault(bul(k), []).append(k)
        self.bilesenler = sorted(gr.values())
        canli = self.yapi.canli()
        self._maske = {}
        for k in range(1, self.yapi.K + 1):
            sok_r = {r for r in range(1, 7) if (r, k) not in canli}
            if sok_r:
                self._maske[k] = self._okuma_maskesi(self.kopyalar[k - 1], sok_r)
        for k in set(self.yapi.dondurulmus):                                     # B2: eski kopyalar donar (geri alınmaz)
            for p in self.kopyalar[k - 1].parameters():
                p.requires_grad_(False)
        self._ortak_cache = {}

    def _okuma_maskesi(self, m, sok_r: set) -> torch.Tensor:
        """Okuma özellik maskesi [F]: sökülen bölgelerin tiplerine ait özellikler 0."""
        tipler = list(m.columnar_types) + list(m.output_types)
        if m.n_features != len(tipler) * m.cfg.channels:
            raise NotImplementedError("okuma maskesi yalnız 'kv' okuma ve köprüsüz modelde")
        mk = torch.tensor([0.0 if self._tip_bolge.get(t_, MERKEZ) in sok_r else 1.0 for t_ in tipler])
        return mk.to(self._wbase0.device)

    # ---------------------------------------------------------------- büyüme / sökme işlemleri
    def kopya_ekle(self, olcek: int = 1, yeni: nn.Module | None = None):
        """Yeni kopya, kendi anahtarlarıyla; kapı 0 → çıktı değişmez. yeni verilmezse temelin (kopya 1) o anki ağırlıklarının kopyası; verilirse
        (§111, kullanıcı: "yeni kopya sıfırdan") o model — aynı yapıda, sıfırdan kurulmuş; konnektom tamponları kopya 1 ile paylaşılır. olcek: bakış ölçeği k."""
        m0 = self.kopyalar[0]
        if olcek != 1 and int(olcek) not in [int(x) for x in self.yapi.gorunum]:
            raise ValueError(f"ölçek {olcek} girdi görünümlerinde yok ({self.yapi.gorunum})")
        if yeni is None:
            ortak = {id(getattr(m0, ad)): getattr(m0, ad) for ad, _ in m0.named_buffers() if ad not in ("wbase", "pr_anahtar")}
            m = _copy.deepcopy(m0, memo=dict(ortak))
        else:
            m = yeni.to(self._wbase0.device)
            b0 = dict(m0.named_buffers())
            for ad, _ in list(m.named_buffers()):
                if ad in b0 and ad not in ("wbase", "pr_anahtar"):
                    sahip = m
                    for parca in ad.split(".")[:-1]:
                        sahip = getattr(sahip, parca)
                    sahip._buffers[ad.split(".")[-1]] = b0[ad]
        for p in m.parameters():
            p.requires_grad_(True)
        for ad in ("kn_adim", "bf16_durum"):
            setattr(m, ad, getattr(m0, ad, 0 if ad == "kn_adim" else False))
        self.kopyalar.append(m)
        yeni_grup = int(olcek) != 1 and int(olcek) not in {self.yapi.olcek_of(k) for k in range(1, self.yapi.K + 1)}
        if self.yapi.olcek or olcek != 1:
            self.yapi.olcek = [self.yapi.olcek_of(k) for k in range(1, self.yapi.K + 1)] + [int(olcek)]
        self.yapi.K += 1
        self._anahtarla(self.yapi.K)
        # kapı başlangıcı: grup içi toplamsal kapı (A4) 0; yeni ölçek grubunun kapısı "sigmoid" biçiminde logit(a₀) (§111 kurtarma), "kirp"te 0
        z0 = math.log(self.yapi.kapi_a0 / (1 - self.yapi.kapi_a0)) if (yeni_grup and self.yapi.kapi_tur == "sigmoid") else 0.0
        self.kapi = nn.Parameter(torch.cat([self.kapi.detach(), torch.full((1,), z0, device=self.kapi.device)]))
        self.kurulum()

    def grup_ilk(self, c: int) -> bool:
        """§111: kopya c kendi ölçek grubunun ilk kopyası mı (ve grup ölçeği ≠ 1)? Böyle kopyaların kapısı birleşimdeki a_g'dir."""
        k = self.yapi.olcek_of(c)
        return k != 1 and all(self.yapi.olcek_of(j) != k for j in range(1, c))

    def _grup_kapisi(self, ilk: int) -> torch.Tensor:
        x = self.kapi[ilk - 2]
        return torch.sigmoid(x) if self.yapi.kapi_tur == "sigmoid" else self._kapi_01(x)

    def kapi_degerleri(self) -> list:
        """Günlük için: [(kopya, "grup" | "toplam", etkin değer)] (grup: birleşimdeki a_g; toplam: aynı ölçek grubundaki A4 kapısı)."""
        out = []
        with torch.no_grad():
            for c in range(2, self.yapi.K + 1):
                if self.yapi.gorunum and self.grup_ilk(c):
                    out.append((c, "grup", float(self._grup_kapisi(c))))
                else:
                    out.append((c, "toplam", float(self.kapi[c - 2])))
        return out

    def kapi_turu_cevir(self, tur: str):
        """Ölçek grubu kapılarını "kirp"ten "sigmoid"e çevirir; (0, 1) içindeki kapılarda çıktı birebir (z = logit a)."""
        if self.yapi.kapi_tur == tur:
            return
        if (self.yapi.kapi_tur, tur) != ("kirp", "sigmoid"):
            raise ValueError(f"kapı çevirme yalnız kirp → sigmoid ({self.yapi.kapi_tur} → {tur})")
        with torch.no_grad():
            for c in range(2, self.yapi.K + 1):
                if self.grup_ilk(c):
                    a = self.kapi[c - 2].clamp(1e-4, 1 - 1e-4)
                    self.kapi[c - 2] = torch.log(a / (1 - a))
        self.yapi.kapi_tur = tur

    def parca_sok(self, r: int, k: int):
        canli = self.yapi.canli()
        if (r, k) not in canli:
            raise ValueError("parça zaten yok")
        self.yapi.sokulen.append((r, k))
        try:
            self.kurulum()
        except Exception:
            self.yapi.sokulen.pop()
            raise

    # ---------------------------------------------------------------- §110 Aşama 4 K2: parça önemi (109 §5.6: çıkışı ortalamayla değiştir)
    def sokulebilir(self) -> list:
        """Sökülebilecek canlı parçalar: bölgesinde başka canlı parça olanlar (her bölgede en az bir parça kalır; orijinal dahil, kullanıcı).
        §112: "başka parça" aynı ölçek grubunda olmalı (köprü yalnız grup içinde) → tek kopyalı ölçek grubunun parçaları sökülemez."""
        canli = self.yapi.canli()
        return sorted(p for p in canli if sum(1 for q in canli if q[0] == p[0] and q[1] in self.yapi.grup(p[1])) >= 2)

    def ortalama_kaydi_ac(self):
        """Bundan sonraki ileri geçişlerde her kopyanın adım başı durumlarının ve ham göz sürüşünün toplamı tutulur."""
        T = self.kopyalar[0].cfg.steps
        dev = self._wbase0.device
        for m in self.kopyalar:
            m.ort_kayit = {"s": torch.zeros(T + 1, m.n_neurons, dtype=torch.float64, device=dev), "n": 0}
            m.girdi_kayit = {"s": torch.zeros(len(m.pr_idx), dtype=torch.float64, device=dev), "n": 0}

    def ortalama_kaydi_kapat(self) -> dict:
        """→ {kopya: {"v": [T+1, N] adım başı ortalama durum, "g": [n_pr] ortalama ham göz sürüşü}}; kayıt kapanır."""
        ort = {}
        for k, m in enumerate(self.kopyalar, 1):
            if m.ort_kayit is not None and m.ort_kayit["n"] > 0:
                ort[k] = {"v": (m.ort_kayit["s"] / m.ort_kayit["n"]).float(),
                          "g": (m.girdi_kayit["s"] / max(1, m.girdi_kayit["n"])).float()}
            m.ort_kayit = m.girdi_kayit = None
        return ort

    def ablasyon_kur(self, r: int, k: int, ort: dict):
        """Parça (r, k): r = göz ise kopya k'nin ham göz sürüşü, yoksa kopya k'deki r bölgesi nöronlarının durumu ortalamayla değiştirilir."""
        self.ablasyon_kaldir()
        m = self.kopyalar[k - 1]
        if r == GOZ:
            m.girdi_ablasyon = ort[k]["g"]
        else:
            idx = torch.as_tensor(np.flatnonzero(self.reg == r), device=self._wbase0.device)
            m.ablasyon = (idx, ort[k]["v"][:, idx])

    def ablasyon_kaldir(self):
        for m in self.kopyalar:
            m.ablasyon = None
            m.girdi_ablasyon = None

    # ---------------------------------------------------------------- ileri geçiş
    _YAYILAN = ("kn_adim", "bf16_durum", "adim_override", "vekil_carpan")

    def __setattr__(self, ad, deger):
        if ad in KopyaBeyin._YAYILAN and "kopyalar" in self._modules:     # çalışma zamanı seçenekleri bütün kopyalara
            for m in self._modules["kopyalar"]:
                setattr(m, ad, deger)
        super().__setattr__(ad, deger)

    def n_parameters(self) -> dict:
        say = lambda ps: sum(p.numel() for p in ps)
        return {"kopya": self.yapi.K, "kopya başına": self.kopyalar[0].n_parameters(), "toplam": say(self.parameters()),
                "eğitilen": say(p for p in self.parameters() if p.requires_grad), "köprü": len(self.kopruler)}

    def __getattr__(self, ad):
        try:
            return super().__getattr__(ad)
        except AttributeError:
            if "kopyalar" not in self._modules:
                raise
            return getattr(self._modules["kopyalar"][0], ad)

    def _bas(self, m, v, k):
        f = m.readout(v, None)
        if k in self._maske:
            f = f * self._maske[k]
        return m.head_forward(f)

    def _cok_olcek(self) -> bool:
        return any(self.yapi.olcek_of(k) != 1 for k in range(1, self.yapi.K + 1))

    def forward(self, tiles: torch.Tensor, state=None) -> dict:
        if state is not None:
            raise NotImplementedError("KopyaBeyin video durumu desteklemiyor")
        if self.yapi.gorunum:                                                   # §111: girdide ölçek görünümleri yığılı
            if self._cok_olcek():
                return self._cok_olcekli(tiles)
            tiles = tiles[:, :self.kopyalar[0].cfg.in_channels]                   # yalnız ölçek 1 kopyaları: ana karo (eski yol)
        don = set(self.yapi.dondurulmus)
        outs = {}
        v0 = None
        for bil in self.bilesenler:
            gradsiz = all(k in don for k in bil) and torch.is_grad_enabled()
            with torch.no_grad() if gradsiz else _bos():
                if len(bil) == 1:
                    k = bil[0]
                    m = self.kopyalar[k - 1]
                    v = m.core(m.drive(tiles))
                    outs[k] = self._bas(m, v, k)
                    if k == 1:
                        v0 = v
                else:
                    vs = self._ortak_cekirdek(bil, tiles)
                    for k, v in vs.items():
                        outs[k] = self._bas(self.kopyalar[k - 1], v, k)
                        if k == 1:
                            v0 = v
        out = outs[1]
        for k in range(2, self.yapi.K + 1):
            out = out + self.kapi[k - 2] * outs[k]
        return self.kopyalar[0]._pack(out, v0)

    # ---------------------------------------------------------------- §111 çok ölçekli kopyalar (tasarım 111_cok_olcekli_tasarim.md §2–§3)
    def _hizalama(self, k: int):
        from .olcek import OlcekHizalama
        c = self.__dict__.setdefault("_hz_cache", {})
        if k not in c:
            c[k] = OlcekHizalama(self.kopyalar[0].eye, k)
        return c[k]

    @staticmethod
    def _kapi_01(x: torch.Tensor) -> torch.Tensor:
        """Ölçek grubu kapısı a ∈ [0, 1] (ileri: kırpılmış; geri: sınır dışında da gradyan geçer → 0'da takılıp kalmaz)."""
        return x.clamp(0, 1) + (x - x.detach()) * ((x < 0) | (x > 1)).to(x.dtype)

    def _cok_olcekli(self, tiles: torch.Tensor) -> dict:
        """Her kopya kendi ölçek görünümüne bakar, kendi başlığıyla kendi ızgarasında tahmin yapar. Aynı ölçekteki kopyalar A4'teki gibi toplanır
        (grup = ilk kopya + Σ kapı · kopya). Gruplar ana ızgaraya geometrik olarak tam taşınır (OlcekHizalama) ve öğrenilen sorumlulukla birleşir:
        P = 1 − (1 − σ(h₁)) · Π_g (1 − a_g σ(h_g)) (a_g = grubun ilk kopyasının kapısı, 0'dan → eklendiği an çıktı birebir), ofset / log boyut =
        grup 1'inki + Σ_g (r_g / Σ r) · (taşınmış − grup 1), r₁ = σ(h₁), r_g = a_g σ(h_g). Isı çıktısı logit(P) (kararlı biçimde).
        §112: üç adıma ayrıldı (gorunumler → kopya_ciktilari → birlestir; işlem sırası eskisiyle birebir); bölge budaması (köprü yalnız ölçek grubu
        içinde) destekleniyor."""
        if self.kopyalar[0].cfg.quality:
            raise NotImplementedError("§111 çok ölçek kalite dalıyla denenmedi")
        outs, v0 = self.kopya_ciktilari(self.gorunumler(tiles))
        return self.birlestir(outs, v0)

    def gorunumler(self, tiles: torch.Tensor) -> dict:
        """Girdide yığılı ölçek görünümleri → {ölçek k: [B, Cin, H, W]} (k = 1 ana karo)."""
        Cin = self.kopyalar[0].cfg.in_channels
        gor = [int(x) for x in self.yapi.gorunum]
        if tiles.shape[1] != Cin * (1 + len(gor)):
            raise ValueError(f"girdi {tiles.shape[1]} kanal; beklenen {Cin} × (1 + {len(gor)} görünüm)")
        view = {1: tiles[:, :Cin]}
        for i, k in enumerate(gor):
            view[k] = tiles[:, Cin * (i + 1):Cin * (i + 2)]
        return view

    def kopya_ciktilari(self, view: dict, sadece=None) -> tuple:
        """§112: {kopya: (ısı, ofset, log boyut)} — her kopya kendi ölçek görünümünde, kendi başlığıyla, kapısız; ve v0 = kopya 1'in son durumu
        (hesaplanmadıysa None). Köprüyle bağlı kopyalar (bölge budaması; köprü yalnız aynı ölçek grubunda) ortak çekirdekte birlikte koşar, sökülen
        bölgelerin okuma özellikleri maskelenir. sadece: yalnız bu kopyaları içeren bileşenler hesaplanır (önem taraması: değişmeyen kopyalar yeniden
        hesaplanmaz; sonuç tam ileri geçişle birebir, kopyalar bağımsız)."""
        don = set(self.yapi.dondurulmus)
        outs, v0 = {}, None
        for bil in self.bilesenler:
            if sadece is not None and not set(bil) & set(sadece):
                continue
            k = self.yapi.olcek_of(bil[0])
            if any(self.yapi.olcek_of(c) != k for c in bil):
                raise RuntimeError(f"köprü ölçek grupları arasında (bileşen {bil}); §112 kuralına aykırı yapı")
            with torch.no_grad() if (all(c in don for c in bil) and torch.is_grad_enabled()) else _bos():
                if len(bil) == 1 and bil[0] not in self._maske:
                    c = bil[0]
                    o = self.kopyalar[c - 1](view[k])
                    outs[c] = (o["heat"], o["offset"], o["logsize"])
                    if c == 1:
                        v0 = o["state"]
                    continue
                if len(bil) > 1:
                    vs = self._ortak_cekirdek(bil, view[k])
                else:
                    m = self.kopyalar[bil[0] - 1]
                    vs = {bil[0]: m.core(m.drive(view[k]))}
                for c, v in vs.items():
                    out = self._bas(self.kopyalar[c - 1], v, c)
                    outs[c] = (out[..., 0], out[..., 1:3], out[..., 3:5])
                    if c == 1:
                        v0 = v
        return outs, v0

    def birlestir(self, outs: dict, v0=None) -> dict:
        """§112: kopya çıktılarını birleştirir (aynı ölçekte toplamsal kapı, ölçekler arası öğrenilen sorumluluk; tanım _cok_olcekli'de)."""
        m0 = self.kopyalar[0]
        gruplar = {}
        for c in range(1, self.yapi.K + 1):
            gruplar.setdefault(self.yapi.olcek_of(c), []).append(c)
        if 1 not in gruplar:
            raise ValueError("ölçek 1 grubu yok (kopya 1 ölçek 1 olmalı)")
        gout = {}
        for k, cs in gruplar.items():
            acc = None
            for c in cs:
                h, o, l = outs[c]
                if acc is None:
                    acc = [h, o, l]
                    ilk = c
                else:
                    g = self.kapi[c - 2]
                    acc = [acc[0] + g * h, acc[1] + g * o, acc[2] + g * l]
            gout[k] = (acc, ilk)
        h1, o1, l1 = gout[1][0]
        if len(gout) == 1:
            return m0._pack(torch.cat([h1[..., None], o1, l1], -1), v0)
        n_goz = 2 if m0.n_eyes == 2 else 1
        r1 = torch.sigmoid(h1)
        logQ = torch.zeros_like(h1)
        rs, ofs, lss = [], [], []
        for k, (acc, ilk) in gout.items():
            if k == 1:
                continue
            hk, ok, lk = self._hizalama(k).tasi(acc[0], acc[1], acc[2], n_goz)
            q = self._grup_kapisi(ilk) * torch.sigmoid(hk)
            logQ = logQ + torch.log1p(-q.clamp(max=1 - 1e-6))
            rs.append(q)
            ofs.append(ok)
            lss.append(lk)
        t = -torch.expm1(logQ)                                                  # 1 − Q (q = 0 → tam 0)
        heat = h1 - logQ + torch.log1p(t * torch.exp(-h1.clamp(min=-80.0)))
        S = (r1 + sum(rs)).clamp(min=1e-12)[..., None]
        off = o1 + sum((r[..., None] / S) * (ok - o1) for r, ok in zip(rs, ofs))
        ls = l1 + sum((r[..., None] / S) * (lk - l1) for r, lk in zip(rs, lss))
        return m0._pack(torch.cat([heat[..., None], off, ls], -1), v0)

    # ---------------------------------------------------------------- ortak çekirdek (köprüyle bağlı kopyalar)
    def _ortak_yapi(self, bil: tuple, dev):
        """Bileşenin ortak çizgesi (CSR) ve kenar → (kopya, özgün kenar, bağ) eşlemesi; yapı değişince yeniden kurulur."""
        key = (tuple(bil), str(dev))
        if key in self._ortak_cache:
            return self._ortak_cache[key]
        from .model import _csr
        m0 = self.kopyalar[0]
        N = m0.n_neurons
        off = {k: i * N for i, k in enumerate(bil)}
        canli = self.yapi.canli()
        pre0, post0 = m0.pre.cpu().numpy(), m0.post.cpu().numpy()
        P, Q, parca = [], [], []                                      # parça: (tür, kopya/bağ no, kenar indeksleri)
        for k in bil:                                                 # kopyaların canlı iç kenarları (köprüye dönüşmemiş iç bağlar)
            ic = [b for b in self.baglar if not b.kopru and b.k_kay == k and b.r_kay != GOZ]
            sec = np.zeros(len(pre0), bool)
            for b in ic:
                sec[(self._rp == b.r_kay) & (self._rq == b.r_hed)] = True
            e = np.flatnonzero(sec)
            P.append(pre0[e] + off[k]); Q.append(post0[e] + off[k]); parca.append(("ic", k, e))
        anahtar = {}
        for i, b in enumerate(self.kopruler):
            if b.k_kay not in off or b.k_hed not in off:
                continue
            anahtar[i] = self._kenar_anahtari(b, None if b.r_kay == GOZ else self.bag_kenarlari(b)).to(dev)
            if b.r_kay == GOZ:
                continue
            e = self.bag_kenarlari(b)
            P.append(pre0[e] + off[b.k_kay]); Q.append(post0[e] + off[b.k_hed]); parca.append(("kopru", i, e))
        pre, post = np.concatenate(P), np.concatenate(Q)
        o = np.lexsort((pre, post))                                   # CSR satır = post
        n = N * len(bil)
        pre_s, post_s = pre[o], post[o]
        ot = np.lexsort((post_s, pre_s))
        t = lambda x: torch.as_tensor(x).to(dev)
        y = {"n": n, "off": off, "o": t(o), "parca": parca, "anahtar": anahtar,
             "e_t": [t(e) for _, _, e in parca],
             "crow": t(_csr(post_s, pre_s, n)), "col": t(pre_s), "crow_t": t(_csr(pre_s[ot], post_s[ot], n)),
             "col_t": t(post_s[ot]), "perm_t": t(ot), "post": t(post_s), "pre": t(pre_s)}
        self._ortak_cache[key] = y
        return y

    def _ortak_cekirdek(self, bil: list, tiles: torch.Tensor) -> dict:
        """Köprüyle bağlı kopyaların birlikte simülasyonu. Yalnız kullanılan seçenekler (relu / sat, STP, modülatör, süperpozisyon); diğerleri
        hata verir. Döner {kopya: v [N, B]}."""
        from .model import _SparseMatmul
        m0 = self.kopyalar[0]
        cfg = m0.cfg
        for ad in ("shunt", "divisive", "fatigue", "type_gain", "homeostasis", "act_soft", "dir_synapse", "glut_sign"):
            if getattr(cfg, ad, False):
                raise NotImplementedError(f"ortak çekirdek {ad} desteklemiyor")
        if cfg.channels > 1 or cfg.activation not in ("relu", "sat") or cfg.noise_sigma > 0 or cfg.surrogate_gamma > 0:
            raise NotImplementedError("ortak çekirdek yalnız d = 1, relu / sat, gürültüsüz")
        dev = tiles.device
        y = self._ortak_yapi(tuple(bil), dev)
        N = m0.n_neurons
        drives = {k: self.kopyalar[k - 1].drive(tiles) for k in bil}
        B = tiles.shape[0]
        # --- kenar ağırlıkları (CSR sırasında)
        ws = []
        for (tur, i, _), et in zip(y["parca"], y["e_t"]):
            if tur == "ic":
                ws.append(self.kopyalar[i - 1].weights()[et])
            else:
                b = self.kopruler[i]
                ms = self.kopyalar[b.sahip - 1]
                a = torch.nn.functional.softplus(ms.alpha_raw)[ms.pair[et]]
                ws.append(self._wbase0[et] * a * y["anahtar"][i] * self.kopru_kapi[f"k{b.tohum()}"])
        w = torch.cat(ws)[y["o"]]
        w_t = w.detach()[y["perm_t"]]
        # --- nöron başına parametreler ve girdi
        cat = lambda f: torch.cat([f(self.kopyalar[k - 1]) for k in bil])
        lam = cat(lambda m: m._sel(torch.sigmoid(m.leak_raw), m.type_id))[:, None]
        bia = cat(lambda m: m._sel(m.bias, m.type_id))[:, None]
        if cfg.stp:
            phi = cat(lambda m: m._sel(torch.tanh(m.stp_phi), m.type_id))[:, None]
            tau_s = cat(lambda m: m._sel(1 + torch.nn.functional.softplus(m.stp_tau), m.type_id))[:, None]
        views = cfg.superposition
        I = tiles.new_zeros(y["n"], B)

        def inp(m, d):                                                # anahtarsız girdi (girdi nöronu sırasında [n_pr, B])
            return d[m.pr_view, :, m.pr_col, m.pr_kind] if views else d[:, m.pr_col, m.pr_kind].T
        ham = {k: inp(m0, d) for k, d in drives.items()}
        for k in list(ham):                                           # §110 Aşama 4 K2: göz parçası kaydı / ortalamayla değiştirme
            mk = self.kopyalar[k - 1]
            if mk.girdi_kayit is not None:
                mk.girdi_kayit["s"] += ham[k].detach().sum(1).to(mk.girdi_kayit["s"].dtype)
                mk.girdi_kayit["n"] += ham[k].shape[1]
            if mk.girdi_ablasyon is not None:
                ham[k] = mk.girdi_ablasyon.to(ham[k].dtype)[:, None].expand(-1, ham[k].shape[1])
        kidx = {b: i for i, b in enumerate(self.kopruler)}
        for b in self.baglar:                                         # göz bağları: iç (kopyanın kendi anahtarıyla) ve köprüler
            if b.r_kay != GOZ or b.k_hed not in y["off"] or b.k_kay not in drives:
                continue
            sec = torch.as_tensor(np.flatnonzero(self._pr_reg == b.r_hed), device=dev)
            mh = self.kopyalar[b.k_hed - 1]
            x = ham[b.k_kay][sec]
            if b.kopru:
                x = x * y["anahtar"][kidx[b]][:, None] * self.kopru_kapi[f"k{b.tohum()}"]
            elif mh.pr_anahtar is not None:
                x = x * mh.pr_anahtar[sec][:, None]
            I = I.index_add(0, m0.pr_idx[sec] + y["off"][b.k_hed], x)
        V = tiles.new_zeros(y["n"], B)
        S = torch.zeros_like(V) if cfg.stp else None
        abl = [(self.kopyalar[k - 1].ablasyon[0] + y["off"][k], self.kopyalar[k - 1].ablasyon[1])
               for k in bil if self.kopyalar[k - 1].ablasyon is not None]
        kay = [(k, self.kopyalar[k - 1].ort_kayit) for k in bil if self.kopyalar[k - 1].ort_kayit is not None]

        def abl_kay(V, t):                                            # §110 Aşama 4 K2 (ayrı çekirdekle aynı sıra: önce değiştir, sonra kaydet)
            for idx, ort in abl:
                V = V.index_copy(0, idx, ort[t].to(V.dtype)[:, None].expand(-1, V.shape[1]))
            for k, kk in kay:
                kk["s"][t] += V[y["off"][k]:y["off"][k] + N].detach().sum(1).to(kk["s"].dtype)
            return V
        T_ = m0.adim_override or cfg.steps
        for t in range(T_):
            V = abl_kay(V, t)
            a = torch.relu(V)
            if cfg.activation == "sat":
                a = torch.tanh(a)
            out = a
            if cfg.stp:
                out = out * (1 + phi * S).clamp(min=0)
                S = S + (a - S) / tau_s
            rec = _SparseMatmul.apply(w, out, y["crow"], y["col"], y["crow_t"], y["col_t"], y["perm_t"], y["post"], y["pre"], w_t)
            if cfg.modulators:                                        # her kopyanın kendi hacim iletimi (kendi nöronlarına)
                carp = []
                for k in bil:
                    m = self.kopyalar[k - 1]
                    ak = a[y["off"][k]:y["off"][k] + N]
                    M = ak.new_zeros(m.n_mod_types, B).index_add_(0, m.mod_j, m._sel(ak, m.mod_idx)) / m.mod_cnt[:, None]
                    lg = ak.new_zeros(m._n_types, B).index_add_(0, m.modp_k, m.mod_beta[:, None] * m._sel(M, m.modp_j))
                    carp.append(torch.exp(m._sel(lg, m.type_id)))
                rec = rec * torch.cat(carp)
            V = (1 - lam) * V + lam * (rec + bia + I)
        V = abl_kay(V, T_)
        for k, kk in kay:
            kk["n"] += B
        return {k: V[y["off"][k]:y["off"][k] + N] for k in bil}


class _bos:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False
