#!/usr/bin/env python3
"""
§84 Canlı video izleyici (kullanıcı 15.10): RGB ve termal sinek modelleri aynı pencerede, yan yana, val kümesindeki gerçek
video dizileri üzerinde kare kare çalışır. Yeşil = gerçek insan, turuncu = doğru tespit (IoU ≥ 0,3), kırmızı = yanlış alarm.
Tespit, değerlendirmeyle aynı yoldan yapılır (bindirmeli karolama 0,5, merkez7p2 kod çözme, iki göz birleştirme, önek NMS).
Dizi: manifest'teki özgün dosyanın klasörü ve sondaki kare numarası (yalnız val; test kümesi kullanılmaz).

Eşikler (varsayılan): val'de F1'i en yüksek yapan değer — RGB uzun_80_rgb 0,35 (kesinlik 0,47, duyarlılık 0,33, görüntü başına
1,5 yanlış alarm), termal uzun_75 0,40 (0,33 / 0,33, 2,3 yanlış alarm).
Tuşlar: boşluk dur / devam · . (dururken) bir kare · + / − iki eşik · a / z RGB eşiği · k / m termal eşiği · r / t sıradaki
        RGB / termal dizisi (büyük harf: geri) · 1 2 3 kare atlama · q ya da Esc çıkış
Diziler: val + eğitim (etikette "[eğitimde görüldü]") + testten yalnız VisDrone (kullanıcı isteği); --test bütün testi ekler.
Kullanım: py -3 tools/canli_video.py [--rgb-run uzun_80_rgb] [--th-run uzun_75] [--esik 0.3] [--rgb-dizi ...] [--th-dizi ...]
"""
from __future__ import annotations

import os

os.environ.setdefault("FLYBRAIN_DECODE", "merkez7p2")
os.environ.setdefault("FLYBRAIN_OVERLAP", "0.5")

import argparse  # noqa: E402
import csv  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import tools.train_flybrain as tf  # noqa: E402
from flybrain.detection import decode_cpu, merge_top  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PANEL_W = 900
SETAD = {"wisard": "WiSARD", "rgbtdroneperson": "RGBT", "birdsai": "BIRDSAI", "hit_uav": "HIT-UAV", "visdrone": "VisDrone"}


def font(n, kalin=False):
    for f in (("segoeuib.ttf" if kalin else "segoeui.ttf"), "arial.ttf"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{f}", n)
        except OSError:
            pass
    return ImageFont.load_default()


F_B, F_S = font(20, True), font(16)


SPLIT_AD = {"val": "val", "train": "eğitimde görüldü", "test": "test"}


def diziler(modality: str, test_setleri=("visdrone",)) -> dict:
    """Görüntüleri özgün video dizisine grupla (manifest'teki özgün dosya): anahtar = (set, bölme, özgün klasör + sondaki sayı
    hariç ad); kare sırası = o sayı. val ve eğitim bölmeleri; test yalnız test_setleri'ndekiler ("*" = hepsi).
    VisDrone DET'te anahtar video kimliği (0000289_02999_d_… → 0000289): aynı uçuştan ~500 kare arayla anlık görüntüler."""
    yol = {}
    for sp in ("val", "train", "test"):
        d = tf.DATA / modality / "images" / sp
        if d.is_dir():
            yol.update({f"images/{sp}/{p.name}": p for p in tf.list_images(modality, sp)})
    by = {}
    with open(tf.DATA / modality / "manifest.csv", encoding="utf-8") as h:
        for r in csv.DictReader(h):
            sp = r["output"].split("/")[1]
            if r["output"] not in yol or (sp == "test" and "*" not in test_setleri and r["dataset"] not in test_setleri):
                continue
            o = Path(r["original"].replace("\\", "/"))
            if r["dataset"] == "visdrone":
                kok, no = o.stem.split("_")[0], int(o.stem.split("_")[1])
            else:
                m = re.match(r"^(.*?)(\d+)$", o.stem)
                kok, no = (m.group(1), int(m.group(2))) if m else (o.stem, 0)
            by.setdefault((r["dataset"], sp, f"{o.parent.name}/{kok}"), []).append((no, yol[r["output"]]))
    return {k: [p for _, p in sorted(v)] for k, v in by.items() if len(v) >= (5 if k[0] == "visdrone" else 40)}


def sirala(d: dict) -> list:
    """önce val, sonra VisDrone, sonra eğitim dizileri; her grupta uzundan kısaya (termal WiSARD en sonda: model orada ≈ 0)"""
    return sorted(d, key=lambda k: ({"val": 0, "test": 1, "train": 2}[k[1]], k[0] == "wisard" and "IR" in k[2], -len(d[k])))


def etiket(k) -> str:
    klasor = f"video {k[2].split('/')[1]}" if k[0] == "visdrone" else k[2].split("/")[0]
    return f"{SETAD.get(k[0], k[0])} {klasor} [{SPLIT_AD[k[1]]}]"


class Model:
    def __init__(self, run: str):
        ck = torch.load(ROOT / "results/flybrain" / run / "best.pt", map_location="cpu", weights_only=False)
        self.args = ck["args"]
        self.m = tf.build(argparse.Namespace(**self.args), DEV)
        self.m.load_state_dict(ck["model"])
        self.m.eval()
        self.ch = self.m.cfg.in_channels
        self.tiler = tf.tiler_for(self.m, self.args.get("pad", "zero"))
        self.run, self.it = run, ck.get("iter")

    @torch.no_grad()
    def tespit(self, p: Path):
        img = tf.load_image(p, self.ch)
        _, H, W = img.shape
        tiles, org = self.tiler.extract(img)
        dets = []
        for i in range(0, len(tiles), 128):
            dets += decode_cpu(self.m(tiles[i:i + 128].to(DEV)), self.m.eye, score_thr=0.01, max_det=100)
        merged = merge_top(dets, org, H, W, 0.5, 300, True)
        return img, merged.numpy() if len(merged) else np.zeros((0, 5), np.float32), tf.load_boxes(p, H, W).numpy()


def iou(a, b):
    """a [n,4], b [m,4] (y, x, h, w) → [n, m]"""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    y1 = np.maximum(a[:, None, 0], b[None, :, 0]); x1 = np.maximum(a[:, None, 1], b[None, :, 1])
    y2 = np.minimum(a[:, None, 0] + a[:, None, 2], b[None, :, 0] + b[None, :, 2])
    x2 = np.minimum(a[:, None, 1] + a[:, None, 3], b[None, :, 1] + b[None, :, 3])
    inter = np.clip(y2 - y1, 0, None) * np.clip(x2 - x1, 0, None)
    return inter / (a[:, None, 2] * a[:, None, 3] + b[None, :, 2] * b[None, :, 3] - inter + 1e-9)


def esle(det, gt, thr=0.3):
    """açgözlü eşleme (skor sırası): doğru tespit bayrakları ve bulunan gerçek kutular"""
    ok = np.zeros(len(det), bool)
    bulundu = np.zeros(len(gt), bool)
    M = iou(det[:, :4], gt[:, :4])
    for i in range(len(det)):
        if not len(gt):
            break
        j = int(np.argmax(np.where(bulundu, -1, M[i])))
        if not bulundu[j] and M[i, j] >= thr:
            ok[i], bulundu[j] = True, True
    return ok, bulundu


def panel(baslik, alt, img, det, gt, esik):
    a = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    if a.shape[2] == 1:
        a = np.repeat(a, 3, 2)
    H, W = a.shape[:2]
    s = PANEL_W / W
    im = Image.fromarray(a).resize((PANEL_W, int(H * s)), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    det = det[det[:, 4] >= esik] if len(det) else det
    ok, bulundu = esle(det, gt)
    for (y, x, h, w), b in zip(gt[:, :4], bulundu):
        d.rectangle([x * s - 2, y * s - 2, (x + w) * s + 2, (y + h) * s + 2], outline=(60, 220, 90), width=2)
    for (y, x, h, w, sc), o in zip(det, ok):
        c = (255, 160, 30) if o else (235, 50, 50)
        d.rectangle([x * s, y * s, (x + w) * s, (y + h) * s], outline=c, width=2)
        d.text((x * s, y * s - 17), f"{sc:.2f}".replace(".", ","), fill=c, font=F_S)
    ust = Image.new("RGB", (PANEL_W, 64), (14, 17, 22))
    u = ImageDraw.Draw(ust)
    u.text((12, 6), baslik, fill=(235, 238, 242), font=F_B)
    u.text((12, 36), alt + f" · gerçek {len(gt)} · bulunan {int(bulundu.sum())} · yanlış alarm {int((~ok).sum())}",
           fill=(170, 178, 188), font=F_S)
    out = Image.new("RGB", (PANEL_W, 64 + im.height), (14, 17, 22))
    out.paste(ust, (0, 0))
    out.paste(im, (0, 64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb-run", default="uzun_80_rgb")
    ap.add_argument("--th-run", default="uzun_75")
    ap.add_argument("--esik-rgb", type=float, default=0.35)
    ap.add_argument("--esik-th", type=float, default=0.40)
    ap.add_argument("--rgb-dizi", default="", help="dizi adında geçen metin (ör. VIS_0025)")
    ap.add_argument("--th-dizi", default="", help="dizi adında geçen metin (ör. Karen_FLIR_IR_1)")
    ap.add_argument("--test", action="store_true", help="bütün test dizilerini de ekle (varsayılan: testten yalnız VisDrone)")
    a = ap.parse_args()
    print("modeller yükleniyor…", flush=True)
    mR, mT = Model(a.rgb_run), Model(a.th_run)
    ts = ("*",) if a.test else ("visdrone",)
    dR, dT = diziler("rgb640", ts), diziler("thermal", ts)
    kR, kT = sirala(dR), sirala(dT)
    print(f"RGB dizileri ({len(kR)}):", *[f"  {i}: {etiket(k)} ({len(dR[k])} kare)" for i, k in enumerate(kR)], sep="\n")
    print(f"termal dizileri ({len(kT)}):", *[f"  {i}: {etiket(k)} ({len(dT[k])} kare)" for i, k in enumerate(kT)], sep="\n")
    iR = next((i for i, k in enumerate(kR) if a.rgb_dizi and a.rgb_dizi in k[2]), 0)
    iT = next((i for i, k in enumerate(kT) if a.th_dizi and a.th_dizi in k[2]), 0)
    fR = fT = 0
    eR, eT, adim, dur = a.esik_rgb, a.esik_th, 1, False
    win = "Sinek beyni canli: RGB | termal"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 2 * PANEL_W + 8, 818)
    t_son = time.time()
    while True:
        kr, kt = kR[iR], kT[iT]
        pr, pt = dR[kr][fR % len(dR[kr])], dT[kt][fT % len(dT[kt])]
        t0 = time.time()
        imgR, detR, gtR = mR.tespit(pr)
        imgT, detT, gtT = mT.tespit(pt)
        sure = time.time() - t0
        A = panel(f"RGB · {mR.run} (iterasyon {mR.it:,})".replace(",", "."),
                  f"{etiket(kr)} · dizi {iR + 1}/{len(kR)} · kare {fR % len(dR[kr]) + 1}/{len(dR[kr])}",
                  imgR, detR, gtR, eR)
        B = panel(f"Termal · {mT.run} (iterasyon {mT.it:,})".replace(",", "."),
                  f"{etiket(kt)} · dizi {iT + 1}/{len(kT)} · kare {fT % len(dT[kt]) + 1}/{len(dT[kt])}",
                  imgT, detT, gtT, eT)
        Hh = max(A.height, B.height)
        tuval = Image.new("RGB", (2 * PANEL_W + 8, Hh + 34), (8, 10, 13))
        tuval.paste(A, (0, 0))
        tuval.paste(B, (PANEL_W + 8, 0))
        dd = ImageDraw.Draw(tuval)
        fps = 1 / max(time.time() - t_son, 1e-6)
        t_son = time.time()
        v = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
        dd.text((12, Hh + 7), f"eşik RGB {v(eR)} / termal {v(eT)} · kare atlama {adim} · model süresi {v(sure)} sn · {v(fps, 1)} kare/sn"
                f"{' · DURDU' if dur else ''} · yeşil gerçek · turuncu doğru tespit · kırmızı yanlış alarm · "
                f"boşluk dur · + − eşik (a z RGB, k m termal) · r t dizi · 1 2 3 hız · q çıkış", fill=(200, 206, 214), font=F_S)
        cv2.imshow(win, cv2.cvtColor(np.asarray(tuval), cv2.COLOR_RGB2BGR))
        k = cv2.waitKey(1 if not dur else 0) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord(" "):
            dur = not dur
        elif k in (ord("+"), ord("=")):
            eR, eT = min(0.95, eR + 0.05), min(0.95, eT + 0.05)
        elif k in (ord("-"), ord("_")):
            eR, eT = max(0.05, eR - 0.05), max(0.05, eT - 0.05)
        elif k in (ord("a"), ord("z")):
            eR = min(0.95, max(0.05, eR + (0.05 if k == ord("a") else -0.05)))
        elif k in (ord("k"), ord("m")):
            eT = min(0.95, max(0.05, eT + (0.05 if k == ord("k") else -0.05)))
        elif k in (ord("r"), ord("R")):
            iR, fR = (iR + (1 if k == ord("r") else -1)) % len(kR), 0
        elif k in (ord("t"), ord("T")):
            iT, fT = (iT + (1 if k == ord("t") else -1)) % len(kT), 0
        elif k in (ord("1"), ord("2"), ord("3")):
            adim = {ord("1"): 1, ord("2"): 3, ord("3"): 10}[k]
        if not dur or k == ord("."):
            fR, fT = fR + adim, fT + adim
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
