#!/usr/bin/env python3
"""§111 son plan Aşama 1: çok ölçekli büyüyen beyinde KOPYA budaması (eğitimsiz; plan results/rapor/111_son_plan.md, kullanıcı 25.11 "Evet, başla").

Geri doğru eleme: her turda kalan kopyaların her biri (kopya 1 hariç) tek tek sökülüp val800'de (eğitimdeki küme: random.Random(0).sample(val, 800))
ölçülür; havuzlanmış düşüşü en küçük aday ölçütü sağlıyorsa kalıcı sökülür, sağlamıyorsa durulur.
  Ölçüt: havuzlanmış val800 düşüşü ≤ --esik (0,003) ve BIRDSAI / HIT-UAV / WiSARD'ın hiçbirinde düşüş > --set-esik (0,005); düşüşler hep BAŞLANGIÇ
  modeline göre (birikmez).
Sökme: aynı ölçekteki (toplamsal kapılı) kopya → yalnız terimi düşer. Bir ölçeğin TEK kopyası → o ölçek ve görünümü tamamen kalkar. Bir ölçek
grubunun ilk kopyası grupta başka kopya varken sökülmez (grup kapısı biçim değiştirirdi).
Kullanım: py -3 tools/kopya_buda_111.py --kosu h111/M_t3_K6 --cikti h111/M_t3_bud [--esik 0.003 --set-esik 0.005]
          (yalnız sökme, ölçmeden): --sok 6,5"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("FLYBRAIN_DECODE", "merkez7p2")
os.environ.setdefault("FLYBRAIN_OVERLAP", "0.5")
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from flybrain.buyume import Yapi  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
RAPOR = ROOT / "results" / "rapor"
SETLER = ["birdsai", "hit_uav", "wisard", "rgbtdroneperson"]


def grup_ilk(y: Yapi, c: int) -> bool:
    k = y.olcek_of(c)
    return k != 1 and all(y.olcek_of(j) != k for j in range(1, c))


def sok(args_d: dict, sd: dict, c: int):
    """Kopya c'yi (1'den; c ≥ 2) söker → (yeni args sözlüğü, yeni durum sözlüğü, yeni yapı, kalkan görünüm ölçeği ya da None)."""
    y = Yapi.oku(args_d["kopya_yapi"])
    if c < 2 or c > y.K or y.sokulen:
        raise ValueError(f"kopya {c} sökülemez (K {y.K}, sokulen {y.sokulen})")
    k = y.olcek_of(c)
    ayni = [j for j in range(1, y.K + 1) if y.olcek_of(j) == k]
    if grup_ilk(y, c) and len(ayni) > 1:
        raise ValueError(f"kopya {c} ölçek 1/{k} grubunun ilki ve grupta başka kopya var ({ayni})")
    kalkan = k if (k != 1 and ayni == [c]) else None
    y2 = Yapi.oku(y.json())
    y2.K = y.K - 1
    y2.olcek = [y.olcek_of(j) for j in range(1, y.K + 1) if j != c] if y.olcek else []
    y2.dondurulmus = sorted({j - (1 if j > c else 0) for j in y.dondurulmus if j != c})
    if kalkan is not None:
        y2.gorunum = [g for g in y.gorunum if int(g) != kalkan]
    s2 = {}
    for ad, v in sd.items():
        if ad.startswith("kopyalar."):
            i = int(ad.split(".")[1])
            if i == c - 1:
                continue
            if i > c - 1:
                ad = "kopyalar." + str(i - 1) + ad[len(f"kopyalar.{i}"):]
        s2[ad] = v
    kp = sd["kapi"].clone()
    s2["kapi"] = torch.cat([kp[:c - 2], kp[c - 1:]])
    return dict(args_d, kopya_yapi=y2.json()), s2, y2, kalkan


def kur(args_d: dict, sd: dict, device):
    from tools.train_flybrain import build
    m = build(argparse.Namespace(**args_d), device)
    m.load_state_dict(sd)
    return m.eval()


def olc(args_d, sd, device, val_sub):
    from tools.train_flybrain import evaluate
    m = kur(args_d, sd, device)
    t = time.time()
    r = evaluate(m, val_sub, m.kopyalar[0].cfg.in_channels, device, pad_mode=args_d.get("pad", "replicate"))
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    out = {"havuz": r["mAP50"], **{s: r["by_dataset"].get(s, {}).get("mAP50", float("nan")) for s in SETLER}, "sn": round(time.time() - t)}
    out["uc"] = (out["birdsai"] + out["hit_uav"] + out["wisard"]) / 3
    return out


def tr(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kosu", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--esik", type=float, default=0.003)
    ap.add_argument("--set-esik", type=float, default=0.005)
    ap.add_argument("--sok", default="", help="ölçmeden doğrudan sök (virgüllü, büyükten küçüğe uygulanır)")
    ap.add_argument("--tag", default="111_budama")
    a = ap.parse_args()
    D = ROOT / "results" / "flybrain"
    ck = torch.load(D / a.kosu / "best.pt", map_location="cpu", weights_only=False)
    args_d, sd = dict(ck["args"]), ck["model"]
    hedef = D / a.cikti
    hedef.mkdir(parents=True, exist_ok=True)
    RAPOR.mkdir(parents=True, exist_ok=True)
    if a.sok:
        for c in sorted((int(x) for x in a.sok.split(",")), reverse=True):
            args_d, sd, y, kalkan = sok(args_d, sd, c)
            print(f"sökülen kopya {c} → yapı {y.json()} (kalkan görünüm {kalkan})")
        torch.save(dict(ck, model=sd, args=args_d, kaynak=f"{a.kosu} − kopya {a.sok}"), hedef / "best.pt")
        return
    from tools.train_flybrain import list_images
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = list_images(args_d.get("modality", "thermal"), "val")
    val_sub = random.Random(0).sample(val, min(800, len(val)))
    print(f"[{time.strftime('%H:%M:%S')}] başlangıç ölçümü: {a.kosu} ({Yapi.oku(args_d['kopya_yapi']).json()})", flush=True)
    taban = olc(args_d, sd, device, val_sub)
    print(f"  taban val800 havuz {taban['havuz']:.4f} {taban}", flush=True)
    turlar, sokulen_ad, kimlik = [], [], list(range(1, Yapi.oku(args_d["kopya_yapi"]).K + 1))   # kimlik: şimdiki sıradaki kopyanın özgün numarası
    while True:
        y = Yapi.oku(args_d["kopya_yapi"])
        adaylar = []
        for c in range(2, y.K + 1):
            try:
                a2, s2, y2, kalkan = sok(args_d, sd, c)
            except ValueError as e:
                print(f"  aday k{kimlik[c - 1]} atlandı: {e}", flush=True)
                continue
            r = olc(a2, s2, device, val_sub)
            dus = {s: taban[s] - r[s] for s in ("havuz", "birdsai", "hit_uav", "wisard", "uc", "rgbtdroneperson")}
            ok = dus["havuz"] <= a.esik and all(dus[s] <= a.set_esik for s in ("birdsai", "hit_uav", "wisard"))
            adaylar.append({"kopya": kimlik[c - 1], "sira": c, "olcek": y.olcek_of(c), "kalkan_gorunum": kalkan, "sonuc": r, "dusus": dus, "uygun": ok})
            print(f"  [{time.strftime('%H:%M:%S')}] tur {len(turlar) + 1}: k{kimlik[c - 1]} (1/{y.olcek_of(c)}) söküldüğünde havuz {r['havuz']:.4f} "
                  f"(düşüş {dus['havuz']:+.4f}), üç set {r['uc']:.4f}, WiSARD {r['wisard']:.3f}, uygun {ok}, {r['sn']} sn", flush=True)
        uygun = [x for x in adaylar if x["uygun"]]
        secilen = min(uygun, key=lambda x: x["dusus"]["havuz"]) if uygun else None
        turlar.append({"yapi": y.json(), "kimlik": list(kimlik), "adaylar": adaylar, "secilen": secilen["kopya"] if secilen else None})
        if secilen is None:
            print("  uygun aday yok → budama bitti", flush=True)
            break
        args_d, sd, y2, _ = sok(args_d, sd, secilen["sira"])
        kimlik.pop(secilen["sira"] - 1)
        sokulen_ad.append(secilen["kopya"])
        print(f"  → kopya {secilen['kopya']} kalıcı söküldü; yapı {y2.json()}", flush=True)
        if y2.K <= 1:
            break
    son = turlar[-1]
    sonuc = {"kaynak": a.kosu, "taban": taban, "turlar": turlar, "sokulen": sokulen_ad, "kalan_kimlik": kimlik, "esik": a.esik, "set_esik": a.set_esik,
             "yapi": Yapi.oku(args_d["kopya_yapi"]).json()}
    if sokulen_ad:
        torch.save(dict(ck, model=sd, args=args_d, kaynak=f"{a.kosu} − kopya {sokulen_ad}"), hedef / "best.pt")
    (RAPOR / f"{a.tag}.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# §111 kopya budaması: {a.kosu} (eğitimsiz, val800)", "",
         f"Geri doğru eleme; ölçüt: havuzlanmış düşüş ≤ {tr(a.esik, 3)} ve BIRDSAI / HIT-UAV / WiSARD'da düşüş ≤ {tr(a.set_esik, 3)} (hep başlangıç modeline göre). "
         f"Kod çözme {os.environ.get('FLYBRAIN_DECODE')}, bindirme {os.environ.get('FLYBRAIN_OVERLAP')}.", "",
         f"**Başlangıç** ({Yapi.oku(ck['args']['kopya_yapi']).json()}): havuz {tr(taban['havuz'])}, BIRDSAI {tr(taban['birdsai'], 3)}, HIT-UAV {tr(taban['hit_uav'], 3)}, "
         f"WiSARD {tr(taban['wisard'], 3)}, RGBT {tr(taban['rgbtdroneperson'], 3)}, üç set {tr(taban['uc'])}; {taban['sn']} sn", ""]
    for i, t in enumerate(turlar, 1):
        L += [f"## Tur {i} (kopyalar {t['kimlik']})", "", "| sökülen | ölçek | havuz | düşüş | BIRDSAI | HIT-UAV | WiSARD | RGBT | üç set | uygun |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for x in t["adaylar"]:
            r, d = x["sonuc"], x["dusus"]
            L.append(f"| k{x['kopya']}{' (görünüm 1/' + str(x['kalkan_gorunum']) + ' kalkar)' if x['kalkan_gorunum'] else ''} | 1/{x['olcek']} | {tr(r['havuz'])} | "
                     f"{d['havuz']:+.4f} | {tr(r['birdsai'], 3)} | {tr(r['hit_uav'], 3)} | {tr(r['wisard'], 3)} | {tr(r['rgbtdroneperson'], 3)} | {tr(r['uc'])} | "
                     f"{'✅' if x['uygun'] else '—'} |")
        L += ["", f"Seçilen: {('kopya ' + str(t['secilen'])) if t['secilen'] else 'yok (budama biter)'}", ""]
    L += [f"**Sonuç:** sökülen kopyalar {sokulen_ad or 'yok'}; kalan yapı {sonuc['yapi']}" + (f" → `{a.cikti}/best.pt`" if sokulen_ad else "")]
    (RAPOR / f"{a.tag}.md").write_text("\n".join(L), encoding="utf-8")
    print(f"✓ {a.tag}.md; sökülen {sokulen_ad}", flush=True)


if __name__ == "__main__":
    main()
