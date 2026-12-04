#!/usr/bin/env python3
"""Termal son model (agirliklar/M_t3_bud_termal.pt; büyüyen çok ölçekli beyin, 5 kopya) yükleme ve ileri geçiş testi (CPU).
(a) Yapı: 5 kopya, ölçekler [1, 2, 1, 1, 1], girdide bir ek görünüm (1/2), 204.519 öğrenilen parametre.
(b) İki ayrı yükleme aynı girdide birebir aynı çıktıyı verir (tamponlar konnektomdan belirlenimli kurulur).
(c) Çıktı biçimi: kolon başına ısı, ofset, log boyut; sayılar sonlu.
Çalıştır: py -3 tests/test_son_model.py"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools.agirlik import yukle  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
W = ROOT / "agirliklar" / "M_t3_bud_termal.pt"

if __name__ == "__main__":
    a = yukle(W, "cpu")
    y = a.yapi
    n = sum(p.numel() for p in a.parameters())
    print(f"(a) kopya {y.K}, ölçekler {y.olcek}, görünümler {y.gorunum}, öğrenilen parametre {n:,}")
    assert y.K == 5 and [int(k) for k in y.olcek] == [1, 2, 1, 1, 1] and [int(k) for k in y.gorunum] == [2] and n == 204519
    m0 = a.kopyalar[0]
    g = torch.Generator().manual_seed(7)
    x = torch.rand(2, m0.cfg.in_channels * 2, m0.eye.height, m0.eye.width, generator=g)
    with torch.no_grad():
        o1 = a(x)
        o2 = yukle(W, "cpu")(x)
    for k in ("heat", "offset", "logsize"):
        assert torch.equal(o1[k], o2[k]), k
        assert torch.isfinite(o1[k]).all(), k
    print(f"(b) iki yükleme birebir aynı; (c) ısı {tuple(o1['heat'].shape)}, ofset {tuple(o1['offset'].shape)}, "
          f"log boyut {tuple(o1['logsize'].shape)}")
    assert o1["heat"].shape == (2, m0.n_columns) and o1["offset"].shape == (2, m0.n_columns, 2)
    print("test_son_model: geçti")
