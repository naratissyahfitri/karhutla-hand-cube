"""Ubah file JPG/PNG di folder 'gambar' menjadi awan partikel 3D padat (kubah bulat).
Semua gambar memakai SKALA YANG SAMA, jadi ukurannya konsisten."""
import glob
import os

import cv2
import numpy as np

HAPUS_LATAR = True      # True = potong otomatis ke objeknya (latar gelap dibuang)
TEBAL = 0.45            # tinggi kubah 3D (satuan dunia); 0 = gambar datar
RESOLUSI = 960          # resolusi sampling warna/posisi (makin besar makin tajam)
AMBANG = 14             # beda warna dari latar yang dianggap objek (kecil = tanah gelap ikut)
DEPAN = 0.80            # porsi partikel di muka depan (sisanya muka belakang)


def _pisahkan_objek(img):
    t, l = img.shape[:2]
    penuh = np.ones((t, l), np.uint8)
    if not HAPUS_LATAR:
        return penuh
    tepi = np.vstack([img[0], img[-1], img[:, 0], img[:, -1]]).astype(float)
    latar = np.median(tepi, 0)
    if np.mean(np.linalg.norm(tepi - latar, axis=1) < 30) > 0.8:     # latar polos
        mask = (np.linalg.norm(img.astype(float) - latar, axis=2) > AMBANG).astype(np.uint8)
    else:                                                            # latar ramai
        m = np.zeros((t, l), np.uint8)
        kotak = (int(l * .04), int(t * .04), int(l * .92), int(t * .92))
        cv2.grabCut(img, m, kotak, np.zeros((1, 65)), np.zeros((1, 65)), 5,
                    cv2.GC_INIT_WITH_RECT)
        mask = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    if HAPUS_LATAR:                                          # buang garis kisi tipis & bintik
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if HAPUS_LATAR and kontur:                               # hanya objek terbesar
        kontur = [max(kontur, key=cv2.contourArea)]
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, kontur, -1, 1, cv2.FILLED)       # tutup lubang di dalam objek
    return mask if mask.mean() > 0.03 else penuh


def _siapkan(path):
    asli = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if asli is None:
        return None
    s = RESOLUSI / max(asli.shape[:2])
    img = cv2.resize(asli, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    mask = _pisahkan_objek(img)
    ys, xs = np.nonzero(mask)
    kotak = (xs.min(), xs.max() + 1, ys.min(), ys.max() + 1)
    return img, mask, xs, ys, kotak


def _bentuk(data, ukur):
    img, mask, xs, ys, (x0, x1, y0, y1) = data
    # kubah bulat sempurna: profil seperempat lingkaran dari tepi ke pusat objek
    jarak = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    t = np.clip(jarak / (jarak.max() + 1e-6), 0, 1)
    kubah = np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1)) * TEBAL

    def bentuk(n):
        rng = np.random.default_rng(1)
        i = rng.choice(len(xs), n, replace=len(xs) < n)       # tanpa pengulangan = merata
        x, y = xs[i], ys[i]
        gx = x + rng.uniform(-0.5, 0.5, n)
        gy = y + rng.uniform(-0.5, 0.5, n)
        depan = rng.random(n) < DEPAN
        z = np.where(depan, 1, -1) * kubah[y, x]
        pos = np.stack([(gx - (x0 + x1) / 2) * ukur,
                        ((y0 + y1) / 2 - gy) * ukur,
                        z], 1)
        warna = np.clip(img[y, x][:, ::-1] / 255.0 * 1.05 + 0.02, 0, 1)
        warna = np.where(depan[:, None], warna, warna * 0.8)   # muka belakang sedikit lebih gelap
        return pos, warna

    return bentuk


def muat(folder, lebar_maks=2.4, tinggi_maks=2.4):
    nama, data = [], []
    for path in sorted(glob.glob(os.path.join(glob.escape(folder), "*"))):
        if path.lower().endswith((".jpg", ".jpeg", ".png")):
            d = _siapkan(path)
            if d:
                n = os.path.splitext(os.path.basename(path))[0]
                nama.append("FOTO " + n.encode("ascii", "ignore").decode())
                data.append(d)
                print("Gambar dimuat:", os.path.basename(path))
    if not data:
        return []
    # satu skala untuk SEMUA gambar: yang terbesar tepat muat, lainnya mengikuti skala yang sama
    ukur = min(min(lebar_maks / (k[1] - k[0]), tinggi_maks / (k[3] - k[2]))
               for *_, k in data)
    return [(n, _bentuk(d, ukur)) for n, d in zip(nama, data)]
