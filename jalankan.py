"""
Kubus Hologram versi VS Code (tanpa TouchDesigner).
Jalankan: python jalankan.py      Keluar: tekan Q      Layar penuh on/off: tekan F      Sembunyikan/tampilkan tulisan: tekan H
Ganti gambar:  KEPAL tangan (tangan mana pun)  |  N / spasi / panah kanan = berikutnya  |  B / panah kiri = sebelumnya
               1..9 = langsung ke gambar nomor sekian
"""
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

import foto_3d
import kubus_engine as M

KAMERA = 0                      # ganti 1 atau 2 kalau webcam tidak terbuka
LEBAR, TINGGI = 1600, 900       # resolusi gambar; ditampilkan memenuhi layar
LAYAR_PENUH = True
ISI_LAYAR = "regang"            # "regang": semua gambar kamera terlihat, penuh layar
                                # "potong": tanpa melar, tapi tepinya terpotong (zoom)
TANGAN_GANTI = "Mana saja"      # kepal tangan MANA PUN = ganti gambar (paling mudah; label kiri/kanan MediaPipe sering tertukar).
                                # Mau dibatasi satu tangan? isi "Right" (tangan kanan) atau "Left" (kiri)
GANTI_OTOMATIS = 0              # detik. 0 = hanya manual (kepal/keyboard). Isi misalnya 8 = gambar berganti sendiri tiap 8 detik
BESAR_TAMPIL = 0.58             # tinggi kubus = 58% tinggi layar (lebih kecil = kubus makin kecil)
BESAR_GAMBAR = 2.45             # ukuran gambar (satuan dunia; kubus = 2.2). Tidak ikut mengecil saat kubus dikecilkan
UKURAN = 1.0                    # pengali tambahan untuk BESAR_TAMPIL
KERANGKA = True                 # tampilan tangan: garis putih tipis + titik di ujung jari; False = disembunyikan
JUMLAH_PARTIKEL = 200000        # makin banyak = makin padat/jelas         # turunkan (misalnya 20000) kalau komputer terasa berat
NAMA_JENDELA = "Kubus Hologram"
FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(FOLDER, "hand_landmarker.task")
URL_MODEL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
WARNA_TANGAN = (255, 255, 255)   # kedua tangan satu warna: putih
UJUNG_JARI = (4, 8, 12, 16, 20)  # jempol, telunjuk, tengah, manis, kelingking
K = TINGGI / 720                # pengali ukuran agar sama di resolusi berbeda
F_KAMERA = (LEBAR / 2) / np.tan(np.radians(22.5))
PX_PER_SATUAN = F_KAMERA / 13   # piksel per satuan dunia pada skala 1


def proyeksi(pos, pusat, skala):
    """Titik 3D -> koordinat layar (float) dan kedalaman z."""
    q = pos - (0, 4.3, 13)                       # posisi kamera
    c, s = np.cos(np.radians(17)), np.sin(np.radians(17))
    y = q[:, 1] * c - q[:, 2] * s
    z = q[:, 1] * s + q[:, 2] * c
    y0, z0 = -4.3 * c + 13 * s, -4.3 * s - 13 * c
    px = pusat[0] + F_KAMERA * (q[:, 0] / -z) * skala
    py = pusat[1] - F_KAMERA * (y / -z - y0 / -z0) * skala
    return px, py, z


def gambar(pos, warna, ukuran, pusat, skala=1.0, kuat=1.0):
    """Gambar titik 3D di sekitar titik `pusat` pada layar hitam, plus efek cahaya."""
    px, py, z = proyeksi(pos, pusat, skala)
    urut = np.argsort(z)                         # yang jauh digambar dulu
    urut = urut[ukuran[urut] > 0]
    px, py = px[urut].astype(np.int32), py[urut].astype(np.int32)
    ok = (px >= 0) & (px < LEBAR - 1) & (py >= 0) & (py < TINGGI - 1)
    urut = urut[ok]
    idx = py[ok] * LEBAR + px[ok]                # indeks piksel datar
    bgr = (np.clip(warna[urut][:, ::-1], 0, 1) * 255).astype(np.uint8)
    uk = ukuran[urut]
    layar = np.zeros((TINGGI, LEBAR, 3), np.uint8)
    datar = layar.reshape(-1, 3)
    datar[idx] = bgr                              # semua titik minimal 1 piksel
    sedang = uk > 0.012                           # titik sedang: L 3 piksel
    if sedang.any():
        i2, c2 = idx[sedang], bgr[sedang]
        datar[i2 + 1] = c2
        datar[i2 + LEBAR] = c2
        besar = uk[sedang] > 0.016                # titik besar: persegi 2x2
        if besar.any():
            datar[i2[besar] + LEBAR + 1] = c2[besar]

    kecil = cv2.resize(layar, (LEBAR // 4, TINGGI // 4), interpolation=cv2.INTER_AREA)
    cahaya = cv2.resize(cv2.GaussianBlur(kecil, (0, 0), 4), (LEBAR, TINGGI))
    return cv2.addWeighted(layar, 1.0, cahaya, kuat, 0)


def batas_layar(tujuan, skala):
    """Jaga supaya kotak tidak keluar layar."""
    hw = 0.56 * M.LEBAR_KUBUS * PX_PER_SATUAN * skala
    hh = 0.56 * M.TINGGI_KUBUS * PX_PER_SATUAN * skala
    x = np.clip(tujuan[0], hw, LEBAR - hw) if 2 * hw < LEBAR else LEBAR / 2
    y = np.clip(tujuan[1], hh, TINGGI - hh) if 2 * hh < TINGGI else TINGGI / 2
    return np.array([x, y])


def gambar_tangan(layar, daftar):
    """Garis putih tipis di seluruh tangan, titik hanya di ujung jari. Tanpa efek cahaya."""
    for titik in daftar:
        p = [(int(x), int(y)) for x, y in titik]
        for a, b in M.TULANG:
            cv2.line(layar, p[a], p[b], WARNA_TANGAN, 1, cv2.LINE_AA)
        for u in UJUNG_JARI:
            cv2.circle(layar, p[u], max(2, int(3.5 * K)), WARNA_TANGAN, -1, cv2.LINE_AA)
    return layar


def gambar_indikator(layar, mesin):
    """Cincin kecil di pojok kanan atas: terisi saat kepalan terdeteksi, berkedip hijau saat gambar berganti.
    Jadi Anda tahu kepalan sudah terbaca atau belum."""
    pusat = (LEBAR - int(60 * K), int(60 * K))
    r = int(26 * K)
    if mesin.progres > 0.0:
        cv2.circle(layar, pusat, r, (90, 90, 90), max(2, int(3 * K)), cv2.LINE_AA)
        cv2.ellipse(layar, pusat, (r, r), -90, 0, 360 * mesin.progres, (0, 200, 255), max(3, int(5 * K)), cv2.LINE_AA)
        cv2.putText(layar, "KEPAL", (pusat[0] - int(34 * K), pusat[1] + r + int(26 * K)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * K, (0, 200, 255), 1, cv2.LINE_AA)
    if mesin.kilat > 0.0:
        cv2.circle(layar, pusat, int(r * (1 + 0.6 * (1 - mesin.kilat))), (80, 255, 120),
                   max(3, int(5 * K)), cv2.LINE_AA)
    return layar


def potong_sesuai_layar(frame):
    t, l = frame.shape[:2]
    if l / t > LEBAR / TINGGI:
        baru = int(t * LEBAR / TINGGI)
        return frame[:, (l - baru) // 2:(l - baru) // 2 + baru]
    baru = int(l * TINGGI / LEBAR)
    return frame[(t - baru) // 2:(t - baru) // 2 + baru]


def main():
    if not os.path.exists(MODEL):
        print("Mengunduh model tangan (sekali saja)...")
        urllib.request.urlretrieve(URL_MODEL, MODEL + ".tmp")
        os.replace(MODEL + ".tmp", MODEL)

    with open(MODEL, "rb") as berkas:            # dibaca sebagai bytes: aman untuk path apa pun
        isi_model = berkas.read()
    vision = mp.tasks.vision
    opsi = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=isi_model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,       # lebih longgar: tangan mengepal & tangan yang saling menempel lebih mudah terdeteksi
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    kamera = cv2.VideoCapture(KAMERA)
    if not kamera.isOpened():
        raise SystemExit("Webcam tidak bisa dibuka. Coba ubah KAMERA = 1 di jalankan.py")
    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    foto = foto_3d.muat(os.path.join(FOLDER, "gambar"),
                        BESAR_GAMBAR, BESAR_GAMBAR)
    M.N_PARTIKEL = JUMLAH_PARTIKEL
    if foto:                                     # hanya foto Anda yang ditampilkan
        M.ADEGAN[:] = foto
    mesin = M.Mesin()

    cv2.namedWindow(NAMA_JENDELA, cv2.WINDOW_NORMAL)
    if LAYAR_PENUH:
        cv2.setWindowProperty(NAMA_JENDELA, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    mulai = lalu = time.perf_counter()
    cap_lalu = -1
    layar_tengah = np.array([LEBAR / 2, TINGGI / 2])
    pusat = layar_tengah.copy()
    skala_dasar = BESAR_TAMPIL * UKURAN * TINGGI / (PX_PER_SATUAN * M.TINGGI_KUBUS)
    skala = skala_dasar
    uji_sampai = 0.0                             # tombol uji: kubus tampil 5 detik tanpa tangan
    penuh = LAYAR_PENUH
    tulisan = True                               # tombol H: sembunyikan/tampilkan tulisan

    with vision.HandLandmarker.create_from_options(opsi) as pelacak:
        while True:
            ok, frame = kamera.read()
            if not ok:
                print("Gambar dari webcam terputus.")
                break
            frame = cv2.flip(frame, 1)           # seperti cermin
            if ISI_LAYAR == "potong":
                frame = potong_sesuai_layar(frame)
            M.ASPEK = frame.shape[1] / frame.shape[0]

            sekarang = time.perf_counter()
            cap = max(cap_lalu + 1, int((sekarang - mulai) * 1000))
            cap_lalu = cap
            hasil = pelacak.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), cap)
            frame = cv2.resize(frame, (LEBAR, TINGGI))

            tangan, gerakan = None, ""
            daftar_tangan, tengah_tangan, semua_titik = [], [], []
            pertama_layar = None
            g_kanan = g_kiri = ""
            ada_kepal = False
            kiri_layar = None                    # titik tangan kiri di layar: dipakai menggeser kubus
            for i, lm in enumerate(hasil.hand_landmarks):    # y dibalik supaya "atas" = positif
                titik_i = np.array([(p.x, 1 - p.y) for p in lm])
                titik_layar = np.column_stack([titik_i[:, 0] * LEBAR, (1 - titik_i[:, 1]) * TINGGI])
                sisi = hasil.handedness[i][0].category_name
                g = M.kenali_gerakan(titik_i)
                if tangan is None:
                    tangan = titik_i
                    pertama_layar = titik_layar
                semua_titik.append(titik_i)
                daftar_tangan.append(titik_layar)
                if g == "KEPAL" and TANGAN_GANTI in ("Mana saja", "Semua", "Any", sisi):
                    ada_kepal = True             # kepal (tangan mana pun, atau sesuai TANGAN_GANTI) = ganti gambar
                if sisi == TANGAN_GANTI:         # tangan kanan: kepal = ganti gambar
                    g_kanan = g
                else:                            # tangan kiri: menggeser kubus (L = buka, telapak = tutup)
                    g_kiri = g
                    kiri_layar = titik_layar
                tengah_tangan.append(titik_layar[[0, 5, 9, 13, 17]].mean(0))
            if M.cubit_dua_tangan(semua_titik):  # cubit / bentuk L di KEDUA tangan = munculkan/sembunyikan kubus
                gerakan = "CUBIT"                # (tidak memakai label kiri/kanan: sering tertukar saat tangan berdekatan)
            elif ada_kepal:
                gerakan = "KEPAL"
            elif g_kiri in ("L", "TELAPAK"):
                gerakan = g_kiri
            elif g_kanan in ("L", "TELAPAK"):
                gerakan = g_kanan

            tujuan = skala_baru = None
            acuan = kiri_layar if kiri_layar is not None else pertama_layar   # tangan kiri; kalau label tertukar, tangan mana pun
            if acuan is not None:                # kubus mengikuti tangan
                telapak = np.linalg.norm(acuan[9] - acuan[0]) / K
                skala_baru = skala_dasar * np.clip(telapak / 160, 0.9, 1.1)
                tangan_xy = acuan[[0, 5, 9, 13, 17]].mean(0)
                tujuan = tangan_xy - (0, 0.45 * M.TINGGI_KUBUS * PX_PER_SATUAN * skala_baru)
                tujuan = batas_layar(tujuan, skala_baru * (1 - 0.5 * mesin.buka))
            baru_muncul = mesin.muncul < 0.05

            dt, lalu = sekarang - lalu, sekarang
            sumber = []                          # posisi kedua tangan di dunia 3D: arah sebaran partikel
            f = (LEBAR / 2) / np.tan(np.radians(22.5))
            for tengah in tengah_tangan:
                dx = (tengah[0] - pusat[0]) * 13 / (f * max(skala, 0.2))
                dy = (pusat[1] - tengah[1]) * 13 / (f * max(skala, 0.2)) / 0.96
                sumber.append(np.clip([dx, dy, 0.0], -8, 8))
            pos, warna, ukuran = mesin.langkah(
                dt, tangan, gerakan=gerakan, sumber=sumber,
                ada=(tangan is not None or sekarang < uji_sampai))

            if tujuan is not None:
                halus = 1.0 if baru_muncul else min(1.0, dt * 12)   # muncul langsung di tangan
                pusat += (tujuan - pusat) * halus
                skala += (skala_baru - skala) * halus

            if (GANTI_OTOMATIS > 0 and mesin.tampil and mesin.aktif and mesin.muncul > 0.5
                    and mesin.waktu - mesin.t_ganti > GANTI_OTOMATIS):
                mesin.lanjut()                   # ganti otomatis berkala

            pakai_foto = M.ADEGAN[mesin.adegan][0].startswith("FOTO")
            skala_gbr = skala * (1 - 0.5 * mesin.buka)     # saat kotak terbuka, diperkecil agar muat layar
            efek = gambar(pos, warna, ukuran, pusat, skala_gbr, 0.5 if pakai_foto else 1.0)
            latar = cv2.convertScaleAbs(frame, alpha=0.45 if pakai_foto else 0.7)
            layar = cv2.add(latar, efek)

            if KERANGKA and daftar_tangan:
                layar = gambar_tangan(layar, daftar_tangan)
            layar = gambar_indikator(layar, mesin)

            for i, baris in enumerate(mesin.teks().split("\n") if tulisan else []):
                cv2.putText(layar, baris, (int(28 * K), TINGGI - int((60 - i * 32) * K)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75 * K, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(NAMA_JENDELA, layar)
            kode = cv2.waitKeyEx(1)
            tombol = kode & 0xFF
            if kode in (2555904, 65363, 63235):          # panah kanan (Windows / Linux / Mac)
                tombol = ord("n")
            elif kode in (2424832, 65361, 63234):        # panah kiri
                tombol = ord("b")
            elif tombol == 32:                           # spasi
                tombol = ord("n")
            if tombol == ord("q"):
                break
            if tombol == ord("h"):
                tulisan = not tulisan
            if tombol == ord("f"):
                penuh = not penuh
                cv2.setWindowProperty(NAMA_JENDELA, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if penuh else cv2.WINDOW_NORMAL)
            if ord("1") <= tombol <= ord("9"):           # angka 1..9: langsung ke gambar nomor sekian
                uji_sampai = sekarang + 5
                mesin.aktif = True
                mesin.lanjut(ke=tombol - ord("1"))
            if tombol in (ord("o"), ord("c"), ord("n"), ord("b"), ord("k")):
                uji_sampai = sekarang + 5
            if tombol == ord("k"):
                mesin.aktif = not mesin.aktif
            if tombol in (ord("o"), ord("n"), ord("b")):
                mesin.aktif = True
            if tombol == ord("o"):
                mesin.terbuka = True
            if tombol == ord("c"):
                mesin.terbuka = False
            if tombol == ord("n"):
                mesin.lanjut()
            if tombol == ord("b"):
                mesin.lanjut(arah=-1)

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
