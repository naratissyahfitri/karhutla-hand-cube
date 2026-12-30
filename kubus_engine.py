"""
Mesin Kubus Hologram: baca gerakan tangan + bentuk 3D + partikel.
Hanya butuh numpy (sudah ada di dalam TouchDesigner).
"""
import numpy as np

# ============ PENGATURAN (boleh diubah) ============
Y_KE_ATAS   = True    # ubah ke False kalau jempol harus ke BAWAH baru terdeteksi
CERMIN      = False   # ubah ke True kalau titik tangan bergerak terbalik kiri-kanan
ASPEK       = 16 / 9  # rasio gambar webcam
AMBANG_CUBIT = 0.32  # jempol-telunjuk dianggap menyatu kalau jaraknya < 32% ukuran telapak (dulu 20%/12%: terlalu ketat)
AMBANG_BINGKAI = 0.60  # bentuk L dua tangan: ujung jempol/telunjuk kedua tangan saling bertemu (< 60% ukuran telapak)
TAHAN       = 0.25    # detik gerakan harus ditahan sebelum dianggap sah (CUBIT, L, TELAPAK)
TAHAN_KEPAL = 0.10    # kepalan lebih singkat: cukup ditahan 0,1 detik (kepalan sering terdeteksi hanya sekejap)
TOLERANSI   = 0.40    # detik gerakan boleh "putus" sesaat (deteksi berkedip) tanpa mengulang hitungan tahan
JEDA_LEPAS  = 0.08    # kepalan yang sempat dilepas lebih dari ini, lalu dikepal lagi = hitungan BARU (bisa ganti gambar lagi)
JEDA_GANTI  = 0.60    # detik minimal antar-pergantian gambar lewat kepalan (mencegah ganti dobel karena deteksi berkedip)
AMBANG_KEPAL = 0.90   # ujung jari dianggap menekuk kalau jaraknya ke pusat telapak < 90% ukuran telapak (makin besar = makin mudah)
API_PADA    = ("gambar 2",)  # gambar yang diberi efek api & bara menyala (cocok dengan nama file; () = tidak ada)
N_BARA      = 3500    # jumlah percikan bara yang melayang naik dari api (0 = tanpa percikan)
TUMBUH      = 2.5     # kecepatan kubus tumbuh dari kecil ke besar (makin besar = makin cepat)
N_PARTIKEL  = 5000
PUTAR_KUBUS = 0.0     # 0 = kubus diam; 0.2 = berputar pelan seperti versi awal
DURASI_GANTI = 1.0    # detik: lama peralihan antar-gambar (partikel awan lalu menyatu jadi gambar)
# Ukuran kubus (satuan dunia)
LEBAR_KUBUS, TINGGI_KUBUS, DALAM_KUBUS = 2.2, 2.2, 2.2   # kubus sama sisi
# ===================================================

NAMA_TITIK = ["wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"] + [
    f"{jari}_{ruas}"
    for jari in ("index_finger", "middle_finger", "ring_finger", "pinky")
    for ruas in ("mcp", "pip", "dip", "tip")
]
TULANG = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
          (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
          (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def _jarak(a, b):
    return float(np.linalg.norm(a - b))


def _arah(a, b):
    v = b - a
    return v / (np.linalg.norm(v) + 1e-9)


def _siap(titik):
    """(21, 2) koordinat 0..1 -> koordinat yang sudah dikoreksi rasio gambar."""
    p = np.array(titik, dtype=float)
    p[:, 0] *= ASPEK
    if not Y_KE_ATAS:
        p[:, 1] *= -1
    return p


def _ukuran(p):
    """Ukuran tangan yang stabil (tahan saat tangan miring/menghadap kamera)."""
    return max(_jarak(p[0], p[9]), 1.1 * _jarak(p[5], p[17]))


def _jari_menekuk(p):
    """Empat jari (telunjuk, tengah, manis, kelingking): True kalau menekuk ke telapak.
    Dua ukuran dipakai bersamaan (salah satu cukup), supaya kepalan terbaca dari sudut apa pun:
      1) ujung jari tidak lebih jauh dari sendi tengah (dihitung dari pergelangan)
      2) ujung jari dekat dengan pusat telapak"""
    u = _ukuran(p)
    pusat = p[[0, 5, 9, 13, 17]].mean(0)
    hasil = []
    for ujung in (8, 12, 16, 20):
        rasio = _jarak(p[0], p[ujung]) / (_jarak(p[0], p[ujung - 2]) + 1e-9)
        ke_telapak = _jarak(p[ujung], pusat) / u
        hasil.append(rasio < 1.12 or ke_telapak < AMBANG_KEPAL)
    return hasil


def _kepal(p):
    """Kepalan: telunjuk menekuk + minimal 3 dari 4 jari menekuk (jempol bebas: di luar atau di dalam).
    Satu jari yang 'bandel' tidak menggagalkan kepalan."""
    u = _ukuran(p)
    if u < 1e-4:
        return False
    jari = _jari_menekuk(p)
    return jari[0] and sum(jari) >= 3


def _kepal_kuat(p):
    """Kepalan yang jelas sekali (semua ujung jari menempel telapak). Dipakai agar kepalan tidak dikira cubit/bingkai."""
    u = _ukuran(p)
    if u < 1e-4:
        return False
    pusat = p[[0, 5, 9, 13, 17]].mean(0)
    return all(_jarak(p[ujung], pusat) / u < 0.75 for ujung in (8, 12, 16, 20))


def _cubit(p):
    """Ujung jempol dan telunjuk menyatu. Kepalan tidak ikut: telunjuk tidak boleh melengkung ke telapak."""
    u = _ukuran(p)
    if u < 1e-4:
        return False
    telunjuk_melengkung = _jarak(p[0], p[8]) < _jarak(p[0], p[6]) * 0.95
    return (_jarak(p[4], p[8]) / u < AMBANG_CUBIT and not telunjuk_melengkung
            and not _kepal_kuat(p))


def cubit_dua_tangan(daftar_titik):
    """True jika KEDUA tangan membentuk cubit, atau membentuk bingkai L:
    ujung jempol + telunjuk tangan yang satu bertemu dengan tangan yang lain.
    Tidak bergantung pada label kiri/kanan (label sering salah saat dua tangan berdekatan)."""
    if len(daftar_titik) < 2:
        return False
    a, b = _siap(daftar_titik[0]), _siap(daftar_titik[1])
    if _kepal_kuat(a) or _kepal_kuat(b):         # ada tangan mengepal: bukan cubit/bingkai (dua kepalan yang bersentuhan
        return False                             # dulu salah dikira bingkai sehingga kubus malah hilang)
    if _cubit(a) and _cubit(b):
        return True
    u = (_ukuran(a) + _ukuran(b)) / 2
    if u < 1e-4:
        return False
    silang = (_jarak(a[4], b[8]) + _jarak(b[4], a[8])) / 2      # jempol-A ke telunjuk-B, jempol-B ke telunjuk-A
    sejajar = (_jarak(a[4], b[4]) + _jarak(a[8], b[8])) / 2     # jempol ke jempol, telunjuk ke telunjuk
    return min(silang, sejajar) / u < AMBANG_BINGKAI


def kenali_gerakan(titik):
    """titik: array (21, 2) koordinat 0..1. Hasil: 'CUBIT', 'L', 'KEPAL', 'TELAPAK' atau ''."""
    if titik is None:
        return ""
    p = _siap(titik)
    telapak = _jarak(p[0], p[9])
    if telapak < 1e-4:
        return ""

    if _kepal(p):                                # kepal DIPERIKSA DULU: dulu kepalan sering terbaca "CUBIT"
        return "KEPAL"                           # (jempol menempel di dekat telunjuk) sehingga gambar tidak berganti

    if _cubit(p):
        return "CUBIT"

    # empat jari: lurus kalau ujungnya jauh lebih jauh dari pergelangan daripada sendi tengah
    telunjuk, tengah, manis, kelingking = [
        _jarak(p[0], p[ujung]) > _jarak(p[0], p[ujung - 2]) * 1.15
        for ujung in (8, 12, 16, 20)
    ]
    # jempol: lurus dan menjauh dari telapak
    lurus = float(np.dot(_arah(p[2], p[3]), _arah(p[3], p[4]))) > 0.7
    jempol = lurus and _jarak(p[4], p[5]) > telapak * 0.45

    if jempol and telunjuk and not (tengah or manis or kelingking):
        sudut = np.degrees(np.arccos(np.clip(
            np.dot(_arah(p[2], p[4]), _arah(p[5], p[8])), -1, 1)))
        if 40 <= sudut <= 125:
            return "L"
    if telunjuk and tengah and manis and kelingking:
        return "TELAPAK"
    return ""


# ---------------- Objek 3D (dibuat dari rumus) ----------------
_rng = np.random.default_rng(7)


def _warna(a, b, t):
    t = np.clip(t, 0, 1)[:, None]
    return np.array(a) * (1 - t) + np.array(b) * t


def planet(n):
    nb = int(n * 0.55)
    i = np.arange(nb) + 0.5
    y = 1 - 2 * i / nb
    r = np.sqrt(1 - y * y)
    th = i * np.pi * (3 - 5 ** 0.5)
    bola = np.stack([r * np.cos(th), y, r * np.sin(th)], 1) * 1.15
    wb = _warna((1.0, 0.45, 0.15), (1.0, 0.85, 0.55), 0.5 + 0.5 * np.sin(y * 13))
    nc = n - nb
    rad = np.sqrt(_rng.uniform(1.6 ** 2, 2.5 ** 2, nc))
    a = _rng.uniform(0, 2 * np.pi, nc)
    cincin = np.stack([rad * np.cos(a), _rng.normal(0, 0.015, nc), rad * np.sin(a)], 1)
    c, s = np.cos(0.38), np.sin(0.38)
    cincin = cincin @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    wc = _warna((0.35, 0.65, 1.0), (0.85, 0.9, 1.0), 0.5 + 0.5 * np.sin(rad * 16))
    return np.vstack([bola, cincin]), np.vstack([wb, wc])


def hati(n):
    t = _rng.uniform(0, 2 * np.pi, n)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    u = _rng.uniform(-1, 1, n)
    isi = np.sqrt(1 - u * u) ** 0.5          # menggembungkan bentuk ke arah depan-belakang
    p = np.stack([x * isi, (y + 2.5) * isi - 2.5, u * 7], 1) / 8.5
    p[:, 1] += 0.25
    return p, _warna((1.0, 0.05, 0.25), (1.0, 0.55, 0.75), (p[:, 1] + 1.5) / 3)


def dna(n):
    ns = int(n * 0.7)
    t = _rng.uniform(-1, 1, ns)
    untai = _rng.integers(0, 2, ns)
    a = t * 2.5 * np.pi + untai * np.pi
    s = np.stack([0.9 * np.cos(a), t * 2.0, 0.9 * np.sin(a)], 1)
    s += _rng.normal(0, 0.04, s.shape)
    ws = np.where(untai[:, None] == 0, (0.1, 0.9, 1.0), (0.8, 0.3, 1.0))
    nt = n - ns
    k = (_rng.integers(0, 22, nt) + 0.5) / 22 * 2 - 1
    f = _rng.uniform(-1, 1, nt)
    ak = k * 2.5 * np.pi
    tangga = np.stack([0.9 * f * np.cos(ak), k * 2.0, 0.9 * f * np.sin(ak)], 1)
    wt = _warna((0.2, 1.0, 0.5), (1.0, 0.95, 0.3), (f + 1) / 2)
    return np.vstack([s, tangga]), np.vstack([ws, wt])


def galaksi(n):
    r = _rng.uniform(0, 1, n) ** 0.7 * 2.6
    a = _rng.integers(0, 4, n) * np.pi / 2 + r * 2.2 + _rng.normal(0, 0.22, n)
    y = _rng.normal(0, 0.09, n) * (1.8 - r * 0.55)
    p = np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
    c, s = np.cos(0.55), np.sin(0.55)        # miringkan supaya spiralnya terlihat
    p = p @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    return p, _warna((1.0, 0.9, 0.6), (0.25, 0.35, 1.0), r / 2.2)


ADEGAN = [("PLANET", planet), ("HATI", hati), ("DNA", dna), ("GALAKSI", galaksi)]


# ---------------- Kotak bersih: hanya garis tipis ----------------
WARNA_KUBUS = np.array([0.80, 0.90, 1.0])


def _bingkai(a, b, rapat=41):
    """Garis bingkai persegi panjang a x b. Hasil: s di [-a/2, a/2], t di [0, b]."""
    na, nb = max(int(a * rapat), 2), max(int(b * rapat), 2)
    ua, ub = np.linspace(0, 1, na), np.linspace(0, 1, nb)
    s = np.concatenate([ua, ua, np.zeros(nb), np.ones(nb)])
    t = np.concatenate([np.zeros(na), np.ones(na), ub, ub])
    return (s - 0.5) * a, t * b


def kubus(buka):
    """buka 0 = tertutup, 1 = semua sisi rebah seperti kotak kado.
    Hasil: (titik, redup) - redup 0..1 untuk tutup yang memudar saat kotak terbuka."""
    W, H, D = LEBAR_KUBUS, TINGGI_KUBUS, DALAM_KUBUS
    hx, hy, hz = W / 2, H / 2, D / 2
    a = buka * np.pi / 2
    c, sn = np.cos(a), np.sin(a)
    s, t = _bingkai(W, H)                        # dinding depan & belakang
    y, dz = -hy + t * c, t * sn
    depan = np.stack([s, y, hz + dz], 1)
    belakang = np.stack([s, y, -(hz + dz)], 1)
    s, t = _bingkai(D, H)                        # dinding kanan & kiri
    y, dx = -hy + t * c, t * sn
    kanan = np.stack([hx + dx, y, s], 1)
    kiri = np.stack([-(hx + dx), y, s], 1)
    s, t = _bingkai(W, D)                        # alas & tutup
    alas = np.stack([s, np.full_like(s, -hy), t - hz], 1)
    tutup = alas.copy()
    tutup[:, 1] = hy + buka * 1.4                # tutup terangkat lalu memudar
    badan = np.vstack([depan, belakang, kanan, kiri, alas])
    redup = np.concatenate([np.ones(len(badan)), np.full(len(tutup), max(0.0, 1 - buka * 1.6))])
    return np.vstack([badan, tutup]), redup


def _putar_y(p, a):
    c, s = np.cos(a), np.sin(a)
    return p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _ss(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _arus(p, t, f):
    """Medan aliran berputar (ABC flow, bebas divergensi) -> awan berbulu seperti asap."""
    x, y, z = p[:, 0] + f[:, 0], p[:, 1] + f[:, 1], p[:, 2] + f[:, 2]
    return np.stack([np.sin(2.1 * y + 1.3 * t) + np.cos(1.7 * z - 0.9 * t),
                     np.sin(2.3 * z + 1.1 * t) + np.cos(1.9 * x + 0.7 * t),
                     np.sin(1.8 * x + 1.2 * t) + np.cos(2.2 * y - 1.0 * t)], 1)


def kekuatan_api(w):
    """w: warna (n,3) RGB 0..1 -> seberapa 'api' tiap titik (0..1): terang, jenuh, oranye/merah (bukan hijau/abu)."""
    r, g, b = w[:, 0], w[:, 1], w[:, 2]
    terang = np.clip((r - 0.45) / 0.3, 0, 1)
    jenuh = np.clip((r - b - 0.25) / 0.25, 0, 1)
    bukan_hijau = np.clip((r - g + 0.08) / 0.2, 0, 1)
    return terang * jenuh * bukan_hijau


# ---------------- Keadaan + animasi ----------------
class Mesin:
    def __init__(self):
        self.bentuk = [f(N_PARTIKEL) for _, f in ADEGAN]
        self.fase = _rng.uniform(0, 2 * np.pi, (N_PARTIKEL, 3))
        self.acak = _rng.random(N_PARTIKEL)                      # sifat acak tiap partikel
        self.ukuran_p = _rng.choice([0.010, 0.014, 0.020], N_PARTIKEL, p=[0.85, 0.12, 0.03])
        self.pos = np.zeros((N_PARTIKEL, 3))
        self.vel = np.zeros((N_PARTIKEL, 3))
        self.warna = self.bentuk[0][1].copy()
        self.warna_lama = self.warna.copy()
        # efek api: indeks titik api + sifat acak tiap titik, hanya untuk gambar yang dipilih di API_PADA
        self.api = {}
        rg = np.random.default_rng(11)
        for k, (nama, _) in enumerate(ADEGAN):
            if nama.startswith("FOTO") and any(a.lower() in nama.lower() for a in API_PADA):
                w = self.bentuk[k][1]
                kuat = kekuatan_api(w)
                idx = np.nonzero(kuat > 0.3)[0]
                if len(idx) == 0:
                    continue
                kuning = np.clip(w[idx, 1] / (w[idx, 0] + 1e-6), 0, 1)        # makin kuning = nyala cepat; makin merah = bara pelan
                sumber = rg.choice(idx, min(N_BARA, len(idx) * 3), replace=True) if N_BARA > 0 else idx[:0]
                self.api[k] = dict(idx=idx, kuat=kuat[idx], kuning=kuning,
                                   fase=rg.uniform(0, 2 * np.pi, len(idx)),
                                   sumber=sumber,
                                   umur=rg.random(len(sumber)), laju=rg.uniform(0.25, 0.6, len(sumber)),
                                   geser=rg.uniform(0, 2 * np.pi, (len(sumber), 2)),
                                   acak=rg.random(len(sumber)))
        self.api_tampil = 0.0        # 0..1: efek api menyala halus saat gambar api sudah diam di tempatnya
        self.adegan = 0
        self.foto_lama = None        # indeks foto sebelumnya (untuk memudarkan gambar lama)
        self.aktif = False           # kubus muncul setelah jempol+telunjuk KEDUA tangan dicubit
        self.sumber = None
        self.tampil = False          # gambar baru muncul setelah kepalan pertama
        self.muncul = 0.0            # 0 = kubus tersembunyi (tidak ada tangan), 1 = terlihat
        self.peralihan = 9.0         # detik sejak gambar terakhir berganti
        self.terbuka = False
        self.buka = 0.0
        self.waktu = 0.0
        self.gerakan = ""
        # keluaran untuk penggambar (jalankan.py)
        self.alpha_foto = 0.0        # 0..1 seberapa terlihat gambar tajam (tekstur)
        self.indeks_foto = 0         # gambar mana yang ditampilkan sebagai tekstur
        self.sudut_foto = 0.0
        self.skala_foto = 1.0
        self._calon, self._lama, self._terpakai, self._hilang = "", 0.0, False, 0.0
        self._sejak_kepal, self._kepal_pakai = 9.0, False
        self.t_ganti = -99.0         # waktu pergantian gambar terakhir (untuk jeda & ganti otomatis)
        self.progres = 0.0           # 0..1: seberapa dekat kepalan menuju sah (untuk indikator di layar)
        self.kilat = 0.0             # 1 -> 0: berkedip sesaat setelah gambar berganti

    def lanjut(self, arah=1, ke=None):
        """Munculkan gambar pertama, atau ganti gambar (peralihan DURASI_GANTI detik).
        arah = +1 berikutnya, -1 sebelumnya; ke = nomor gambar langsung (mulai 0)."""
        self.t_ganti, self.kilat = self.waktu, 1.0
        selesai = self.peralihan >= DURASI_GANTI
        foto_lama = ADEGAN[self.adegan][0].startswith("FOTO")
        if not self.tampil:
            self.tampil = True
            self.adegan = (ke % len(ADEGAN)) if ke is not None else 0
            self.pos = _rng.normal(0, 0.08, self.pos.shape)
            self.vel[:] = 0
            self.warna_lama = self.bentuk[self.adegan][1].copy()
            self.foto_lama = None
        else:
            self.warna_lama = self.bentuk[self.adegan][1].copy() if selesai else self.warna.copy()
            self.foto_lama = self.adegan if (selesai and foto_lama) else None
            self.adegan = (ke if ke is not None else self.adegan + arah) % len(ADEGAN)
        sebar = _rng.normal(0, 1, self.pos.shape)
        sebar /= np.linalg.norm(sebar, axis=1, keepdims=True) + 1e-9
        self.vel += sebar * _rng.uniform(0.5, 2.0, (len(self.pos), 1)) * (2.0 / DURASI_GANTI)
        self.peralihan = 0.0

    def _proses_gerakan(self, g, dt):
        if g == "KEPAL":                         # kepalan selalu langsung dihitung (tanpa menunggu toleransi gerakan lain)
            if self._calon != "KEPAL":
                sambung = self._sejak_kepal < JEDA_LEPAS and self._kepal_pakai   # putus < 0,08 dtk = kepalan yang sama
                self._calon, self._lama, self._hilang = "KEPAL", (TAHAN_KEPAL if sambung else dt), 0.0
                self._terpakai = sambung
                self._kepal_pakai = sambung
            self._sejak_kepal = 0.0
        else:
            self._sejak_kepal += dt
        if g == self._calon:
            if self._hilang > JEDA_LEPAS and self._terpakai:
                self._lama, self._terpakai = 0.0, False    # gerakan sempat dilepas lalu diulang: hitungan baru
            self._hilang = 0.0
            self._lama += dt
        elif self._calon == "":                  # dari diam ke gerakan baru: langsung mulai menghitung
            self._calon, self._lama, self._terpakai, self._hilang = g, dt, False, 0.0
        elif g != "" and self._terpakai:         # gerakan sebelumnya sudah dipakai & kini ada gerakan lain: langsung ganti
            self._calon, self._lama, self._terpakai, self._hilang = g, dt, False, 0.0
        else:                                    # gerakan sempat putus: beri toleransi, jangan langsung ulang
            self._hilang += dt
            if self._hilang > TOLERANSI:
                self._calon, self._lama, self._terpakai, self._hilang = g, 0.0, False, 0.0
        tahan = TAHAN_KEPAL if self._calon == "KEPAL" else TAHAN
        self.progres = min(1.0, self._lama / tahan) if (self._calon == "KEPAL" and not self._terpakai) else 0.0
        if self._lama >= tahan and not self._terpakai and self._calon != "":
            g = self._calon
            if g == "KEPAL" and self.waktu - self.t_ganti < JEDA_GANTI:
                return                           # baru saja ganti: tunggu jeda, kepalan tetap dihitung
            self._terpakai = True                # sekali per gerakan
            self._kepal_pakai = self._kepal_pakai or g == "KEPAL"
            self.gerakan = g
            if g == "CUBIT":
                self.aktif = not self.aktif          # cubit = munculkan / sembunyikan kubus
            elif g == "L":
                self.terbuka = True
            elif g == "TELAPAK":
                self.terbuka = False
            elif g == "KEPAL" and self.aktif:
                self.lanjut()

    def langkah(self, dt, tangan=None, paksa_buka=False, gerakan=None, ada=None, sumber=None):
        """Majukan satu frame. Hasil: (posisi, warna, ukuran) semua titik."""
        dt = float(np.clip(dt, 0.001, 0.05))
        self.waktu += dt
        self.kilat = max(0.0, self.kilat - dt * 3.0)
        if ada is None:
            ada = tangan is not None
        self.sumber = sumber
        target_muncul = 1.0 if (ada and self.aktif) else 0.0
        laju = TUMBUH if target_muncul > self.muncul else 7.0     # tumbuh pelan, hilang cepat
        self.muncul += (target_muncul - self.muncul) * min(1.0, dt * laju)
        g = kenali_gerakan(tangan) if gerakan is None else gerakan
        self._proses_gerakan(g if ada else "", dt)

        tujuan_buka = 1.0 if (self.terbuka or paksa_buka) else 0.0
        self.buka += (tujuan_buka - self.buka) * min(1.0, dt * 3.5)

        sudut_kubus = self.waktu * 0.2
        p_alpha = 1.0
        self.alpha_foto = 0.0
        if self.tampil:
            bentuk, warna_t = self.bentuk[self.adegan]
            nama = ADEGAN[self.adegan][0]
            foto = nama.startswith("FOTO")
            if foto:
                skala = 1.0
                sudut = 0.6 * np.sin(self.waktu * 0.8)       # gambar hanya berayun (tidak berputar)
                sudut_kubus = self.waktu * PUTAR_KUBUS
            else:
                skala = 0.85 + 0.15 * self.buka
                sudut = 0.6 * np.sin(self.waktu * 0.8) if nama.startswith("HATI") else self.waktu * 0.45
            target = _putar_y(bentuk, sudut) * skala
            if nama == "HATI":
                target = target * (1 + 0.07 * max(0.0, np.sin(self.waktu * 6)) ** 4)
            if self.buka > 0.01:
                target += 0.03 * np.sin(self.waktu * 2 + self.fase) * self.buka
            self.sudut_foto, self.skala_foto = sudut, skala

            u = self.peralihan / DURASI_GANTI                 # 0 -> 1 selama peralihan
            if foto and u >= 1.0:
                # diam: partikel tepat di tempatnya, yang ditampilkan adalah tekstur tajam
                self.pos[:] = target
                self.vel[:] = 0
                self.warna = warna_t
                self.peralihan += dt
            else:
                # 1) partikel runtuh jadi awan berputar di tengah (u 0..0.45)
                # 2) awan berganti warna menjadi gambar baru, lalu ditarik membentuk gambar (u 0.25..0.8)
                # 3) partikel diam rapat membentuk gambar (u 0.8..1)
                R = 2.0 / DURASI_GANTI                      # percepat fisika sesuai durasi
                s = _ss((u - 0.25) / 0.55)
                kumpul = 16.0 * R * R * (1 - _ss((u - 0.2) / 0.3)) * (1 - s)
                acc = (target - self.pos) * ((0.3 + 29.7 * s) * R * R) - self.pos * kumpul
                acc += _arus(self.pos, self.waktu, self.fase * 0.35) * (4.5 * R * R * (1 - s)) \
                    * (0.6 + 0.8 * self.acak)[:, None]
                self.vel += acc * dt
                self.vel *= np.exp(-(3.0 + 4.0 * s) * R * dt)
                self.pos += self.vel * dt
                self.peralihan += dt

                ganti = _ss((u - 0.30) / 0.20)
                dasar = self.warna_lama * (1 - ganti) + warna_t * ganti
                putih = 0.65 * np.sin(np.pi * np.clip(u / 0.85, 0, 1)) * (0.5 + 0.5 * self.acak)
                redam = 1 - 0.6 * np.sin(np.pi * np.clip(u / 0.85, 0, 1))   # awan lebih tipis/berbulu
                self.warna = (dasar * (1 - putih[:, None]) + putih[:, None]) * redam

        m = self.muncul
        terlihat = m > 0.03
        rusuk, redup = kubus(self.buka)
        besar = 0.03 + 0.97 * m                    # kubus tumbuh dari kecil ke besar saat muncul
        rusuk = _putar_y(rusuk, sudut_kubus) * besar
        terang = 0.95 - 0.25 * self.buka
        warna_rusuk = WARNA_KUBUS[None, :] * (redup * terang * m)[:, None]
        self.alpha_foto *= m if terlihat else 0.0

        ada_partikel = self.tampil and terlihat and p_alpha > 0.01
        diam = self.tampil and ADEGAN[self.adegan][0].startswith("FOTO") and self.peralihan >= DURASI_GANTI
        ukuran_p = (np.full(len(self.pos), 0.014) if diam else self.ukuran_p) if ada_partikel else np.zeros(len(self.pos))
        ukuran_rusuk = 0.014 if terlihat else 0.0

        posisi_p = self.pos * besar
        warna_p = self.warna * (m * p_alpha)
        ember_pos = np.zeros((0, 3))
        ember_warna = np.zeros((0, 3))
        ember_ukuran = np.zeros(0)
        data = self.api.get(self.adegan) if self.tampil else None
        self.api_tampil += ((1.0 if (diam and data is not None) else 0.0) - self.api_tampil) * min(1.0, dt * 2.5)
        if data is not None and self.api_tampil > 0.01 and ada_partikel:
            ember_pos, ember_warna, ember_ukuran, posisi_p, warna_p = self._efek_api(
                data, posisi_p, warna_p, besar, m)
        return (np.vstack([posisi_p, rusuk, ember_pos]),
                np.vstack([warna_p, warna_rusuk, ember_warna]),
                np.concatenate([ukuran_p, np.full(len(rusuk), ukuran_rusuk), ember_ukuran]))

    def _efek_api(self, d, posisi_p, warna_p, besar, m):
        """Api berkobar + bara berkedip pada titik api, ditambah percikan bara yang melayang naik."""
        t, ef = self.waktu, self.api_tampil
        idx, kuning, fase = d["idx"], d["kuning"], d["fase"]
        kuat = d["kuat"] ** 1.6                                                 # hanya inti api yang menyala; tepi lembut tidak ikut
        p0 = self.pos[idx]
        # kedipan: api kuning berkobar cepat, bara merah bernapas pelan; fase mengikuti posisi supaya terlihat bergelombang
        laju = 2.0 + 9.0 * kuning
        gel = np.sin(t * laju + fase + p0[:, 0] * 5.0 + p0[:, 1] * 3.0)
        gel2 = np.sin(t * laju * 1.7 + fase * 2.3 + p0[:, 1] * 7.0)
        k = np.clip(0.5 + 0.35 * gel + 0.25 * gel2, 0, 1)                       # 0..1
        # api menjilat ke atas sedikit
        naik = (0.012 + 0.03 * kuning) * k * kuat * ef
        gerak = np.stack([0.006 * gel2 * kuat * ef, naik, np.zeros_like(naik)], 1)
        posisi_p = posisi_p.copy()
        posisi_p[idx] += gerak * besar
        # warna: terang & kekuningan saat puncak, merah tua saat redup
        w = self.warna[idx]
        panas = np.array([1.0, 0.72, 0.22])
        cahaya = ((0.55 + 1.1 * k) * kuat)[:, None]
        w2 = w * (1 - 0.25 * kuat[:, None] * ef) + panas * cahaya * 0.16 * ef + w * 0.45 * (k * kuat * ef)[:, None]
        redup = 1 - ef * kuat * (1 - k) * 0.45                                  # saat redup, api menggelap
        warna_p = warna_p.copy()
        warna_p[idx] = np.clip(w2 * redup[:, None], 0, 1.6) * m
        # percikan bara: lahir di titik api, naik, bergoyang, memudar
        if len(d["sumber"]) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), posisi_p, warna_p
        u = (d["umur"] + t * d["laju"]) % 1.0                                    # 0 lahir -> 1 padam
        dasar = self.pos[d["sumber"]]
        goyang = 0.09 * np.sin(t * 2.2 + d["geser"][:, 0] * 3.0 + u * 7.0)
        goyang2 = 0.06 * np.sin(t * 1.7 + d["geser"][:, 1] * 3.0 + u * 5.0)
        e = dasar + np.stack([goyang * u, 0.10 + 0.85 * u ** 0.9, goyang2 * u], 1)
        terang = np.clip(1.4 * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.6, 0, 1) * (1 - u) ** 0.4
        kedip = 0.7 + 0.3 * np.sin(t * 17 + d["acak"] * 40)
        warna_e = (np.array([1.0, 0.55, 0.12]) * (1 - u[:, None]) + np.array([0.85, 0.12, 0.03]) * u[:, None])
        warna_e = warna_e * (terang * kedip * ef * m * 1.0)[:, None]
        ukuran_e = np.where(d["acak"] > 0.8, 0.02, 0.014) * (ef > 0.05)
        return e * besar, warna_e, ukuran_e, posisi_p, warna_p

    def teks(self):
        if not self.aktif:
            if self._calon == "CUBIT" and not self._terpakai:
                return "Tahan sebentar...\n"
            return "Cubit jempol + telunjuk di KEDUA tangan (atau bentuk L lalu\ntemukan ujung jari kedua tangan) untuk memunculkan kubus"
        if self.muncul < 0.5:
            return "Tunjukkan tangan ke kamera\n"
        if not self.tampil:
            return "KUBUS KOSONG\nkepalkan tangan (atau tekan N / spasi) untuk memunculkan gambar"
        status = "TERBUKA" if self.terbuka else "TERTUTUP"
        return (f"{ADEGAN[self.adegan][0]}  |  KUBUS {status}\n"
                "tangan kiri = geser   L = buka   telapak = tutup   kepal = gambar berikutnya   (N/B/1-9 = keyboard)")
