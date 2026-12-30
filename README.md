# Karhutla Hand Cube

Visualisasi foto bertema **karhutla (kebakaran hutan dan lahan)** dalam kubus hologram 3D yang dikendalikan dengan gerakan tangan lewat webcam. Setiap foto diubah menjadi awan partikel 3D, lalu ditampilkan di atas tampilan kamera.

## Fitur

- Kontrol tanpa sentuhan dengan MediaPipe Hand Landmarker (hingga dua tangan)
- Peralihan antarfoto berupa partikel yang menyebar lalu menyatu kembali
- Efek api dan percikan bara pada foto `gambar 2`
- Kubus mengikuti posisi tangan dan bisa dibuka seperti kotak kado
- Latar foto dipotong otomatis

## Kebutuhan

- Python 3
- Webcam
- Pustaka: `numpy`, `opencv-python`, `mediapipe`

## Cara Menjalankan

```bash
git clone https://github.com/naratissyahfitri/karhutla-hand-cube.git
cd karhutla-hand-cube
pip install -r requirements.txt
python jalankan.py
```

## Gerakan Tangan

| Gerakan | Fungsi |
|---|---|
| Cubit jempol + telunjuk di **kedua** tangan | Munculkan atau sembunyikan kubus |
| Kepalkan tangan | Tampilkan foto pertama, lalu ganti ke foto berikutnya |
| Bentuk huruf **L** dengan satu tangan | Buka kubus |
| Buka telapak tangan | Tutup kubus |
| Gerakkan tangan | Pindahkan kubus |

Kubus bisa juga dimunculkan dengan membentuk L di kedua tangan lalu mempertemukan ujung jarinya.

## Tombol Keyboard

| Tombol | Fungsi |
|---|---|
| `N` / Spasi / Panah kanan | Foto berikutnya |
| `B` / Panah kiri | Foto sebelumnya |
| `1`–`9` | Langsung ke foto sesuai nomor |
| `K` | Munculkan atau sembunyikan kubus |
| `O` / `C` | Buka / tutup kubus |
| `F` | Layar penuh |
| `H` | Sembunyikan atau tampilkan tulisan |
| `Q` | Keluar |

## Struktur Proyek

```
karhutla-hand-cube/
├── jalankan.py            # program utama: kamera, deteksi tangan, tampilan
├── kubus_engine.py        # pengenalan gerakan, kubus, partikel, efek api
├── foto_3d.py             # mengubah foto menjadi partikel 3D
├── hand_landmarker.task   # model deteksi tangan
├── requirements.txt       # daftar pustaka
└── gambar/                # foto yang ditampilkan (JPG/PNG)
```

## Mengganti Foto

Masukkan file JPG atau PNG ke folder `gambar`. Urutan tampil mengikuti nama file. Efek api diatur lewat `API_PADA` di `kubus_engine.py`.

## Jika Ada Kendala
- **Webcam tidak terbuka:** ubah `KAMERA = 0` di `jalankan.py` menjadi `1` atau `2`.
- **Program terasa berat:** turunkan `JUMLAH_PARTIKEL` di `jalankan.py`, misalnya menjadi `20000`.

- **Webcam tidak terbuka:** ubah `KAMERA = 0` di `jalankan.py` menjadi `1` atau `2`.
- **Program terasa berat:** turunkan `JUMLAH_PARTIKEL` di `jalankan.py`, misalnya menjadi `20000`.
