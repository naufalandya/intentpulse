from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

# Multi-vertical dynamic workflow definitions matching standard `check_intent` contract:
# Each workflow defines custom `(key, label, description)` intents + realistic informal WA/chat messages.
# Train on 6 verticals; evaluate zero-shot generalization on 2 COMPLETELY UNSEEN verticals + held-out utterances!

WORKFLOWS: dict[str, dict[str, Any]] = {
    "restaurant": {
        "split": "train_and_eval",
        "defs": [
            {"key": "reservasi", "label": "Reservasi Meja", "description": "Pelanggan ingin booking atau memesan meja makan di restoran untuk jumlah orang dan jam tertentu"},
            {"key": "menu_harga", "label": "Menu & Harga", "description": "Pelanggan menanyakan daftar makanan, minuman, paket promo, atau harga menu"},
            {"key": "cek_pesanan", "label": "Status Pesanan", "description": "Pelanggan menanyakan status pesanan delivery atau pre-order apakah sudah dikirim"},
            {"key": "komplain", "label": "Komplain", "description": "Pelanggan mengeluhkan makanan salah, kurang, dingin, basi, atau pelayanan lambat"},
            {"key": "lokasi_jam", "label": "Lokasi & Jam Buka", "description": "Pelanggan menanyakan alamat cabang restoran, parkir, atau jam operasional buka tutup"},
        ],
        "samples": [
            ("reservasi", "kak mau booking meja buat 6 orang malem ini jam 7 ada?"),
            ("reservasi", "bisa reservasi VIP room untuk acara ulang tahun sabtu depan?"),
            ("reservasi", "mau pesen tempat duduk outdoor 4 org besok siang dong"),
            ("reservasi", "I want to book a table for 4 tonight at 8pm"),
            ("reservasi", "masih ada slot meja kosong buat dinner jam 19.30?"),
            ("reservasi", "tolong bookingin 2 meja gabung buat rombongan kantor jumat siang"),
            ("reservasi", "can we reserve a private dining table for 10 guests?"),
            ("reservasi", "mau ubah jam booking meja dari jam 6 jadi jam 7 malam"),
            ("menu_harga", "minta daftar menu sama harganya dong kak"),
            ("menu_harga", "paket nasi tumpeng buat 20 orang harganya brp ya?"),
            ("menu_harga", "ada menu vegetarian atau halal ga di sini?"),
            ("menu_harga", "can you share the menu and price list please?"),
            ("menu_harga", "minuman kopi susu gula aren berapaan?"),
            ("menu_harga", "hari ini lagi ada promo paket makan siang apa aja?"),
            ("menu_harga", "sate maranggi seporsi isi berapa tusuk dan berapa harganya?"),
            ("menu_harga", "do you have kids meal options on the menu?"),
            ("cek_pesanan", "pesanan saya atas nama Budi udah sampai mana ya?"),
            ("cek_pesanan", "order delivery nomor 8821 udah diambil driver belum?"),
            ("cek_pesanan", "pre order kue ulang tahun saya sudah siap diambil?"),
            ("cek_pesanan", "where is my delivery order? it has been 50 minutes"),
            ("cek_pesanan", "cek status pesanan grabfood saya dong kak"),
            ("cek_pesanan", "makanan yang saya pesan tadi sudah dimasak belum?"),
            ("cek_pesanan", "can you check if my takeaway order is ready for pickup?"),
            ("cek_pesanan", "pesanan katering buat besok pagi sudah dikonfirmasi kan?"),
            ("komplain", "kak pesanan ayam bakar saya gosong dan sambalnya ketinggalan!"),
            ("komplain", "kecewa banget nunggu 1 jam makanan datang sudah dingin semua"),
            ("komplain", "ini pesennya es teh tawar kenapa dikasih manis, salah kirim!"),
            ("komplain", "my order arrived missing two drinks and the soup spilled"),
            ("komplain", "pelayanannya lambat sekali dan kasirnya salah hitung bill"),
            ("komplain", "dagingnya bau amis gak layak makan, minta refund sekarang"),
            ("komplain", "the food was cold and we got the wrong dish"),
            ("komplain", "parah banget bungkusnya bocor tumpah kemana-mana"),
            ("lokasi_jam", "alamat cabang Kemang di jalan apa ya?"),
            ("lokasi_jam", "hari minggu buka dari jam berapa sampai jam berapa?"),
            ("lokasi_jam", "ada tempat parkir mobil yang luas gak di lokasi?"),
            ("lokasi_jam", "what are your opening hours on weekends and where is the branch?"),
            ("lokasi_jam", "cabang Senopati sekarang masih buka ga?"),
            ("lokasi_jam", "shareloc lokasi restorannya dong kak"),
            ("lokasi_jam", "do you have a branch in South Jakarta and what time do you close?"),
            ("lokasi_jam", "tanggal merah besok tetap buka seperti biasa kan?"),
        ],
        "ood": [
            "resep cara membuat rendang padang sendiri di rumah gimana?",
            "siapa pemenang piala dunia sepak bola terakhir?",
            "ramalan zodiak scorpio minggu ini gimana ya?",
        ],
    },
    "ecommerce": {
        "split": "train_and_eval",
        "defs": [
            {"key": "cek_resi", "label": "Cek Resi & Pengiriman", "description": "Pelanggan ingin melacak paket, cek nomor resi JNE/J&T/SiCepat, atau estimasi pengiriman"},
            {"key": "stok_produk", "label": "Stok & Ukuran", "description": "Pelanggan menanyakan ketersediaan stok barang, warna, ukuran, atau spesifikasi produk"},
            {"key": "retur_refund", "label": "Retur & Refund", "description": "Pelanggan ingin menukar barang rusak/salah ukuran atau mengajukan pengembalian dana"},
            {"key": "pembayaran", "label": "Pembayaran & Ongkir", "description": "Pelanggan menanyakan metode bayar COD/transfer/QRIS, kode voucher, atau biaya ongkir"},
        ],
        "samples": [
            ("cek_resi", "kak resi pesanan saya no INV-992 udah dikirim belum ya?"),
            ("cek_resi", "paket saya kok statusnya di gudang bekasi terus dari kemarin"),
            ("cek_resi", "estimasi sampai ke Surabaya pakai J&T berapa hari?"),
            ("cek_resi", "please track my package, tracking number hasn't updated"),
            ("cek_resi", "minta nomor resi pengiriman buat order atas nama Dewi dong"),
            ("cek_resi", "barang saya sudah diserahkan ke kurir SiCepat belum?"),
            ("cek_resi", "when will my parcel arrive in Bandung?"),
            ("cek_resi", "cek status pengiriman orderan saya yang kemarin sore dong"),
            ("stok_produk", "sepatu lari warna hitam ukuran 42 masih ready stok gak?"),
            ("stok_produk", "jaket denim ini bahannya tebal atau tipis ya kak?"),
            ("stok_produk", "kalau berat 70kg tinggi 175cm cocoknya size L atau XL?"),
            ("stok_produk", "is the navy blue hoodie still in stock for size M?"),
            ("stok_produk", "warna sage green kapan restock lagi ya?"),
            ("stok_produk", "tas ransel ini muat laptop 15 inch ga?"),
            ("stok_produk", "do you have size 40 available in white?"),
            ("stok_produk", "spesifikasi dimensi koper kabin 20 inch berapa cm?"),
            ("retur_refund", "barang yang datang sobek di lengan, saya mau ajukan retur"),
            ("retur_refund", "ukuran bajunya kekecilan, bisa tukar ke size XL ga kak?"),
            ("retur_refund", "saya pesan hitam dikirim merah, tolong proses refund dana"),
            ("retur_refund", "item arrived damaged, how do I return it for a refund?"),
            ("retur_refund", "cara pengembalian barang rusak lewat ekspedisi gimana?"),
            ("retur_refund", "uang refund saya kapan masuk ke rekening lagi?"),
            ("retur_refund", "wrong color delivered, I want an exchange or refund"),
            ("retur_refund", "resleting tasnya macet pas baru dibuka, mau tukar baru"),
            ("pembayaran", "bisa bayar di tempat COD ke daerah Tangerang gak?"),
            ("pembayaran", "ongkir ke Medan untuk berat 2 kg kena berapa?"),
            ("pembayaran", "saya sudah transfer ke BCA tapi status belum terkonfirmasi"),
            ("pembayaran", "do you accept QRIS or credit card installments?"),
            ("pembayaran", "ada kode voucher gratis ongkir bulan ini ga kak?"),
            ("pembayaran", "nomor rekening virtual account Mandiri berapa ya?"),
            ("pembayaran", "how much is shipping cost to Bali?"),
            ("pembayaran", "bisa bayar pakai GoPay atau OVO gak?"),
        ],
        "ood": [
            "tolong jelaskan teori relativitas Einstein secara singkat",
            "kunci gitar lagu barat yang gampang buat pemula apa ya?",
        ],
    },
    "clinic_pharmacy": {
        "split": "train_and_eval",
        "defs": [
            {"key": "jadwal_dokter", "label": "Jadwal & Daftar Dokter", "description": "Pasien ingin cek jadwal praktik dokter, daftar antrean klinik, atau buat janji temu"},
            {"key": "konsultasi_obat", "label": "Konsultasi & Stok Obat", "description": "Pasien menanyakan dosis obat, interaksi obat, efek samping, atau ketersediaan obat di apotek"},
            {"key": "gejala_darurat", "label": "Gejala Darurat", "description": "Pasien melaporkan gejala kritis seperti sesak napas berat, nyeri dada, kejang, atau perdarahan hebat"},
            {"key": "bpjs_biaya", "label": "BPJS & Biaya Layanan", "description": "Pasien menanyakan tarif konsultasi, biaya cek lab, atau apakah menerima BPJS/asuransi"},
        ],
        "samples": [
            ("jadwal_dokter", "dokter spesialis anak hari kamis praktik jam berapa ya?"),
            ("jadwal_dokter", "mau daftar antrean poli gigi untuk besok pagi atas nama Andi"),
            ("jadwal_dokter", "bisa buat janji temu dengan dr. Rina minggu ini?"),
            ("jadwal_dokter", "I would like to book an appointment with a dermatologist tomorrow"),
            ("jadwal_dokter", "jadwal praktik dokter kandungan sore ini masih buka?"),
            ("jadwal_dokter", "mau reschedule jadwal kontrol dari rabu ke jumat"),
            ("konsultasi_obat", "boleh minum paracetamol bareng sama ibuprofen ga dok?"),
            ("konsultasi_obat", "obat batuk sirup anak yang aman buat umur 3 tahun ada?"),
            ("konsultasi_obat", "dosis amoxicillin 500mg diminum berapa kali sehari sesudah makan?"),
            ("konsultasi_obat", "do you have insulin pens in stock and what are the side effects?"),
            ("konsultasi_obat", "stok vitamin D3 1000 IU di apotek masih tersedia?"),
            ("konsultasi_obat", "efek samping obat darah tinggi amlodipine apa aja ya?"),
            ("gejala_darurat", "tolong ayah saya tiba-tiba nyeri dada hebat dan sesak napas!"),
            ("gejala_darurat", "anak saya demam 40 derajat dan barusan kejang-kejang!"),
            ("gejala_darurat", "ada pendarahan hebat dan pasien pingsan tidak sadarkan diri"),
            ("gejala_darurat", "emergency severe chest pain and difficulty breathing right now"),
            ("gejala_darurat", "bibir membiru dan susah bernapas setelah minum obat alergi"),
            ("gejala_darurat", "kepala terbentur keras muntah-muntah dan pandangan kabur"),
            ("bpjs_biaya", "klinik ini menerima pembayaran pakai BPJS Kesehatan gak?"),
            ("bpjs_biaya", "berapa tarif konsultasi dokter umum dan cek darah lengkap?"),
            ("bpjs_biaya", "bisa klaim asuransi Prudential atau Allianz cashless di sini?"),
            ("bpjs_biaya", "how much is the lab blood test and do you accept insurance?"),
            ("bpjs_biaya", "biaya scaling karang gigi di poli gigi berapa ya?"),
            ("bpjs_biaya", "syarat rujukan faskes 1 untuk pakai BPJS apa saja?"),
        ],
        "ood": [
            "harga tiket pesawat Jakarta Bali bulan depan berapa?",
            "tuliskan puisi tentang matahari terbenam di pantai",
        ],
    },
    "saas_support": {
        "split": "train_and_eval",
        "defs": [
            {"key": "bug_error", "label": "Bug & Error Teknis", "description": "Pengguna melaporkan aplikasi crash, error HTTP 500/504, gagal login, atau API bermasalah"},
            {"key": "billing_plan", "label": "Tagihan & Paket", "description": "Pengguna menanyakan invoice, upgrade paket langganan, refund, atau metode pembayaran"},
            {"key": "cara_pakai", "label": "Panduan & Integrasi", "description": "Pengguna bertanya cara setting fitur, dokumentasi API, atau tutorial integrasi webhook"},
            {"key": "human_agent", "label": "Hubungkan CS Manusia", "description": "Pengguna meminta berbicara langsung dengan tim support manusia atau sales representative"},
        ],
        "samples": [
            ("bug_error", "API kita balik error 504 gateway timeout terus sejak pagi"),
            ("bug_error", "ga bisa login dashboard muncul forbidden 403"),
            ("bug_error", "webhook tidak terkirim dan log menunjukkan SSL error"),
            ("bug_error", "the app crashes whenever I export the CSV report"),
            ("bug_error", "kenapa sync database berhenti di 50 persen terus gagal?"),
            ("bug_error", "getting 500 internal server error on /v1/messages endpoint"),
            ("billing_plan", "tolong kirim ulang PDF invoice bulan November dong"),
            ("billing_plan", "cara upgrade dari paket Starter ke Enterprise gimana?"),
            ("billing_plan", "kartu kredit kami terpotong dua kali, minta refund ya"),
            ("billing_plan", "we need a tax invoice and want to switch to annual billing"),
            ("billing_plan", "berapa harga tambahan 10 seat user per bulan?"),
            ("billing_plan", "batalkan perpanjangan otomatis langganan bulan depan"),
            ("cara_pakai", "gimana cara setting webhook WhatsApp ke endpoint server saya?"),
            ("cara_pakai", "ada dokumentasi contoh request REST API pakai cURL atau Python?"),
            ("cara_pakai", "cara nambahin member baru dengan role read-only di workspace gmn?"),
            ("cara_pakai", "how do I configure SSO SAML integration with Okta?"),
            ("cara_pakai", "tutorial bikin workflow auto-reply pertama kali di mana ya?"),
            ("cara_pakai", "how to connect custom knowledge base PDF to the bot?"),
            ("human_agent", "saya mau bicara langsung sama CS manusia dong jangan bot"),
            ("human_agent", "tolong sambungkan ke tim sales enterprise kalian sekarang"),
            ("human_agent", "transfer me to a live human support agent please"),
            ("human_agent", "bisa telepon atau chat langsung sama admin orang beneran ga?"),
            ("human_agent", "I want to talk to an account manager about custom pricing"),
            ("human_agent", "hubungkan saya ke operator manusia sekarang juga"),
        ],
        "ood": [
            "rekomendasi film komedi netflix paling lucu tahun ini",
            "bagaimana cara merawat kucing persia agar bulunya lebat?",
        ],
    },
    # ─── COMPLETELY UNSEEN ZERO-SHOT TEST VERTICALS (NEVER IN TRAINING!) ────
    "unseen_property": {
        "split": "zero_shot_test_only",
        "defs": [
            {"key": "jadwal_survei", "label": "Jadwal Survei Lokasi", "description": "Calon pembeli ingin menjadwalkan kunjungan atau survei langsung melihat rumah atau apartemen"},
            {"key": "simulasi_kpr", "label": "Simulasi KPR & DP", "description": "Calon pembeli menanyakan uang muka DP, cicilan KPR bulanan, tenor, atau syarat pengajuan kredit rumah"},
            {"key": "spesifikasi_unit", "label": "Spesifikasi & Fasilitas", "description": "Calon pembeli menanyakan luas tanah, luas bangunan, jumlah kamar tidur, sertifikat SHM, atau fasilitas perumahan"},
        ],
        "samples": [
            ("jadwal_survei", "kak bisa janjian survei lihat rumah contoh sabtu pagi jam 10?"),
            ("jadwal_survei", "saya mau datang cek lokasi unit apartemennya besok siang"),
            ("jadwal_survei", "can I schedule a site visit to view the 2-bedroom apartment this weekend?"),
            ("jadwal_survei", "kapan marketing ada di lokasi buat nemenin lihat show unit?"),
            ("simulasi_kpr", "kalau DP 10 persen, cicilan KPR tenor 15 tahun per bulan berapa ya?"),
            ("simulasi_kpr", "syarat dokumen pengajuan KPR bank syariah untuk karyawan swasta apa aja?"),
            ("simulasi_kpr", "what is the down payment and monthly mortgage estimate for 20 years?"),
            ("simulasi_kpr", "bisa pakai KPR BTN atau Mandiri dan ada promo bebas biaya BPHTB ga?"),
            ("spesifikasi_unit", "tipe 60 luas tanahnya berapa meter dan kamar tidurnya ada berapa?"),
            ("spesifikasi_unit", "sertifikatnya sudah SHM pecah per unit atau masih HGB?"),
            ("spesifikasi_unit", "what is the floor area, number of bedrooms, and is there a swimming pool?"),
            ("spesifikasi_unit", "listriknya berapa watt dan sumber airnya PAM atau sumur bor?"),
        ],
        "ood": [
            "cara bikin nasi goreng kambing yang enak gimana?",
            "siapa pencetak gol terbanyak liga inggris musim lalu?",
        ],
    },
    "unseen_automotive": {
        "split": "zero_shot_test_only",
        "defs": [
            {"key": "booking_servis", "label": "Booking Servis Bengkel", "description": "Pelanggan ingin menjadwalkan servis berkala, ganti oli, atau perbaikan mobil di bengkel"},
            {"key": "cek_sparepart", "label": "Harga & Stok Sparepart", "description": "Pelanggan menanyakan harga atau ketersediaan suku cadang seperti kampas rem, aki, ban, atau filter"},
            {"key": "darurat_derek", "label": "Bantuan Darurat & Derek", "description": "Pelanggan mengalami mobil mogok di jalan, ban pecah, aki soak, dan butuh bantuan derek darurat"},
        ],
        "samples": [
            ("booking_servis", "mau booking servis berkala 20.000 km dan ganti oli buat besok pagi"),
            ("booking_servis", "bengkel besok minggu ada slot kosong buat spooring balancing?"),
            ("booking_servis", "I want to schedule a routine oil change and engine tune-up tomorrow"),
            ("booking_servis", "bisa daftar servis AC mobil hari jumat jam 9 pagi?"),
            ("cek_sparepart", "harga kampas rem depan Avanza original berapa ya kak?"),
            ("cek_sparepart", "aki kering GS Astra 45Ah masih ready stok di bengkel?"),
            ("cek_sparepart", "do you have OEM brake pads and oil filters in stock?"),
            ("cek_sparepart", "ban ukuran 195/65 R15 merek Bridgestone harganya berapa satu?"),
            ("darurat_derek", "tolong mobil saya mogok di tol dalam kota butuh mobil derek sekarang!"),
            ("darurat_derek", "aki mobil soak di parkiran mall tidak bisa starter, bisa panggil teknisi darurat?"),
            ("darurat_derek", "emergency my car broke down on the highway and I need a tow truck"),
            ("darurat_derek", "ban pecah di jalan tol KM 15 butuh bantuan darurat segera"),
        ],
        "ood": [
            "rekomendasi hotel bintang 4 di Ubud Bali dong",
            "bagaimana cara menanam anggrek bulan di rumah?",
        ],
    },
}

# Bilingual (ID + EN + chat slang) 3-class Sentiment Dataset for merged intent+sentiment routing
SENTIMENT_CORPUS: dict[str, list[str]] = {
    "positive": [
        "Terima kasih banyak ya kak, pelayanannya cepat dan ramah banget!",
        "Mantap banget makanannya enak semua, pasti order lagi!",
        "Awesome, thank you so much for the fast response!",
        "Sangat membantu, masalah saya langsung beres dalam 5 menit!",
        "Keren banget fiturnya jalan mulus tanpa kendala",
        "Great service, the delivery arrived earlier than expected!",
        "Puas banget belanja di sini, barang original dan packing rapi",
        "Makasih banyak min, super helpful dan sabar banget jelasinnya",
        "Love the product quality, definitely recommending to my team!",
        "Alhamdulillah pesanan sudah sampai dengan aman dan lengkap, makasih!",
        "Everything works smoothly now, appreciate your quick help!",
        "Enak banget kopinya, tempatnya juga nyaman buat kerja",
        "Best customer support experience I have had this year!",
        "Sip mantap kak, responsnya gercep banget",
        "Suka banget sama hasil desainnya, sesuai ekspektasi!",
        "Thank you! The refund came through right away.",
        "Pelayanan dokter dan perawatnya sangat baik dan telaten",
        "Super fast shipping and the shoes fit perfectly!",
        "Luar biasa, sangat memuaskan, bintang lima!",
        "Good job team, the update fixed everything cleanly!",
        "Makasih ya udah dibantu proses cepat banget",
        "Really appreciate the clear explanation, very helpful!",
        "Baju bahannya adem banget, jahitan rapi, puas!",
        "Works like a charm, thanks a ton!",
        "Rekomendasi terbaik, harga ramah dan kualitas oke banget",
        "Happy with the upgrade, latency dropped significantly!",
        "Terima kasih banyak, sangat profesional dan tepat waktu",
        "Delicious food and friendly staff, will come back again!",
        "Gercep banget adminnya, langsung beres urusannya, thx!",
        "Excellent experience from booking to checkout!",
    ],
    "neutral": [
        "Kak mau tanya alamat cabang Kemang di jalan apa ya?",
        "Minta daftar menu dan harga paket makan siang dong",
        "Can you check the status of order #8821 please?",
        "Berapa tarif konsultasi dokter umum hari ini?",
        "Jadwal praktik dokter gigi hari kamis jam berapa?",
        "What are your opening hours on Saturday?",
        "Mau booking meja buat 4 orang malam ini jam 7",
        "Sepatu lari ukuran 42 warna hitam masih tersedia?",
        "Please send the PDF invoice for November billing",
        "Bagaimana cara menghubungkan webhook ke endpoint kami?",
        "Bisa bayar pakai QRIS atau transfer BCA?",
        "Ongkir ke Surabaya untuk berat 2 kg berapa ya?",
        "I want to schedule an appointment for tomorrow morning",
        "Tolong kirim nomor resi pengiriman pesanan saya",
        "Apa syarat pengajuan cuti tahunan di SOP perusahaan?",
        "Berapa kurs dolar USD ke rupiah hari ini?",
        "Hitung PPN 11 persen dari 10 juta rupiah",
        "Apakah klinik ini menerima BPJS Kesehatan?",
        "Could you share the API documentation link?",
        "Ubah jadwal reservasi saya dari jam 6 ke jam 7 malam",
        "Cek stok vitamin D3 1000 IU di apotek dong",
        "Is the navy hoodie available in size M?",
        "Mau tanya dimensi ukuran koper kabin 20 inch",
        "Kapan tanggal jatuh tempo tagihan bulan ini?",
        "Let me know when the takeaway order is ready",
        "Saya mau daftar antrean poli anak atas nama Budi",
        "Where can I download past payment receipts?",
        "Apakah hari libur nasional besok tetap buka?",
        "Minta simulasi cicilan KPR tenor 15 tahun",
        "Harga kampas rem depan Avanza berapa ya?",
    ],
    "negative": [
        "Kecewa banget pesanan saya salah kirim dan makanannya sudah dingin!",
        "Parah banget nunggu 1 jam lebih gak ada kabar sama sekali!",
        "Terrible experience, my package arrived completely damaged!",
        "API error 504 terus dari pagi bikin bisnis kami rugi!",
        "Kenapa kartu kredit saya terpotong dua kali?! Tolong balikin uang saya!",
        "Pelayanannya lambat sekali dan admin tidak responsif!",
        "Very frustrating, I still cannot log in after resetting my password twice!",
        "Barang datang sobek dan kotor, gak sesuai foto sama sekali, minta refund!",
        "Kecewa berat, kualitasnya jelek banget padahal harganya mahal",
        "Worst support ever, nobody answered my ticket for 3 days!",
        "Dagingnya bau gak segar, parah banget tidak layak makan!",
        "Aplikasi crash melulu tiap kali mau checkout, bikin emosi!",
        "Unacceptable delay and missing items in my delivery!",
        "Resleting tas langsung rusak pas baru dibuka, mengecewakan!",
        "Tagihan melonjak gak masuk akal tanpa pemberitahuan sebelumnya!",
        "This is broken again right after your update, fix it immediately!",
        "Kapok order di sini, pengiriman telat parah dan bungkusnya bocor!",
        "System keeps throwing 500 errors and blocking all our users!",
        "Salah hitung tagihan dan respon CS sangat tidak membantu",
        "Completely disappointed with the poor build quality.",
        "Uang refund saya sudah 2 minggu belum masuk juga, gimana sih!",
        "The waiter was rude and got our entire order wrong!",
        "Koneksi putus-putus terus dan data laporan hilang semua!",
        "Sangat buruk, tidak profesional sama sekali!",
        "Stop charging my card, I already canceled last month!",
        "Barang palsu bukan original, penipuan ini!",
        "Audio calls keep dropping and support ignores our messages!",
        "Kesal banget antrean berantakan dan jadwal dokter molor 2 jam!",
        "Really unhappy with how this outage was handled.",
        "Makanan gosong, porsi sedikit, dan sambalnya basi!",
    ],
}


def build_dynamic_datasets(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # 1. Build contrastive pairs from train_and_eval verticals (80% train / 20% held-out eval)
    train_pairs: list[dict[str, Any]] = []
    eval_cases: list[dict[str, Any]] = []
    zero_shot_cases: list[dict[str, Any]] = []

    for wf_name, wf in WORKFLOWS.items():
        defs = wf["defs"]
        samples = list(wf["samples"])
        ood_msgs = list(wf.get("ood", []))
        rng.shuffle(samples)

        if wf["split"] == "zero_shot_test_only":
            for key, msg in samples:
                zero_shot_cases.append({"workflow": wf_name, "text": msg, "expected": key, "defs": defs})
            for msg in ood_msgs:
                zero_shot_cases.append({"workflow": wf_name, "text": msg, "expected": "other", "defs": defs})
        else:
            cut = int(len(samples) * 0.80)
            for key, msg in samples[:cut]:
                train_pairs.append({"workflow": wf_name, "text": msg, "expected": key, "defs": defs})
            for key, msg in samples[cut:]:
                eval_cases.append({"workflow": wf_name, "text": msg, "expected": key, "defs": defs})
            for msg in ood_msgs:
                eval_cases.append({"workflow": wf_name, "text": msg, "expected": "other", "defs": defs})

    rng.shuffle(train_pairs)

    # 2. Build stratified sentiment train/val/test splits (70/15/15)
    sent_tr, sent_va, sent_te = [], [], []
    for lbl in sorted(SENTIMENT_CORPUS):
        items = list(dict.fromkeys(SENTIMENT_CORPUS[lbl]))
        rng.shuffle(items)
        n = len(items)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)
        for t in items[:n_tr]:
            sent_tr.append({"text": t, "sentiment": lbl})
        for t in items[n_tr : n_tr + n_va]:
            sent_va.append({"text": t, "sentiment": lbl})
        for t in items[n_tr + n_va :]:
            sent_te.append({"text": t, "sentiment": lbl})

    for fname, rows in (
        ("dynamic_train.jsonl", train_pairs),
        ("dynamic_eval.jsonl", eval_cases),
        ("dynamic_zero_shot_unseen.jsonl", zero_shot_cases),
        ("sentiment_train.jsonl", sent_tr),
        ("sentiment_val.jsonl", sent_va),
        ("sentiment_test.jsonl", sent_te),
    ):
        (out_dir / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    return {
        "dynamic_train": len(train_pairs),
        "dynamic_eval": len(eval_cases),
        "dynamic_zero_shot_unseen": len(zero_shot_cases),
        "sentiment_train": len(sent_tr),
        "sentiment_val": len(sent_va),
        "sentiment_test": len(sent_te),
    }


if __name__ == "__main__":
    stats = build_dynamic_datasets(Path(__file__).resolve().parent)
    print(f"Built dynamic check_intent & sentiment datasets: {stats}")
