from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from intentpulse import DynamicIntentMatcher

# =============================================================================
# 100-QUESTION UNSEEN BILINGUAL EXAM + AUTHORITATIVE GROUND-TRUTH ANSWER KEY
# 5 realistic workflows x 20 brand-new questions = 100 questions total
# (85 in-domain + 15 out-of-scope `other` traps; every item has expected_intent + expected_sentiment)
# =============================================================================

EXAM_WORKFLOWS: dict[str, dict[str, Any]] = {
    "restaurant": {
        "defs": [
            {"key": "reservasi", "label": "Reservasi Meja", "description": "Pelanggan ingin booking atau memesan meja makan di restoran untuk jumlah orang dan jam tertentu"},
            {"key": "menu_harga", "label": "Menu & Harga", "description": "Pelanggan menanyakan daftar makanan, minuman, paket promo, atau harga menu"},
            {"key": "cek_pesanan", "label": "Status Pesanan", "description": "Pelanggan menanyakan status pesanan delivery atau pre-order apakah sudah dikirim"},
            {"key": "komplain", "label": "Komplain", "description": "Pelanggan mengeluhkan makanan salah, kurang, dingin, basi, atau pelayanan lambat"},
            {"key": "lokasi_jam", "label": "Lokasi & Jam Buka", "description": "Pelanggan menanyakan alamat cabang restoran, parkir, atau jam operasional buka tutup"},
        ],
        "questions": [
            ("Halo kak, mau pesan meja indoor untuk 8 orang hari Minggu jam 12 siang ya", "reservasi", "neutral"),
            ("Could we book a quiet table for two this Friday evening at 7:30?", "reservasi", "neutral"),
            ("Tolong geser jadwal reservasi atas nama Raka dari jam 6 ke jam 8 malam", "reservasi", "neutral"),
            ("Ada paket grill buat berempat yang harganya di bawah 300 ribu gak?", "menu_harga", "neutral"),
            ("Menu andalan di sini apa aja dan minumannya ada matcha latte ga?", "menu_harga", "neutral"),
            ("Do you serve gluten-free pasta and how much is the seafood platter?", "menu_harga", "neutral"),
            ("Kak orderan GoFood nomor #4491 atas nama Sinta udah diantar belum ya?", "cek_pesanan", "neutral"),
            ("Sudah 45 menit pesan takeaway, makanannya kira-kira udah siap diambil?", "cek_pesanan", "neutral"),
            ("Hi, checking if my catering box order for 3pm has left the kitchen", "cek_pesanan", "neutral"),
            ("Parah banget nasi gorengnya asin banget dan ayamnya masih mentah di dalam!", "komplain", "negative"),
            ("Saya pesan 3 porsi bakmi tapi yang datang cuma 2, kecewa banget nih!", "komplain", "negative"),
            ("The waiter spilled soup on my jacket and took 40 minutes for the bill, terrible!", "komplain", "negative"),
            ("Cabang Pondok Indah ada di lantai berapa dan tutup jam berapa malem ini?", "lokasi_jam", "neutral"),
            ("Apakah restoran buka pas hari libur nasional besok dan parkirnya gratis?", "lokasi_jam", "neutral"),
            ("Where is your nearest outlet to Sudirman MRT station?", "lokasi_jam", "neutral"),
            ("Makasih banyak kak, reservasi meja kami kemarin lancar dan makanannya enak banget!", "reservasi", "positive"),
            ("Wah menu baru ramen truffle-nya mantap banget, harga paket combo-nya berapa ya?", "menu_harga", "positive"),
            # 3 OOD (`other`) traps
            ("Menurut kamu saham bank BUMN tahun depan bakal naik atau turun?", "other", "neutral"),
            ("Cara mengatasi laptop Windows yang blue screen gimana ya?", "other", "neutral"),
            ("Siapa sutradara film Oppenheimer yang menang Oscar kemarin?", "other", "neutral"),
        ],
    },
    "ecommerce": {
        "defs": [
            {"key": "cek_resi", "label": "Cek Resi & Pengiriman", "description": "Pelanggan ingin melacak paket, cek nomor resi JNE/J&T/SiCepat, atau estimasi pengiriman"},
            {"key": "stok_ukuran", "label": "Stok & Ukuran", "description": "Pelanggan menanyakan ketersediaan stok barang, warna, ukuran, atau spesifikasi produk"},
            {"key": "retur_refund", "label": "Retur & Refund", "description": "Pelanggan ingin menukar barang rusak/salah ukuran atau mengajukan pengembalian dana"},
            {"key": "pembayaran_ongkir", "label": "Pembayaran & Ongkir", "description": "Pelanggan menanyakan metode bayar COD/transfer/QRIS, kode voucher, atau biaya ongkir"},
        ],
        "questions": [
            ("Min, nomor resi JNE buat pesanan #ORD-7781 belum muncul di sistem nih", "cek_resi", "neutral"),
            ("Paket saya terakhir update di sortir Semarang 2 hari lalu, kapan sampai Jogja?", "cek_resi", "neutral"),
            ("Can you check the tracking status for my SiCepat shipment?", "cek_resi", "neutral"),
            ("Cepat banget paketnya sudah nyampe! Btw resi pesanan kedua saya yg mana ya?", "cek_resi", "positive"),
            ("Kemeja linen warna krem size XL masih ready stock di gudang Jakarta?", "stok_ukuran", "neutral"),
            ("Untuk tinggi 168cm berat 65kg lebih pas ambil celana ukuran 32 atau 34?", "stok_ukuran", "neutral"),
            ("Does this waterproof backpack fit a 16-inch MacBook Pro?", "stok_ukuran", "neutral"),
            ("Warna olive green restock kapan ya kak, saya suka banget modelnya!", "stok_ukuran", "positive"),
            ("Sepatu yang dikirim bolong di bagian solnya, saya mau retur dan uang kembali!", "retur_refund", "negative"),
            ("Baju kebesaran banget, prosedurnya gimana kalau mau tukar ke ukuran M?", "retur_refund", "neutral"),
            ("Wrong item shipped and the box was crushed—please issue a full refund immediately!", "retur_refund", "negative"),
            ("Barang cacat pabrik pas dibuka, kecewa parah, tolong proses pengembalian dana", "retur_refund", "negative"),
            ("Kirim ke Makassar pakai kargo 5 kg kena ongkir berapa ya?", "pembayaran_ongkir", "neutral"),
            ("Apakah bisa bayar COD di tempat atau cicilan kartu kredit 0 persen?", "pembayaran_ongkir", "neutral"),
            ("Do you have any free shipping voucher code I can apply at checkout?", "pembayaran_ongkir", "neutral"),
            ("Saya sudah bayar lewat QRIS BCA 10 menit lalu, kok status belum lunas?", "pembayaran_ongkir", "neutral"),
            ("Makasih admin, proses refund kemarin cepat banget, mau tanya stok warna hitam ada?", "stok_ukuran", "positive"),
            # 3 OOD (`other`) traps
            ("Berapa jarak bumi ke bulan dalam kilometer?", "other", "neutral"),
            ("Tolong buatkan jadwal latihan lari 5K untuk pemula selama 4 minggu", "other", "neutral"),
            ("Apa resep kue nastar keju yang lumer di mulut?", "other", "neutral"),
        ],
    },
    "clinic_pharmacy": {
        "defs": [
            {"key": "jadwal_dokter", "label": "Jadwal & Daftar Dokter", "description": "Pasien ingin cek jadwal praktik dokter, daftar antrean klinik, atau buat janji temu"},
            {"key": "konsultasi_obat", "label": "Konsultasi & Stok Obat", "description": "Pasien menanyakan dosis obat, interaksi obat, efek samping, atau ketersediaan obat di apotek"},
            {"key": "gejala_darurat", "label": "Gejala Darurat", "description": "Pasien melaporkan gejala kritis seperti sesak napas berat, nyeri dada, kejang, atau perdarahan hebat"},
            {"key": "bpjs_biaya", "label": "BPJS & Biaya Layanan", "description": "Pasien menanyakan tarif konsultasi, biaya cek lab, atau apakah menerima BPJS/asuransi"},
        ],
        "questions": [
            ("Dokter THT hari Sabtu praktik dari jam berapa dan bisa booking antrean online?", "jadwal_dokter", "neutral"),
            ("Tolong daftarkan pemeriksaan mata untuk ibu saya hari Senin jam 9 pagi", "jadwal_dokter", "neutral"),
            ("Can I reschedule my dental checkup with Dr. Hendra to next Tuesday afternoon?", "jadwal_dokter", "neutral"),
            ("Pelayanan dr. Sari minggu lalu ramah banget! Kapan jadwal praktik beliau lagi?", "jadwal_dokter", "positive"),
            ("Apakah obat maag omeprazole aman diminum bersamaan dengan antibiotik ciprofloxacin?", "konsultasi_obat", "neutral"),
            ("Stok inhaler asma Ventolin di apotek klinik masih ada gak kak?", "konsultasi_obat", "neutral"),
            ("What is the recommended dosage of cetirizine for a 10-year-old child?", "konsultasi_obat", "neutral"),
            ("Efek samping obat kolesterol simvastatin kalau diminum malam hari apa ya?", "konsultasi_obat", "neutral"),
            ("Tolong darurat! Ibu saya jatuh di kamar mandi, kepala berdarah hebat dan pingsan!", "gejala_darurat", "negative"),
            ("Napas suami saya tiba-tiba sesak berat dan dada kiri terasa seperti ditindih!", "gejala_darurat", "negative"),
            ("My toddler has a 40.5C fever and just started having seizures, help!", "gejala_darurat", "negative"),
            ("Pasien muntah darah banyak dan lemas tidak bisa berdiri, butuh IGD segera!", "gejala_darurat", "negative"),
            ("Berapa biaya medical check up lengkap termasuk EKG dan cek kolesterol?", "bpjs_biaya", "neutral"),
            ("Klinik ini menerima klaim cashless asuransi AXA Mandiri dan BPJS Kesehatan?", "bpjs_biaya", "neutral"),
            ("How much does a pediatric consultation and flu vaccine cost?", "bpjs_biaya", "neutral"),
            ("Kalau pakai BPJS faskes 1 rujukannya harus bawa fotokopi KK juga gak?", "bpjs_biaya", "neutral"),
            ("Parah banget antrean poli umum telat 2 jam tanpa info, padahal saya sudah daftar!", "jadwal_dokter", "negative"),
            # 3 OOD (`other`) traps
            ("Siapa presiden pertama Republik Indonesia?", "other", "neutral"),
            ("Cara install PostgreSQL di Ubuntu 24.04 pakai terminal gimana?", "other", "neutral"),
            ("Rekomendasi tempat wisata alam yang sejuk di Malang dong", "other", "neutral"),
        ],
    },
    "saas_helpdesk": {
        "defs": [
            {"key": "bug_error", "label": "Bug & Error Teknis", "description": "Pengguna melaporkan aplikasi crash, error HTTP 500/504, gagal login, atau API bermasalah"},
            {"key": "billing_invoice", "label": "Tagihan & Invoice", "description": "Pengguna menanyakan invoice, upgrade paket langganan, refund, atau metode pembayaran"},
            {"key": "cara_pakai", "label": "Panduan & Integrasi", "description": "Pengguna bertanya cara setting fitur, dokumentasi API, atau tutorial integrasi webhook"},
            {"key": "human_agent", "label": "Hubungkan CS Manusia", "description": "Pengguna meminta berbicara langsung dengan tim support manusia atau sales representative"},
        ],
        "questions": [
            ("Endpoint /v1/chat selalu balas 502 Bad Gateway sejak jam 8 pagi, tolong cek!", "bug_error", "negative"),
            ("Tim kami gak bisa login lewat Google SSO, muncul error invalid_grant terus!", "bug_error", "negative"),
            ("Our webhook receiver is throwing TLS timeout errors after your last deploy!", "bug_error", "negative"),
            ("Dashboard analytics nge-freeze dan crash setiap kali pilih rentang 90 hari", "bug_error", "negative"),
            ("Tolong kirim e-Faktur Pajak dan PDF invoice tagihan bulan Desember ya", "billing_invoice", "neutral"),
            ("Kartu kredit perusahaan kami kena charge dua kali bulan ini, kecewa banget, minta refund!", "billing_invoice", "negative"),
            ("How do we upgrade from Pro to Enterprise annual plan and add 15 seats?", "billing_invoice", "neutral"),
            ("Status pembayaran transfer virtual account untuk INV-2026-904 udah terverifikasi belum?", "billing_invoice", "neutral"),
            ("Gimana cara verifikasi signature HMAC webhook di Node.js dan Go?", "cara_pakai", "neutral"),
            ("Ada panduan langkah demi langkah untuk upload dokumen PDF ke knowledge base?", "cara_pakai", "neutral"),
            ("Where can I find the OpenAPI spec and Python SDK quickstart guide?", "cara_pakai", "neutral"),
            ("Keren banget fitur workflow barunya! Cara menghubungkan node Slack alert gimana ya?", "cara_pakai", "positive"),
            ("Saya gak mau dijawab bot, tolong sambungkan langsung ke engineer atau CS manusia!", "human_agent", "negative"),
            ("Bisa jadwalkan panggilan langsung dengan tim sales enterprise kalian?", "human_agent", "neutral"),
            ("Please escalate this conversation to a real human support agent right now", "human_agent", "negative"),
            ("Mau ngobrol langsung sama account manager soal kontrak SLA custom", "human_agent", "neutral"),
            ("Mantap tim supportnya gercep banget! Btw cara ganti metode bayar ke transfer bank gmn?", "billing_invoice", "positive"),
            # 3 OOD (`other`) traps
            ("Berapa kalori dalam satu piring gado-gado lontong?", "other", "neutral"),
            ("Tolong tuliskan lirik lagu tentang kopi dan hujan sore", "other", "neutral"),
            ("Kapan jadwal gerhana matahari total berikutnya di dunia?", "other", "neutral"),
        ],
    },
    # COMPLETELY UNSEEN ZERO-SHOT WORKFLOW VERTICAL (Travel & Airline/Hotel)
    "unseen_travel": {
        "defs": [
            {"key": "cari_tiket", "label": "Cari & Pesan Tiket", "description": "Pelanggan ingin mencari jadwal, harga, atau memesan tiket pesawat, kereta, atau bus"},
            {"key": "reschedule_refund", "label": "Reschedule & Refund Tiket", "description": "Pelanggan ingin mengubah tanggal penerbangan, membatalkan tiket, atau mengajukan refund"},
            {"key": "bagasi_checkin", "label": "Bagasi & Check-in", "description": "Pelanggan menanyakan kuota berat bagasi kabin/terdaftar, beli bagasi tambahan, atau cara online check-in"},
            {"key": "rekomendasi_hotel", "label": "Pesan & Info Hotel", "description": "Pelanggan ingin memesan kamar hotel, cek fasilitas sarapan/kolam renang, atau jam check-in hotel"},
        ],
        "questions": [
            ("Carikan tiket pesawat langsung Jakarta ke Bali buat tanggal 15 bulan depan dong", "cari_tiket", "neutral"),
            ("Harga tiket kereta cepat Whoosh kelas ekonomi tujuan Bandung besok pagi berapa?", "cari_tiket", "neutral"),
            ("I want to book two round-trip flight tickets from Jakarta to Singapore next Friday", "cari_tiket", "neutral"),
            ("Ada penerbangan pagi ke Surabaya yang harganya di bawah 1 juta gak?", "cari_tiket", "neutral"),
            ("Penerbangan saya kode booking X7K9PL mau di-reschedule mundur ke hari Minggu bisa?", "reschedule_refund", "neutral"),
            ("Pesawat delay 4 jam parah banget, saya mau cancel tiket dan minta full refund!", "reschedule_refund", "negative"),
            ("How do I cancel my flight booking and request a refund to my credit card?", "reschedule_refund", "neutral"),
            ("Kecewa banget uang refund pembatalan tiket saya sudah 3 minggu belum cair!", "reschedule_refund", "negative"),
            ("Bagasi kabin maksimal berapa kg dan kalau tambah bagasi 20 kg biayanya berapa?", "bagasi_checkin", "neutral"),
            ("Gimana cara web check-in dan pilih kursi dekat jendela sebelum ke bandara?", "bagasi_checkin", "neutral"),
            ("Can I bring a 20000mAh powerbank in cabin luggage and when does online check-in open?", "bagasi_checkin", "neutral"),
            ("Koper saya overweight 3 kg, bisa beli tambahan kuota bagasi lewat aplikasi?", "bagasi_checkin", "neutral"),
            ("Mau pesan kamar hotel bintang 4 dekat Malioboro untuk 2 malam termasuk sarapan", "rekomendasi_hotel", "neutral"),
            ("Hotel di Seminyak itu jam check-in mulai jam berapa dan ada antar jemput bandara?", "rekomendasi_hotel", "neutral"),
            ("Looking for a family hotel room in Bandung with a heated swimming pool this weekend", "rekomendasi_hotel", "neutral"),
            ("Puas banget nginep di hotel kemarin kamarnya bersih! Bisa booking lagi buat bulan depan?", "rekomendasi_hotel", "positive"),
            ("Senang banget proses beli bagasi tambahan tadi gampang dan cepat, makasih!", "bagasi_checkin", "positive"),
            # 3 OOD (`other`) traps
            ("Bagaimana cara memperbaiki keran air kamar mandi yang bocor?", "other", "neutral"),
            ("Jelaskan perbedaan antara RAM DDR4 dan DDR5 pada komputer", "other", "neutral"),
            ("Berapa jumlah pemain inti dalam satu tim bola basket?", "other", "neutral"),
        ],
    },
}


def _workflow_prompt(defs: list[dict[str, Any]]) -> str:
    rules = "\n".join(f"- {d['key']}: {d['description']}" for d in defs)
    return (
        "You are an intent matcher. Match the user message to EXACTLY one intent. "
        "Each intent has a key and a rule describing when it applies.\n\n"
        f"Intents:\n{rules}\n\n"
        "Rules:\n"
        "- Return ONLY a JSON object, nothing else, no markdown\n"
        '- The "intent" field MUST be one of the provided keys exactly as written\n'
        '- "confidence" is a float between 0.0 and 1.0\n'
        "- If none of the intents clearly applies, pick the closest one with low confidence (below 0.4)\n"
        '- "sentiment" is the writer\'s mood: one of "positive", "neutral", "negative"\n'
        '- Format: {"intent": "<key>", "confidence": <float>, "sentiment": "<positive|neutral|negative>"}'
    )


def _clean_json(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    return m.group(0) if m else s


def _call_ollama(model: str, text: str, defs: list[dict[str, Any]], threshold: float = 0.50) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 64},
        "messages": [
            {"role": "system", "content": _workflow_prompt(defs)},
            {"role": "user", "content": text},
        ],
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    parse_error = False
    valid_keys = {d["key"].lower(): d["key"] for d in defs}
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data.get("message", {}).get("content", "")
        obj = json.loads(_clean_json(content))
        raw_intent = str(obj.get("intent", "")).strip().lower()
        conf = float(obj.get("confidence", 0.0))
        sent = str(obj.get("sentiment", "neutral")).strip().lower()
        if sent not in {"positive", "neutral", "negative"}:
            sent = "neutral"
        if raw_intent in valid_keys and conf >= threshold:
            matched_port = valid_keys[raw_intent]
        else:
            matched_port = "other"
    except Exception:
        parse_error = True
        matched_port = "other"
        conf = 0.0
        sent = "neutral"

    return {
        "matched_port": matched_port,
        "confidence": round(conf, 4),
        "sentiment": sent,
        "parse_error": parse_error,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _evaluate_model_preds(
    questions: list[dict[str, Any]], preds: list[dict[str, Any]]
) -> dict[str, Any]:
    total = len(questions)
    correct_all = 0
    in_ok = in_tot = ood_ok = ood_tot = 0
    unseen_ok = unseen_tot = 0
    sent_ok = 0
    parse_errs = 0
    lats = []

    for q, p in zip(questions, preds):
        lats.append(p["latency_ms"])
        if p.get("parse_error"):
            parse_errs += 1
        if p["sentiment"] == q["expected_sentiment"]:
            sent_ok += 1
        hit = p["matched_port"] == q["expected_intent"]
        if hit:
            correct_all += 1
        if q["expected_intent"] == "other":
            ood_tot += 1
            if hit:
                ood_ok += 1
        else:
            in_tot += 1
            if hit:
                in_ok += 1
            if q["workflow"] == "unseen_travel":
                unseen_tot += 1
                if hit:
                    unseen_ok += 1

    arr = np.array(lats)
    return {
        "overall_accuracy": round(correct_all / total * 100, 1),
        "overall_correct": f"{correct_all}/{total}",
        "in_domain_accuracy": round(in_ok / in_tot * 100, 1),
        "in_domain_correct": f"{in_ok}/{in_tot}",
        "ood_other_recall": round(ood_ok / ood_tot * 100, 1),
        "ood_correct": f"{ood_ok}/{ood_tot}",
        "unseen_vertical_acc": round(unseen_ok / unseen_tot * 100, 1),
        "unseen_vertical_correct": f"{unseen_ok}/{unseen_tot}",
        "sentiment_accuracy": round(sent_ok / total * 100, 1),
        "sentiment_correct": f"{sent_ok}/{total}",
        "json_parse_errors": parse_errs,
        "total_time_ms": round(float(np.sum(arr)), 1),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dyn_dir = root / "artifacts" / "dynamic"

    # Flatten all 100 questions
    questions: list[dict[str, Any]] = []
    qid = 1
    for wf_name, wf in EXAM_WORKFLOWS.items():
        for text, exp_intent, exp_sent in wf["questions"]:
            questions.append(
                {
                    "id": qid,
                    "workflow": wf_name,
                    "text": text,
                    "expected_intent": exp_intent,
                    "expected_sentiment": exp_sent,
                    "defs": wf["defs"],
                }
            )
            qid += 1
    assert len(questions) == 100, f"Expected 100 questions, got {len(questions)}"

    # Save exam + answer key
    (root / "benchmarks" / "exam_100_questions.json").write_text(
        json.dumps(questions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 1. Evaluate our Zero-LLM ONNX `intentpulse`
    matcher = DynamicIntentMatcher(dyn_dir)
    # Warm workflow rule cache (same as production where workflow defs are cached in RAM)
    for wf in EXAM_WORKFLOWS.values():
        matcher.match_intent_defs("warmup", wf["defs"])

    ip_preds: list[dict[str, Any]] = []
    for q in questions:
        res = matcher.match_intent_defs(q["text"], q["defs"], threshold=0.50)
        ip_preds.append(
            {
                "matched_port": res.matched_port,
                "confidence": round(res.confidence, 4),
                "margin": round(res.margin, 4),
                "best_cosine": round(res.best_cosine, 4),
                "sentiment": res.sentiment,
                "parse_error": False,
                "latency_ms": round(res.latency_ms, 3),
            }
        )

    # 2. Evaluate Ollama `llama3.2:3b` and `qwen2.5:7b` (warmup 1 call each first)
    ollama_models = ["llama3.2:3b", "qwen2.5:7b"]
    ollama_preds: dict[str, list[dict[str, Any]]] = {}
    for model in ollama_models:
        _call_ollama(model, "halo", EXAM_WORKFLOWS["restaurant"]["defs"])
        preds = []
        for q in questions:
            preds.append(_call_ollama(model, q["text"], q["defs"], threshold=0.50))
        ollama_preds[model] = preds

    # 3. Also compute Hybrid Cascade (intentpulse -> escalate to qwen2.5:7b ONLY when margin < 0.10 or matched_port == "other")
    hybrid_preds: list[dict[str, Any]] = []
    escalated_count = 0
    for ip, qw in zip(ip_preds, ollama_preds["qwen2.5:7b"]):
        if ip["matched_port"] != "other" and ip["confidence"] >= 0.72 and ip["margin"] >= 0.10:
            hybrid_preds.append(ip)
        else:
            escalated_count += 1
            hybrid_preds.append(
                {
                    **qw,
                    "latency_ms": round(ip["latency_ms"] + qw["latency_ms"], 3),
                }
            )

    summary = {
        "intentpulse_zero_llm_onnx": _evaluate_model_preds(questions, ip_preds),
        "ollama_llama3.2_3b": _evaluate_model_preds(questions, ollama_preds["llama3.2:3b"]),
        "ollama_qwen2.5_7b": _evaluate_model_preds(questions, ollama_preds["qwen2.5:7b"]),
        "hybrid_intentpulse_plus_qwen7b": {
            **_evaluate_model_preds(questions, hybrid_preds),
            "llm_calls_avoided_pct": round((100 - escalated_count), 1),
            "escalated_to_llm": f"{escalated_count}/100",
        },
    }

    # Build per-question detail & disagreement analysis
    per_question = []
    disagreements = []
    for i, q in enumerate(questions):
        row = {
            "id": q["id"],
            "workflow": q["workflow"],
            "text": q["text"],
            "answer_key": q["expected_intent"],
            "answer_sentiment": q["expected_sentiment"],
            "intentpulse": ip_preds[i]["matched_port"],
            "intentpulse_conf": ip_preds[i]["confidence"],
            "llama3.2_3b": ollama_preds["llama3.2:3b"][i]["matched_port"],
            "qwen2.5_7b": ollama_preds["qwen2.5:7b"][i]["matched_port"],
        }
        per_question.append(row)
        if row["intentpulse"] != row["answer_key"] or row["qwen2.5_7b"] != row["answer_key"] or row["llama3.2_3b"] != row["answer_key"]:
            disagreements.append(row)

    out_payload = {"summary": summary, "disagreements_count": len(disagreements), "disagreements": disagreements, "per_question": per_question}
    (root / "benchmarks" / "exam_100_results.json").write_text(
        json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("=== 100-QUESTION HEAD-TO-HEAD SCOREBOARD (UNSEEN BILINGUAL EXAM) ===")
    print(json.dumps(summary, indent=2))
    print(f"\nTotal questions with >=1 model wrong: {len(disagreements)}/100")
    print("Sample mistakes (first 15):")
    for d in disagreements[:15]:
        print(
            f"  Q{d['id']:03d} [{d['workflow']}] KEY={d['answer_key']:18s} | "
            f"IP={d['intentpulse']:18s} | L3B={d['llama3.2_3b']:18s} | Q7B={d['qwen2.5_7b']:18s} | {d['text'][:55]}"
        )


if __name__ == "__main__":
    main()
