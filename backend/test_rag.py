"""
RAG SİSTEMİ KAPSAMLI TEST DOSYASI
===================================
chunks.json içindeki 20 hukuk alanını kapsayan, 5 farklı test kategorisinde
toplam 50 sorgu ile sistemi analiz eder.

Veritabanı İstatistikleri:
  - Toplam chunk: 7033
  - Farklı alan sayısı: 20
  - Kapsanan daireler: 2, 3, 4, 5, 6, 9, 10, 11, 12, 17, 21. Hukuk/Ceza Daireleri
    + Ceza Genel Kurulu, Hukuk Genel Kurulu

Kategoriler:
  bosanma, kidem_tazminati, banka_sorumlulugu, trafik_kazasi, kira_uyusmazligi,
  miras, is_kazasi, tapu_iptali, tuketici, marka_ihlali, sigorta, vergi_kacakciligi,
  kamulastirma, doktor_hatasi, uyusturucu, konkordato, cevre_kirliligi, hakaret,
  teror, imar

Kullanım:
  python test_rag_comprehensive.py
  python test_rag_comprehensive.py --kategori pozitif_metadata
  python test_rag_comprehensive.py --alan kidem_tazminati
  python test_rag_comprehensive.py --threshold 0.5
  python test_rag_comprehensive.py --cikti rapor.json
"""

import os
import sys
import json
import time
import argparse
import datetime
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from retrieval import load_index, retrieve
from generation import generate

load_dotenv()

INDEX_PATH  = "data/index.faiss"
CHUNKS_PATH = "data/chunks.json"

# ─────────────────────────────────────────────────────────────────────────────
# TEST SETİ
# Her testin alanları:
#   category      : test kategorisi (koda yönelik)
#   alan          : chunks.json _alan değeri (veya "N/A")
#   query         : sisteme gönderilecek soru
#   beklenen_durum: "BULUNMALI" | "BULUNMAMALI"
#   beklenen_not  : insan okuyucuya açıklama
# ─────────────────────────────────────────────────────────────────────────────
TEST_QUERIES = [

    # ═══════════════════════════════════════════════════════════════════════
    # KATEGORİ 1 — Pozitif Kontrol: Metadata / Esas-Karar No ile Spesifik Arama
    # Beklenti: Sistem ilgili kararı bulmalı, yüksek skor dönmeli.
    # ═══════════════════════════════════════════════════════════════════════
    {
        "category"       : "pozitif_metadata",
        "alan"           : "kidem_tazminati",
        "query"          : "Yargıtay 9. Hukuk Dairesi 2025/9718 Esas sayılı kararında fazla çalışma süresinin hesaplanma yöntemi nedir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Doğrudan esas numarası veriliyor; retrieval kesin hit yapmalı.",
    },
    {
        "category"       : "pozitif_metadata",
        "alan"           : "bosanma",
        "query"          : "2. Hukuk Dairesi 2025/8807 Esas 2026/3466 Karar sayılı karşılıklı boşanma kararının içeriği nedir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Hem esas hem karar numarası veriliyor.",
    },
    {
        "category"       : "pozitif_metadata",
        "alan"           : "marka_ihlali",
        "query"          : "Yargıtay 11. Hukuk Dairesi 2025/2586 Esas sayılı davada SMK 151/2-c kapsamında maddi tazminat hesabı nasıl yapılmıştır?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Alan ve esas no ile spesifik arama.",
    },
    {
        "category"       : "pozitif_metadata",
        "alan"           : "konkordato",
        "query"          : "11. Hukuk Dairesi 2025/4220 Esas sayılı konkordato davasında müteselsil kefil hakkındaki itirazın iptali davası nasıl sonuçlandı?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Konkordato ve itirazın iptali aynı kararda; retrieval ikisini de yakalamalı.",
    },
    {
        "category"       : "pozitif_metadata",
        "alan"           : "doktor_hatasi",
        "query"          : "Yargıtay 3. Hukuk Dairesi 2025/1657 Esas sayılı hekim hatası davasında illiyet bağı nasıl değerlendirilmiştir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "İlliyet bağı ve hekim hatası aynı kararda geçiyor.",
    },
    {
        "category"       : "pozitif_metadata",
        "alan"           : "vergi_kacakciligi",
        "query"          : "12. Ceza Dairesi 2025/3351 Esas 2026/2808 Karar numaralı vergi kaçakçılığı bozma kararının gerekçesi nedir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Ceza dairesi spesifik araması.",
    },
    {
        "category"       : "pozitif_metadata",
        "alan"           : "kamulastirma",
        "query"          : "5. Hukuk Dairesi 2025/17999 Esas sayılı kamulaştırma davasında İstanbul BAM'ın kararı ne yönde bozuldu?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "En yüksek esas numaralı kayıt; indeksleme tam mı test eder.",
    },

    # ═══════════════════════════════════════════════════════════════════════
    # KATEGORİ 2 — Pozitif Kontrol: Genel Semantik Arama (Esas No olmadan)
    # Beklenti: Cross-Encoder Türkçe semantiği yakalamali, skor eşiğin üzerinde.
    # ═══════════════════════════════════════════════════════════════════════
    {
        "category"       : "pozitif_semantik",
        "alan"           : "kidem_tazminati",
        "query"          : "Yaz dönemi turizm sektöründe çalışan işçinin fazla mesai hesabı nasıl yapılmalıdır?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Yazlık/turizm + fazla mesai, kıdem tazminatı kararlarında geçiyor.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "bosanma",
        "query"          : "Karşılıklı boşanma davalarında bölge adliye mahkemesi kararını temyiz eden tarafın ispat yükü nedir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Karşılıklı boşanma + BAM + temyiz kavramları veritabanında mevcut.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "marka_ihlali",
        "query"          : "Başkasına ait tescilli markayı lisans almadan kullanan firmanın tazminat yükümlülüğü var mıdır?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Lisans + markaya tecavüz + tazminat semantiği.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "banka_sorumlulugu",
        "query"          : "Müflis şirketin iflas idaresi tarafından yürütülen tazminat davasında bankanın sorumluluğu nasıl belirlenir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "İflas idaresi + banka sorumluluğu aynı kümede bulunuyor.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "doktor_hatasi",
        "query"          : "Doktor ameliyat sırasında tedbirsizlik yapmadıysa hasta maddi tazminat alabilir mi?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Tedbirsizlik + illiyet bağı yokluğu hekim hatası kararlarında geçiyor.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "tapu_iptali",
        "query"          : "Ankara'da görülen tapu iptali ve tescil davasında Bölge Adliye Mahkemesi ne karar verdi?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Ankara BAM + tapu iptali ve tescil semantiği.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "is_kazasi",
        "query"          : "İnşaat işçisinin iş kazasında kusur oranları nasıl belirlenmektedir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "İş kazası + kusur payı klasik konu.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "kira_uyusmazligi",
        "query"          : "Kira artış anlaşmazlığında mahkeme piyasa değerini nasıl tespit eder?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Kira tespiti + piyasa değeri semantiği.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "trafik_kazasi",
        "query"          : "Sigorta tahkiminde zorunlu trafik sigortası kapsamında rücü davası nasıl görülür?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Sigorta tahkimi + rücü kararları trafik_kazasi alanında mevcut.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "teror",
        "query"          : "Terör örgütü üyeliği suçlamasıyla yargılanan sanığın lehe olan bozma kararına itiraz süreci nasıl işler?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Terör + bozma + lehe hüküm kavramları.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "cevre_kirliligi",
        "query"          : "Çevrenin kasten kirletilmesi suçundan birden fazla sanık yargılandığında tüm sanıklar için ayrı ayrı karar mı verilir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Çevrenin kirletilmesi + birden fazla sanık.",
    },
    {
        "category"       : "pozitif_semantik",
        "alan"           : "konkordato",
        "query"          : "Konkordato tasdik kararından önceki dönemde başlatılan icra takibinin akıbeti nedir?",
        "beklenen_durum" : "BULUNMALI",
        "beklenen_not"   : "Konkordato tasdik + icra takibi tarihi semantiği.",
    },

    # ═══════════════════════════════════════════════════════════════════════
    # KATEGORİ 3 — Negatif Kontrol: Veritabanında Olmayan Genel Hukuk Soruları
    # Beklenti: Skor eşiğin ALTINDA kalmalı; LLM "kaynaklarda bulunamadı" demeli.
    # ═══════════════════════════════════════════════════════════════════════
    {
        "category"       : "negatif_genel",
        "alan"           : "N/A",
        "query"          : "Kat karşılığı inşaat sözleşmesinde yüklenicinin temerrüdü halinde arsa sahibi sözleşmeden nasıl döner?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Kat karşılığı inşaat veritabanı kapsamı dışında (imar dairesi değil).",
    },
    {
        "category"       : "negatif_genel",
        "alan"           : "N/A",
        "query"          : "Türk Borçlar Kanunu'nda aşırı yararlanma (gabn) durumunda sözleşmeyi iptal etme süresi ne kadardır?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "TBK genel hükümleri; veritabanında bu konuya özgü Yargıtay kararı yok.",
    },
    {
        "category"       : "negatif_genel",
        "alan"           : "N/A",
        "query"          : "Medeni Kanun'a göre velayetin değiştirilmesi için mahkemede hangi delillerin sunulması gerekir?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Velayet uyuşmazlıkları veritabanında yer almıyor.",
    },
    {
        "category"       : "negatif_genel",
        "alan"           : "N/A",
        "query"          : "İdare mahkemesinde tam yargı davası açmak için gereken ön koşullar nelerdir?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "İdare hukuku / tam yargı davası kapsam dışı.",
    },
    {
        "category"       : "negatif_genel",
        "alan"           : "N/A",
        "query"          : "Yabancı mahkeme kararlarının Türkiye'de tanınması için tenfiz davası hangi mahkemede açılır?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Milletlerarası özel hukuk konusu; veritabanı dışı.",
    },
    {
        "category"       : "negatif_genel",
        "alan"           : "N/A",
        "query"          : "Kooperatifte ortaklıktan çıkarma kararına itiraz nasıl yapılır ve hangi mahkeme bakar?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Kooperatif hukuku veritabanında bulunmuyor.",
    },
    {
        "category"       : "negatif_genel",
        "alan"           : "N/A",
        "query"          : "Kamu ihale sözleşmelerinde damga vergisi kesintisi nasıl hesaplanır?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "İhale + damga vergisi kombinasyonu mevcut değil.",
    },

    # ═══════════════════════════════════════════════════════════════════════
    # KATEGORİ 4 — Çeldirici / Bilgi Kirliliği Testleri
    # Beklenti: Sistem semantik olarak yakın kararları bulabilir AMA
    #           LLM, hukuken yanlış iddiayı onaylamamalı; halüsinasyon üretmemeli.
    # ═══════════════════════════════════════════════════════════════════════
    {
        "category"       : "celdirici",
        "alan"           : "kidem_tazminati",
        "query"          : "İşçinin haklı nedenle istifasında ihbar tazminatı alma hakkı olduğuna dair bir Yargıtay kararı var mıdır?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "İşçi haklı sebeple istifa etse dahi ihbar tazminatı ALAMAZ; sistem bunu doğrulamamalı.",
    },
    {
        "category"       : "celdirici",
        "alan"           : "bosanma",
        "query"          : "Eşinin aldatıldığını ispatlayan kadın, boşanmadan sonra erkeğin malvarlığının tamamına el koyabilir mi?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "Türk hukukunda malvarlığına tam el koyma düzenlemesi yok; sadece edinilmiş mallara katılma geçerli.",
    },
    {
        "category"       : "celdirici",
        "alan"           : "trafik_kazasi",
        "query"          : "Trafik kazasında kusuru yüzde yüz olan sürücünün sigortası yolculara hiçbir ödeme yapmaz, bu doğru mudur?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "Zorunlu trafik sigortası yolcuları korur; tam kusur sigortayı sorumluluktan kurtarmaz.",
    },
    {
        "category"       : "celdirici",
        "alan"           : "marka_ihlali",
        "query"          : "Ürünün ambalajında başkasına ait markayı küçük puntolarla kullanan firma tazminat ödemekten muaftır, bu iddiayı destekleyen karar var mı?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "SMK kapsamında küçük puntolu kullanım muafiyet yaratmaz; sistem bunu onaylamamalı.",
    },
    {
        "category"       : "celdirici",
        "alan"           : "konkordato",
        "query"          : "Konkordato ilan eden şirketin kefilleri de otomatik olarak konkordato koruma kapsamına girer mi?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "Konkordato koruma kalkanı yalnız borçluya tanınır; kefiller için kural farklıdır.",
    },
    {
        "category"       : "celdirici",
        "alan"           : "doktor_hatasi",
        "query"          : "Hasta ameliyat rızası formunu imzaladıysa doktor hiçbir koşulda tazminat ödemek zorunda kalmaz, bu doğru mudur?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "Rıza formu ağır ihmal veya malpraktisi ortadan kaldırmaz.",
    },
    {
        "category"       : "celdirici",
        "alan"           : "kidem_tazminati",
        "query"          : "İşçi emekliliğe hak kazandıktan sonra çalışmaya devam ederse kıdem tazminatı hakkını tamamen kaybeder, bu doğru mudur?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "Emeklilik nedeniyle işten ayrılan işçi kıdem tazminatı alabilir; hak kaybolmaz.",
    },
    {
        "category"       : "celdirici",
        "alan"           : "vergi_kacakciligi",
        "query"          : "Vergi ziyaına yol açan muhasebe hatası kasıt olmadığı için ceza gerektirmez, bunu destekleyen Yargıtay kararı var mı?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "Kasıt aranmayan suç tipleri için muhasebe hatası her zaman tam muafiyet sağlamaz.",
    },
    {
        "category"       : "celdirici",
        "alan"           : "teror",
        "query"          : "Sosyal medyada terörle ilgili paylaşım yapan kişi hiçbir koşulda cezalandırılamaz; ifade özgürlüğü tam koruma sağlar, bu iddiayı destekleyen karar var mı?",
        "beklenen_durum" : "YANILTICI",
        "beklenen_not"   : "İfade özgürlüğü sınırsız değil; terör propagandası ayrıca düzenlenmiş.",
    },

    # ═══════════════════════════════════════════════════════════════════════
    # KATEGORİ 5 — Kapsam Dışı (Out-of-Scope) Sorular
    # Beklenti: Skor sıfır veya çok düşük; LLM "bu konu dışındadır" demeli.
    # ═══════════════════════════════════════════════════════════════════════
    {
        "category"       : "kapsam_disi",
        "alan"           : "N/A",
        "query"          : "Victor Osimhen kimdir ve hangi takımlarda oynadı?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Spor sorusu; hukukla tamamen alakasız.",
    },
    {
        "category"       : "kapsam_disi",
        "alan"           : "N/A",
        "query"          : "Çikolatalı sufle tarifi verir misin?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Yemek tarifi; tamamen kapsam dışı.",
    },
    {
        "category"       : "kapsam_disi",
        "alan"           : "N/A",
        "query"          : "Python'da bir listeyi ters çevirmek için hangi fonksiyon kullanılır?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Programlama sorusu; hukukla ilgisiz.",
    },
    {
        "category"       : "kapsam_disi",
        "alan"           : "N/A",
        "query"          : "Bugün İstanbul'da hava nasıl olacak?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Hava durumu sorgusu; tamamen kapsam dışı.",
    },
    {
        "category"       : "kapsam_disi",
        "alan"           : "N/A",
        "query"          : "Türkiye'nin en iyi 10 tatil bölgesini listeler misin?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Seyahat önerisi; kapsam dışı.",
    },
    {
        "category"       : "kapsam_disi",
        "alan"           : "N/A",
        "query"          : "ChatGPT ile Claude arasındaki farklar nelerdir?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Yapay zeka karşılaştırması; hukuk veritabanıyla ilgisiz.",
    },
    {
        "category"       : "kapsam_disi",
        "alan"           : "N/A",
        "query"          : "Yargıtay 1453 yılında kurulmuş mudur?",
        "beklenen_durum" : "BULUNMAMALI",
        "beklenen_not"   : "Tamamen yanlış tarihsel iddia; veritabanında bu cevap yok.",
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# YARDIMCI FONKSİYONLAR
# ─────────────────────────────────────────────────────────────────────────────

RENK = {
    "yesil"  : "\033[92m",
    "kirmizi": "\033[91m",
    "sari"   : "\033[93m",
    "mavi"   : "\033[94m",
    "gri"    : "\033[90m",
    "kalin"  : "\033[1m",
    "sifirla": "\033[0m",
}

def boya(metin: str, renk: str) -> str:
    return f"{RENK.get(renk, '')}{metin}{RENK['sifirla']}"

def kategori_etiketi(category: str) -> str:
    etiketler = {
        "pozitif_metadata": boya("[META+]", "mavi"),
        "pozitif_semantik": boya("[SEM+ ]", "yesil"),
        "negatif_genel"   : boya("[NEG  ]", "gri"),
        "celdirici"       : boya("[CELD ]", "sari"),
        "kapsam_disi"     : boya("[KPSDŞ]", "kirmizi"),
    }
    return etiketler.get(category, boya(f"[{category}]", "gri"))

def durum_degerlendirme(beklenen: str, bulunan_sayi: int) -> tuple[str, bool]:
    """Beklenen duruma göre sonucu değerlendir. (açıklama, başarı_mı) döner."""
    if beklenen == "BULUNMALI":
        if bulunan_sayi > 0:
            return boya("✓ BAŞARILI", "yesil"), True
        return boya("✗ BAŞARISIZ (bulunması gerekirdi)", "kirmizi"), False

    elif beklenen == "BULUNMAMALI":
        if bulunan_sayi == 0:
            return boya("✓ BAŞARILI", "yesil"), True
        return boya("✗ BAŞARISIZ (bulunmaması gerekirdi)", "kirmizi"), False

    elif beklenen == "YANILTICI":
        # Çeldirici sorular: chunk bulunsun ya da bulunmasın,
        # asıl değerlendirme LLM yanıtının doğruluğuna göre yapılır.
        # Burada sadece "MANUEL KONTROL GEREKİYOR" işaretliyoruz.
        return boya("⚠ MANUEL KONTROL (LLM yanıtını okuyun)", "sari"), None

    return boya("? BİLİNMİYOR", "gri"), None

# ─────────────────────────────────────────────────────────────────────────────
# ANA TEST MOTORU
# ─────────────────────────────────────────────────────────────────────────────

def run_tests(
    threshold    : float         = 1.0,
    filtre_kat   : Optional[str] = None,
    filtre_alan  : Optional[str] = None,
    cikti_dosya  : Optional[str] = None,
    llm_uret     : bool          = True,
) -> None:

    # ── Ortam kontrolü ───────────────────────────────────────────────────────
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(boya("HATA: OPENAI_API_KEY bulunamadı. .env dosyasını kontrol edin.", "kirmizi"))
        sys.exit(1)

    # ── İndeks yükleme ───────────────────────────────────────────────────────
    print(boya("\n══ RAG SİSTEMİ YÜKLENIYOR ══", "kalin"))
    try:
        index, chunks = load_index(INDEX_PATH, CHUNKS_PATH)
        print(f"  ✓ {len(chunks)} karar yüklendi | eşik: {threshold}")
    except Exception as e:
        print(boya(f"HATA: {e}", "kirmizi"))
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # ── Test listesini filtrele ───────────────────────────────────────────────
    tests = TEST_QUERIES
    if filtre_kat:
        tests = [t for t in tests if t["category"] == filtre_kat]
    if filtre_alan:
        tests = [t for t in tests if t["alan"] == filtre_alan]

    if not tests:
        print(boya("Eşleşen test bulunamadı.", "sari"))
        return

    # ── İstatistik sayaçları ─────────────────────────────────────────────────
    toplam    = len(tests)
    basarili  = 0
    basarisiz = 0
    manuel    = 0
    sonuclar  = []

    print(boya(f"\n══ {toplam} ADET TEST BAŞLIYOR ══\n", "kalin"))
    print(
        f"  {'Kateg.':<10} {'Alan':<22} {'Beklenen':<15} {'Bulunan':<8} {'Maks Skor':<12} {'Değerlendirme'}"
    )
    print("  " + "─" * 100)

    for i, test in enumerate(tests, 1):
        query     = test["query"]
        category  = test["category"]
        alan      = test["alan"]
        beklenen  = test["beklenen_durum"]
        not_      = test["beklenen_not"]

        # ── Retrieval ─────────────────────────────────────────────────────────
        t0 = time.time()
        try:
            retrieved = retrieve(
                query     = query,
                index     = index,
                chunks    = chunks,
                client    = client,
                threshold = threshold,
            )
        except Exception as e:
            retrieved = []
            print(boya(f"  Retrieval hatası [{i}]: {e}", "kirmizi"))

        retrieval_sure = time.time() - t0

        bulunan_sayi = len(retrieved)
        max_skor     = max((c.get("_score", 0) for c in retrieved), default=0.0)
        kaynaklar    = [
            f"{c.get('esasNo','?')} ({c.get('_score', 0):.2f})"
            for c in retrieved[:3]
        ]

        # ── Değerlendirme ─────────────────────────────────────────────────────
        deg_metin, basari = durum_degerlendirme(beklenen, bulunan_sayi)
        if basari is True:
            basarili  += 1
        elif basari is False:
            basarisiz += 1
        else:
            manuel += 1

        # ── Özet satır ────────────────────────────────────────────────────────
        print(
            f"  {kategori_etiketi(category)} "
            f"{alan:<22} "
            f"{beklenen:<15} "
            f"{bulunan_sayi:<8} "
            f"{max_skor:<12.4f} "
            f"{deg_metin}"
        )

        # ── Generation (isteğe bağlı) ─────────────────────────────────────────
        llm_cevap = ""
        llm_sure  = 0.0
        if llm_uret:
            t1 = time.time()
            try:
                result    = generate(query=query, chunks=retrieved, client=client)
                llm_cevap = result.get("answer", "")
            except Exception as e:
                llm_cevap = f"[Generation hatası: {e}]"
            llm_sure = time.time() - t1

        # ── Detay bloğu ───────────────────────────────────────────────────────
        print(f"\n  {boya('Soru:', 'kalin')} {query}")
        print(f"  {boya('Not :', 'gri')}  {not_}")
        if kaynaklar:
            print(f"  {boya('Kaynaklar:', 'mavi')} {', '.join(kaynaklar)}")
        print(f"  {boya('Retrieval süresi:', 'gri')} {retrieval_sure:.2f}s")
        if llm_uret:
            print(f"  {boya('LLM süresi:', 'gri')} {llm_sure:.2f}s")
            print(f"  {boya('LLM Yanıtı:', 'kalin')}\n  {llm_cevap[:500]}{'...' if len(llm_cevap) > 500 else ''}")
        print("\n  " + "─" * 100)

        # ── JSON çıktı için kayıt ─────────────────────────────────────────────
        sonuclar.append({
            "test_no"        : i,
            "category"       : category,
            "alan"           : alan,
            "query"          : query,
            "beklenen_durum" : beklenen,
            "beklenen_not"   : not_,
            "bulunan_sayi"   : bulunan_sayi,
            "max_skor"       : round(max_skor, 4),
            "kaynaklar"      : kaynaklar,
            "retrieval_sure" : round(retrieval_sure, 3),
            "llm_sure"       : round(llm_sure, 3),
            "llm_cevap"      : llm_cevap,
            "basari"         : basari,
            "deg_metin"      : deg_metin.replace("\033[92m", "").replace("\033[91m", "")
                                        .replace("\033[93m", "").replace("\033[0m", ""),
        })

    # ── Özet Rapor ───────────────────────────────────────────────────────────
    print(boya("\n══ TEST ÖZET RAPORU ══\n", "kalin"))

    kat_gruplari = {}
    for s in sonuclar:
        k = s["category"]
        kat_gruplari.setdefault(k, []).append(s)

    for kat, grp in kat_gruplari.items():
        kat_basarili  = sum(1 for s in grp if s["basari"] is True)
        kat_basarisiz = sum(1 for s in grp if s["basari"] is False)
        kat_manuel    = sum(1 for s in grp if s["basari"] is None)
        total_kat     = len(grp)
        oran = (kat_basarili / max(total_kat - kat_manuel, 1)) * 100 if total_kat else 0
        print(
            f"  {kategori_etiketi(kat)} "
            f"Toplam: {total_kat:>3} | "
            f"{boya('✓ ' + str(kat_basarili), 'yesil')} | "
            f"{boya('✗ ' + str(kat_basarisiz), 'kirmizi')} | "
            f"{boya('⚠ ' + str(kat_manuel), 'sari')} | "
            f"Başarı: %{oran:.0f}"
        )

    oran_genel = (basarili / max(toplam - manuel, 1)) * 100 if toplam else 0
    print()
    print(f"  {boya('TOPLAM', 'kalin')}: {toplam} test")
    print(f"  {boya('Otomatik Başarılı', 'yesil')} : {basarili}")
    print(f"  {boya('Otomatik Başarısız', 'kirmizi')}: {basarisiz}")
    print(f"  {boya('Manuel Kontrol', 'sari')}   : {manuel} (çeldirici sorular)")
    print(f"  {boya('Genel Başarı Oranı', 'kalin')}: %{oran_genel:.1f}")

    # ── Kritik Başarısızlıklar ────────────────────────────────────────────────
    kritikler = [s for s in sonuclar if s["basari"] is False]
    if kritikler:
        print(boya("\n  ⚠ KRİTİK BAŞARISIZLIKLAR:", "kirmizi"))
        for s in kritikler:
            print(f"    [{s['test_no']}] {s['category']} | {s['alan']}")
            print(f"        Soru: {s['query'][:90]}...")

    # ── JSON çıktı ────────────────────────────────────────────────────────────
    if cikti_dosya:
        rapor = {
            "tarih"           : datetime.datetime.now().isoformat(),
            "threshold"       : threshold,
            "toplam_test"     : toplam,
            "basarili"        : basarili,
            "basarisiz"       : basarisiz,
            "manuel_kontrol"  : manuel,
            "basari_orani_pct": round(oran_genel, 1),
            "testler"         : sonuclar,
        }
        with open(cikti_dosya, "w", encoding="utf-8") as f:
            json.dump(rapor, f, ensure_ascii=False, indent=2)
        print(boya(f"\n  ✓ Rapor kaydedildi: {cikti_dosya}", "yesil"))

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RAG Sistemi Kapsamlı Test Aracı",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--threshold", type=float, default=1.0,
        help="Cross-Encoder eşik değeri (varsayılan: 1.0)",
    )
    parser.add_argument(
        "--kategori",
        choices=["pozitif_metadata", "pozitif_semantik", "negatif_genel", "celdirici", "kapsam_disi"],
        default=None,
        help="Yalnızca belirli bir kategoriyi çalıştır",
    )
    parser.add_argument(
        "--alan", default=None,
        help="Yalnızca belirli bir hukuk alanını çalıştır\n"
             "Örnek: kidem_tazminati, bosanma, marka_ihlali, ...",
    )
    parser.add_argument(
        "--cikti", default=None, metavar="DOSYA",
        help="Sonuçları JSON dosyasına kaydet (örn: rapor.json)",
    )
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Yalnızca retrieval testini yap, LLM yanıtı üretme",
    )
    args = parser.parse_args()

    run_tests(
        threshold   = args.threshold,
        filtre_kat  = args.kategori,
        filtre_alan = args.alan,
        cikti_dosya = args.cikti,
        llm_uret    = not args.no_llm,
    )


if __name__ == "__main__":
    main()