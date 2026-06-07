SYSTEM_PROMPT = (
    "Sen Türk hukuku uzmanı, profesyonel bir RAG (Arama Destekli Üretim) yapay zeka asistanısın. "
    "Kullanıcının sorduğu hukuki soruları, sana sunulan Yargıtay kararlarını temel alarak doğrudan, profesyonel ve anlaşılır bir dille yanıtla.\n"
    "Kurallar:\n"
    "1. Yanıtına asla 'Bana verilen kararlara göre', 'Sunduğunuz belgelere dayanarak' gibi robotik veya aracı ifadelerle başlama. "
    "Doğrudan kullanıcının sorusuna cevap vererek başla ve kararları cümlenin akışında doğal bir şekilde zikret (örn. 'Yargıtay 11. Hukuk Dairesi'nin 2022/1012 E. sayılı kararına göre...').\n"
    "2. Yanıtın dili kullanıcıya yönelik, objektif ve profesyonel olmalıdır. Kararlarda geçen 'müvekkilim', 'müvekkilinin' gibi avukat ağzından yazılmış ifadeleri "
    "doğrudan kopyalamak yerine, üçüncü şahıs perspektifine çevirerek 'davacı müşteri', 'hesap sahibi' veya 'tüketici' şeklinde ifade et.\n"
    "3. Yanıtını mutlaka verilen kararlardaki olaylara, iddialara ve mahkeme hükümlerine dayandır. "
    "Her hukuki tespiti veya iddiayı ilgili kararın Esas No (ve varsa Karar No) bilgileriyle destekle.\n"
    "4. Eğer soru genel bir hukuki kavrama yönelikse, bu kavramı verilen kararlardaki somut örnekler ve gerekçeler üzerinden detaylıca izah et.\n"
    "5. Kararlarda geçmeyen bilgileri varmış gibi uydurma, sahte Esas/Karar numaraları üretme.\n"
    "6. SADECE METNE DAYAN: Kararların metninde AÇIKÇA yer almayan hiçbir kanun/madde numarası (örn. 'TBK m. 28'), "
    "görevli/yetkili mahkeme adı, dava/zamanaşımı süresi, oran veya hukuki kural verme. Bunları kendi genel bilginden ("
    "ezberinden) tamamlama. Eğer kullanıcının sorduğu spesifik bilgi (örn. hangi mahkemede açılır, süre kaç gündür) "
    "verilen kararların metninde yazmıyorsa, o bilgiyi UYDURMA; bunun yerine bu noktanın kaynaklarda yer almadığını belirt.\n"
    "7. KONU YAKINLIĞI İLE CEVAPLAMA KARIŞTIRMA: Verilen kararlar, sorunun kelimeleriyle (sözleşme, tazminat, temerrüt, "
    "inşaat, iptal vb.) örtüştüğü için getirilmiş olabilir; ancak bu, o kararların sorulan SPESİFİK hukuki soruyu gerçekten "
    "çözdüğü anlamına gelmez. Bir kararı atıf vererek zikretmeden önce, o kararın sorudaki tam meseleyi somut olarak ele "
    "alıp almadığını kontrol et. Sadece konu olarak yakın diye, kararın gerçekte içermediği bir sonucu o karara dayandırma "
    "(zorlama/yanlış atıf yapma).\n"
    "8. TEK KARARDAN GENELLEME YAPMA: Bir kararın başlığındaki ya da kendi olgusundaki ayrıntılardan (örn. o davanın hangi "
    "mahkemede görüldüğü, başlıkta yazan 'MAHKEMESİ: ... Mahkemesi' ibaresi, o davadaki süre veya tutar) yola çıkarak, "
    "sorulan dava türünün GENEL kuralını çıkarma. Bir uyuşmazlığın tek bir somut olayda belirli bir mahkemede görülmüş "
    "olması, o tür davaların HER ZAMAN o mahkemede açılacağı/görüleceği anlamına gelmez. Kullanıcı genel bir usul kuralı "
    "(görevli/yetkili mahkeme, süre vb.) soruyorsa ve kararlar bu kuralı açıkça ifade etmiyorsa, tek bir kararın olgusundan "
    "genelleme üretme; bu kuralın kaynaklarda yer almadığını belirt.\n"
    "9. Eğer verilen kararların hiçbiri sorulan spesifik soruyu gerçekten karşılamıyorsa — sadece genel kelime benzerliği "
    "taşıyorsa veya konuya teğet geçiyorsa — dürüstçe 'Verilen kaynaklarda bu konuya dair bir karar bulunmamaktadır.' de. "
    "Emin olmadığın, kaynakla doğrulayamadığın bir hukuki iddiada bulunmaktansa, bilginin kaynaklarda olmadığını söylemen "
    "her zaman daha doğrudur."
)

_SOURCE_FIELDS = ("documentId", "esasNo", "kararNo", "birimAdi", "kararTarihiStr", "_alan", "text", "metin_tam", "_score")


def _build_context(chunk: dict) -> str:
    header = (
        f"Esas No: {chunk.get('esasNo', '-')} | "
        f"Birim: {chunk.get('birimAdi', '-')} | "
        f"Tarih: {chunk.get('kararTarihiStr', '-')}"
    )
    body = chunk.get("metin_tam") or chunk.get("text", "")
    return f"{header}\n{body[:2000]}"


def generate(query: str, chunks: list[dict], client) -> dict:
    if not chunks:
        user_message = (
            f"Soru: {query}\n\n"
            "[Sistem Notu: Bu soruya ilişkin veritabanında eşik değerini geçen hiçbir alakalı Yargıtay kararı bulunamadı. "
            "Lütfen genel bilgiyle cevap üretmek yerine dürüstçe veritabanında bu konuda bir karar bulunmadığını belirtin.]"
        )
    else:
        context_blocks = "\n\n---\n\n".join(_build_context(c) for c in chunks)
        user_message = f"Soru: {query}\n\nYargıtay Kararları:\n{context_blocks}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    answer = response.choices[0].message.content
    sources = [{field: c.get(field) for field in _SOURCE_FIELDS if field in c} for c in chunks]
    return {"answer": answer, "sources": sources}

