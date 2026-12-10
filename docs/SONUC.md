# kripto-lab — Sonuç belgesi

Tarih: 2026-12-10 · Durum: **rafa kaldırıldı** (K-39)

Kısa sonuç: 42 ön kayıtlı deneme yapıldı, hiçbiri kabul eşiğini geçmedi. Binance USDT-M
perpetual'larında kaldıraçlı, kârlı bir trend stratejisi için kanıt bulunamadı. Bu yüzden canlı
işleme geçilmedi ve proje kâr hedefi açısından durduruldu.

---

## 1. Amaç ve yöntem

**Amaç.** Binance USDT-M perpetual futures'ta tüm maliyetlerden sonra kâr bırakan bir strateji
var mı, bunu kendimizi kandırmadan test etmek. Bu aşamada canlı emir yoktu, API anahtarı da
kullanılmadı.

**Veri hattı.**
- 1 saatlik mum ve mark price verisi data.binance.vision'dan alındı. Aylık zip'ler, eksik
  günler için günlük zip'ler indirildi.
- Her dosya SHA256 ile doğrulandı.
- Funding geçmişi Binance API'sinden geldi. API'de eksik olan dönemler vision'ın aylık
  dosyalarından tamamlandı.
- Delist edilen semboller de veriye dahil, yani survivorship yanlılığı yok. Delistten sonra
  görülen donmuş fiyatlı, sıfır hacimli mumlar eksik veri sayıldı (K-37 l).
- Veride boşluk varsa sessizce doldurulmuyor: kurallı şekilde dolduruluyor, kural aşılırsa
  program hata veriyor.

**Maliyet ve funding modeli.**
- İşlem ücreti %0.05 (taker). Slippage BTC/ETH'de 2 baz puan, diğer sembollerde 5 baz puan.
- Funding, gerçek geçmiş oranlarla ve gerçek damga saatlerinde uygulandı.
- Funding aralığının 8 saat olduğu varsayılmadı. 4 ve 1 saatlik aralıklar da var ve sonradan
  değişebiliyor.

**Likidasyon.**
- Last price değil mark price esas alındı, Binance'in yaptığı gibi.
- Her pozisyon izole marjla tutuldu. Ödenen funding marjı eritiyor; likidasyon fiyatı her
  barda yeniden hesaplanıyor.
- Likidasyonda kalan marjın tamamı kaybedilmiş sayıldı. Bu, en temkinli varsayım.

**Motor zamanlaması.** Bir mumun kapanışında verilen karar, bir sonraki mumun açılışında
uygulanıyor. Bu, geleceğe bakmayı (lookahead) yapısal olarak engelliyor.

**Holdout kilidi.**
- 2025-12-01 – 2026-11-30 arasındaki veri hiçbir aşamada kullanılmadı.
- Veri yükleyici bu aralığı ancak açık bir gerekçeyle açıyor ve her açılışı kayda geçiriyor.
- Kilit hiç açılmadı. Bu dönem hâlâ el değmemiş bir test seti.

**Walk-forward.**
- Pencereler: 24 ay eğitim, 6 ay test, 6 ay adım.
- Eğitimin sonundan 7 günlük embargo kesildi.
- Parametre yalnızca eğitim döneminde seçildi.

**Deflated Sharpe Ratio (DSR).** Çok sayıda deneme yapınca şans eseri iyi görünen sonucu ayıklar.
Kabul eşiği %95, N ise yapılan deneme sayısı. Eşik aşılmadan hiçbir strateji kabul edilmedi.

**PBO (CSCV).** Ölçtüğü şey şu: eğitimde en iyi görünen seçenek, görmediği veride ortancanın
altına ne sıklıkla düşüyor? 0.5'in üstü, seçimin gürültüye dayandığını gösterir.

**Ön kayıt disiplini.**
- Her deney ailesinin kuralları, parametre ızgarası ve değerlendirmesi koşudan önce BEYIN.md'ye
  yazıldı (K-28, K-36).
- Sonuç görüldükten sonra hiçbir kural değiştirilmedi.
- Her koşu `experiments/trials.csv` deneme defterine otomatik yazıldı.

---

## 2. Denenenler ve sonuçlar

OOS (görülmemiş dönem): 2022-01-01 – 2025-11-30. Tüm sonuçlarda maliyet, funding ve likidasyon
dahil.

### G-04 — BTC ve ETH üzerinde tek sembol trend (38 deneme, K-28)

Aileler:
- **A:** TSMOM (30/60/90/180 gün, walk-forward ile seçim).
- **B:** Donchian kırılımı (20/55/100, walk-forward ile seçim).
- **C:** Ensemble TSMOM.
- **D:** C'ye funding filtresi eklenmiş hâli.
- **E:** BTC + ETH portföyü.

Her biri iki biçimde denendi: LS (long/short) ve LF (long/flat). Pozisyon boyutu volatiliteye
göre ayarlandı: hedef %40, tavan 3x.

| BTC (OOS) | Sharpe | CAGR | Maks. DD | DSR |
|---|---|---|---|---|
| D-LF (en iyi) | 0.68 | +15.0% | −26.0% | 0.446 |
| C-LF | 0.68 | +15.5% | −30.9% | 0.446 |
| A-LF (WF) | 0.63 | +16.5% | −47.0% | 0.404 |
| Buy & hold (maliyetsiz) | 0.58 | +18.4% | −67.4% | — |
| Perp buy & hold | 0.49 | +12.3% | −69.8% | — |

| ETH (OOS) | Sharpe | CAGR | Maks. DD | DSR |
|---|---|---|---|---|
| B-LF (WF, en iyi) | 0.28 | +3.9% | −44.5% | 0.173 |
| D-LF | −0.09 | −4.1% | −39.6% | 0.050 |
| Buy & hold | 0.27 | −5.4% | −76.7% | — |

- DSR eşiğini geçen aday yok.
- PBO: 38 denemenin tamamında 0.870; yalnız BTC'de 0.919, yalnız ETH'de 0.442.

### G-14 — Geniş evren trend portföyü (4 deneme, K-36)

**Kurulum.**
- Evren: her ay, son 30 günün hacmine göre ilk 20 USDT-M perp.
- Dahil olma şartı: 180 günlük geçmiş. Delist edilen semboller dahil.
- Toplamda 146 sembol evrene girdi; 25'i sonradan delist oldu.
- Sinyal: ensemble TSMOM.
- Ağırlık: 1/vol risk eşitleme, %30 portföy vol hedefi, 2x brüt tavan.
- Yeniden dengeleme: aylık, aralarda %25 bant.

| OOS | Sharpe | CAGR | Maks. DD | Likidasyon | DSR |
|---|---|---|---|---|---|
| U-LF | −0.09 | −7.4% | −52.5% | 26 | 0.044 |
| U-LS | −0.16 | −10.4% | −56.2% | 50 | 0.033 |
| U-LF-F | −0.13 | −8.2% | −52.5% | 26 | 0.037 |
| U-LS-F | −0.17 | −10.4% | −52.7% | 50 | 0.031 |
| Kıyas: aynı evren, hep long | −0.08 | −8.2% | −48.3% | 193 | — |
| BTC buy & hold | 0.58 | +18.4% | −67.4% | — | — |
| G-04 BTC D-LF | 0.68 | +15.0% | −26.0% | 0 | — |

- **DSR (N=42):** geçen yok.
- **PBO:** birleşik ızgarada 0.835, yalnız G-14'te 0.955.
- **Tam dönem (fiilen 2020-07'den):** U-LF'nin Sharpe'ı 0.52. Getirinin tamamı 2020–21 boğa
  piyasasından geliyor; OOS'ta bu getiri yok.
- **Karar:** reddedildi (K-38).

### En iyi aday: BTC D-LF

Bu strateji kabul edilmedi; "yedek aday" olarak not edildi (K-32).

- Long/flat çalışıyor. Ortalama kaldıracı 0.74x, yani fiilen kaldıraçsız.
- B&H'ye göre düşüşü çok daha küçük: −26% (B&H −67%). Sharpe biraz daha yüksek: 0.68 (B&H 0.58).
- Ancak DSR 0.446; %95 eşiğinin çok altında.
- Yorum: kaldıracı azaltılmış BTC tutma modu gibi davranıyor. Gerçek bir avantajı (edge)
  olduğu kanıtlanmadı.

**Toplam:** 42 ön kayıtlı deneme, kabul edilen aday yok. Defterde 611 satır var. Bunlar
walk-forward eğitim koşularını ve tekrarları da içeriyor; DSR'nin N değeri tekil adaylardan
hesaplandı.

---

## 3. Öğrenilenler

1. **Funding, long tarafının gizli vergisi.**
   - 2020–2025'te funding büyük ölçüde pozitifti; long tutan sürekli ödeme yaptı.
   - BTC perp buy-and-hold, OOS döneminde başlangıç sermayesinin %36'sı kadar funding ödedi.
   - Tam dönemde izole marj funding ile eridi. 2022-06-18'de BTC pozisyonu likide oldu
     (toplam funding sermayenin 2.6 katı, ETH'de 7.7 katı).
   - En iyi aday D-LF'de bile funding (0.23), işlem ücretinin (0.10) iki katından fazla tuttu.
   - Funding filtresi (D ve F varyantları) bu maliyeti azalttı ama sonucu anlamlı kılmadı.
2. **2022–2025'te altcoin'ler BTC'nin çok gerisinde kaldı.**
   - Hacimce ilk 20'yi eşit riskle hep long tutan portföy OOS'ta yılda −8.2% getirdi. Aynı
     dönemde BTC +18.4% getirdi.
   - En çok kaybettiren semboller: LTC, LINK, XRP, ETH, SHIB, NEAR.
   - Çeşitlendirme burada riski azaltmadı. Tersine, BTC'den uzaklaştırıp getiriyi düşürdü.
3. **Kaldıraç kâr kaynağı değil.**
   - Vol hedefli B&H, düz B&H'den daha kötü sonuç verdi.
   - 1x perp B&H'de bile funding marjı eritip likidasyona yol açtı.
   - Riske göre en iyi sonucu veren adaylar, kaldıracı 1x'in altında kullananlar oldu.
   - Kaldıraç ancak zaten var olan bir avantajı büyütür. Avantaj yoksa yalnızca maliyeti
     (funding, ücret) ve likidasyon riskini büyütür.
4. **Trend sinyalleri rejime bağımlı.** Hemen her aday yalnızca yatay rejimde kazanıyor;
   kazancın tamamı tek bir rejime yığılmış.
5. **Disiplin işe yarıyor.** Tam dönem sonuçları (ör. U-LF 0.52, BTC D-LF 1.09) tek başına
   bakılınca ikna ediciydi. Ön kayıt, OOS ayrımı ve DSR/PBO olmasaydı bu stratejiler canlıya
   alınmış olabilirdi.

---

## 4. Bilinen kısıtlar ve açık bulgular

**Model kısıtları (bilinçli tercih):**
- Likidasyon, hesaplanan likidasyon fiyatından dolduruluyor (iyimser). Kalan marjın tamamının
  kaybedilmesi bu iyimserliği örtüyor (K-29, K-20). Binance'in güncel likidasyon ücreti
  doğrulanmadı.
- Her simülasyon diliminin ilk barında 1 saatlik yürütme gecikmesi var (D-16). Günlük
  stratejilerde etkisi önemsiz.
- G-04 ve G-14'te tüm emirler taker sayıldı; maker emir ve gerçek emir defteri derinliği
  modellenmedi.
- Stres testleri (G-07) ve motor çapraz kontrolü (G-10) yapılmadı.

**G-14 incelemesinin açık MEDIUM bulguları (düzeltilmedi):**
1. Vision funding'de ortadaki bir ayın dosyası eksikse indirme başarılı görünüyor; boşluk ancak
   simülasyonda, pozisyon varken yakalanıyor.
2. Vision listesi boş dönerse listeleme hatası ile "veri yok" durumu ayırt edilmiyor.
3. `volume` sütunu yoksa sıfır hacim kuralı hata vermeden devre dışı kalıyor.
4. Seyrek işlem gören gerçek bir sıfır hacimli 1h bar da eksik sayılıyor (temkinli tarafta).
5. `trials.csv`'ye yazarken dosya kilidi yok. Bazı fonksiyonlar 50 satırı aşıyor
   (`engine.simulate`, `build_panel`, `render`).
6. `scripts/run_g14.py`, G-04 kodunu `sys.path` üzerinden içe aktarıyor. G-04 kodu `src/`
   altına taşınmalı.
7. Evren seçimi yalnızca seçimden önceki son günün verisine bakıyor; o gün eksikse sembol bütün
   ay dışarıda kalıyor. Ön kayıt ihlali olacağı için değiştirilmez.
8. Funding pencere kontrolü, karar anından sonraki eksik damgaları da sayıyor. Bu yalnızca hata
   üretiyor, sinyale bilgi sızdırmıyor.

**Açık LOW bulgular:**
- Oturum tipi `Any`.
- `close_all` yalnızca ilk hatayı yükseltiyor.
- Vision'daki NaN funding oranı ancak motorda yakalanıyor.
- `universe_stats` NaT'ı sessizce geçiyor.
- Son seçim ayı doğrulanmıyor.
- Eksik funding damgasının zamanı eşit aralıklı varsayılıyor.
- İlk ve son funding boşluğunda yerel kural kör.
- Rapor üretiminde `print` kullanılıyor.

**Defter:** `trials.csv`'de G-04 satırlarının üçer kopyası var (aynı Sharpe). `trial_stats`
anahtara göre tekilleştirdiği için N değişmiyor.

**Veri ihlali:** PAXGUSDT (altın tokeni) 2025-11 seçimine girdi. K-36 gereği çıkarılmadı; etkisi
OOS'un yalnızca son ayı.

---

## 5. Projeye dönülürse nereden başlanmalı

1. **Önce yukarıdaki MEDIUM bulguları kapat.** Özellikle 1, 2, 3 ve 6: veri hattının sessiz
   hataları ve G-04 kodunun `src/`'ye taşınması. Kopya defter satırlarını tekilleştir.
2. **Yeni fikir = yeni ön kayıt.** Deneme sayısı 42'den devam eder. Her yeni deneme DSR eşiğini
   yükseltir; az ve iyi gerekçeli deneme yap.
3. **Yön tahmini yerine maliyet ve yapı tarafına bak.** Bu projede trend primi, maliyet
   sonrasında ayırt edilemedi.
   - Carry (spot long + perp short) ertelendi (K-34). Funding yeniden yükselirse ilk aday bu
     olabilir.
   - Baz ve likidasyon riski ayrıca modellenmeli.
4. **BTC D-LF'yi kaldıraçsız bir risk yönetimi kuralı olarak ele al.** Kâr stratejisi olarak
   değil. Yine de holdout açılmadan kabul edilmez.
5. **Holdout'u (2025-12 – 2026-11) yalnızca bir kez ve tek bir seçilmiş aday için aç.** Kilit
   şimdiye kadar hiç açılmadı; bu, projenin en değerli varlığı.
6. **Canlıya geçmeden önce:** G-11 (kill switch, borsa tarafında stop, senkronizasyon) ve G-12
   (API güvenliği) tamamlanmalı. Bu görevler ertelendi ama silinmedi.

İlgili dosyalar:
- Kararlar: `docs/BEYIN.md`
- Görevler: `docs/GOREVLER.md`
- Ayrıntılı raporlar: `docs/arastirma/g04-sonuclar-2026-12-02.md`,
  `docs/arastirma/g14-sonuclar-2026-12-05.md`
