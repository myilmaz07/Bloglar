# Anomali Tespitinde Human-in-the-Loop

## Bir bankanın kripto lansmanı üzerinden denetimsiz modelin döngüsüne insanı eklemek

![](docs/images/cover.png)

Çeşitli ortamlarda anomali tespitini denetimsiz modellerle yapmak gayet mantıklı ve pratik bir çözüm. Bu modeller her ne kadar anomali tespitinde başarılı olsa da bazı senaryolarda bu başarı, eğitim için kullanılan verilerde rastlanmayan veya az rastlanılan desenleri yakalamaya yetmiyor. Bazı senaryolarda ise ortamda yapılan bir değişiklik sonucunda değişen deseni tanıyamayan model yeni normale de anomali diyebiliyor. İşte bu yazımda bu denetimsiz modelin öğrenme döngüsüne insanı da ekleyerek uçtan uca kurguladığım bir senaryoda anomali tespiti başarımızı nasıl artırabiliriz ondan bahsedeceğim.

## 1. Giriş: Modelin Sabit Kalması

Modeller eğitildikten sonra artık ağırlıkları sabit kalan adeta ekran görüntüsü alınmış fonksiyonlar gibidirler. Aynı sorulara aynı cevapları verirler. Bir insan davranışına benzer şekilde sorularla öğrenmezler. Bu durum; yukarıda da belirttiğim gibi modelin incelediğimiz ortamın normalleri değiştiğinde artık yanlış alarmlar üretmesine ve bu yanlış alarmların sayısı arttıkça gerçek alarmların da tespit edilmesinin zorlaşmasına sebep olur.

Ortamdaki değişiklik sonrası desen yakalayabileceğimiz kadar çok data biriktirdiysek aslında modeli tekrardan eğitebiliriz. Bu yeni deseni öğrenmiş yeni bir modeldir ve yanlış alarmlardan bu şekilde kurtulabiliriz.

Ancak yeni ortamda henüz desen yakalayabilecek kadar datamız olmadığı durumlarda sürekli bir şekilde yanlış alarmlar görmektense bunları ilgili uzmanların yorumlarıyla filtreleyebiliriz.

## 2. Human-in-the-Loop Nedir?

Human-in-the-Loop, bir makine öğrenmesi sistemine insanın dahil edilmesidir. Bu senaryoda desen yakalaması çok iyi olan bir model ve sistemde tecrübeli olan bir uzmanın güçlerini birleştirerek başarıyı artırması diyebiliriz. Model önerir, insan değerlendirir ve bu değerlendirme farklı yollarla sistemde değer kazanır.

![](docs/images/diagrams/hitl-loop.png)

Bu yazıda bahsedeceğim senaryoda HITL, ana modelin yerine geçmek yerine onun çıktısını filtreleyen bir model olarak karşımıza çıkıyor. Sistemdeki olayları özetlemek gerekirse: Denetimsiz modelimiz olan Isolation Forest bir kere eğitilir ve anomalileri tespit edip alarmlar üretir. Uzmanımız alarmları inceler ve bazı alarmları "yanlış alarm", "doğru alarm" gibi etiketlerle işaretler. Bu işaretlerle birlikte filtre modelimiz LightGBM eğitilir. Ve artık uzman kararlarımıza göre denetimsiz modelimizi filtreleyip elimizdeki yanlış alarmları susturan bir anomali sistemi elde etmiş oluruz.

HITL'i sadece bu senaryoya özel bir şey olarak düşünmemek lazım. Uzmanın modele nerede ve nasıl dokunduğuna göre farklı şekillerde karşımıza çıkabiliyor:

![](docs/images/tables/hitl-forms.png)

## 3. Neden HITL?

Ortamımızdaki değişikliklerle mücadele etmenin yolu tabii ki sadece HITL değil. Modelimizi belirli zaman dilimlerinde güncel veriyle eğitmek, datamızı modelin mevsimsel geçişleri de yakalayabileceği şekilde işlemek veya sürekli öğrenen (online) modeller kullanmak elbette burada çözümler arasında.

Bu yazıda bu yöntemlerin senaryo üzerindeki kıyaslamasından çok HITL terimini anlatmak istiyorum. Açıkçası senaryoyu HITL terimini somut bir olay üzerinde anlatmak istediğim için bu şekilde kurguladım.

Bu senaryoda HITL'in şu yönlerini öne çıkartmak istedim:

- **Maliyeti çok az:** Bankalarda halihazırda zaten sistemde üretilen alarmları izleyen uzmanlar mevcut. Bu uzmanların kararlarını bir arayüz üzerinden biriktirmesi mevcut sistemin üzerine büyük bir efor çıkartmıyor.
- **Uyum süresi:** Yeni deseni yakalayabileceğimiz kadar verinin birikmesini beklemeden hızlıca yanlış alarmlara karşı çözüm üretebiliyoruz.

HITL'in etkisini net görebilmek için demoda diğer yöntemleri bilerek kullanmadım. Isolation Forest bir kere eğitiliyor ve bir daha hiç eğitilmiyor. Yeni duruma uyum sağlama işini tamamen uzmana ve filtre modele bırakıyoruz.

## 4. Demo Senaryosu: Bir Bankanın Kripto Lansmanı

Kurgumuzda bir bankanın internet ve mobil bankacılık uygulamasındaki logları incelediğimizi düşünelim. İlk başta senaryoda iki tür davranış olsun: müşterilerin normal diyebileceğimiz günlük bankacılık işlemlerini temsil eden 10 kalıp ve 5 gerçek saldırı kalıbı.

Sonra bankanın kripto para alım-satım özelliğini eklediğini düşünelim. Bu yeni özellik oturumlarda modeli eğitirken görmediğimiz 5 yeni kalıbı da beraberinde getiriyor. Üstelik kripto kullanıcılarının aktif saatleriyle eski banka kullanıcılarının aktif olduğu saatler ve işlem yoğunluğu da farklı.

![](docs/images/tables/patterns.png)

Her oturumu 7 özellikle temsil ediyoruz: Giriş saati, oturum süresi, işlem sayısı, ortalama tutar, başarısız giriş sayısı, yeni cihaz bilgisi ve dakika başına API isteği. Senaryo gibi datayı da tamamen üretiyoruz. Yani veri tamamen sentetik. Her kalıp bahsettiğim 7 özellik için bir profil oluşturuyor ve üretici servisimiz bu profillere gürültüler ekleyerek sentetik oturumlar oluşturuyor.

```python
FEATURES = ["login_hour", "session_minutes", "tx_count", "avg_amount", "failed_logins", "new_device", "api_rate"]

ANOMALY_PATTERNS = {
    "credential_stuffing": (3, 1, 0, 0, 8, 0.95, 40),
    "account_takeover_drain": (2, 4, 5, 9000, 3, 0.95, 15),
    "bot_scraping": (4, 30, 0, 0, 3, 0.9, 120),
    "money_mule_burst": (1, 9, 25, 700, 3, 0.9, 30),
    "sim_swap_wire": (23, 3, 1, 25000, 3, 1.0, 12),
}

NEW_NORMAL_PATTERNS = {
    "crypto_spot_trading": (22, 25, 18, 350, 0, 0.05, 45),
    "crypto_price_watch": (1, 40, 0, 0, 0, 0.05, 60),
    "crypto_night_scalping": (3, 15, 30, 150, 0, 0.05, 50),
    "crypto_wallet_withdrawal": (0, 6, 1, 12000, 0, 0.05, 10),
    "crypto_portfolio_rebalance": (23, 12, 10, 2500, 0, 0.05, 35),
}

PHASE_MIX = {
    "initial": [(NORMAL_PATTERNS, "normal", 0.95), (ANOMALY_PATTERNS, "anomaly", 0.05)],
    "shift": [(NORMAL_PATTERNS, "normal", 0.70), (NEW_NORMAL_PATTERNS, "new_normal", 0.25), (ANOMALY_PATTERNS, "anomaly", 0.05)],
}
```

Tuple içindeki her değer `FEATURES` listesindeki sırayla aynı özelliğe karşılık geliyor. 10 normal kalıbı yer kaplamasın diye buraya koymadım, onlar da aynı yapıda ve repoda duruyor.

Saldırı kalıplarıyla kripto kalıplarını yan yana koyduğumuzda ikisinin de gece saatlerinde, yüksek işlem sayısıyla ve yoğun API trafiğiyle çalıştığını görüyoruz. Asıl fark son sütunlarda: Saldırılarda başarısız giriş denemeleri var ve oturum büyük ihtimalle yeni bir cihazdan açılıyor. Kripto kullanıcılarında ise ikisi de yok. Bir güvenlik uzmanı bu farkı alarma ilk baktığında görür. Ama sadece "normal neye benzer" diye öğrenmiş bir model için ikisi de aynı derecede sıra dışı.

`PHASE_MIX` ise geçişi tanımlıyor. Kripto lansmanından önce trafiğin %95'i normal, %5'i saldırı. Lansmandan sonra trafiğin dörtte biri kripto kullanıcılarından geliyor. Her oturumun bir de gerçek etiketi var ama bu etiketi modellere hiçbir zaman vermiyoruz. Sadece sonuçları ölçmek ve demoda uzmanın kararını simüle etmek için kullanıyoruz.

## 5. Mimari

Sistemi üç halkalı bir zincir gibi düşünebiliriz. İlk halkada etiket istemeyen Isolation Forest, ikinci halkada alarmları inceleyen güvenlik uzmanı, üçüncü halkada da uzmanın kararlarıyla eğitilen LightGBM var.

![](docs/images/diagrams/architecture.png)

Demoyu okuyucuların kendi bilgisayarında kolayca çalıştırabilmesi için her şeyi tek bir repoda topladım. Python tarafında veri üretimi ve modeller, NestJS tarafında API ve veritabanı, Next.js tarafında da uzmanın kullandığı panel var.

![](docs/images/tables/tech-stack.png)

Arayüz sadece NestJS API ile konuşuyor. NestJS veritabanını yönetiyor ve gerektiğinde Python tarafındaki ML servisini çağırıyor. ML servisinin kendi hafızası yok, sadece hesaplama yapıyor. Uzmanın verdiği her karar backend tarafında SQLite'ta saklanıyor. Zaten HITL'in asıl malzemesi de bu kararlar.

## 6. Isolation Forest

Isolation Forest veriyi rastgele bölen ağaçlar kuruyor ve bir noktayı diğerlerinden ayırmak için kaç bölme gerektiğine bakıyor. Kalabalığın içindeki sıradan bir oturumu yalnız bırakmak için çok sayıda bölme gerekiyor. Sıra dışı bir oturum ise birkaç bölmede tek başına kalıyor. Az bölmeyle ayrılan oturumlar yüksek anomali skoru alıyor.

Bu modeli seçmemin sebebi etiket istememesi. Bankacılıkta etiketli saldırı verisi bulmak hem zor hem pahalı. Isolation Forest ise sadece normalin neye benzediğini öğrenerek çalışabiliyor. Demoda modeli kripto lansmanından önceki trafikle bir kere eğitiyorum ve trafiğin yaklaşık %5'ini alarm olarak işaretleyecek şekilde ayarlıyorum.

```python
def train_isolation_forest(df: pd.DataFrame) -> IsolationForest:
    """Fits the unsupervised first-stage detector on unlabeled baseline traffic."""
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    return model.fit(df[FEATURES])


def score_isolation_forest(model: IsolationForest, df: pd.DataFrame) -> pd.DataFrame:
    """Adds an anomaly score (higher means more anomalous) and a boolean alert flag to each session."""
    return df.assign(
        if_score=-model.decision_function(df[FEATURES]),
        if_flag=model.predict(df[FEATURES]) == -1,
    )
```

Kripto lansmanından önce model gayet iyi çalışıyor. Gerçek saldırıların hepsini yakalıyor ve neredeyse hiç yanlış alarm üretmiyor. Sorun lansmandan sonra başlıyor.

![](docs/images/charts/01-if-score-distribution.png)

Grafikte lansman sonrası trafikteki üç grubun Isolation Forest skorlarını görüyoruz. Normal oturumlar eşiğin epey solunda kalıyor, gerçek saldırılar da beklediğimiz gibi sağında. Ama kripto oturumları da saldırılarla neredeyse aynı bölgeye düşüyor ve %95'inden fazlası alarm üretiyor. Yani model farklı olanı bulmakta başarılı ama farklı olanın tehlikeli olup olmadığını bilmiyor. Bunu modelin bir hatası olarak görmemek lazım, zaten böyle çalışan bir model. Bu ayrımı yapabilmek için bağlama ihtiyacımız var ve o bağlam da uzmanda.

## 7. Güvenlik Uzmanı

Isolation Forest'ın işaretlediği her oturum uzmanın paneline düşüyor. Uzman oturumun özelliklerine bakıyor ve iki karardan birini veriyor: **True Anomaly**, yani gerçekten şüpheli bir oturum ya da **False Positive**, yani model yanılmış ve bu meşru bir davranış.

![](docs/images/screenshots/dashboard.png)

Panelin üstündeki butonlar demonun akışını yönetiyor: normal trafik üretmek, kripto lansmanını simüle etmek ve ikinci modeli yeniden eğitmek. "Demo evaluation" kartları ise sadece demo için var. Gerçek etiketlere bakarak uzmanın henüz incelemediği alarmlarda kripto ve saldırı oturumlarının ne kadarının hâlâ alarm ürettiğini gösteriyor. Ekran görüntüsünü iki HITL turundan sonra aldım. Yeni gelen trafikte kripto oturumlarının hiçbiri alarm üretmiyor, gerçek saldırıların ise %90'ı hâlâ uzmana ulaşıyor.

Uzmanın kararını veritabanında tek bir alanda tutuyoruz:

```ts
@Column('real')
ifScore: number;

@Column()
isFlagged: boolean;

@Column('real', { nullable: true })
lgbmScore: number | null;

@Column({ type: 'boolean', nullable: true })
expertFeedback: boolean | null;
```

`expertFeedback` başta boş. Uzman bir alarma "True Anomaly" dediğinde `true`, "False Positive" dediğinde `false` oluyor. Kararı kaydeden endpoint de oldukça sade:

```ts
/**
 * PATCH /sessions/:id/feedback - records the expert decision for one session.
 */
@Patch(':id/feedback')
updateFeedback(@Param('id', ParseIntPipe) id: number, @Body() body: { expertFeedback: boolean }) {
  return this.sessions.updateFeedback(id, body.expertFeedback);
}
```

Aslında HITL tarafında yaptığımız şeyin büyük kısmı bu kadar. Uzman zaten alarmlara bakıyordu, biz sadece verdiği kararı bir yere yazıyoruz ve bu karar ikinci model için bir eğitim etiketine dönüşüyor.

Burada bir detay daha var. Uzmanın geçmiş kararlarını silmiyoruz. Kripto lansmanından önce onayladığı saldırı alarmları da saklanıyor ve eğitime giriyor. Böylece lansmandan sonra az sayıda etiket olsa bile ikinci model her saldırı türünden örnek görmüş oluyor.

### Uzmanın zamanı: Active Learning

Kripto lansmanından sonra panelde yüzlerce alarm birikiyor ve uzmanın hepsine tek tek bakması mümkün değil. Peki uzman hangi alarmlara bakmalı?

Burada modelin en çok kararsız kaldığı alarmları öne almak mantıklı. Model bir alarmın saldırı olduğundan zaten %99 eminse, uzmanın onu onaylaması modele pek yeni bir şey öğretmiyor. Olasılığı %50 civarında olan bir alarm ise modelin tam olarak bilmediği bir şey. Bu yaklaşıma **active learning** deniyor. Paneldeki sıralamayı da bu mantıkla yaptım:

```tsx
/**
 * Active learning order: unreviewed alerts first, those LightGBM is least sure about (score near 0.5) on top.
 */
function reviewPriority(s: Session) {
  if (s.expertFeedback !== null) return 2;
  return s.lgbmScore === null ? 0 : Math.abs(s.lgbmScore - 0.5);
}
```

İncelenmemiş alarmlar her zaman önce geliyor, bunların arasında da olasılığı 0,5'e en yakın olanlar en üstte duruyor. Böylece uzmanın verdiği her karar modele mümkün olduğunca fazla bilgi taşıyor.

## 8. LightGBM

İkinci modelimiz, uzmanın etiketlediği alarmlarla eğitilen bir LightGBM sınıflandırıcısı. Girdi olarak oturumun 7 özelliğini ve Isolation Forest skorunu birlikte alıyor.

Bu ikisi birbirini tamamlıyor. Isolation Forest skoru bize oturumun ne kadar sıra dışı olduğunu söylüyor, ham özellikler ise neden sıra dışı olduğunu. Gece yapılan yoğun işlem bilinen bir cihazla ve sıfır hatalı girişle birlikteyse büyük ihtimalle bir kripto kullanıcısıdır. Aynı yoğunluk yeni bir cihaz ve art arda hatalı girişlerle geliyorsa saldırı olma ihtimali yüksek. Uzmanın zaten bildiği bu ayrımı LightGBM onun verdiği etiketlerden öğreniyor.

```python
STACKED_FEATURES = FEATURES + ["if_score"]


def train_lightgbm(df: pd.DataFrame) -> LGBMClassifier:
    """Trains the second-stage classifier on expert labels using raw features plus the Isolation Forest score.
    Labels are heavily imbalanced (most post-shift alerts are false positives), so classes are re-weighted."""
    model = LGBMClassifier(
        n_estimators=100, learning_rate=0.05, num_leaves=4, min_child_samples=1, class_weight="balanced", verbose=-1
    )
    return model.fit(df[STACKED_FEATURES], df["label"].astype(int))
```

LightGBM'i seçmemin sebebi tablo verisinde güçlü olması, az veriyle hızlı eğitilmesi ve yeniden eğitmenin çok ucuz olması. HITL döngüsünde model her turda yeniden eğitileceği için bu son kısım önemli. Lansmandan sonra uzmanın önüne gelen alarmların çoğu yanlış alarm olduğu için etiketler dengesiz. Bu yüzden `class_weight="balanced"` kullanıyorum, az veriyle ezber yapmasın diye de ağaçları küçük tutuyorum.

Döngüyü kapatan kısım backend'deki yeniden eğitim metodu. Uzman "Retrain LightGBM" butonuna bastığında etiketli tüm oturumlar ML servisine gidiyor, model eğitiliyor ve paneldeki bütün alarmlar yeniden skorlanıyor:

```ts
/**
 * Retrains LightGBM on all expert-labelled sessions, then re-scores every flagged session.
 */
async retrain() {
  const labeled = await this.repo.find({ where: { expertFeedback: Not(IsNull()) } });
  await this.callMl('/train', { samples: labeled.map((s) => this.toSample(s, s.expertFeedback)) });

  const flagged = await this.findAnomalies();
  const { scores } = await this.callMl<{ scores: number[] }>('/predict', {
    samples: flagged.map((s) => this.toSample(s)),
  });
  flagged.forEach((s, i) => (s.lgbmScore = scores[i]));
  await this.repo.save(flagged);

  return { trainedOn: labeled.length, rescored: flagged.length };
}
```

Burada iki tercihimden bahsetmek istiyorum. Birincisi, LightGBM bir alarmı silmiyor, sadece önceliklendiriyor. Olasılığı yüksek alarmlar "Escalate", düşük olanlar "Suppress" olarak işaretleniyor ama ham alarm her zaman saklanıyor. İkincisi, Isolation Forest'ı bilerek yeniden eğitmiyorum. İlk model geniş bir ağ gibi çalışmaya devam ediyor. Yarın kripto kullanıcılarını taklit eden yeni bir saldırı türü çıksa bile Isolation Forest onu yakalayıp uzmanın önüne getirecek.

## 9. Akış Adım Adım

Demoyu çalıştırdığınızda izleyeceğiniz yol şu şekilde:

1. **Normal trafik:** "Generate Normal Traffic" butonuyla oturumlar üretiliyor. Isolation Forest sadece gerçek saldırıları yakalıyor ve uzman bunları "True Anomaly" olarak onaylıyor.
2. **Kripto lansmanı:** "Simulate Seasonal Transition" butonuyla kripto kalıpları trafiğe ekleniyor ve panel bir anda yanlış alarmla doluyor.
3. **Geri bildirim:** Uzman, active learning sırasıyla gelen yaklaşık 20 alarmı etiketliyor.
4. **Yeniden eğitim:** "Retrain LightGBM" butonuyla ikinci model eğitiliyor ve alarmlar yeniden skorlanıyor.
5. **Turlar:** 3. ve 4. adımlar iki üç kez tekrarlanıyor.
6. **Sonuç:** Yeni gelen trafikte kripto alarmları bastırılıyor, gerçek saldırılar uzmana ulaşmaya devam ediyor.

Arka planda servisler arasındaki konuşma da şöyle:

![](docs/images/diagrams/sequence.png)

## 10. Sonuçlar: HITL Öncesi ve Sonrası

HITL'in gerçekten işe yarayıp yaramadığını görmek için senaryoyu arayüz olmadan komut satırından da çalıştırdım. Bu versiyonda uzmanı, gerçek etiketlere bakıp doğru karar veren bir fonksiyonla simüle ediyorum. Her turda 20 alarm etiketleniyor ve her aşamayı modelin hiç görmediği 2000 oturumluk yeni bir trafikte ölçüyorum. Sonuç tesadüf olmasın diye de senaryoyu 10 farklı seed ile tekrarlayıp ortalamasını aldım.

Üç metriğe bakıyorum:

- **Kripto oturumlarına alarm:** Meşru kripto kullanıcılarının ne kadarının uzmanın önüne alarm olarak düştüğü. Düşük olması iyi.
- **Yakalanan gerçek saldırı:** Gerçek saldırıların ne kadarının alarm olarak uzmana ulaştığı. Yüksek olması iyi.
- **Precision:** Uzmanın gördüğü alarmların ne kadarının gerçekten saldırı olduğu.

![](docs/images/tables/results.png)

Kripto lansmanından hemen sonra tablo pek iç açıcı değil. Model yeni davranışı hiç tanımıyor ve kripto oturumlarının %96,5'ine anomali diyor. Alarm sayısı 102'den 584'e çıkıyor ve uzmanın önüne gelen her altı alarmdan beşi yanlış.

HITL devreye girince tablo hızlıca değişiyor. Lansman öncesindeki 10 onaylı alarmla birlikte toplam 30 etiketten sonra kripto oturumlarına verilen alarm oranı %2'ye iniyor. Üç turdan sonra binde ikiye düşüyor. Bu sırada gerçek saldırıların yaklaşık %97'si yakalanmaya devam ediyor. Uzmanın gördüğü alarm sayısı da lansman öncesindeki seviyeye geri dönüyor ve bu alarmların neredeyse hepsi gerçek saldırı.

![](docs/images/charts/02-confusion-before-after.png)

Matris aynı sonucu tek bir çalıştırma üzerinden gösteriyor. Kripto satırına bakarsak HITL öncesinde 500 kripto oturumunun 473'ü alarm üretiyor, HITL sonrasında bu sayı sıfıra iniyor. Saldırı satırında ise 100 saldırının 95'i hâlâ uzmana ulaşıyor. Matris tek bir çalıştırmanın, tablo ise 10 çalıştırmanın ortalaması olduğu için rakamlar birebir aynı değil.

![](docs/images/charts/03-hitl-rounds.png)

Bu sonuç için birinci modeli hiç yeniden eğitmedik ve yeni desen için haftalarca veri birikmesini beklemedik. Uyumu sağlayan şey uzmanın birkaç düzine kararı oldu.

Tabii sistem kusursuz değil. Gerçek saldırıların yaklaşık %3'ü kaçıyor. Bunlar saldırı izlerini sadece kısmen taşıyan sınırdaki oturumlar. Mesela oturum yeni bir cihazdan açılmış ama hiç hatalı şifre denemesi yok. Bu oturumlar özellikleri bakımından gerçekten kripto kullanıcılarına çok benziyor.

## 11. HITL'in Sınırları

HITL güzel bir çözüm ama her şeyi çözen bir yöntem de değil. Kullanmadan önce bilmemiz gereken birkaç sınırı var.

**Uzmanın zamanı sınırlı.** Uzmanın günde bakabileceği alarm sayısı belli. Active learning'i bu yüzden neredeyse zorunlu görüyorum. Hangi alarmın etiketleneceğini rastgele değil, akıllıca seçmek gerekiyor.

**Veride sinyal yoksa uzman da öğretemez.** Uzmanın yaptığı ayrım verideki özelliklere hiç yansımıyorsa model o ayrımı öğrenemez. Demoda kaçan %3'lük saldırılar bunun küçük bir örneği.

**Uzman da hata yapabilir.** Yorgunluk ya da tutarsız etiketler ikinci modeli bozabilir. Kritik kararlarda çift onay veya etiketlerin bir kısmının başka bir uzman tarafından kontrol edilmesi gibi önlemler almak gerekir.

**Modele fazla güvenmek.** Uzman zamanla modelin önerisini sorgulamadan onaylamaya başlayabilir. Bu durumda model artık uzmandan değil, kendi tahminlerinden öğrenmeye başlar.

**Modelin emin olduğu hatalar görünmez.** Active learning sadece modelin kararsız kaldığı alarmları öne çıkarıyor. Modelin emin şekilde bastırdığı bir saldırı uzmanın önüne hiç gelmeyebilir. Bu yüzden bastırılan alarmlardan da düzenli olarak rastgele örnekler uzmana gösterilmeli.

## 12. Üretime Taşırken

Bu demo bir kavram kanıtı. Benzer bir sistemi gerçek bir ortama taşırken dikkat edilmesi gerektiğini düşündüğüm birkaç nokta var:

- Bastırılan alarmlar silinmemeli, denetim için saklanmalı.
- Her kararın hangi model sürümüyle ve hangi etiketlere dayanarak verildiği izlenebilmeli.
- Etiket kümeleri ve model sürümleri versiyonlanmalı, gerektiğinde geri dönülebilmeli.
- Bastırma eşiği iş birimiyle birlikte, kaçırılan bir saldırının maliyeti düşünülerek belirlenmeli.
- HITL tek başına bırakılmamalı, drift tespiti ve periyodik yeniden eğitim gibi yöntemlerle birlikte çalışmalı.

## 13. Sonuç

Denetimsiz anomali modelleri farklı olanı bulmakta gerçekten çok başarılı. Ama farklı olanın tehlikeli olup olmadığını söyleyemiyorlar. Bu ayrımı yapabilecek bilgi ürünü ve müşteriyi tanıyan uzmanda.

Yeniden eğitim ya da sürekli öğrenen modeller gibi yöntemler ortamdaki değişikliklerle başa çıkmak için hâlâ değerli. Ama yeni desen için yeterli veri henüz yokken ve alarmlara zaten bir uzman bakıyorken, onun kararlarını sisteme geri vermek bence çok ucuz ve etkili bir çözüm.

Bu demoda bir Isolation Forest, bir güvenlik uzmanı ve bir LightGBM modeli birkaç düzine etiketle kripto kaynaklı yanlış alarmları neredeyse sıfıra indirdi ve bunu yaparken gerçek saldırıları da büyük ölçüde gözden kaçırmadı.

## Kaynak Kod

Projenin tüm kodu GitHub'da: [repo linki]

Demoyu çalıştırmak için üç terminal yeterli:

```bash
cd ml && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn service:app --port 8000
```

```bash
cd backend && npm install && npm run start
```

```bash
cd frontend && npm install && npm run dev
```

Sonra tarayıcıda http://localhost:3000 adresini açmanız yeterli. Sonuç tablosunu kendiniz üretmek isterseniz `ml` klasöründe `.venv/bin/python demo.py 10` komutunu çalıştırabilirsiniz.
