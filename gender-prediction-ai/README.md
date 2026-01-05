# 🎯 Gender Prediction at Scale

نظام ذكاء اصطناعي قوي للتنبؤ بجنس الأسماء يعمل على ملايين الأسماء.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ الميزات

- 🚀 **سريع**: معالجة أكثر من 10,000 اسم في الثانية
- 🎯 **دقيق**: دقة تتجاوز 95%
- 🌍 **متعدد اللغات**: يدعم الأسماء العربية والإنجليزية
- ⚖️ **عادل**: مصمم لتجنب التحيز بين الفئات
- 📈 **قابل للتوسع**: يعمل على ملايين الأسماء
- 🌐 **API جاهز**: واجهة FastAPI للنشر السريع

## 🏗️ هيكل المشروع

```
📁 Gender Prediction at Scale/
├── 📁 src/
│   ├── 📁 data/           # توليد وتحميل البيانات
│   ├── 📁 models/         # نماذج LSTM و Transformer
│   └── 📁 training/       # التدريب والتقييم
├── 📁 api/                # FastAPI Server
├── 📁 web/                # واجهة الويب
├── 📁 notebooks/          # Colab Notebook
├── 📄 train.py            # سكربت التدريب
├── 📄 predict.py          # سكربت التنبؤ
├── 📄 config.yaml         # الإعدادات
└── 📄 requirements.txt    # المتطلبات
```

## 🚀 البدء السريع

### 1️⃣ تثبيت المتطلبات

```bash
pip install -r requirements.txt
```

### 2️⃣ التدريب

```bash
# التدريب مع الإعدادات الافتراضية
python train.py

# تحديد نوع النموذج
python train.py --model lstm --epochs 50

# استخدام بيانات مخصصة
python train.py --data-path ./data/names.csv
```

### 3️⃣ التنبؤ

```bash
# الوضع التفاعلي
python predict.py -i

# التنبؤ باسم واحد
python predict.py --name "محمد"

# معالجة ملف CSV
python predict.py --input names.csv --output results.csv
```

### 4️⃣ تشغيل API

```bash
cd api
uvicorn main:app --reload
```

زيارة: http://localhost:8000/docs

### 5️⃣ تشغيل واجهة الويب

افتح `web/index.html` في المتصفح.

## 📊 التدريب على Google Colab

1. ارفع `notebooks/colab_training.py` إلى Google Colab
2. شغل الخلايا بالترتيب
3. النموذج المُدرّب سيُحفظ في Google Drive

## 🤖 النماذج المتاحة

| النموذج | الوصف | الدقة | السرعة |
|---------|-------|-------|--------|
| LSTM | شبكة LSTM ثنائية الاتجاه مع Attention | ~96% | ⭐⭐⭐⭐ |
| Transformer | نموذج Transformer خفيف | ~97% | ⭐⭐⭐ |

## 📡 API Endpoints

| Endpoint | Method | الوصف |
|----------|--------|-------|
| `/predict` | POST | التنبؤ باسم واحد |
| `/predict/batch` | POST | التنبؤ بقائمة أسماء (حتى 1000) |
| `/predict/file` | POST | معالجة ملف CSV |
| `/health` | GET | فحص صحة الخدمة |

### مثال استخدام API

```python
import requests

# التنبؤ باسم واحد
response = requests.post(
    "http://localhost:8000/predict",
    json={"name": "محمد"}
)
print(response.json())
# {'name': 'محمد', 'gender': 'male', 'gender_ar': 'ذكر', 'confidence': 98.5, ...}

# التنبؤ بقائمة
response = requests.post(
    "http://localhost:8000/predict/batch",
    json={"names": ["محمد", "فاطمة", "John", "Sarah"]}
)
print(response.json())
```

## ⚙️ الإعدادات

تعديل `config.yaml` لتخصيص:

- حجم البيانات
- معمارية النموذج
- معلمات التدريب
- إعدادات API

## 📈 النتائج

بعد التدريب على 100,000 اسم:

- **Accuracy**: 96.2%
- **F1-Score**: 95.8%
- **ROC-AUC**: 98.1%

## 🛠️ متطلبات النظام

- Python 3.8+
- PyTorch 2.0+
- 4GB RAM (8GB موصى به)
- GPU (اختياري لكن موصى به)

## 📝 الترخيص

MIT License

## 🤝 المساهمة

المساهمات مرحب بها! افتح Issue أو Pull Request.

---

صُنع بـ ❤️ باستخدام PyTorch و FastAPI
