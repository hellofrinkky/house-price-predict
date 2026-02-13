# House Price Prediction Web App

ระบบทำนายราคาบ้านด้วย Multiple Linear Regression

## 📊 ข้อมูล

- **จำนวน Samples**: 100 รายการ
- **จำนวน Features**: 5 features
  1. ขนาดพื้นที่ (ตร.ม.)
  2. จำนวนห้องนอน
  3. อายุบ้าน (ปี)
  4. ระยะห่างจากตัวเมือง (กม.)
  5. ชั้นที่
- **Target**: ราคาบ้าน (บาท)

## 🚀 วิธีใช้งาน

### 1. ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Model

```bash
python train_model.py
```

### 3. รัน Web App

```bash
python app.py
```

เปิดเบราว์เซอร์ที่ `http://localhost:5000`

## 📦 ไฟล์ในโปรเจกต์

- `data.csv` - ข้อมูลสำหรับ training
- `train_model.py` - สคริปต์ train และ evaluate model
- `model.pkl` - โมเดลที่ train เสร็จแล้ว
- `app.py` - Flask web application
- `templates/index.html` - หน้าเว็บ UI
- `requirements.txt` - Python dependencies

## 🌐 Deploy บน Render

1. สร้าง GitHub repository และ push โค้ด
2. ไปที่ [render.com](https://render.com)
3. เลือก "New Web Service"
4. เชื่อมต่อ GitHub repo
5. ตั้งค่า:
   - Build Command: `pip install -r requirements.txt && python train_model.py`
   - Start Command: `gunicorn app:app`
6. Deploy!

## 📈 Model Performance

รัน `train_model.py` เพื่อดูผลการประเมินโมเดล (R², RMSE, MAE)
# house-price-predict
