# 🎭 Face Detection Attendance System

ระบบบันทึกการเข้าร่วมกิจกรรมด้วยการสแกนใบหน้าแบบ Real-time พร้อมการตรวจสอบ Liveness (Anti-Spoofing) และบันทึกข้อมูลลง MySQL อัตโนมัติ

---

## ✨ ฟีเจอร์หลัก

| ฟีเจอร์ | รายละเอียด |
|---|---|
| 🤖 ตรวจจับใบหน้า Real-time | ใช้ `face_recognition` + OpenCV HOG model |
| 👁️ Liveness Detection | ตรวจการกะพริบตา (EAR) เพื่อป้องกันการปลอมแปลงด้วยรูปภาพ |
| 🗄️ บันทึกลง MySQL | บันทึก log การเข้าร่วมพร้อมวันที่, เวลา และชื่อกิจกรรม |
| 🖥️ GUI สำหรับลงทะเบียน | Tkinter UI สำหรับเพิ่มใบหน้าและ Train โมเดล |
| 📊 วิเคราะห์คุณภาพรูปภาพ | ให้คะแนนรูป (ความคมชัด, ขนาดหน้า, ความสมบูรณ์) ก่อน Train |
| 🔊 เสียงแจ้งเตือน | เล่นเสียงเมื่อสแกนหน้าสำเร็จ |
| 💡 CLAHE Enhancement | ปรับปรุงภาพอัตโนมัติเพื่อรองรับแสงน้อย |

---

## 📁 โครงสร้างโปรเจกต์

```
Face Detection/
│
├── train_ui_model.py              # GUI สำหรับลงทะเบียนใบหน้าและ Train โมเดล
├── realtime.py                    # สคริปต์หลัก — สแกนหน้า + บันทึก attendance
├── testcamera.py                  # ทดสอบกล้อง / หา Camera ID
├── makesound.py                   # สร้างไฟล์เสียงแจ้งเตือน (gTTS)
│
├── deploy.prototxt                # DNN model config (Caffe SSD)
├── res10_300x300_ssd_iter_140000.caffemodel  # DNN weights สำหรับตรวจจับใบหน้า
├── known_faces.pkl                # ไฟล์โมเดลที่ Train แล้ว (สร้างโดย train_ui_model.py)
├── scan_success.mp3               # ไฟล์เสียงแจ้งเตือนสำเร็จ
├── attendance.csv                 # ตัวอย่างข้อมูล attendance (อ้างอิง)
│
└── dataset/                       # โฟลเดอร์เก็บรูปภาพสำหรับ Train
    └── <ชื่อบุคคล>/
        ├── <ชื่อบุคคล>_1.jpg
        └── <ชื่อบุคคล>_2.jpg
```

---

## 🛠️ Requirements

### Python Packages

```bash
pip install opencv-python
pip install face-recognition
pip install numpy
pip install Pillow
pip install pygame
pip install mysql-connector-python
pip install gtts
```

> **Note:** `face_recognition` ต้องการ `dlib` ซึ่งอาจต้องติดตั้ง CMake และ Visual Studio Build Tools บน Windows

### ระบบฐานข้อมูล MySQL

สร้างฐานข้อมูลและตารางดังนี้:

```sql
CREATE DATABASE db_face_1;
USE db_face_1;

CREATE TABLE registered_faces (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(255) UNIQUE NOT NULL,
    image_path TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE attendance_log (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    scan_date DATE NOT NULL,
    scan_time TIME NOT NULL,
    activity VARCHAR(255),
    UNIQUE KEY unique_attendance (user_id, scan_date),
    FOREIGN KEY (user_id) REFERENCES registered_faces(id)
);
```

---

## ⚙️ การตั้งค่า

แก้ไขค่า Database ในไฟล์ `realtime.py` และ `train_ui_model.py`:

```python
DB_HOST = "localhost"
DB_USER = "root"
DB_PASS = "your_password"   # ← เปลี่ยนเป็นรหัสผ่านของคุณ
DB_NAME = "db_face_1"
```

ปรับค่าความไว (ถ้าต้องการ):

```python
TOLERANCE      = 0.45   # ค่าต่ำ = เข้มงวดขึ้น (แนะนำ 0.4–0.5)
EYE_AR_THRESH  = 0.20   # ค่า EAR สำหรับตรวจกะพริบตา
CAMERA_ID      = 0      # ID ของกล้อง (ดูจาก testcamera.py)
```

---

## 🚀 วิธีใช้งาน

### ขั้นตอนที่ 1 — หา Camera ID (ถ้าไม่แน่ใจ)

```bash
python testcamera.py
```

ดูผลลัพธ์และนำ Camera ID ที่ขึ้น ✅ ไปใส่ใน `CAMERA_ID` ใน `realtime.py`

---

### ขั้นตอนที่ 2 — ลงทะเบียนใบหน้าและ Train โมเดล

```bash
python train_ui_model.py
```

**วิธีใช้ GUI:**

1. ใส่ **ชื่อบุคคล** ในช่องชื่อ
2. คลิก **📂 เลือกรูป** เพื่อเพิ่มรูปภาพ
3. ระบบจะวิเคราะห์คุณภาพรูปและให้คะแนน (ต้องได้ ≥ 60%)
4. คลิก **บันทึกรูปภาพนี้** เพื่อ Crop ใบหน้า + บันทึกลง Dataset + Train โมเดล

**เกณฑ์คะแนนรูปภาพ:**

| คะแนน | ความหมาย |
|---|---|
| 80–100% ⭐ | ดีมาก — เหมาะสำหรับการใช้งาน |
| 60–79% ✅ | ใช้ได้ |
| 0–59% ❌ | คุณภาพต่ำ — ไม่แนะนำ |

---

### ขั้นตอนที่ 3 — เริ่มระบบสแกน Attendance

```bash
python realtime.py
```

ระบบจะถามชื่อกิจกรรม จากนั้นเปิดหน้าต่างกล้อง:

| สถานะ | สี | ความหมาย |
|---|---|---|
| Unknown | 🔵 น้ำเงิน | ไม่รู้จักใบหน้า |
| กำลังตรวจสอบ | 🟠 ส้ม | รอให้กะพริบตา |
| ผ่านแล้ว | 🟢 เขียว | บันทึก attendance แล้ว |

**ปุ่มลัดในหน้าต่างกล้อง:**

| ปุ่ม | การทำงาน |
|---|---|
| `Q` | ออกจากระบบ |
| `S` | บันทึก Snapshot รูปภาพ |
| `R` | Reset session (ล้างรายชื่อที่สแกนแล้วในรอบนี้) |

---

### (ทางเลือก) สร้างไฟล์เสียงใหม่

```bash
python makesound.py
```

สร้างไฟล์ `scan_success.mp3` ด้วยภาษาไทยจาก gTTS

---

## 🔄 ขั้นตอนการทำงานของระบบ

```
รูปภาพ → train_ui_model.py → dataset/ → known_faces.pkl
                                              ↓
กล้อง → realtime.py → ตรวจจับใบหน้า → เปรียบเทียบ Encoding
                              ↓
                    ตรวจ Liveness (กะพริบตา)
                              ↓
                    บันทึก attendance_log → MySQL
                              ↓
                    แสดงผล Overlay + เสียงแจ้งเตือน
```

---

## 🧠 เทคโนโลยีที่ใช้

- **Face Detection:** OpenCV DNN (Caffe SSD ResNet-10) + `face_recognition` HOG
- **Face Recognition:** `face_recognition` (dlib) — 128-dimensional face embedding
- **Liveness Detection:** Eye Aspect Ratio (EAR) algorithm
- **Image Enhancement:** CLAHE (Contrast Limited Adaptive Histogram Equalization)
- **UI:** Tkinter
- **Database:** MySQL
- **Sound:** pygame mixer + gTTS

---

## ⚠️ ข้อควรระวัง

- **อย่า** commit ไฟล์ที่มี password จริงขึ้น GitHub — ให้ใช้ environment variable หรือ `.env` file แทน
- ไฟล์ `.caffemodel` มีขนาดใหญ่ (~10 MB) ควรเพิ่มใน `.gitignore` หรือใช้ Git LFS
- ไฟล์ `known_faces.pkl` และ `dataset/` เก็บข้อมูลส่วนบุคคล ควรระวังเรื่องความเป็นส่วนตัว

---

## 📝 .gitignore แนะนำ

```gitignore
# Model files (ขนาดใหญ่)
*.caffemodel
known_faces.pkl

# Dataset (ข้อมูลส่วนตัว)
dataset/

# Snapshots
snapshot_*.jpg

# Python cache
__pycache__/
*.pyc
*.pyo

# VS Code
.vscode/

# Environment
.env
```

---

## 📄 License

MIT License — ใช้งานได้อย่างอิสระสำหรับการศึกษาและโปรเจกต์ส่วนตัว
