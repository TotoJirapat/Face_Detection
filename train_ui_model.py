import cv2
import numpy as np
import os
import shutil
import pickle
import threading
import face_recognition
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from PIL import Image, ImageTk
import mysql.connector 

# Config
DATASET_DIR      = "dataset"
MODEL_FILE       = "known_faces.pkl"
BLUR_GOOD        = 100
BLUR_OK          = 40
MIN_FACE_PX      = 40
SCORE_PASS       = 60
FACE_PADDING     = 0.30
FACE_ASPECT_MIN  = 0.70
LANDMARK_GAP_MIN = 0.22

# MySQL DATABASE CONFIG
DB_HOST = "localhost"
DB_USER = ""      
DB_PASS = ""  #รหัสผ่าน
DB_NAME = "db_face_1" 

# DNN Config
PROTO_FILE = "deploy.prototxt"
CAFFE_FILE = "res10_300x300_ssd_iter_140000.caffemodel"
DNN_CONF   = 0.30
DNN_MEAN   = (104.0, 177.0, 123.0)
_NET       = None

# Colors
C = {
    "bg":           "#f0f4f8", "panel":        "#ffffff", "panel2":       "#f5f8fc",
    "border":       "#d0dce8", "hdr_bg":       "#1a237e", "hdr_fg":       "#ffffff",
    "btn_add":      "#1565c0", "btn_del":      "#c62828", "btn_ds":       "#6a1b9a",
    "btn_train":    "#2e7d32", "btn_train_dis":"#9e9e9e", "btn_fg":       "#ffffff",
    "txt":          "#212121", "txt2":         "#455a64", "txt3":         "#78909c",
    "s_great":      "#1b5e20", "s_ok":         "#0d47a1", "s_warn":       "#e65100",
    "s_bad":        "#b71c1c", "list_bg":      "#f8fafd", "list_sel":     "#bbdefb",
    "list_sel_fg":  "#0d47a1", "bottom_bg":    "#e8edf8", "dnn_ok_bg":    "#e8f5e9",
    "dnn_ok_fg":    "#1b5e20", "dnn_err_bg":   "#fff3e0", "dnn_err_fg":   "#e65100",
}

def apply_clahe(img_bgr):
    try:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq  = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)
    except Exception:
        return img_bgr

# เปลี่ยนชื่อรูปให้เหมือนกันชื่อคนที่ตั้ง
def save_and_rename_image(raw_image, person_name):
    save_dir = "dataset"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    file_name = f"{person_name}.jpg"
    file_path = os.path.join(save_dir, file_name)
    cv2.imwrite(file_path, raw_image)
    return file_path
    
def imread_safe(path):
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None

def _img_to_rgb_for_dlib(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)

def _label_confidence(conf):
    pct = conf * 100
    if conf >= 0.90: return f"ตรวจพบชัดเจนมาก ({pct:.0f}%) ✅"
    if conf >= 0.70: return f"ตรวจพบได้ดี ({pct:.0f}%) ✅"
    return f"ตรวจพบแต่ไม่แน่ใจ ({pct:.0f}%) ⚠️"

def _label_confidence_partial(conf): return f"ตรวจพบบางส่วน ({conf*100:.0f}%) — หน้าอาจถูกตัดขาด"
def _label_blur(blur_var):
    if blur_var >= BLUR_GOOD: return "คมชัดมาก ✅"
    if blur_var >= BLUR_OK:   return "คมชัดพอใช้ ✅"
    return "ภาพเบลอเกินไป ⚠️ — ลองถ่ายใหม่ให้นิ่งขึ้น"
def _label_face_size(fw, fh, face_ok): return f"ใหญ่พอดี ({fw}×{fh} px) ✅" if face_ok else f"เล็กเกินไป ({fw}×{fh} px) ⚠️ — เข้าใกล้กล้องมากขึ้น"
def _label_count(n):
    if n == 1: return "พบ 1 คน ✅"
    if n  > 1: return f"พบ {n} คน ⚠️ — ควรมีเพียง 1 คนในภาพ"
    return "ไม่พบใบหน้า ❌"
def _label_resolution(w, h):
    megapx = (w * h) / 1_000_000
    quality = "สูง" if megapx >= 2 else ("ปานกลาง" if megapx >= 1 else "ต่ำ")
    return f"{w}×{h} px  (ความละเอียด{quality})"

def _score_fg(s):
    if s >= 80: return C["s_great"]
    if s >= 60: return C["s_ok"]
    if s >= 40: return C["s_warn"]
    return C["s_bad"]

def _score_icon(s):
    if s >= 80: return "⭐"
    if s >= 60: return "✅"
    if s >= 40: return "⚠️"
    return "❌"

def _score_pbar_style(s):
    if s >= 80: return "Great.Horizontal.TProgressbar"
    if s >= 60: return "Ok.Horizontal.TProgressbar"
    if s >= 40: return "Warn.Horizontal.TProgressbar"
    return             "Bad.Horizontal.TProgressbar"

def load_dnn_net():
    global _NET
    if _NET is not None: return True
    if not os.path.exists(PROTO_FILE) or not os.path.exists(CAFFE_FILE): return False
    try:
        _NET = cv2.dnn.readNetFromCaffe(PROTO_FILE, CAFFE_FILE)
        return True
    except Exception as e:
        print(f"[DNN] โหลดไม่สำเร็จ: {e}")
        return False

def detect_faces_dnn(img_bgr, conf_thresh=DNN_CONF):
    if _NET is None: return [], []
    h, w = img_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img_bgr, (300, 300)), 1.0, (300, 300), DNN_MEAN)
    _NET.setInput(blob)
    dets = _NET.forward()
    locs, confs = [], []
    for i in range(dets.shape[2]):
        conf = float(dets[0, 0, i, 2])
        if conf < conf_thresh: continue
        box = dets[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = int(max(0, x1)), int(max(0, y1))
        x2, y2 = int(min(w - 1, x2)), int(min(h - 1, y2))
        if x2 <= x1 or y2 <= y1: continue
        locs.append((y1, x2, y2, x1))
        confs.append(conf)
    return locs, confs

def crop_and_save_face(src_path, dest_path, padding=FACE_PADDING):
    img = imread_safe(src_path)
    if img is None: return False
    locs, _ = detect_faces_dnn(img)
    if not locs:
        shutil.copy2(src_path, dest_path)
        return False
    h, w = img.shape[:2]
    top, right, bottom, left = locs[0]
    fh, fw = bottom - top, right - left
    pad_y, pad_x = int(fh * padding), int(fw * padding)
    y1 = max(0, top - pad_y);    y2 = min(h, bottom + pad_y)
    x1 = max(0, left - pad_x);   x2 = min(w, right  + pad_x)
    cropped = img[y1:y2, x1:x2]
    ext = Path(dest_path).suffix.lower()
    if ext == ".png":
        ok, buf = cv2.imencode(".png", cropped)
    else:
        ok, buf = cv2.imencode(".jpg", cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ext not in (".jpg", ".jpeg"): dest_path = str(Path(dest_path).with_suffix(".jpg"))
    if ok:
        buf.tofile(dest_path)
        return True
    return False

def _check_face_complete(rgb, locs):
    top, right, bottom, left = locs[0]
    fw = max(right - left, 1)
    fh = max(bottom - top, 1)
    if (fh / fw) < FACE_ASPECT_MIN: return False, "เห็นเฉพาะบางส่วน ❌ — หน้าผากหรือคางถูกตัด"
    try:
        lm_list = face_recognition.face_landmarks(rgb, locs)
        if not lm_list: return False, "ตรวจ landmark ไม่สำเร็จ ❌ — ใบหน้าไม่ครบหรือหันข้างเกินไป"
        lm         = lm_list[0]
        left_eye   = lm.get("left_eye",  [])
        right_eye  = lm.get("right_eye", [])
        top_lip    = lm.get("top_lip",   [])
        bottom_lip = lm.get("bottom_lip",[])
        mouth_pts  = top_lip + bottom_lip
        if not left_eye or not right_eye: return False, "ไม่เห็นตาครบทั้ง 2 ข้าง ❌ — หันข้างหรือถูกบัง"
        le_x = float(np.mean([p[0] for p in left_eye]))
        re_x = float(np.mean([p[0] for p in right_eye]))
        eye_spread = abs(re_x - le_x) / fw
        if eye_spread < 0.15: return False, "ใบหน้าหันข้างมากเกินไป ❌ — กรุณาหันหน้าตรงเข้ากล้อง"
        if not mouth_pts: return False, "ไม่เห็นปาก ❌ — คางอาจถูกตัดออก"
        eyes_pts = left_eye + right_eye
        eye_y    = float(np.mean([p[1] for p in eyes_pts]))
        mouth_y  = float(np.mean([p[1] for p in mouth_pts]))
        if (mouth_y - eye_y) / fh < LANDMARK_GAP_MIN: return False, "เห็นเฉพาะตอนบน ❌ — คางหรือปากถูกตัดออก"
        return True, "เห็นใบหน้าครบ ✅"
    except Exception:
        return True, "เห็นใบหน้าครบ ✅"

def analyze_image(path):
    img = imread_safe(path)
    if img is None: return {"score": 0, "ok": False, "label": "❌ อ่านไฟล์ไม่ได้", "details": {}, "thumb": None, "face_count": 0, "confs": []}
    img = apply_clahe(img)
    h, w     = img.shape[:2]
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    locs, confs = detect_faces_dnn(img)
    n   = len(locs)
    rgb = _img_to_rgb_for_dlib(img)
    pil = Image.fromarray(rgb)
    pil.thumbnail((280, 260), Image.LANCZOS)
    thumb = ImageTk.PhotoImage(pil)

    if n == 0:
        return {"score": 5, "ok": False, "label": "❌ ไม่พบใบหน้า — ลองถ่ายรูปให้เห็นหน้าชัดขึ้น",
                "details": {"ความคมชัดภาพ": _label_blur(blur_var), "ใบหน้าในภาพ": "ไม่พบใบหน้า ❌", "ความละเอียดรูป": _label_resolution(w, h)},
                "thumb": thumb, "face_count": 0, "confs": []}

    top, right, bottom, left = locs[0]
    fw, fh  = right - left, bottom - top
    face_ok = min(fw, fh) >= MIN_FACE_PX
    conf0   = confs[0]
    face_complete, complete_detail = _check_face_complete(rgb, locs)

    if not face_complete:
        score = min(int(conf0 * 20), 20)
        return {
            "score": score, "ok": False, "label": f"❌ ใบหน้าไม่สมบูรณ์ — {complete_detail.split('❌')[-1].strip()}",
            "details": {"การตรวจจับใบหน้า": _label_confidence_partial(conf0), "ความคมชัดภาพ": _label_blur(blur_var), "ขนาดใบหน้า": _label_face_size(fw, fh, face_ok), "ครบถ้วนของใบหน้า": complete_detail, "ความละเอียดรูป": _label_resolution(w, h)},
            "thumb": thumb, "face_count": n, "confs": confs
        }

    conf_pts = conf0 * 45
    blur_pts = min(blur_var / BLUR_GOOD, 1.0) * 20
    size_pts = min(min(fw, fh) / 120,    1.0) * 20
    face_pts = 10 if n == 1 else 3
    res_pts  = min((w * h) / (640 * 480), 1.0) * 5
    score    = int(min(conf_pts + blur_pts + size_pts + face_pts + res_pts, 100))

    if conf0 < 0.40: score = min(score, 20)
    elif conf0 < 0.60: score = min(score, 50)
    elif conf0 < 0.75: score = min(score, 75)

    reasons = []
    if blur_var < BLUR_OK: reasons.append("ภาพเบลอ")
    if not face_ok:        reasons.append("ใบหน้าเล็กเกินไป")
    if n > 1:              reasons.append(f"มีหลายคนในภาพ ({n} คน)")
    if conf0 < 0.60:       reasons.append(f"ความมั่นใจต่ำ ({conf0*100:.0f}%)")

    if   score >= 80: label = "ดีมาก — เหมาะสำหรับการนำไปใช้"
    elif score >= 60: label = "ใช้ได้" + (f" — {', '.join(reasons)}" if reasons else " — รูปมีคุณภาพดี")
    elif score >= 40: label = f"คุณภาพต่ำ — {', '.join(reasons)}"
    else:             label = f"ไม่เหมาะสม — {', '.join(reasons)}"

    return {
        "score": score, "ok": score >= SCORE_PASS, "label": label,
        "details": {"การตรวจจับใบหน้า": _label_confidence(conf0), "ความคมชัดภาพ": _label_blur(blur_var), "ขนาดใบหน้า": _label_face_size(fw, fh, face_ok), "ครบถ้วนของใบหน้า": complete_detail, "จำนวนคนในภาพ": _label_count(n), "ความละเอียดรูป": _label_resolution(w, h)},
        "thumb": thumb, "face_count": n, "confs": confs
    }

def do_train(status_cb, done_cb):
    enc_list, name_list = [], []
    if not os.path.exists(DATASET_DIR):
        done_cb(False, "❌ ไม่พบโฟลเดอร์ dataset/"); return
    persons = sorted([p for p in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, p))])
    if not persons:
        done_cb(False, "❌ ไม่พบข้อมูลใน dataset/"); return
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs = [(p, f) for p in persons for f in os.listdir(os.path.join(DATASET_DIR, p)) if Path(f).suffix.lower() in exts]
    total, skip = len(all_imgs), 0

    for i, (person, fn) in enumerate(all_imgs, 1):
        path = os.path.join(DATASET_DIR, person, fn)
        status_cb(f"[{i}/{total}]  กำลังประมวลผล {person} / {fn} …")
        img = imread_safe(path)
        if img is None:
            skip += 1; continue
        try:
            rgb = _img_to_rgb_for_dlib(img)
            h, w = rgb.shape[:2]
            if min(h, w) < 150:
                scale   = 150 / min(h, w)
                rgb_big = np.ascontiguousarray(cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LANCZOS4), dtype=np.uint8)
            else:
                rgb_big = rgb
            encs = None
            locs_dnn, _ = detect_faces_dnn(img)
            if locs_dnn:
                try:
                    encs = face_recognition.face_encodings(rgb, locs_dnn)
                    if encs: status_cb(f"[{i}/{total}]  ✅ [M1-DNN] {fn}")
                except Exception: pass
            if not encs:
                try:
                    encs = face_recognition.face_encodings(rgb_big)
                    if encs: status_cb(f"[{i}/{total}]  ✅ [M2-HOG] {fn}")
                except Exception: pass
            if not encs:
                try:
                    locs_hog = face_recognition.face_locations(rgb_big, number_of_times_to_upsample=2)
                    if locs_hog:
                        encs = face_recognition.face_encodings(rgb_big, locs_hog)
                        if encs: status_cb(f"[{i}/{total}]  ✅ [M3-HOG×2] {fn}")
                except Exception: pass
            if not encs:
                try:
                    rh, rw = rgb_big.shape[:2]
                    m = max(5, int(min(rh, rw) * 0.03))
                    encs = face_recognition.face_encodings(rgb_big, [(m, rw-m, rh-m, m)])
                    if encs: status_cb(f"[{i}/{total}]  ✅ [M4-FullFrame] {fn}")
                except Exception: pass
            if encs:
                enc_list.append(encs[0]); name_list.append(person)
            else:
                skip += 1
                status_cb(f"[{i}/{total}]  ⚠️ ไม่พบใบหน้าเลย: {fn}")
        except Exception as e:
            skip += 1
            status_cb(f"[{i}/{total}]  ❌ Error: {fn} — {str(e)[:60]}")

    if not enc_list:
        done_cb(False, f"❌ ไม่สามารถประมวลผลได้เลย (ข้าม {skip} รูป)"); return
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"encodings": enc_list, "names": name_list}, f)
    summary = "  |  ".join(f"{p} ({name_list.count(p)} รูป)" for p in sorted(set(name_list)))
    done_cb(True, f"✅ บันทึกสำเร็จ!  {len(set(name_list))} คน  ·  {len(enc_list)} ตัวอย่าง  ·  ข้าม {skip}\n{summary}")

class TrainApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("โมเดลตรวจสอบใบหน้า")
        self.geometry("980x730")
        self.minsize(820, 600)
        self.configure(bg=C["bg"])
        self.file_data   = {}
        self.current_img = None
        self._dnn_ok     = False
        self._style()
        self._build_ui()
        self._init_dnn()

    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        for name, color in [("Great.Horizontal.TProgressbar", "#2e7d32"), ("Ok.Horizontal.TProgressbar", "#1565c0"), ("Warn.Horizontal.TProgressbar", "#e65100"), ("Bad.Horizontal.TProgressbar", "#c62828"), ("Train.Horizontal.TProgressbar", "#1b5e20")]:
            s.configure(name, troughcolor="#dce3ec", background=color, thickness=16)

    def _init_dnn(self):
        ok = load_dnn_net()
        self._dnn_ok = ok
        if ok:
            self.dnn_var.set("ระบบตรวจสอบใบหน้าพร้อมใช้งาน")
            self.dnn_bar.config(bg=C["dnn_ok_bg"]); self.dnn_lbl.config(bg=C["dnn_ok_bg"], fg=C["dnn_ok_fg"])
            self._set_status("✔  พร้อมใช้งาน")
        else:
            missing = [f for f in (PROTO_FILE, CAFFE_FILE) if not os.path.exists(f)]
            self.dnn_var.set(f"⚠️  ระบบยังไม่พร้อม — ไม่พบไฟล์: {', '.join(missing)}")
            self.dnn_bar.config(bg=C["dnn_err_bg"]); self.dnn_lbl.config(bg=C["dnn_err_bg"], fg=C["dnn_err_fg"])
            self._set_status("⚠️  วางไฟล์ .prototxt และ .caffemodel ในโฟลเดอร์เดียวกัน")
            messagebox.showwarning("⚠️  ระบบยังไม่พร้อม", f"ไม่พบไฟล์:\n  • {PROTO_FILE}\n  • {CAFFE_FILE}\n\nวางไว้โฟลเดอร์เดียวกับ train_ui_model.py")

    def _build_ui(self):
        self._build_header()
        self._build_dnn_bar()
        body = tk.Frame(self, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=14, pady=10)
        self._build_left(body)
        self._build_right(body)
        self._build_bottom()

    def _build_header(self):
        hdr = tk.Frame(self, bg=C["hdr_bg"], pady=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text="โมเดลตรวจสอบใบหน้า", bg=C["hdr_bg"], fg=C["hdr_fg"], font=("Segoe UI", 15, "bold")).pack()

    def _build_dnn_bar(self):
        self.dnn_bar = tk.Frame(self, bg=C["panel2"])
        self.dnn_bar.pack(fill="x")
        self.dnn_var = tk.StringVar(value="⏳  กำลังโหลดระบบ …")
        self.dnn_lbl = tk.Label(self.dnn_bar, textvariable=self.dnn_var, bg=C["panel2"], fg=C["txt2"], font=("Segoe UI", 9, "bold"), pady=5, padx=14, anchor="w")
        self.dnn_lbl.pack(fill="x")

    def _build_left(self, parent):
        left = tk.Frame(parent, bg=C["panel"], highlightbackground=C["border"], highlightthickness=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        nr = tk.Frame(left, bg=C["panel"])
        nr.pack(fill="x", padx=14, pady=(14, 8))
        tk.Label(nr, text="👤  ชื่อคน :", bg=C["panel"], fg=C["txt"], font=("Segoe UI", 11, "bold")).pack(side="left")
        self.name_var = tk.StringVar()
        tk.Entry(nr, textvariable=self.name_var, bg=C["panel2"], fg=C["txt"], insertbackground=C["txt"], font=("Segoe UI", 11), relief="solid", bd=1, width=22).pack(side="left", padx=10, ipady=4)
        br = tk.Frame(left, bg=C["panel"])
        br.pack(fill="x", padx=14, pady=(0, 10))
        self._btn(br, "📂  เลือกรูป",   self._pick_files, C["btn_add"], C["btn_fg"]).pack(side="left", padx=(0, 6))
        self._btn(br, "🗑  ลบที่เลือก", self._remove_selected, C["btn_del"], C["btn_fg"]).pack(side="left", padx=(0, 6))
        self._btn(br, "🗂  ดู dataset",  self._show_dataset, C["btn_ds"],  C["btn_fg"]).pack(side="left")
        tk.Label(left, text="รายการรูปที่เลือก :", bg=C["panel"], fg=C["txt2"], font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(4, 2))
        lf = tk.Frame(left, bg=C["border"], bd=1)
        lf.pack(fill="both", expand=True, padx=14, pady=(0, 6))
        sb = tk.Scrollbar(lf, bg=C["panel2"], troughcolor=C["panel2"])
        sb.pack(side="right", fill="y")
        self.listbox = tk.Listbox(lf, yscrollcommand=sb.set, bg=C["list_bg"], fg=C["txt"], selectbackground=C["list_sel"], selectforeground=C["list_sel_fg"], font=("Consolas", 10), activestyle="none", relief="flat", bd=0, highlightthickness=0)
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        sb.config(command=self.listbox.yview)
        self.summary_var = tk.StringVar(value="ยังไม่ได้เลือกรูป")
        tk.Label(left, textvariable=self.summary_var, bg=C["panel"], fg=C["txt3"], font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(0, 10))

    def _build_right(self, parent):
        rc = tk.Frame(parent, bg=C["panel"], width=340, highlightbackground=C["border"], highlightthickness=1)
        rc.pack(side="right", fill="y"); rc.pack_propagate(False)
        self.right_canvas = tk.Canvas(rc, bg=C["panel"], highlightthickness=0)
        self.right_scrollbar = ttk.Scrollbar(rc, orient="vertical", command=self.right_canvas.yview)
        self.right_canvas.configure(yscrollcommand=self.right_scrollbar.set)
        self.right_scrollbar.pack(side="right", fill="y")
        self.right_canvas.pack(side="left", fill="both", expand=True)
        right = tk.Frame(self.right_canvas, bg=C["panel"])
        self.right_canvas.create_window((0, 0), window=right, anchor="nw", width=320)
        right.bind("<Configure>", lambda e: self.right_canvas.configure(scrollregion=self.right_canvas.bbox("all")))
        def _mw(event): self.right_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        rc.bind("<Enter>", lambda e: rc.bind_all("<MouseWheel>", _mw))
        rc.bind("<Leave>", lambda e: rc.unbind_all("<MouseWheel>"))
        tk.Label(right, text="ผลการวิเคราะห์รูปภาพ", bg=C["panel"], fg=C["txt"], font=("Segoe UI", 12, "bold")).pack(pady=(14, 8))
        self.img_label = tk.Label(right, bg=C["panel2"], text="← เลือกรูปเพื่อดูตัวอย่าง", fg=C["txt3"], font=("Segoe UI", 9), relief="solid", bd=1, width=30, height=10)
        self.img_label.pack(padx=12, pady=(0, 10))
        sf = tk.Frame(right, bg=C["panel"]); sf.pack(fill="x", padx=14)
        tk.Label(sf, text="คะแนนรูป :", bg=C["panel"], fg=C["txt2"], font=("Segoe UI", 9)).pack(anchor="w")
        self.score_var = tk.IntVar(value=0)
        self.progress  = ttk.Progressbar(sf, variable=self.score_var, maximum=100, length=275, style="Bad.Horizontal.TProgressbar")
        self.progress.pack(fill="x", pady=4)
        self.score_label = tk.Label(sf, text="—", bg=C["panel"], fg=C["txt"], font=("Segoe UI", 13, "bold"))
        self.score_label.pack(anchor="w")
        gf = tk.Frame(right, bg=C["panel2"], highlightbackground=C["border"], highlightthickness=1); gf.pack(fill="x", padx=14, pady=10)
        for pct, fg, txt in [("80-100%", C["s_great"], "ดีมาก"), ("60-79%",  C["s_ok"], "ใช้ได้"), ("0-59%",   C["s_warn"], "คุณภาพต่ำ  —  ใช้งานได้แต่ไม่แนะนำ")]:
            r = tk.Frame(gf, bg=C["panel2"]); r.pack(fill="x", padx=8, pady=2)
            tk.Label(r, text=pct, bg=C["panel2"], fg=C["txt3"], font=("Consolas", 8), width=8, anchor="e").pack(side="left")
            tk.Label(r, text=txt, bg=C["panel2"], fg=fg, font=("Segoe UI", 9, "bold")).pack(side="left", padx=6)
        tk.Frame(right, bg=C["border"], height=1).pack(fill="x", padx=14, pady=4)
        self.detail_frame = tk.Frame(right, bg=C["panel"]); self.detail_frame.pack(fill="x", padx=14)
        self.verdict_var = tk.StringVar(value="")
        self.verdict_lbl = tk.Label(right, textvariable=self.verdict_var, bg=C["panel"], fg=C["txt2"], font=("Segoe UI", 9, "bold"), wraplength=280, justify="left")
        self.verdict_lbl.pack(padx=14, pady=8, anchor="w")

    def _build_bottom(self):
        bottom = tk.Frame(self, bg=C["bottom_bg"], pady=8, highlightbackground=C["border"], highlightthickness=1); bottom.pack(fill="x")
        self.status_var = tk.StringVar(value="✔  พร้อมใช้งาน")
        tk.Label(bottom, textvariable=self.status_var, bg=C["bottom_bg"], fg=C["txt2"], font=("Segoe UI", 9)).pack(side="left", padx=14)
        self.train_progress = ttk.Progressbar(bottom, mode="indeterminate", length=150, style="Train.Horizontal.TProgressbar")
        self.train_progress.pack(side="right", padx=10)
        self.train_btn = tk.Button(bottom, text="บันทึกรูปภาพนี้", command=self._do_train_thread, bg=C["btn_train_dis"], fg=C["btn_fg"], font=("Segoe UI", 11, "bold"), relief="flat", bd=0, cursor="arrow", activebackground=C["btn_train_dis"], activeforeground=C["btn_fg"], padx=20, pady=6, state="disabled")
        self.train_btn.pack(side="right", padx=(0, 6))
        self.train_hint_var = tk.StringVar(value="")
        tk.Label(bottom, textvariable=self.train_hint_var, bg=C["bottom_bg"], fg=C["s_bad"], font=("Segoe UI", 8, "italic")).pack(side="right", padx=(0, 4))

    def _btn(self, parent, text, cmd, bg, fg, font=("Segoe UI", 9, "bold"), **kw):
        return tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, font=font, relief="flat", bd=0, cursor="hand2", activebackground=bg, activeforeground=fg, **kw)
    def _set_status(self, msg): self.status_var.set(msg); self.update_idletasks()
    def _update_train_btn(self):
        good, total = sum(1 for v in self.file_data.values() if v["ok"]), len(self.file_data)
        if good > 0:
            self.train_btn.config(state="normal", bg=C["btn_train"], activebackground=C["btn_train"], cursor="hand2"); self.train_hint_var.set("")
        elif total > 0:
            self.train_btn.config(state="disabled", bg=C["btn_train_dis"], activebackground=C["btn_train_dis"], cursor="arrow"); self.train_hint_var.set(f"❌ รูปทั้ง {total} รูป คะแนนต่ำกว่า {SCORE_PASS}%")
        else:
            self.train_btn.config(state="disabled", bg=C["btn_train_dis"], activebackground=C["btn_train_dis"], cursor="arrow"); self.train_hint_var.set("")
    def _update_summary(self):
        n, ok = len(self.file_data), sum(1 for v in self.file_data.values() if v["ok"])
        self.summary_var.set(f"รวม {n} รูป  │  ✅ ใช้ได้ {ok}  │  ❌ ต่ำกว่าเกณฑ์ {n - ok}" if n else "ยังไม่ได้เลือกรูป")
        self._update_train_btn()
    def _reset_ui(self):
        self.file_data.clear(); self.listbox.delete(0, "end"); self.name_var.set(""); self._update_summary(); self._clear_preview(); self._set_status("✔  พร้อมใช้งาน — ใส่ชื่อและเลือกรูปคนถัดไปได้เลย")
    def _pick_files(self):
        if not self._dnn_ok and not messagebox.askyesno("⚠️ ระบบยังไม่พร้อม", "ไม่พบไฟล์ระบบที่จำเป็น\nดำเนินการต่อมั้ย?"): return
        name = self.name_var.get().strip()
        if not name: messagebox.showwarning("แจ้งเตือน", "กรุณาใส่ชื่อคนก่อน!"); return
        paths = filedialog.askopenfilenames(title="เลือกรูปใบหน้า", filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not paths: return
        self._set_status("กำลังเริ่มกระบวนการวิเคราะห์รูปภาพ...")
        threading.Thread(target=self._process_picked_files, args=(paths, name), daemon=True).start()
    def _process_picked_files(self, paths, name):
        total, processed = len(paths), 0
        for i, path in enumerate(paths, 1):
            if path in self.file_data: continue
            self.after(0, self._set_status, f"กำลังวิเคราะห์  {i}/{total}  →  {Path(path).name}")
            result = analyze_image(path); result["name"] = name
            self.after(0, self._add_to_listbox, path, result)
            processed += 1
        self.after(0, self._set_status, f"เพิ่ม {processed} รูปเรียบร้อย")
    def _add_to_listbox(self, path, result):
        self.file_data[path] = result; s = result["score"]
        self.listbox.insert("end", f"{_score_icon(s)}  {s:3d}%   {Path(path).name}")
        self.listbox.itemconfig("end", fg=_score_fg(s))
        self._update_summary()
    def _remove_selected(self):
        sel = self.listbox.curselection()
        if not sel: return
        idx = sel[0]; path = list(self.file_data.keys())[idx]
        del self.file_data[path]; self.listbox.delete(idx); self._update_summary(); self._clear_preview()
    def _show_dataset(self):
        if not os.path.exists(DATASET_DIR): messagebox.showinfo("Dataset", "ยังไม่มีโฟลเดอร์ dataset/"); return
        persons = sorted([p for p in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, p))])
        if not persons: messagebox.showinfo("Dataset", "dataset/ ว่างเปล่า"); return
        exts, info = {".jpg", ".jpeg", ".png", ".bmp"}, "📂 dataset ปัจจุบัน\n" + "─" * 36 + "\n\n"
        for p in persons:
            n = len([f for f in os.listdir(os.path.join(DATASET_DIR, p)) if Path(f).suffix.lower() in exts])
            info += f"  👤  {p:<22s} {n} รูป\n"
        messagebox.showinfo("Dataset", info)
    def _on_select(self, _=None):
        sel = self.listbox.curselection()
        if not sel: return
        self._show_preview(self.file_data[list(self.file_data.keys())[sel[0]]])
    def _show_preview(self, result):
        if result.get("thumb"): self.current_img = result["thumb"]; self.img_label.configure(image=self.current_img, text="", width=0, height=0)
        else: self.img_label.configure(image="", text="ไม่สามารถแสดงรูปได้", width=30, height=10)
        sc = result["score"]
        self.score_var.set(sc); self.progress.config(style=_score_pbar_style(sc))
        fg, short = _score_fg(sc), {80: "ดีมาก", 60: "ใช้ได้", 40: "คุณภาพต่ำ"}.get(next((t for t in [80, 60, 40] if sc >= t), 0), "ไม่เหมาะสม")
        self.score_label.config(text=f"{sc}%   {short}", fg=fg)
        for w in self.detail_frame.winfo_children(): w.destroy()
        for k, v in result.get("details", {}).items():
            row = tk.Frame(self.detail_frame, bg=C["panel"]); row.pack(fill="x", pady=1)
            tk.Label(row, text=k, bg=C["panel"], fg=C["txt2"], font=("Segoe UI", 9), width=18, anchor="w").pack(side="left")
            tk.Label(row, text=v, bg=C["panel"], fg=C["txt"], font=("Segoe UI", 9, "bold"), anchor="w", wraplength=160, justify="left").pack(side="left")
        self.verdict_var.set(result["label"]); self.verdict_lbl.config(fg=fg)
    def _clear_preview(self):
        self.img_label.configure(image="", text="← เลือกรูปเพื่อดูตัวอย่าง", width=30, height=10)
        self.current_img = None; self.score_var.set(0); self.progress.config(style="Bad.Horizontal.TProgressbar"); self.score_label.config(text="—", fg=C["txt"]); self.verdict_var.set("")
        for w in self.detail_frame.winfo_children(): w.destroy()

    def _do_train_thread(self):
        if not self._dnn_ok: messagebox.showerror("❌ ระบบยังไม่พร้อม", f"วางไฟล์:\n  • {PROTO_FILE}\n  • {CAFFE_FILE}"); return
        name = self.name_var.get().strip()
        if not name: messagebox.showwarning("แจ้งเตือน", "กรุณาใส่ชื่อคนก่อน!"); return
        if not self.file_data: messagebox.showwarning("แจ้งเตือน", "กรุณาเลือกรูปก่อน!"); return
        good = {p: v for p, v in self.file_data.items() if v["ok"]}; bad = len(self.file_data) - len(good)
        if not good: messagebox.showerror("❌ ไม่สามารถบันทึกได้", f"รูปทั้งหมดคะแนนต่ำกว่า {SCORE_PASS}%\n\n  • ภาพคมชัด ไม่เบลอ\n  • เห็นใบหน้าครบ\n  • ใบหน้าขนาดใหญ่พอ\n  • มีเพียง 1 คน"); return
        if bad > 0 and not messagebox.askyesno("ยืนยัน", f"✅ รูปที่ใช้ได้ {len(good)} รูป\n❌ รูปที่ข้าม {bad} รูป\n\nบันทึกเฉพาะรูปที่ใช้ได้?"): return
        dest = os.path.join(DATASET_DIR, name)
        os.makedirs(dest, exist_ok=True)
        
        cropped_ok = 0
        first_img_path = "" # เก็บพาร์ทรูปแรกไว้ลง Database
        
        # ใช้ enumerate เพื่อให้ได้ลำดับที่ของรูป (i) มาด้วย โดยเริ่มจาก 1
        for i, path in enumerate(good, 1):
            # ดึงนามสกุลไฟล์เดิมมา เช่น .jpg, .png
            ext = Path(path).suffix.lower() 
            # ถ้าไม่มีหรือไม่ใช่นามสกุลมาตรฐาน ให้บังคับเป็น .jpg ตอนที่ crop_and_save_face แปลงให้
            if ext not in [".jpg", ".jpeg", ".png"]: 
                ext = ".jpg"
            
            # --- ไฮไลท์การแก้: สร้างชื่อไฟล์ใหม่ เช่น สมชาย_1.jpg, สมชาย_2.jpg ---
            new_filename = f"{name}_{i}{ext}"
            dest_file = os.path.join(dest, new_filename)
            
            if crop_and_save_face(path, dest_file):
                cropped_ok += 1
                if first_img_path == "":
                    # แปลง path กลับข้างให้ใช้ / เสมอกันฐานข้อมูลพังเวลาย้ายไประบบอื่น (Windows -> Linux)
                    first_img_path = dest_file.replace("\\", "/")

        # เพิ่มการบันทึกลงฐานข้อมูล MySQL
        if first_img_path != "":
            try:
                conn = mysql.connector.connect(host=DB_HOST, user=DB_USER, password=DB_PASS, database=DB_NAME)
                cursor = conn.cursor()
                sql = "INSERT INTO registered_faces (name, image_path) VALUES (%s, %s) ON DUPLICATE KEY UPDATE image_path = %s"
                cursor.execute(sql, (name, first_img_path, first_img_path))
                conn.commit()
                cursor.close()
                conn.close()
            except Exception as e:
                print(f"[MySQL] Error saving registered face: {e}")

        self._set_status(f"บันทึก {len(good)} รูป → dataset/{name}/  (crop {cropped_ok}/{len(good)})")
        self.train_progress.start(10)
        threading.Thread(
            target=do_train,
            args=(lambda m: self.after(0, self._set_status, m), lambda ok, m: self.after(0, self._on_train_done, ok, m)),
            daemon=True
        ).start()

    def _on_train_done(self, ok, msg):
        self.train_progress.stop(); self._set_status(msg)
        if ok: messagebox.showinfo("บันทึกสำเร็จ", msg); self._reset_ui()
        else: messagebox.showerror("บันทึกไม่สำเร็จ", msg)

if __name__ == "__main__":
    app = TrainApp()
    app.mainloop()