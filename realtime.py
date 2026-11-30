import cv2
import face_recognition
import pickle
import numpy as np
import os
import threading
import random
import pygame
import mysql.connector
from datetime import datetime
from PIL import ImageFont, ImageDraw, Image

# CONFIG
MODEL_FILE     = "known_faces.pkl"
TOLERANCE      = 0.45
CAMERA_ID      = 0
SCALE          = 0.5
SUCCESS_FRAMES = 80
FADE_FRAMES    = 15

# MySQL DATABASE CONFIG
DB_HOST = "localhost"
DB_USER = "root"      
DB_PASS = "toto0991592075toto"  # รหัสผ่าน
DB_NAME = "db_face_1" 

# ค่าตรวจสอบกะพริบตา
EYE_AR_THRESH    = 0.20 

# PERFORMANCE CLASSES 
class VideoStream:
    def __init__(self, src=0, width=1280, height=720):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False

    def start(self):
        threading.Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            (self.grabbed, self.frame) = self.stream.read()
            if not self.grabbed:
                self.stop()

    def read(self):
        if self.frame is not None:
            # กลับซ้ายขวาให้กลายเป็น "กระจกเงา"
            return cv2.flip(self.frame, 1) 
        return None

    def stop(self):
        self.stopped = True
        if self.stream.isOpened():
            self.stream.release()

def apply_clahe(img):
    if img is None: return None
    try:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    except:
        return img

# --- MATH LOGIC ---
def calculate_ear(eye: list) -> float:
    a = np.linalg.norm(np.array(eye[1]) - np.array(eye[5]))
    b = np.linalg.norm(np.array(eye[2]) - np.array(eye[4]))
    c = np.linalg.norm(np.array(eye[0]) - np.array(eye[3]))
    return (a + b) / (2.0 * c)


# --- GLOBAL SHARED DATA ---
face_results = {
    "locs": [],
    "names": [],
    "confs": [],
    "stages": [],
    "chals": [],
    "liveness": set(),
    "lock": threading.Lock()
}

_user_state = {}
_state_lock = threading.Lock()

def get_challenge(name):
    with _state_lock:
        if name not in _user_state:
            _user_state[name] = {
                # บังคับให้สุ่มได้แค่ "กะพริบตา" อย่างเดียว
                "task": random.choice(["blink"]), 
                "passed": False
            }
        return _user_state[name]

def inference_thread(vs, known_enc, known_names, meeting, session_logged, entrants, set_overlay_cb):
    global face_results
    
    while not vs.stopped:
        frame = vs.read()
        if frame is None:
            continue
            
        small = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)
        small_processed = apply_clahe(small)
        rgb_small = cv2.cvtColor(small_processed, cv2.COLOR_BGR2RGB)
        rgb_small = np.ascontiguousarray(rgb_small, dtype=np.uint8)
        
        try:
            locs = face_recognition.face_locations(rgb_small, model="hog")
            if not locs:
                with face_results["lock"]:
                    face_results["locs"] = []
                continue
                
            encs = face_recognition.face_encodings(rgb_small, locs)
            lms  = face_recognition.face_landmarks(rgb_small, locs)
        except:
            continue
            
        temp_names, temp_confs, temp_stages, temp_chals = [], [], [], []
        
        for i, enc in enumerate(encs):
            name = "Unknown"
            conf = 0.0
            stage = "unknown"
            chal_text = ""
            
            if known_enc is not None and len(known_enc) > 0:
                dists = face_recognition.face_distance(known_enc, enc)
                best_idx = int(np.argmin(dists))
                if dists[best_idx] <= TOLERANCE:
                    name = known_names[best_idx]
                    conf = (1.0 - float(dists[best_idx])) * 100.0
                    
                    with face_results["lock"]:
                        if name in face_results["liveness"]:
                            stage = "live"
                        else:
                            stage = "checking"
                            state = get_challenge(name)
                            task = state["task"]
                            
                            if i < len(lms):
                                lm = lms[i]
                                top, right, bottom, left = locs[i]
                                
                                if task == "blink":
                                    chal_text = "กรุณากะพริบตา"
                                    if 'left_eye' in lm and 'right_eye' in lm:
                                        ear = (calculate_ear(lm['left_eye']) + calculate_ear(lm['right_eye'])) / 2.0
                                        if ear < EYE_AR_THRESH:
                                            state["passed"] = True

                            if state["passed"]:
                                face_results["liveness"].add(name)
                                stage = "live"
                                print(f"ผ่าน ({task}): {name}")

                    if stage == "live" and name not in session_logged:
                        session_logged.add(name)
                        entrants.append(name)
                        seq = len(session_logged)
                        # เรียกฟังก์ชันบันทึกลง MySQL อย่างเดียว
                        threading.Thread(target=log_attendance, args=(seq, name, meeting), daemon=True).start()
                        set_overlay_cb(name)
                        play_ding()

            temp_names.append(name)
            temp_confs.append(conf)
            temp_stages.append(stage)
            temp_chals.append(chal_text)
            
        with face_results["lock"]:
            face_results["locs"] = locs
            face_results["names"] = temp_names
            face_results["confs"] = temp_confs
            face_results["stages"] = temp_stages
            face_results["chals"] = temp_chals

# --- UI HELPERS ---
_font_cache: dict = {}

def _get_font(size: int) -> ImageFont.FreeTypeFont:
    if size in _font_cache: return _font_cache[size]
    candidates = [
        "THSarabunNew.ttf", "C:/Windows/Fonts/THSarabunNew Bold.ttf",
        "C:/Windows/Fonts/THSarabunNew.ttf", "C:/Windows/Fonts/Tahoma.ttf",
        "C:/Windows/Fonts/cordia.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
    ]
    font = None
    for p in candidates:
        if os.path.exists(p):
            try:
                font = ImageFont.truetype(p, size)
                break
            except Exception: continue
    _font_cache[size] = font or ImageFont.load_default()
    return _font_cache[size]

def put_th(frame: np.ndarray, items: list) -> None:
    pil  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for text, (x, y), size, bgr in items:
        draw.text((x, y), str(text), font=_get_font(size), fill=(int(bgr[2]), int(bgr[1]), int(bgr[0])))
    frame[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# SOUND
SOUND_FILE = "scan_success.mp3"
pygame.mixer.init()

def play_ding():
    if pygame.mixer.music.get_busy(): return
    def _ding():
        if os.path.exists(SOUND_FILE):
            try:
                pygame.mixer.music.load(SOUND_FILE)
                pygame.mixer.music.play()
            except Exception: pass
    threading.Thread(target=_ding, daemon=True).start()

# MYSQL LOGGING ONLY 
def log_attendance(seq: int, name: str, meeting: str) -> None:
    now = datetime.now()
    date_sql = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    try:
        conn = mysql.connector.connect(
            host=DB_HOST, user=DB_USER, password=DB_PASS, database=DB_NAME
        )
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM registered_faces WHERE name = %s", (name,))
        result = cursor.fetchone()
        
        if result:
            user_id = result[0]
            sql = """
                INSERT INTO attendance_log (user_id, scan_date, scan_time, activity) 
                VALUES (%s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE scan_time = VALUES(scan_time)
            """
            val = (user_id, date_sql, time_str, meeting)
            cursor.execute(sql, val)
            conn.commit()
            print(f" [MySQL] บันทึก {name} (ID: {user_id}) เรียบร้อย!")
        else:
            print(f" [MySQL Error] ไม่พบข้อมูล {name} ในฐานข้อมูลหลัก")
        
        cursor.close()
        conn.close()
    except Exception as e:
        print(f" [MySQL Error]: {e}")

# UI BARS
def draw_top_bar(frame: np.ndarray, n_logged: int, meeting: str) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 58), (15, 15, 15), -1)
    cv2.putText(frame, datetime.now().strftime("%d %b %Y   %H:%M:%S"), (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (200, 200, 200), 1)
    put_th(frame, [
        (f"สแกนหน้าแล้ว {n_logged} คน", (w - 280, 5),  27, (0, 230, 130)),
        (meeting,                        (w - 280, 34), 20, (140, 140, 140)),
    ])

def draw_bottom_bar(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 38), (w, h), (15, 15, 15), -1)
    cv2.putText(frame, "q = quit   s = snapshot   r = reset session", (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 120, 120), 1)

def draw_face_box(frame, top, right, bottom, left, name, conf, stage, chal_text):
    if stage == "unknown":
        color = (0, 70, 220) 
    elif stage == "checking":
        color = (0, 165, 255) 
    else:
        color = (0, 220, 100) 

    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    L, T = 18, 3
    for cx, cy, dx, dy in [
        (left,  top,     1,  1), (right, top,    -1,  1),
        (left,  bottom,  1, -1), (right, bottom, -1, -1),
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * L, cy), color, T)
        cv2.line(frame, (cx, cy), (cx, cy + dy * L), color, T)
    
    label_y = top - 36 if top > 50 else bottom + 8
    
    if stage == "unknown":
        label = "Unknown"
    elif stage == "checking":
        label = f"{name} ({chal_text})"
    else:
        label = f"{name} {conf:.0f}%"
        
    put_th(frame, [(label, (left + 4, label_y), 26, color)])

# SUCCESS OVERLAY
def _draw_checkmark(frame: np.ndarray, cx: int, cy: int, r: int) -> None:
    cv2.circle(frame, (cx, cy), r,   (40, 185, 55),  -1)
    cv2.circle(frame, (cx, cy), r+2, (255, 255, 255),  2)
    t  = max(3, r // 7)
    p1 = (cx - int(r * 0.45), cy + int(r * 0.05))
    p2 = (cx - int(r * 0.07), cy + int(r * 0.38))
    p3 = (cx + int(r * 0.50), cy - int(r * 0.28))
    cv2.line(frame, p1, p2, (255, 255, 255), t, cv2.LINE_AA)
    cv2.line(frame, p2, p3, (255, 255, 255), t, cv2.LINE_AA)

def _calc_alpha(remaining: int, total: int, fade: int) -> float:
    passed = total - remaining
    if passed   < fade: return passed   / fade
    if remaining < fade: return remaining / fade
    return 1.0

def render_success_overlay(frame: np.ndarray, name: str, remaining: int) -> np.ndarray:
    alpha    = _calc_alpha(remaining, SUCCESS_FRAMES, FADE_FRAMES)
    H, W     = frame.shape[:2]
    BANNER_H = 118
    BANNER_W = 390
    TOP_BAR  = 58
    x0, y0   = 10, TOP_BAR + 8

    ovl = frame.copy()
    cv2.rectangle(ovl, (x0, y0), (x0 + BANNER_W, y0 + BANNER_H), (22, 130, 42), -1)
    frame = cv2.addWeighted(ovl, min(alpha * 0.88, 0.88), frame, 1 - min(alpha * 0.88, 0.88), 0)

    if alpha < 0.15: return frame

    _draw_checkmark(frame, cx=x0 + 52, cy=y0 + BANNER_H // 2, r=42)
    pil  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text((x0 + 112, y0 + 10), "สแกนหน้าสำเร็จ", font=_get_font(36), fill=(255, 255, 255))
    draw.text((x0 + 112, y0 + 62), f"ยินดีต้อนรับ  {name}", font=_get_font(26), fill=(200, 255, 210))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# MAIN
def run(meeting: str = "ประชุมทั่วไป") -> None:
    global face_results
    
    if not os.path.exists(MODEL_FILE):
        print("❌ ไม่พบ known_faces.pkl — รัน train_ui_model.py ก่อน!")
        return

    with open(MODEL_FILE, "rb") as f:
        data = pickle.load(f)
    known_enc   = data["encodings"]
    known_names = data["names"]
    print(f"✅ โหลด model: {len(set(known_names))} คน  ({len(known_enc)} samples)")

    vs = VideoStream(src=CAMERA_ID).start()
    ovl_lock = threading.Lock()
    ovl_name, ovl_rem = "", 0
    
    def set_overlay(name):
        nonlocal ovl_name, ovl_rem
        with ovl_lock:
            ovl_name, ovl_rem = name, SUCCESS_FRAMES

    session_logged: set  = set()
    entrants:       list = []
    
    threading.Thread(
        target=inference_thread,
        args=(vs, known_enc, known_names, meeting, session_logged, entrants, set_overlay),
        daemon=True
    ).start()

    print(f"🎬 เริ่มระบบ: {meeting}")

    while True:
        frame = vs.read()
        if frame is None: continue

        with face_results["lock"]:
            curr_locs  = face_results["locs"]
            curr_names = face_results["names"]
            curr_confs = face_results["confs"]
            curr_stages = face_results.get("stages", [])
            curr_chals = face_results.get("chals", [])

        sc = int(1 / SCALE)
        for i, (t, r, b, l) in enumerate(curr_locs):
            name = curr_names[i] if i < len(curr_names) else "Unknown"
            conf = curr_confs[i] if i < len(curr_confs) else 0.0
            stage = curr_stages[i] if i < len(curr_stages) else "unknown"
            chal = curr_chals[i] if i < len(curr_chals) else ""
            
            draw_face_box(frame, t * sc, r * sc, b * sc, l * sc, name, conf, stage, chal)

        with ovl_lock:
            if ovl_rem > 0:
                frame = render_success_overlay(frame, ovl_name, ovl_rem)
                ovl_rem -= 1

        draw_top_bar(frame, len(session_logged), meeting)
        draw_bottom_bar(frame)

        if not curr_locs:
            put_th(frame, [("กำลังค้นหาใบหน้า.....", (20, frame.shape[0] - 50), 22, (200, 200, 200))])

        cv2.imshow(f"Attendance — {meeting}", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            fn = f"snapshot_{datetime.now().strftime('%H%M%S')}.jpg"
            cv2.imwrite(fn, frame)
            print(f"📷 บันทึก: {fn}")
        elif key == ord("r"):
            session_logged.clear()
            entrants.clear()
            with face_results["lock"]:
                face_results["liveness"].clear()
            with _state_lock:
                _user_state.clear()
            print("[RESET] รีเซต session แล้ว")

    vs.stop()
    cv2.destroyAllWindows()
    
    print(f"\n{'─' * 50}")
    print(f"📋 สรุป '{meeting}'")
    if entrants:
        print(f"   ผู้เข้าร่วม ({len(entrants)} คน):")
        for i, n in enumerate(entrants, 1):
            print(f"     {i:3d}. {n}")
    else:
        print("   ไม่มีผู้เข้าร่วมถูกบันทึก")
    print("   [Database] ข้อมูลถูกส่งเข้า MySQL เรียบร้อยแล้ว")
    print("─" * 50)

if __name__ == "__main__":
    m = input("ชื่อกิจกรรม: ").strip() or "ประชุมทั่วไป"
    run(m)