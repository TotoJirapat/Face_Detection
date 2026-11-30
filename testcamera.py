# find_camera.py — รันเพื่อหา ID กล้องทุกตัว
import cv2

print("🔍 กำลังหากล้องที่ใช้ได้...")
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            print(f"  ✅ Camera ID = {i}  ({int(w)}x{int(h)})")
            cv2.imshow(f"Camera {i} - กด Q ปิด", frame)
            cv2.waitKey(10000)
        cap.release()
    else:
        print(f"  ❌ Camera ID = {i}  ไม่พบ")

cv2.destroyAllWindows()
print("\nใช้ค่า ID ที่ขึ้น ✅ ไปใส่ใน CAMERA_ID")