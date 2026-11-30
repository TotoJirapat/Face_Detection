from gtts import gTTS

text = "สแกนใบหน้าสำเร็จ"
tts = gTTS(text=text, lang='th')
tts.save("scan_success.mp3")
print("สร้างไฟล์เสียงสำเร็จแล้ว!")