import cv2
from deepface import DeepFace

# 1. 修正：使用 OpenCV 內建的絕對路徑來載入 XML 檔案
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# 讀取圖片（請確保 C:\Users\student\Desktop\0527\ 目錄下有 face_1.jpg 這張圖）
img = cv2.imread("face_1.jpg")

if img is None:
    print("錯誤：找不到 face_1.jpg，請檢查圖片檔名與路徑是否正確！")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 5)

for (x, y, w, h) in faces:
    # 2. 修正：裁切人臉時加上 .copy()，避免 DeepFace 處理記憶體時出錯
    face_img = img[y:y + h, x:x + w].copy()

    # 執行情緒分析
    result = DeepFace.analyze(
        img_path=face_img,
        actions=["emotion"],
        enforce_detection=False,
        detector_backend="skip"
    )

    # 取得主要情緒
    emotion = result[0]["dominant_emotion"]

    # 畫出人臉方框與標籤
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(img, emotion, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

# 顯示結果
cv2.imshow("face", img)
cv2.waitKey(0)
cv2.destroyAllWindows()