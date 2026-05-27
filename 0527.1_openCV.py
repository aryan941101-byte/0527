import os
import shutil
from deepface import DeepFace

# ==================================================
# 基礎路徑設定
# ==================================================
base_project_dir = r"C:\Users\student\Desktop\0527"

# 直接指向你的 data 資料夾
source_base_dir = os.path.join(base_project_dir, "data")
# 最終辨識結果輸出的 face_data_ok 資料夾
final_output_dir = os.path.join(base_project_dir, "face_data_ok")

# 自動建立最終的 face_data_ok 資料夾
os.makedirs(final_output_dir, exist_ok=True)

print("--- 步驟：直接從 data 資料夾讀取照片，並以 DeepFace 辨識輸出至 face_data_ok ---")

# 檢查 data 資料夾是否存在
if not os.path.exists(source_base_dir):
    print(f"❌ 嚴重錯誤：找不到 data 資料夾，請確認路徑：{source_base_dir}")
    exit()

success_count = 0
total_count = 0

# ==================================================
# 直接讀取 data 資料夾底下的所有檔案
# ==================================================
all_files = os.listdir(source_base_dir)

for filename in all_files:
    # 過濾非圖片的檔案，只讀取圖片
    if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    total_count += 1
    img_path = os.path.join(source_base_dir, filename)

    try:
        # 丟給 DeepFace 進行臉部情緒辨識
        result = DeepFace.analyze(
            img_path=img_path,
            actions=["emotion"],
            enforce_detection=False  # 沒抓到臉時用整張圖硬猜，避免程式崩潰
        )

        # 拿到機器辨識出來的情緒結果
        predicted_emotion = result[0]["dominant_emotion"]

        # 在 face_data_ok 裡面建立機器辨識結果的資料夾 (例如: happy, sad...)
        emotion_output_folder = os.path.join(final_output_dir, predicted_emotion)
        os.makedirs(emotion_output_folder, exist_ok=True)

        # 設定新檔案複製的目的地路徑
        save_path = os.path.join(emotion_output_folder, filename)

        # 直接複製到 face_data_ok 底下對應的情緒資料夾
        shutil.copy(img_path, save_path)

        print(f"✅ 成功辨識: {filename} ➔ 機器判定為: {predicted_emotion}")
        success_count += 1

    except Exception as e:
        print(f"❌ 失敗: {filename} 處理出錯: {e}")

print("\n==================================================")
print(f"【執行完畢】")
print(f"共從 data 資料夾中讀取了 {total_count} 張圖片")
print(f"成功將 {success_count} 張圖片辨識並分類到 face_data_ok 資料夾中！")
print("==================================================")