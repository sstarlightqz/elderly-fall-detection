import os
import cv2

# FIX: was "data/raw/{fall,non-fall}" (never existed); actual videos live in
# "dataset_vedio/{fall,non-fall}".
dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_vedio")   #   File path to the dataset directory
video_extensions = (".mp4", ".avi")     #  Video file extensions to look for

categories = ["fall", "non-fall"]   #   List of categories

good_files = []     #List to store good files
bad_files = []      # List to store bad files

    #   Check each category directory
for category in categories:
    category_dir = os.path.join(dataset_dir, category)
    if not os.path.exists(category_dir):
        print(f"ไม่พบโฟลเดอร์: {category_dir}")
        continue
    #   Check each file in the category directory
    for filename in os.listdir(category_dir):
        if not filename.endswith(video_extensions):
            continue

        filepath = os.path.join(category_dir, filename)

        if os.path.getsize(filepath) == 0:
            bad_files.append((category, filename, "ไฟล์มีขนาด 0 byte"))
            continue

        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            bad_files.append((category, filename, "เปิดไฟล์ไม่ได้"))
            cap.release()
            continue

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ret, frame = cap.read()
        cap.release()
    #   Check if the video has frames and if the first frame is readable
        if frame_count <= 0 or not ret or frame is None:
            bad_files.append((category, filename, "อ่านเฟรมไม่ได้ / ไม่มีเฟรม"))
            continue

        good_files.append((category, filename))

total_count = len(good_files) + len(bad_files)

print(f"ตรวจสอบไฟล์ทั้งหมด: {total_count} ไฟล์")
print(f"ไฟล์ปกติ: {len(good_files)} ไฟล์")
print(f"ไฟล์เสีย: {len(bad_files)} ไฟล์")

if bad_files:
    print("\nรายชื่อไฟล์เสีย:")
    for category, filename, reason in bad_files:
        print(f"  [{category}] {filename} - {reason}")
