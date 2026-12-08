import os

# FIX: this pointed at "data/raw/{fall,non-fall}", which has never existed in
# this project -- the actual videos are in "dataset_vedio/{fall,non-fall}".
dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_vedio")   #   File path to the dataset directory
video_extensions = (".mp4", ".avi")     #   Video file extensions to look for
fall_dir = os.path.join(dataset_dir, "fall")     #  File path to the fall directory
non_fall_dir = os.path.join(dataset_dir, "non-fall")    # File path to the non-fall directory
balance = ["Balanced", "Unbalanced"]    #   List to store balanced and unbalanced labels

    #   Check if the dataset directory exists
if not os.path.exists(dataset_dir):
    print("Dataset directory not found.")
elif not os.path.exists(fall_dir) or not os.path.exists(non_fall_dir):
    #   Check each subfolder individually -- dataset_dir can exist while a
    #   subfolder is missing (this happened: data/raw/fall was removed while
    #   data/raw/non-fall was still there, which used to crash os.listdir)
    if not os.path.exists(fall_dir):
        print(f"ไม่พบโฟลเดอร์: {fall_dir}")
    if not os.path.exists(non_fall_dir):
        print(f"ไม่พบโฟลเดอร์: {non_fall_dir}")
else:
    fall_files = [f for f in os.listdir(fall_dir) if f.endswith(video_extensions)]
    non_fall_files = [f for f in os.listdir(non_fall_dir) if f.endswith(video_extensions)]

    fall_count = len(fall_files)    #   Count the number of fall files
    non_fall_count = len(non_fall_files)   #   Count the number of non-fall files
    total_count = fall_count + non_fall_count   #   Calculate the total number of files

    fall_percent = (fall_count / total_count * 100)  #   Calculate the percentage of fall files

    # [1] Output the results
    print(f"ไฟล์ทั้งหมด: {total_count} ไฟล์")
    print(f"ล้ม (fall): {fall_count} ไฟล์")
    print(f"ไม่ล้ม (non-fall): {non_fall_count} ไฟล์")
    print(f"คิดเป็นเปอร์เซ็นต์ของการล้ม: {fall_percent:.2f}%")
    if fall_percent > 50 or fall_percent < 50:
        print(f"มีการล้มมากกว่า 50% ของไฟล์ทั้งหมด | {format(balance[1])}")
    else:
        print(f"มีการล้ม และ ไม่ล้ม ในจำนวนเท่ากันจากไฟล์ทั้งหมด | {format(balance[0])}")
