import os
from PIL import Image
from collections import Counter

def statistic_image_sizes(folder_path):
    size_counter = Counter()
    error_files = []

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(folder_path, filename)
            try:
                with Image.open(img_path) as img:
                    w, h = img.size
                    c = len(img.getbands())  # số channel
                    size_counter[(h, w, c)] += 1
            except Exception as e:
                error_files.append(filename)

    return size_counter, error_files


# ==== SỬ DỤNG ====
train_hr_dir = r"./train_HR"

size_stats, error_files = statistic_image_sizes(train_hr_dir)

print("📊 Thống kê kích cỡ ảnh:")
for size, count in size_stats.most_common():
    print(f"Size {size}: {count} ảnh")

print("\n❌ Ảnh lỗi:", len(error_files))
