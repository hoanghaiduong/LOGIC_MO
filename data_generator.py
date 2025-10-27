# Đề 45: Phân tích mức độ hài lòng của du khách với điểm đến (cao, trung bình, thấp) 
# dựa trên chất lượng dịch vụ địa phương (tốt, trung bình, kém), thời tiết tại điểm đến 
# (nắng, mưa, lạnh), và mức độ đông đúc (cao, trung bình, thấp).
# Lưới có cấu trúc (grid) phủ đều không gian → 5 (service) × 5 (weather) × 7 (crowd) = 175

# Ngẫu nhiên (random) để tăng đa dạng → 200 hàng

# Điểm gần ranh giới (boundary-focused) quanh các mốc chuyển hàm thành viên → sinh ~2400 tổ hợp, rồi drop_duplicates nên tổng cuối cùng còn 2,319.
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

def label_service(x):
    return "kem" if x <= 4 else ("trungbinh" if x < 7 else "tot")

def label_weather(x):
    return "lanh" if x <= 4.5 else ("mua" if x < 6.5 else "nang")

def label_crowd(x):
    return "thap" if x <= 40 else ("trungbinh" if x < 70 else "cao")

rows = []

# (1) GRID: 5*5*7 = 175
services_grid = [1.0, 3.0, 5.0, 7.0, 9.0]
weathers_grid = [2.0, 4.5, 5.0, 6.5, 8.5]
crowds_grid   = [5.0, 20.0, 35.0, 50.0, 65.0, 80.0, 95.0]
for s in services_grid:
    for w in weathers_grid:
        for c in crowds_grid:
            rows.append((s, w, c))

# (2) RANDOM: 200 hàng
n_random = 200
rows += list(zip(
    rng.uniform(0, 10, n_random).round(2),
    rng.uniform(0, 10, n_random).round(2),
    rng.uniform(0,100, n_random).round(1),
))

# (3) BOUNDARY-FOCUSED: quanh các mốc chuyển
service_bounds = [2, 4, 6, 8]
weather_bounds = [2.5, 4.5, 5, 6.5, 7.5]
crowd_bounds   = [20, 40, 60, 70, 80]

def jitter(vals, scale, low, high, n_each=6):
    out = []
    for v in vals:
        for _ in range(n_each):
            val = float(v + rng.normal(0, scale))
            val = max(low, min(high, val))
            out.append(val)
    return out

services_b = jitter(service_bounds, 0.25, 0, 10, n_each=6)  # 4*6 = 24
weathers_b = jitter(weather_bounds, 0.25, 0, 10, n_each=6)  # 5*6 = 30
crowds_b   = jitter(crowd_bounds,   1.0,  0,100, n_each=6)  # 5*6 = 30

# Lấy một phần có kiểm soát để tổng thể ~2.3K sau khi drop_duplicates
for s in services_b:
    for w in weathers_b[:10]:   # 24 * 10 * 10 = 2400 trước khi loại trùng
        for c in crowds_b[:10]:
            rows.append((round(s,2), round(w,2), round(c,1)))

# Ghép, loại trùng, xáo trộn"QSW

df = pd.DataFrame(rows, columns=["service","weather","crowd"]).drop_duplicates()
df = df.sample(frac=1.0, random_state=123).reset_index(drop=True)

# Gán nhãn & cột kết quả trống
df["service_label"] = df["service"].apply(label_service)
df["weather_label"] = df["weather"].apply(label_weather)
df["crowd_label"]   = df["crowd"].apply(label_crowd)
df["satisf_crisp"]  = ""
df["satisf_label"]  = ""

# STT & kiểm tra kích thước
df.insert(0, "STT", np.arange(1, len(df)+1))
print(len(df))  # --> 2319

# Lưu nếu cần
df.to_csv("datasets/fuzzy_sim_inputs_extended.csv", index=False, encoding="utf-8-sig")
df.to_excel("datasets/fuzzy_sim_inputs_extended.xlsx", index=False)
