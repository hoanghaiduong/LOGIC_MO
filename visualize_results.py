# -*- coding: utf-8 -*-
# Chạy: python visualize_results.py --input data.csv

import argparse, os
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
import skfuzzy.control as ctrl

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV/XLSX với cột: service, weather, crowd")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args()

# ----- FIS giống hệt app.py -----
def build_fis():
    S = ctrl.Antecedent(np.arange(0, 10.01, 0.01), 'service')
    W = ctrl.Antecedent(np.arange(0, 10.01, 0.01), 'weather')
    C = ctrl.Antecedent(np.arange(0,100.1, 0.1),  'crowd')
    Y = ctrl.Consequent(np.arange(0, 10.01, 0.01), 'satisf')
    Y.defuzzify_method = 'centroid'
    S['kem']       = fuzz.trapmf(S.universe, [0, 0, 2, 4])
    S['trungbinh'] = fuzz.trimf(S.universe,  [3, 5, 7])
    S['tot']       = fuzz.trapmf(S.universe, [6, 8, 10, 10])
    W['lanh'] = fuzz.trapmf(W.universe, [0, 0, 2.5, 4.5])
    W['mua']  = fuzz.trimf(W.universe,  [3.5, 5, 6.5])
    W['nang'] = fuzz.trapmf(W.universe, [5.5, 7.5, 10, 10])
    C['thap']       = fuzz.trapmf(C.universe, [0, 0, 20, 40])
    C['trungbinh']  = fuzz.trimf(C.universe,  [30, 50, 70])
    C['cao']        = fuzz.trapmf(C.universe, [60, 80, 100, 100])
    Y['thap']      = fuzz.trapmf(Y.universe, [0, 0, 2.5, 4])
    Y['trungbinh'] = fuzz.trimf(Y.universe,  [3.5, 5, 6.5])
    Y['cao']       = fuzz.trapmf(Y.universe, [6, 8, 10, 10])

    rules = []
    def R(s,w,c,y): rules.append(ctrl.Rule(S[s] & W[w] & C[c], Y[y]))
    # crowd thap
    R('tot','nang','thap','cao');      R('tot','mua','thap','trungbinh'); R('tot','lanh','thap','trungbinh')
    R('trungbinh','nang','thap','cao');R('trungbinh','mua','thap','trungbinh'); R('trungbinh','lanh','thap','trungbinh')
    R('kem','nang','thap','trungbinh');R('kem','mua','thap','thap');      R('kem','lanh','thap','thap')
    # crowd trungbinh
    R('tot','nang','trungbinh','cao');     R('tot','mua','trungbinh','trungbinh'); R('tot','lanh','trungbinh','trungbinh')
    R('trungbinh','nang','trungbinh','trungbinh'); R('trungbinh','mua','trungbinh','trungbinh'); R('trungbinh','lanh','trungbinh','thap')
    R('kem','nang','trungbinh','trungbinh');R('kem','mua','trungbinh','thap');   R('kem','lanh','trungbinh','thap')
    # crowd cao
    R('tot','nang','cao','trungbinh'); R('tot','mua','cao','thap'); R('tot','lanh','cao','thap')
    R('trungbinh','nang','cao','thap'); R('trungbinh','mua','cao','thap'); R('trungbinh','lanh','cao','thap')
    R('kem','nang','cao','thap'); R('kem','mua','cao','thap'); R('kem','lanh','cao','thap')
    system = ctrl.ControlSystem(rules)
    return system, S, W, C, Y

_SYSTEM = None
def infer_local(s, w, c):
    global _SYSTEM
    if _SYSTEM is None: _SYSTEM = build_fis()
    system, S, W, C, Y = _SYSTEM
    sim = ctrl.ControlSystemSimulation(system)
    sim.input['service'] = float(s); sim.input['weather'] = float(w); sim.input['crowd'] = float(c)
    sim.compute()
    y = float(sim.output['satisf'])
    if np.isnan(y) or np.isinf(y): raise ValueError("Defuzzification invalid")
    mem = {
        'thap':       float(fuzz.interp_membership(Y.universe, Y['thap'].mf, y)),
        'trungbinh':  float(fuzz.interp_membership(Y.universe, Y['trungbinh'].mf, y)),
        'cao':        float(fuzz.interp_membership(Y.universe, Y['cao'].mf, y)),
    }
    label = max(mem, key=mem.get)
    return y, label, mem

# ----- đọc dữ liệu “chuẩn” -----
def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx",".xls"]:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, engine="python", sep=None)
    df.columns = [c.strip().lower() for c in df.columns]
    need = ["service","weather","crowd"]
    if any(c not in df.columns for c in need):
        raise SystemExit(f"Thiếu cột bắt buộc: {need}. Cột có: {list(df.columns)}")

    # ép số (giữ nguyên; không clip)
    for c in need:
        if df[c].dtype == object:
            df[c] = (df[c].astype(str)
                         .str.replace(",", ".", regex=False)
                         .str.replace(r"[^\d\.\-eE]", "", regex=True))
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # bỏ dòng lỗi định dạng
    before = len(df)
    df = df.dropna(subset=need).copy()
    dropped_na = before - len(df)

    # bỏ dòng ngoài miền (để “đúng so với dữ liệu ban đầu”)
    m = (df["service"].between(0,10)) & (df["weather"].between(0,10)) & (df["crowd"].between(0,100))
    dropped_range = len(df) - m.sum()
    df = df[m].copy()

    if dropped_na or dropped_range:
        print(f"Loại {dropped_na} dòng NaN và {dropped_range} dòng ngoài miền.")
    return df

# ----- vẽ -----
def ensure_dir(d): os.makedirs(d, exist_ok=True); return d

def plot_bar(df, out):
    plt.figure(figsize=(5,4))
    counts = df["satisf_label"].value_counts().reindex(["thap","trungbinh","cao"]).fillna(0)
    plt.bar(counts.index, counts.values)
    plt.title("Phân bố nhãn mức độ hài lòng"); plt.xlabel("Nhãn"); plt.ylabel("Số trường hợp")
    plt.tight_layout(); plt.savefig(os.path.join(out,"bar_labels.png"),dpi=160); plt.close()

def plot_hist(df, out):
    plt.figure(figsize=(6,4))
    plt.hist(df["satisf_crisp"].values, bins=30)
    plt.title("Phân bố giá trị hài lòng (crisp)"); plt.xlabel("0..10"); plt.ylabel("Tần suất")
    plt.tight_layout(); plt.savefig(os.path.join(out,"hist_satisfaction.png"),dpi=160); plt.close()

def plot_heatmap(df, out, crowd_range=(30,70)):
    lo,hi = crowd_range
    sub = df[(df["crowd"]>=lo)&(df["crowd"]<=hi)].copy()
    if sub.empty: return
    sb = np.linspace(0,10,21); wb = np.linspace(0,10,21)
    sub["s_bin"] = pd.cut(sub["service"], sb, include_lowest=True)
    sub["w_bin"] = pd.cut(sub["weather"], wb, include_lowest=True)
    piv = sub.pivot_table(values="satisf_crisp", index="w_bin", columns="s_bin", aggfunc="mean", observed=True)
    arr = piv.values
    plt.figure(figsize=(7,5))
    im = plt.imshow(arr, origin="lower", aspect="auto", extent=[0,10,0,10])
    plt.colorbar(im, label="Satisfaction (mean)")
    plt.title(f"Heatmap: Service vs Weather (Crowd {lo}-{hi})")
    plt.xlabel("Service"); plt.ylabel("Weather")
    plt.tight_layout(); plt.savefig(os.path.join(out,"heatmap_service_weather_crowd_mid.png"),dpi=160); plt.close()

def plot_3d(df, out):
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    smp = df.sample(min(3000,len(df)), random_state=42)
    fig = plt.figure(figsize=(8,6)); ax = fig.add_subplot(111, projection='3d')
    p = ax.scatter(smp["service"],smp["weather"],smp["satisf_crisp"],c=smp["satisf_crisp"],cmap="viridis",s=8,alpha=0.8)
    ax.set_xlabel("Service"); ax.set_ylabel("Weather"); ax.set_zlabel("Satisfaction")
    fig.colorbar(p, ax=ax, shrink=0.7, label="Satisfaction")
    plt.title("3D scatter: Service & Weather → Satisfaction")
    plt.tight_layout(); plt.savefig(os.path.join(out,"scatter3d_service_weather.png"),dpi=160); plt.close()

def main():
    args = parse_args()
    out = ensure_dir(args.outdir)

    df = read_table(args.input)
    if args.limit: df = df.head(args.limit).copy()

    print(f"Loaded {len(df)} rows from {args.input}")
    # suy luận local (không fallback)
    sats, labs, mu_t, mu_tb, mu_c = [], [], [], [], []
    for i, r in df.iterrows():
        y, lab, mem = infer_local(r["service"], r["weather"], r["crowd"])
        sats.append(y); labs.append(lab)
        mu_t.append(mem['thap']); mu_tb.append(mem['trungbinh']); mu_c.append(mem['cao'])

    df["satisf_crisp"] = sats; df["satisf_label"] = labs
    df["mu_thap"] = mu_t; df["mu_trungbinh"] = mu_tb; df["mu_cao"] = mu_c

    base,_ = os.path.splitext(args.input)
    out_csv = base + "_results.csv"; out_xlsx = base + "_results.xlsx"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    try: df.to_excel(out_xlsx, index=False)
    except: pass
    print(f"Saved -> {out_csv}")
    # Lưu kết quả
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 🔹 Thống kê nhanh
    summary_counts = df["satisf_label"].value_counts().reindex(["thap", "trungbinh", "cao"]).fillna(0)
    print("\n=== Tổng số bản ghi theo mức độ hài lòng ===")
    print(summary_counts)

    group_stats = (
        df.groupby("satisf_label")[["service", "weather", "crowd"]]
        .agg(["count", "mean", "min", "max"])
        .round(2)
    )
    print("\n=== Đặc trưng miền giá trị của từng mức độ ===")
    print(group_stats)

    # 🔹 Xuất riêng từng nhóm (tuỳ chọn)
    for label in ["thap", "trungbinh", "cao"]:
        sub = df[df["satisf_label"] == label]
        sub.to_csv(f"{label}_records.csv", index=False, encoding="utf-8-sig")

    plot_bar(df, out); plot_hist(df, out); plot_heatmap(df, out); plot_3d(df, out)
    print(f"Saved figures -> {out}/")
    print("Done.")

if __name__ == "__main__":
    main()
