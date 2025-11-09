# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---- Налаштування ----
DT = 0.002                 # крок дискретизації, с (=> Fs = 500 Гц)
FS = 1.0 / DT              # частота дискретизації
SHOW_FIRST_N_COEFFS = 200  # для окремого графіка "перші 200"
DATA_PATH = Path("A12.txt")

# ---- Допоміжні функції читання даних ----
def to_CxN(arr: np.ndarray) -> np.ndarray:
    """Привести дані до форми (C, N): канали в рядках, час у стовпцях."""
    arr = np.atleast_2d(arr)
    r, c = arr.shape
    if r == 12:
        return arr
    if c == 12:
        return arr.T
    return arr if c >= r else arr.T

def load_raw_data(path: Path = DATA_PATH) -> np.ndarray:
    raw = np.loadtxt(path, delimiter=",")
    return to_CxN(raw).astype(float)

# ---- Перетворення Фур’є за формулами ----
def fourier_cos_sin_coeffs(x: np.ndarray):
    """Повертає A0, A_{N/2}, Aj, Bj для дійсного сигналу x довжини N."""
    x = np.asarray(x, dtype=float)
    N = x.size
    n = np.arange(N)

    A0 = x.mean()

    half = N // 2
    if N % 2 == 0:
        A_half = (2.0 / N) * np.sum(x * np.cos(np.pi * n))
    else:
        A_half = 0.0

    js = np.arange(1, half)
    if js.size:
        cosM = np.cos(2.0 * np.pi * np.outer(n, js) / N)
        sinM = np.sin(2.0 * np.pi * np.outer(n, js) / N)
        Aj = (2.0 / N) * (x[:, None] * cosM).sum(axis=0)
        Bj = (2.0 / N) * (x[:, None] * sinM).sum(axis=0)
    else:
        Aj = np.array([])
        Bj = np.array([])

    return A0, A_half, Aj, Bj

def spectrum_from_coeffs(A0, A_half, Aj, Bj, N: int):
    """C_j для j=0..N/2 (включно)."""
    half = N // 2
    C = np.zeros(half + 1)
    C[0] = abs(A0)
    if half >= 1:
        C[1:half] = np.sqrt(Aj**2 + Bj**2)
        C[half] = abs(A_half)
    return C

def inverse_fourier_from_coeffs(A0, A_half, Aj, Bj, N: int) -> np.ndarray:
    """d[i] = A0 + sum(Aj cos + Bj sin) + A_{N/2} cos(pi i) (якщо N парне)."""
    n = np.arange(N)
    rec = np.full(N, A0, dtype=float)
    half = N // 2
    js = np.arange(1, half)
    if js.size:
        rec += (Aj[None, :] * np.cos(2.0 * np.pi * np.outer(n, js) / N)).sum(axis=1)
        rec += (Bj[None, :] * np.sin(2.0 * np.pi * np.outer(n, js) / N)).sum(axis=1)
    if N % 2 == 0:
        rec += A_half * np.cos(np.pi * n)
    return rec

def analyze_channel(x: np.ndarray, fs: float = FS):
    N = x.size
    A0, A_half, Aj, Bj = fourier_cos_sin_coeffs(x)
    C = spectrum_from_coeffs(A0, A_half, Aj, Bj, N)
    freqs = np.arange(N // 2 + 1) * (fs / N)
    j_nonzero = 1 if (N // 2) >= 1 else 0
    j_peak = j_nonzero + int(np.argmax(C[j_nonzero:]))
    f_peak = freqs[j_peak]
    df = fs / N
    x_rec = inverse_fourier_from_coeffs(A0, A_half, Aj, Bj, N)
    err_rmse = float(np.sqrt(np.mean((x - x_rec) ** 2)))
    err_max = float(np.max(np.abs(x - x_rec)))
    return {
        "A0": A0, "A_half": A_half, "Aj": Aj, "Bj": Bj,
        "C": C, "freqs": freqs, "f_peak": f_peak, "df": df,
        "x_rec": x_rec, "err_rmse": err_rmse, "err_max": err_max
    }

# ---- Вивід як на фото, але за ФОРМУЛАМИ ----
def plot_like_photos_formulas(data: np.ndarray, first_n: int = 1000):
    """1) Спектр C_j; 2) Відновлений сигнал — обидва за формулами."""
    C_, N = data.shape
    rows, cols = 6, 2

    # 1) "Fourier Transform" (C_j)
    plt.figure(figsize=(16, 10))
    for i in range(C_):
        x = data[i, :]
        A0, A_half, Aj, Bj = fourier_cos_sin_coeffs(x)
        Cj = spectrum_from_coeffs(A0, A_half, Aj, Bj, N)
        k = min(first_n, Cj.size)
        ax = plt.subplot(rows, cols, i + 1)
        ax.plot(Cj[:k], color="green", linewidth=0.9)
        ax.set_title(f"Channel {i+1} - Fourier Transform", fontsize=9)
        ax.set_xlim(0, k)
    plt.tight_layout(); plt.show()

    # 2) "Inverse Fourier Transform" (reconstructed d[i])
    plt.figure(figsize=(16, 10))
    for i in range(C_):
        x = data[i, :]
        A0, A_half, Aj, Bj = fourier_cos_sin_coeffs(x)
        rec = inverse_fourier_from_coeffs(A0, A_half, Aj, Bj, N)
        k = min(first_n, N)
        ax = plt.subplot(rows, cols, i + 1)
        ax.plot(rec[:k], color="green", linewidth=0.9)
        ax.set_title(f"Channel {i+1} - Inverse Fourier Transform", fontsize=9)
        ax.set_xlim(0, k)
    plt.tight_layout(); plt.show()

# ---- Порівняння результатів спектра ----
def summarize_first_sine_and_step(data: np.ndarray, save_csv: str = "freq_summary.csv"):
    C, N = data.shape
    df = FS / N
    rows = []
    print(f"N = {N} відліків, Fs = {FS} Гц, крок по частоті Δf = {df} Гц\n")
    for ch in range(C):
        res = analyze_channel(data[ch, :], FS)
        j_nonzero = 1 if (N // 2) >= 1 else 0
        j_peak_rel = int(np.argmax(res["C"][j_nonzero:]))
        j_peak = j_nonzero + j_peak_rel
        f_peak = j_peak * df
        amp_peak = float(res["C"][j_peak])
        rows.append((ch + 1, N, FS, df, j_peak, f_peak, amp_peak))
        print(f"Канал {ch+1:>2}: j_peak={j_peak:>4}  f_peak={f_peak:9.4f} Гц  |C[j_peak]|={amp_peak:.4g}")
    f_peaks = [r[5] for r in rows]
    print("\nПорівняння:")
    print(f"  Δf однаковий для всіх каналів і дорівнює {df} Гц.")
    print(f"  Діапазон першої суттєвої частоти: {min(f_peaks):.4f} … {max(f_peaks):.4f} Гц.")
    # CSV
    if save_csv:
        import csv
        with open(save_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["channel", "N", "Fs(Hz)", "df(Hz)", "j_peak", "f_peak(Hz)", "abs_Cj_peak"])
            w.writerows(rows)
        print(f"\nТаблицю збережено у файлі: {save_csv}")

# ---- Порівняння початкового та відновленого масивів ----
def compare_original_vs_reconstructed(data: np.ndarray, first_n: int = 1000,
                                      save_csv: str = "reconstruction_quality.csv"):
    import csv
    C, N = data.shape
    rows = []

    # 1) Накладання графіків
    plt.figure(figsize=(16, 10))
    for ch in range(C):
        x = data[ch, :]
        xr = analyze_channel(x, FS)["x_rec"]
        err = x - xr
        rmse = float(np.sqrt(np.mean(err**2)))
        max_abs = float(np.max(np.abs(err)))
        r = float(np.corrcoef(x, xr)[0,1]) if (np.std(x)>0 and np.std(xr)>0) else 1.0
        relE = float(np.sum(xr**2) / np.sum(x**2)) if np.sum(x**2)>0 else np.nan
        snr = float(10*np.log10(np.sum(xr**2) / np.sum(err**2))) if np.sum(err**2)>0 else np.inf
        rows.append([ch+1, rmse, max_abs, r, relE, snr])

        ax = plt.subplot(6, 2, ch+1)
        k = min(first_n, N)
        ax.plot(x[:k], label="orig", linewidth=1.0)
        ax.plot(xr[:k], label="recon", linewidth=1.0, linestyle="--")
        ax.set_title(f"Ch{ch+1}: RMSE={rmse:.2f}, r={r:.4f}, Erel={relE:.3f}, SNR={snr:.1f}dB", fontsize=9)
        if ch == 0: ax.legend(fontsize=8)
    plt.tight_layout(); plt.show()

    # 2) Похибка
    plt.figure(figsize=(16, 10))
    for ch in range(C):
        x = data[ch, :]
        xr = analyze_channel(x, FS)["x_rec"]
        ax = plt.subplot(6, 2, ch+1)
        k = min(first_n, N)
        ax.plot((x - xr)[:k], color="green", linewidth=1.0)
        ax.set_title(f"Ch{ch+1}: error (orig - recon)", fontsize=9)
    plt.tight_layout(); plt.show()

    # CSV з метриками
    if save_csv:
        with open(save_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["channel","RMSE","max_abs_err","corr_r","rel_energy","SNR_dB"])
            w.writerows(rows)
        print(f"Збережено метрики відновлення у {save_csv}")

    rmses = [r[1] for r in rows]
    print(f"\nУзагальнення RMSE:  min={min(rmses):.3f}, median={np.median(rmses):.3f}, max={max(rmses):.3f}")

# ---- Точка входу ----
if __name__ == "__main__":
    data = load_raw_data()

    # 1) Вивід «як на фото», але за формулами
    plot_like_photos_formulas(data, first_n=1000)

    # 2) Крок Δf і частота першого піка по каналах
    summarize_first_sine_and_step(data)

    # 3) Порівняння початкового та результуючого масивів
    compare_original_vs_reconstructed(data, first_n=1000)




