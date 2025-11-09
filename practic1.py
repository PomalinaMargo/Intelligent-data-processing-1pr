import base64
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import normaltest
import warnings


DT = 0.002               # крок дискретизації (с)
BINS_MODE = 80           # біни гістограми
SHOW_FIRST_N = 6       # скільки перших каналів малюємо разом
OUT_HTML = "A12_result.html"
EXPECTED_SECONDS = 10
EXPECTED_N = int(round(EXPECTED_SECONDS / DT))  # очікувано 5000


html_template = """
<html>
<head>
<meta charset="UTF-8">
<title>ECG Analysis — A12</title>
<style>
  body {{ font-family: Arial, sans-serif; line-height:1.4; margin: 12px 18px; }}
  h1, h2, h3 {{ margin: 8px 0; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fill,minmax(360px,1fr)); gap:16px; }}
  .card {{ border:1px solid #ddd; border-radius:8px; padding:10px; }}
  .muted {{ color:#666; font-size:0.9em; }}
  img {{ max-width:100%; height:auto; display:block; }}
</style>
</head>
<body>
{content}
</body>
</html>
"""

dataset_info_template = """
<div class="card">
<h3>{channel_name}</h3>
<p class="muted">Mean={mean:.4f} | Var={variance:.4f} | Std={std:.4f} | Harm={harmonic_mean:.4f} | Geom={geometric_mean:.4f}</p>
<p class="muted">Median={median:.4f} | Mode≈{mode:.4f} | Gini={gini_diff:.4f} | Skew={skewness:.4f} | Excess={excess:.4f} | Normality (K², p)={normaltest}</p>
<img src="data:image/png;base64,{histogram}" alt="histogram">
<img src="data:image/png;base64,{cardiogram}" alt="cardiogram">
</div>
"""

file_header_template = """
<h1>{fname}</h1>
<p class="muted">Channels: {n_channels} | Samples: {n_samples} | Δt={dt:.6f}s | Duration≈{duration:.2f}s</p>
"""


def _geom_harm_means_abs(x: np.ndarray):
    xa = np.abs(np.asarray(x))
    pos = xa[xa > 0]
    if pos.size == 0:
        gmean = 0.0
        hmean = np.nan
    else:
        gmean = float(np.exp(np.mean(np.log(pos))))
        hmean = float(pos.size / np.sum(1.0 / pos))
    return gmean, hmean

def _mode_via_hist(x: np.ndarray, bins: int = BINS_MODE):
    counts, edges = np.histogram(x, bins=bins)
    j = int(np.argmax(counts))
    return float(0.5 * (edges[j] + edges[j + 1]))

def _gini_mean_difference(x: np.ndarray):
    x = np.asarray(x)
    n = x.size
    if n < 2:
        return 0.0
    xs = np.sort(x)
    i = np.arange(1, n + 1)
    return float((2.0 / (n * (n - 1))) * np.sum((2 * i - n - 1) * xs))

def _fig_to_base64():
    buf = BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    out = base64.b64encode(buf.read()).decode("utf-8")
    plt.close()
    return out

def zscore_matrix(M: np.ndarray):
    mu = M.mean(axis=1, keepdims=True)
    std = M.std(axis=1, keepdims=True)
    std_safe = np.where(std == 0, 1.0, std)
    return (M - mu) / std_safe

def ecg_module_all_channels(M: np.ndarray):
    return np.linalg.norm(M, axis=0)

def to_CxN(raw: np.ndarray) -> np.ndarray:
    """Привести дані до форми (C, N)."""
    arr = np.atleast_2d(raw)
    r, c = arr.shape
    if r == EXPECTED_N and c <= 64:
        return arr.T
    if c == EXPECTED_N and r <= 64:
        return arr
    if r <= 64 and c > r:
        return arr
    if c <= 64 and r > c:
        return arr.T
    return arr.T if r > c else arr


def get_stat(data: np.ndarray):
    x = np.asarray(data)
    mean = float(np.mean(x))
    variance = float(np.var(x))
    std = float(np.sqrt(variance))

    gmean, hmean = _geom_harm_means_abs(x)
    gini_diff = _gini_mean_difference(x)
    median = float(np.median(x))
    mode_hist = _mode_via_hist(x, bins=BINS_MODE)

    std_safe = std if std != 0 else 1.0
    z = (x - mean) / std_safe

    skewness = float(np.mean(z ** 3))
    excess = float(np.mean(z ** 4) - 3.0)

    if x.size >= 20:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, p = normaltest(z)
        normal_res = (float(stat), float(p))
    else:
        normal_res = ("n/a", "n/a")

    # гістограма
    plt.figure(figsize=(6, 3))
    plt.hist(x, bins=BINS_MODE)
    plt.title("Histogram")
    hist_base64 = _fig_to_base64()

    # кардіограма
    t = np.arange(x.size) * DT
    plt.figure(figsize=(8, 3))
    plt.plot(t, z, linewidth=0.9)
    plt.xlabel("t, s")
    plt.ylabel("z")
    plt.title("Standardized channel (z-score)")
    cardiogram_base64 = _fig_to_base64()

    return {
        "mean": mean,
        "variance": variance,
        "std": std,
        "harmonic_mean": hmean,
        "geometric_mean": gmean,
        "gini_diff": gini_diff,
        "median": median,
        "mode": mode_hist,
        "skewness": skewness,
        "excess": excess,
        "histogram": hist_base64,
        "normaltest": normal_res,
        "cardiogram": cardiogram_base64,
    }


if __name__ == "__main__":
    fname = "A12.txt"
    raw = np.loadtxt(fname, delimiter=",")
    raw_data = to_CxN(raw)  # (C, N)
    n_channels, n_samples = raw_data.shape
    duration = n_samples * DT

    all_reports = file_header_template.format(
        fname=fname, n_channels=n_channels, n_samples=n_samples, dt=DT, duration=duration
    )

    dataset_html = '<div class="grid">'
    for i, channel in enumerate(raw_data):
        channel_info = get_stat(channel)
        channel_info["channel_name"] = f"Channel {i + 1}"
        dataset_html += dataset_info_template.format(**channel_info)
    dataset_html += "</div>"

    # Z-нормалізація та збереження
    Z = zscore_matrix(raw_data)
    np.savetxt(fname.replace(".txt", "_zscore.txt"), Z.T, delimiter=",", fmt="%.6f")

    # зведений графік перших 10 каналів
    t = np.arange(n_samples) * DT
    plt.figure(figsize=(12, 4))
    firstN = min(SHOW_FIRST_N, n_channels)
    for k in range(firstN):
        plt.plot(t, Z[k], label=f"Ch {k + 1}", linewidth=0.9)
    plt.xlabel("t, s")
    plt.ylabel("z")
    plt.title(f"{fname} — First {firstN} channels (z-score)")
    plt.legend(ncol=min(5, firstN), fontsize=8)
    firstN_base64 = _fig_to_base64()

    # модуль по всіх 20 каналах
    mod_all = ecg_module_all_channels(raw_data)
    plt.figure(figsize=(12, 3.2))
    plt.plot(t, mod_all, linewidth=0.9)
    plt.xlabel("t, s")
    plt.ylabel("||x(t)||₂")
    plt.title(f"{fname} — Euclidean norm across all {n_channels} channels")
    mod_base64 = _fig_to_base64()

    summary_html = (
        "<h2>Зведені графіки</h2>"
        f'<img alt="firstN" src="data:image/png;base64,{firstN_base64}"/>'
        "<br/>"
        f'<img alt="mod_all" src="data:image/png;base64,{mod_base64}"/>'
    )

    html = html_template.format(content=all_reports + dataset_html + summary_html)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"OK: {OUT_HTML} згенеровано; також збережено {fname.replace('.txt','_zscore.txt')}")




