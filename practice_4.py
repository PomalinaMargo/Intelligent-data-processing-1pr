
import os
import numpy as np

DATA_PATH = "A12.txt"   # змінюй за потреби
DELIMITER = None        # None = будь-які пробіли; або "," для CSV

def load_raw_data(path: str = DATA_PATH, delimiter=DELIMITER) -> np.ndarray:
    """
    Зчитує дані з текстового файлу в numpy-масив.
    Повертає масив форми (N, m), тобто спостереження-рядки, ознаки-стовпці.
    Автоматично транспонує, якщо вхід мав форму (m, N) з m ≤ 64.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Не знайдено файл '{path}'. Зміни DATA_PATH або поклади файл поруч зі скриптом."
        )

    try:
        X = np.loadtxt(path, delimiter=delimiter)
    except Exception:
        # якщо в файлі змішані роздільники — спробуємо ще раз, даючи шанс комам
        X = np.loadtxt(path, delimiter=",")

    X = np.atleast_2d(X)
    r, c = X.shape

    # Якщо рядків мало (каналів ≤ 64), а стовпців значно більше — вважаємо, що канали по рядках.
    # Нам потрібен формат (N, m), тобто транспонуємо (C, N) -> (N, C)
    if r <= 64 and c > r:
        X = X.T  # тепер (N, m)
    # Інакше припускаємо, що вже (N, m)

    return X


def normalize_columns(X: np.ndarray) -> np.ndarray:
    """Крок 1. Нормалізуємо кожну ознаку: нульове середнє та σ=1."""
    X = np.asarray(X)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0, ddof=0)
    sigma = np.where(sigma == 0, 1.0, sigma)  # захист від ділення на 0
    return (X - mu) / sigma


def corr_matrix(Xz: np.ndarray) -> np.ndarray:
    """Крок 2. Кореляційна матриця (m×m) для нормалізованих даних."""
    C = np.corrcoef(Xz, rowvar=False)  # змінні по стовпцях
    return np.clip(C, -1.0, 1.0)


def pick_four_vars_by_abs_corr(C: np.ndarray, k: int = 4) -> list[int]:
    """
    Крок 3. Обираємо k ознак, що утворюють множину з найбільшими |r|.
    Беремо пари з верхнього трикутника, сортуємо за |r|, збираємо індекси.
    """
    m = C.shape[0]
    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            pairs.append((abs(C[i, j]), i, j))
    pairs.sort(reverse=True)

    chosen = set()
    for _, i, j in pairs:
        chosen.add(i)
        chosen.add(j)
        if len(chosen) >= k:
            break

    if len(chosen) < k:
        # добір за найбільш пов’язаними рядками (підстраховка)
        score = np.nan_to_num(np.max(np.abs(C - np.eye(m)), axis=1))
        for idx in np.argsort(-score):
            chosen.add(int(idx))
            if len(chosen) >= k:
                break

    return sorted(list(chosen))[:k]


def partial_corr_pair_given_set(C: np.ndarray, x: int, y: int, Z) -> float:

    Z = [] if Z is None else list(Z)
    if len(Z) == 0:
        return float(C[x, y])

    def _safe_div(num, den, eps=1e-12):
        den = den if abs(den) > eps else (eps if den == 0 else np.sign(den) * eps)
        return num / den

    if len(Z) == 1:
        z = Z[0]
        num = C[x, y] - C[x, z] * C[y, z]
        den = np.sqrt(max(0.0, (1 - C[x, z] ** 2)) * max(0.0, (1 - C[y, z] ** 2)))
        return float(_safe_div(num, den))

    # |Z| >= 2: r_{xy·Z} = -P_xy / sqrt(P_xx P_yy), де P = pinv(S), S — підматриця кореляцій
    idx = [x, y] + Z
    S = C[np.ix_(idx, idx)]
    P = np.linalg.pinv(S)
    num = -P[0, 1]
    den = np.sqrt(max(0.0, P[0, 0] * P[1, 1]))
    return float(_safe_div(num, den))


def multiple_corr_two_factors(C: np.ndarray, a: int, b: int, c: int) -> float:
    """Крок 6. r_{a|bc} = sqrt( (r_ab^2 + r_ac^2 - 2 r_ab r_ac r_bc) / (1 - r_bc^2) )."""
    r_ab, r_ac, r_bc = C[a, b], C[a, c], C[b, c]
    num = r_ab ** 2 + r_ac ** 2 - 2 * r_ab * r_ac * r_bc
    den = max(0.0, 1 - r_bc ** 2)
    return float(np.sqrt(max(0.0, num / den)) if den > 0 else 1.0)


def multiple_corr_three_factors(C: np.ndarray, a: int, b: int, c: int, d: int) -> float:
    """Крок 7. R_{a|bcd} = sqrt( 1 - (1 - r_ab^2)*(1 - r_{ac·b}^2)*(1 - r_{ad·bc}^2) )."""
    r_ab = C[a, b]
    r_ac_b = partial_corr_pair_given_set(C, a, c, [b])
    r_ad_bc = partial_corr_pair_given_set(C, a, d, [b, c])
    val = 1.0 - (1.0 - r_ab ** 2) * (1.0 - r_ac_b ** 2) * (1.0 - r_ad_bc ** 2)
    return float(np.sqrt(max(0.0, val)))


def describe_strength(r: float) -> str:
    """Груба вербальна інтерпретація сили зв’язку."""
    ar = abs(r)
    if ar < 0.2:
        return "дуже слабкий"
    if ar < 0.4:
        return "слабкий"
    if ar < 0.6:
        return "помірний"
    if ar < 0.8:
        return "сильний"
    return "дуже сильний"


if __name__ == "__main__":
    # Крок 1–2
    X = load_raw_data()
    Xz = normalize_columns(X)
    C = corr_matrix(Xz)

    # Крок 3: оберемо 4 індекси (a,b,c,d)
    a, b, c, d = pick_four_vars_by_abs_corr(C, k=4)
    print(f"Обрані індекси ознак (a,b,c,d): {a}, {b}, {c}, {d}")

    # Крок 4–5: часткові кореляції
    rab_c = partial_corr_pair_given_set(C, a, b, [c])
    rab_d = partial_corr_pair_given_set(C, a, b, [d])
    rac_d = partial_corr_pair_given_set(C, a, c, [d])
    rad_c = partial_corr_pair_given_set(C, a, d, [c])

    print("\nЧАСТКОВІ КОРЕЛЯЦІЇ (Крок 5):")
    print(f"r(a,b | c) = {rab_c:.6f}  → {describe_strength(rab_c)}")
    print(f"r(a,b | d) = {rab_d:.6f}  → {describe_strength(rab_d)}")
    print(f"r(a,c | d) = {rac_d:.6f}  → {describe_strength(rac_d)}")
    print(f"r(a,d | c) = {rad_c:.6f}  → {describe_strength(rad_c)}")

    # Крок 6: множинна для a|bc
    r_a_bc = multiple_corr_two_factors(C, a, b, c)
    print("\nМНОЖИННА КОРЕЛЯЦІЯ (Крок 6):")
    print(f"r(a | b,c) = {r_a_bc:.6f}  → {describe_strength(r_a_bc)}")

    # Крок 7: множинна для a|bcd
    R_a_bcd = multiple_corr_three_factors(C, a, b, c, d)
    print("\nМНОЖИННА КОРЕЛЯЦІЯ (Крок 7):")
    print(f"R(a | b,c,d) = {R_a_bcd:.6f}  → {describe_strength(R_a_bcd)}")

    # Крок 8: ескіз висновків: «майже незалежний» параметр за мінімальною середньою |r|
    with np.errstate(invalid="ignore"):
        A = np.abs(C).copy()
        np.fill_diagonal(A, np.nan)
        mean_abs_r = np.nanmean(A, axis=1)
    candidate = int(np.nanargmin(mean_abs_r))


