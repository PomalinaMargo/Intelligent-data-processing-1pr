import numpy as np
from pathlib import Path
from scipy.stats import f_oneway, f as f_dist

DATA_PATH = Path(__file__).parent / "A12.txt"
raw = np.loadtxt(DATA_PATH, delimiter=",")

def to_CxN(arr: np.ndarray) -> np.ndarray:
    """Повертає масив форми (C, N): канали в рядках, час у стовпцях."""
    arr = np.atleast_2d(arr)
    r, c = arr.shape
    return arr if r <= c else arr.T

raw_data = to_CxN(raw)  # (C, N)
C, N = raw_data.shape
if C != 12:
    if raw_data.T.shape[0] == 12:
        raw_data = raw_data.T
        C, N = raw_data.shape
    else:
        raise ValueError(f"Очікується 12 каналів (рядків), а маємо {C}. Перевір формат A12.txt.")

#  Однофакторний ANOVA (f_oneway)
def analyze_single_factor_from_task1(raw_data, alpha=0.05):
    """Однофакторний ANOVA між 12 каналами через scipy.stats.f_oneway."""
    C, _ = raw_data.shape
    assert C == 12, f"Очікується 12 каналів, але отримано {C}"
    groups = [raw_data[i, :] for i in range(C)]
    F, p = f_oneway(*groups)

    print("\nОднофакторний ANOVA (між каналами)")
    print(f"F = {F:.6f}, p = {p:.6g}")
    if p < alpha:
        print("=> Відмінності між середніми каналів статистично значущі (H0 відхиляємо).")
    else:
        print("=> Немає підстав відхиляти H0 — канали мають схожі середні.")
    return F, p

#  Двофакторний ANOVA
def analyze_two_factor_via_Q_formulas(raw_data, m=5, alpha=0.05):

    C, N = raw_data.shape
    assert C == 12, f"Очікується 12 каналів, але отримано {C}"

    # Розбиваємо час на m блоків однакової довжини; відтинаємо хвіст
    n = N // m
    if n < 2:
        raise ValueError(f"Замало точок у блоці: N={N}, m={m} ⇒ n={n}. Зменш m або візьми довший запис.")
    N_used = m * n

    # X: (m, k, n) = (A рівні, B рівні, повтори)
    X = raw_data[:, :N_used].reshape(C, m, n).transpose(1, 0, 2)
    mA, kB, n_rep = X.shape   # очікуємо kB = 12, n_rep = n

    # Середні по клітинках x̄_{ij}
    cell_means = X.mean(axis=2)     # (m, k)
    # Суми по стовпчиках/рядках (X_i та X_j у методичці)
    Xi = np.sum(cell_means, axis=1) # (m,) суми по j — рівні A
    Xj = np.sum(cell_means, axis=0) # (k,) суми по i — рівні B

    # Формули Q1..Q4
    Q1 = np.sum(cell_means ** 2)
    Q2 = np.sum(Xi ** 2) / mA
    Q3 = np.sum(Xj ** 2) / kB
    Q4 = (np.sum(cell_means) ** 2) / (mA * kB)

    # Оцінки дисперсій ─
    S0_sq = (Q1 + Q4 - Q2 - Q3) / ((kB - 1) * (mA - 1))  # залишкова без взаємодії
    SA_sq = (Q2 - Q4) / (kB - 1)                         # фактор A
    SB_sq = (Q3 - Q4) / (mA - 1)                         # фактор B

    # F-критерії для незалежних факторів
    F_A = SA_sq / S0_sq
    F_B = SB_sq / S0_sq
    # Ступені вільності як на слайді:
    df1_A, df2_A = (kB - 1), (kB - 1) * (mA - 1)
    df1_B, df2_B = (mA - 1), (kB - 1) * (mA - 1)
    p_A = f_dist.sf(F_A, df1_A, df2_A)
    p_B = f_dist.sf(F_B, df1_B, df2_B)

    # Взаємодія (залежні фактори) через Q5 та S_AB^2
    # Q5 = (1/n) * sum_{i,j,r} x_{ijr}^2
    Q5 = (1.0 / n_rep) * np.sum(X ** 2)
    S_AB_sq = (Q5 - n_rep * Q1) / (mA * kB * (n_rep - 1))  # за формулою на слайді
    # Критерій: n * S_AB^2 / S0^2 ~ F(f1, f2)
    F_AB_via_Q = (n_rep * S_AB_sq) / S0_sq
    df1_AB, df2_AB = (kB - 1) * (mA - 1), (mA * kB) * (n_rep - 1)
    p_AB = f_dist.sf(F_AB_via_Q, df1_AB, df2_AB)


    print(f"\nДвофакторний ANOVA : m={mA} блоків часу, k={kB} каналів, n={n_rep} повторів")
    print("Q1={:.6f}, Q2={:.6f}, Q3={:.6f}, Q4={:.6f}".format(Q1, Q2, Q3, Q4))
    print("Оцінки дисперсій:")
    print("  S0^2={:.6f}  SA^2={:.6f}  SB^2={:.6f}".format(S0_sq, SA_sq, SB_sq))
    print("F-тести для незалежних факторів:")
    print(f"  F_A = SA^2/S0^2 = {F_A:.6f}  (df=({df1_A},{df2_A})),  p_A = {p_A:.6g}")
    print(f"  F_B = SB^2/S0^2 = {F_B:.6f}  (df=({df1_B},{df2_B})),  p_B = {p_B:.6g}")
    print("Перевірка взаємодії (залежні фактори):")
    print(f"  Q5={Q5:.6f},  S_AB^2={S_AB_sq:.6f}")
    print(f"  F_AB = n·S_AB^2 / S0^2 = {F_AB_via_Q:.6f}  (df=({df1_AB},{df2_AB})),  p_AB = {p_AB:.6g}")

    def verdict(p): return "значущий (H0 відхиляємо)" if p < alpha else "незначущий (H0 приймаємо)"
    print("\nВисновки (α = {:.2f}):".format(alpha))
    print(f"  Фактор A: {verdict(p_A)}")
    print(f"  Фактор B: {verdict(p_B)}")
    print(f"  Взаємодія A×B: {verdict(p_AB)}")

    return {
        # Q-величини
        "Q1": Q1, "Q2": Q2, "Q3": Q3, "Q4": Q4, "Q5": Q5,
        # Оцінки дисперсій
        "S0_sq": S0_sq, "SA_sq": SA_sq, "SB_sq": SB_sq, "SAB_sq": S_AB_sq,
        # F та p
        "F_A": F_A, "F_B": F_B, "F_AB": F_AB_via_Q,
        "p_A": p_A, "p_B": p_B, "p_AB": p_AB,
        # Ступені вільності
        "df_A": (df1_A, df2_A), "df_B": (df1_B, df2_B), "df_AB": (df1_AB, df2_AB),
        # Розмірності
        "m": mA, "k": kB, "n": n_rep
    }


if __name__ == "__main__":
    print(f"Дані: C={C} каналів, N={N} відліків")
    analyze_single_factor_from_task1(raw_data, alpha=0.05)
    analyze_two_factor_via_Q_formulas(raw_data, m=5, alpha=0.05)
