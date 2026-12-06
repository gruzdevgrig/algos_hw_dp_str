import time
import tracemalloc
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import curve_fit
import streamlit as st

''' ==========================================
поиск подстрок
 =========================================='''

def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """
    Наивный поиск всех вхождений pattern в text (включая перекрывающиеся).
    Возвращает: (список_индексов_начала_вхождений, число_сравнений_символов)
    Временная сложность: O(N * M) в худшем случае, O(N) в среднем на большом алфавите.
    Пространственная сложность: O(1) доп. памяти (без учёта списка ответа).
    """
    if not pattern:
        return [], 0
    n, m = len(text), len(pattern)
    if m > n:
        return [], 0

    occurrences: list[int] = []
    comparisons = 0

    for i in range(n - m + 1):
        match = True
        for j in range(m):
            comparisons += 1
            if text[i + j] != pattern[j]:
                match = False
                break
        if match:
            occurrences.append(i)

    return occurrences, comparisons


def compute_prefix_function(pattern: str) -> tuple[list[int], int]:
    """
    Вычисление префикс-функции (pi-массива) для образца pattern.
    Возвращает: (массив_префикс_функции, число_сравнений_символов)
    Временная сложность: O(M).
    Пространственная сложность: O(M).
    """
    m = len(pattern)
    pi = [0] * m
    comparisons = 0
    j = 0

    for i in range(1, m):
        while j > 0:
            comparisons += 1
            if pattern[i] != pattern[j]:
                j = pi[j - 1]
            else:
                break
        comparisons += 1
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j

    return pi, comparisons


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """
    Алгоритм Кнута–Морриса–Пратта (КМП) для поиска всех вхождений pattern в text.
    Возвращает: (список_индексов_начала_вхождений, число_сравнений_символов)
    Временная сложность: O(N + M) в любом случае.
    Пространственная сложность: O(M) для хранения префикс-функции.
    """
    if not pattern:
        return [], 0
    n, m = len(text), len(pattern)
    if m > n:
        return [], 0

    pi, comparisons = compute_prefix_function(pattern)
    occurrences: list[int] = []
    j = 0

    for i in range(n):
        while j > 0:
            comparisons += 1
            if text[i] != pattern[j]:
                j = pi[j - 1]
            else:
                break
        comparisons += 1
        if text[i] == pattern[j]:
            j += 1

        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1]

    return occurrences, comparisons


def python_find_all(text: str, pattern: str) -> tuple[list[int], int]:
    """
    Эталонный поиск всех вхождений pattern в text через встроенный C-метод str.find().
    Возвращает: (список_индексов_начала_вхождений, 0)
    Временная сложность: O(N * M) в худшем случае, O(N) в среднем.
    Пространственная сложность: O(1) доп. памяти (без учёта списка ответа).
    """
    if not pattern:
        return [], 0
    occurrences: list[int] = []
    start = 0
    while True:
        idx = text.find(pattern, start)
        if idx == -1:
            break
        occurrences.append(idx)
        start = idx + 1
    return occurrences, 0
'''==========================================
LCS
=========================================='''

def lcs_recursive(seq1: str, seq2: str) -> tuple[int, str, int]:
    """
    Наивный рекурсивный поиск длины наибольшей общей подпоследовательности (без кэширования).
    Возвращает: (длина_НОП, пустая_строка, число_рекурсивных_вызовов)
    Временная сложность: O(2^(N + M)).
    Пространственная сложность: O(N + M) по глубине стека вызовов.
    """
    ops_count = 0

    def _solve(i: int, j: int) -> int:
        nonlocal ops_count
        ops_count += 1
        if i == 0 or j == 0:
            return 0
        if seq1[i - 1] == seq2[j - 1]:
            return 1 + _solve(i - 1, j - 1)
        return max(_solve(i - 1, j), _solve(i, j - 1))

    length = _solve(len(seq1), len(seq2))
    return length, "", ops_count


def lcs_dp_2d(seq1: str, seq2: str) -> tuple[int, str, int]:
    """
    Классическое табличное 2D-ДП для поиска НОП с восстановлением самой подпоследовательности.
    Возвращает: (длина_НОП, восстановленная_НОП, число_вычисленных_ячеек)
    Временная сложность: O(N * M).
    Пространственная сложность: O(N * M).
    """
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ops_count = 0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            ops_count += 1
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    res: list[str] = []
    i, j = n, m
    while i > 0 and j > 0:
        if seq1[i - 1] == seq2[j - 1]:
            res.append(seq1[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1

    res.reverse()
    return dp[n][m], "".join(res), ops_count


def lcs_dp_compressed(seq1: str, seq2: str) -> tuple[int, str, int]:
    """
    Оптимизированное по памяти 2D-ДП для поиска длины НОП (с использованием двух строк).
    Возвращает: (длина_НОП, пустая_строка, число_вычисленных_ячеек)
    Временная сложность: O(N * M).
    Пространственная сложность: O(min(N, M)).
    """
    if len(seq1) < len(seq2):
        seq1, seq2 = seq2, seq1

    n, m = len(seq1), len(seq2)
    prev = [0] * (m + 1)
    curr = [0] * (m + 1)
    ops_count = 0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            ops_count += 1
            if seq1[i - 1] == seq2[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, [0] * (m + 1)

    return prev[m], "", ops_count


''' ==========================================
Генерация данных
 =========================================='''

def generate_string_data(n: int, m: int, case_type: str, seed: int = 42) -> tuple[str, str]:
    """
    Генерирует пары (text, pattern) для 5 сценариев из ТЗ.
    Возвращает: (сгенерированный_текст, сгенерированный_паттерн)
    """
    rng = np.random.default_rng(seed)

    if case_type == "1. Случайный текст (латиница a-z)":
        alphabet = list("abcdefghijklmnopqrstuvwxyz")
        text = "".join(rng.choice(alphabet, size=n))
        pattern = "".join(rng.choice(alphabet, size=m))
        return text, pattern

    elif case_type == "2. ДНК-последовательность ({A, C, G, T})":
        alphabet = ["A", "C", "G", "T"]
        text = "".join(rng.choice(alphabet, size=n))
        pattern = "".join(rng.choice(alphabet, size=m))
        return text, pattern

    elif case_type == "3. Вырожденный случай (Worst Case A...AB)":
        text = "A" * (n - 1) + "B"
        pattern = "A" * (m - 1) + "B"
        return text, pattern

    elif case_type == "4. Частые перекрывающиеся вхождения":
        base = "AT"
        pattern = (base * (m // 2 + 1))[:m]
        repeats = max(1, n // max(1, m - 2))
        text = (pattern[:-2] * repeats + "G")[:n]
        return text, pattern

    elif case_type == "5. Ложные префиксы (паттерн отсутствует)":
        half = max(1, m // 2)
        prefix = "".join(rng.choice(["A", "C", "G"], size=half))
        suffix = "T" * (m - half)
        pattern = prefix + suffix
        block = prefix + "A"
        text = (block * (n // len(block) + 1))[:n]
        return text, pattern

    return "", ""


def generate_dp_data(length: int, mode: str, seed: int = 42) -> tuple[str, str]:
    """
    Генерирует пары ДНК-последовательностей длины length для 2D-ДП.
    Возвращает: (последовательность_1, последовательность_2)
    """
    rng = np.random.default_rng(seed)
    alphabet = ["A", "C", "G", "T"]
    seq1 = "".join(rng.choice(alphabet, size=length))

    if mode == "1. Независимые случайные ДНК":
        seq2 = "".join(rng.choice(alphabet, size=length))
        return seq1, seq2

    elif mode == "2. Мутировавшие копии (10% мутаций)":
        seq_list = list(seq1)
        num_mutations = max(1, int(length * 0.10))
        for _ in range(num_mutations):
            if not seq_list:
                break
            op = rng.choice(["sub", "ins", "del"])
            idx = int(rng.integers(0, len(seq_list)))
            if op == "sub":
                seq_list[idx] = rng.choice([c for c in alphabet if c != seq_list[idx]])
            elif op == "ins":
                seq_list.insert(idx, str(rng.choice(alphabet)))
            elif op == "del" and len(seq_list) > 1:
                seq_list.pop(idx)
        return seq1, "".join(seq_list[:length])

    return seq1, seq1
''' ==========================================
стримлит
 =========================================='''

st.set_page_config(page_title="ИДЗ №2: Строки и 2D-ДП (LCS)", layout="wide")
st.title("🧬 ИДЗ №2: Поиск паттернов (КМП) и сравнение последовательностей (LCS)")

tab1, tab2, tab3 = st.tabs([
    "🔍 Часть 1: Поиск подстроки (КМП vs Наивный)",
    "📊 Часть 2: 2D-ДП (LCS: Рекурсия vs Таблица vs Сжатие)",
    "🔬 Интерактивный визуализатор шагов"
])

''' ------------------------------------------
поиск подстроки
 ------------------------------------------'''
with tab1:
    st.subheader("Эмпирический анализ алгоритмов поиска подстроки")
    col_cfg, col_main = st.columns([1, 3])

    with col_cfg:
        str_algos = {
            "Naive Search O(N·M)": naive_search,
            "KMP Search O(N+M)": kmp_search,
            "Python str.find() [C]": python_find_all
        }
        sel_str_algos = st.multiselect(
            "Алгоритмы поиска:",
            list(str_algos.keys()),
            default=["Naive Search O(N·M)", "KMP Search O(N+M)", "Python str.find() [C]"]
        )
        str_case = st.selectbox(
            "Тип входных данных:",
            [
                "1. Случайный текст (латиница a-z)",
                "2. ДНК-последовательность ({A, C, G, T})",
                "3. Вырожденный случай (Worst Case A...AB)",
                "4. Частые перекрывающиеся вхождения",
                "5. Ложные префиксы (паттерн отсутствует)"
            ]
        )
        series_mode = st.radio(
            "Режим эксперимента:",
            ["Серия А: Зависимость от N (при M = 100)", "Серия Б: Зависимость от M (при N = 100 000)"]
        )
        str_repeats = st.slider("Повторов для усреднения:", 3, 10, 5, key="str_rep")
        run_str_btn = st.button("🚀 Запустить бенчмарк строк")

    with col_main:
        if run_str_btn and sel_str_algos:
            is_worst = "Вырожденный" in str_case
            results = []
            prog = st.progress(0)

            if "Серия А" in series_mode:
                x_vals = [1000, 5000, 10000, 20000, 50000, 100000, 300000]
                fixed_m = 100
                total = len(sel_str_algos) * len(x_vals)
                step = 0

                for algo_name in sel_str_algos:
                    func = str_algos[algo_name]
                    for n in x_vals:
                        if "Naive" in algo_name and is_worst and n > 20000:
                            step += 1
                            prog.progress(step / total)
                            continue

                        times, comps = [], 0
                        for r in range(str_repeats):
                            text, pat = generate_string_data(n, fixed_m, str_case, seed=100 + r)
                            t0 = time.perf_counter()
                            _, comps = func(text, pat)
                            t1 = time.perf_counter()
                            times.append((t1 - t0) * 1000)

                        results.append({
                            "Алгоритм": algo_name,
                            "Размер": n,
                            "Время (мс)": np.mean(times),
                            "Отклонение (мс)": np.std(times),
                            "Сравнения": comps
                        })
                        step += 1
                        prog.progress(step / total)

                df_str = pd.DataFrame(results)
                st.dataframe(df_str, use_container_width=True)

                c1, c2 = st.columns(2)
                with c1:
                    fig_lin = go.Figure()
                    for algo in sel_str_algos:
                        sub = df_str[df_str["Алгоритм"] == algo]
                        fig_lin.add_trace(go.Scatter(
                            x=sub["Размер"], y=sub["Время (мс)"],
                            error_y=dict(type="data", array=sub["Отклонение (мс)"], visible=True),
                            mode="lines+markers", name=algo
                        ))
                    fig_lin.update_layout(title="График 1А: Время T(N) (Линейный)",
                                          xaxis_title="Длина текста, N (символов)",
                                          yaxis_title="Время работы, T (мс)")
                    st.plotly_chart(fig_lin, use_container_width=True)

                with c2:
                    fig_log = go.Figure()
                    for algo in sel_str_algos:
                        sub = df_str[(df_str["Алгоритм"] == algo) & (df_str["Время (мс)"] > 0)]
                        fig_log.add_trace(go.Scatter(
                            x=sub["Размер"], y=sub["Время (мс)"],
                            mode="lines+markers", name=algo
                        ))
                    fig_log.update_layout(title="График 1Б: Время T(N) (Log-Log)",
                                          xaxis_title="Длина текста, N (Log)",
                                          yaxis_title="Время работы, T (Log, мс)",
                                          xaxis_type="log", yaxis_type="log")
                    st.plotly_chart(fig_log, use_container_width=True)

                fig_cmp = go.Figure()
                for algo in sel_str_algos:
                    if "Python" in algo:
                        continue
                    sub = df_str[df_str["Алгоритм"] == algo]
                    fig_cmp.add_trace(go.Scatter(
                        x=sub["Размер"], y=sub["Сравнения"],
                        mode="lines+markers", name=algo
                    ))
                x_ref = np.array(x_vals)
                fig_cmp.add_trace(go.Scatter(
                    x=x_ref, y=2 * x_ref + fixed_m,
                    mode="lines", line=dict(dash="dash", color="red"),
                    name="Теор. верхняя граница КМП (2N + M)"
                ))
                fig_cmp.update_layout(title="Число посимвольных сравнений comparisons от N",
                                      xaxis_title="Длина текста, N (символов)",
                                      yaxis_title="Число сравнений")
                st.plotly_chart(fig_cmp, use_container_width=True)

            else:
                m_vals = [10, 50, 100, 300, 1000, 5000]
                fixed_n = 100000
                total = len(sel_str_algos) * len(m_vals)
                step = 0

                for algo_name in sel_str_algos:
                    func = str_algos[algo_name]
                    for m in m_vals:
                        if "Naive" in algo_name and is_worst and m > 300:
                            step += 1
                            prog.progress(step / total)
                            continue

                        times, comps = [], 0
                        for r in range(str_repeats):
                            text, pat = generate_string_data(fixed_n, m, str_case, seed=200 + r)
                            t0 = time.perf_counter()
                            _, comps = func(text, pat)
                            t1 = time.perf_counter()
                            times.append((t1 - t0) * 1000)

                        results.append({
                            "Алгоритм": algo_name,
                            "Длина M": m,
                            "Время (мс)": np.mean(times),
                            "Сравнения": comps
                        })
                        step += 1
                        prog.progress(step / total)

                df_m = pd.DataFrame(results)
                st.dataframe(df_m, use_container_width=True)

                fig_m = go.Figure()
                for algo in sel_str_algos:
                    sub = df_m[df_m["Алгоритм"] == algo]
                    fig_m.add_trace(go.Scatter(
                        x=sub["Длина M"], y=sub["Время (мс)"],
                        mode="lines+markers", name=algo
                    ))
                fig_m.update_layout(title="График 2: Зависимость времени от длины паттерна M (N = 100 000)",
                                    xaxis_title="Длина паттерна, M (символов)",
                                    yaxis_title="Время работы, T (мс)")
                st.plotly_chart(fig_m, use_container_width=True)
'''------------------------------------------
LCS
------------------------------------------'''
with tab2:
    st.subheader("Сравнение 3 реализаций LCS: Экспонента vs Таблица vs Сжатие памяти")
    col_dp_cfg, col_dp_main = st.columns([1, 3])

    with col_dp_cfg:
        dp_mode = st.selectbox(
            "Режим генерации ДНК:",
            ["1. Независимые случайные ДНК", "2. Мутировавшие копии (10% мутаций)"]
        )
        run_rec = st.checkbox("Включить наивную рекурсию (L <= 12)", value=True)
        dp_lengths = st.multiselect(
            "Сетка длин L для табличного и сжатого ДП:",
            [50, 100, 250, 500, 1000, 2000, 3000], 
            default=[50, 100, 250, 500, 1000]
        )
        run_dp_btn = st.button("🚀 Запустить бенчмарк LCS")

    with col_dp_main:
        if run_dp_btn:
            dp_records = []
            prog_dp = st.progress(0)
            rec_lengths = [4, 6, 8, 10, 12] if run_rec else []
            total_dp = len(rec_lengths) + len(dp_lengths) * 2
            step = 0

            # 1. Наивная рекурсия (L <= 12)
            for L in rec_lengths:
                s1, s2 = generate_dp_data(L, dp_mode, seed=42 + L)
                tracemalloc.start()
                t0 = time.perf_counter()
                _, _, ops = lcs_recursive(s1, s2)
                t1 = time.perf_counter()
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                dp_records.append({
                    "Метод": "1. Наивная рекурсия O(2^L)",
                    "L": L,
                    "Время (мс)": (t1 - t0) * 1000,
                    "Пиковая память (КБ)": peak / 1024,
                    "Операции": ops
                })
                step += 1
                prog_dp.progress(step / total_dp)

            # 2. Табличное 2D-ДП и Сжатое ДП
            dp_methods = [
                ("2. Табличное 2D-ДП O(L²)", lcs_dp_2d),
                ("3. Сжатое ДП O(L) памяти", lcs_dp_compressed)
            ]

            for m_name, m_func in dp_methods:
                for L in dp_lengths:
                    s1, s2 = generate_dp_data(L, dp_mode, seed=99 + L)
                    tracemalloc.start()
                    t0 = time.perf_counter()
                    _, _, ops = m_func(s1, s2)
                    t1 = time.perf_counter()
                    _, peak = tracemalloc.get_traced_memory()
                    tracemalloc.stop()

                    dp_records.append({
                        "Метод": m_name,
                        "L": L,
                        "Время (мс)": (t1 - t0) * 1000,
                        "Пиковая память (КБ)": peak / 1024,
                        "Операции": ops
                    })
                    step += 1
                    prog_dp.progress(step / total_dp)

            df_dp = pd.DataFrame(dp_records)
            st.dataframe(df_dp, use_container_width=True)

            # График 3: Время в полулогарифмическом масштабе + Fitting
            fig_dp_time = go.Figure()
            for m_name in df_dp["Метод"].unique():
                sub = df_dp[df_dp["Метод"] == m_name]
                fig_dp_time.add_trace(go.Scatter(
                    x=sub["L"], y=sub["Время (мс)"],
                    mode="lines+markers", name=m_name
                ))

            sub_tab = df_dp[df_dp["Метод"] == "2. Табличное 2D-ДП O(L²)"]
            if len(sub_tab) >= 2:
                try:
                    popt, _ = curve_fit(lambda x, c: c * x**2, sub_tab["L"].values, sub_tab["Время (мс)"].values)
                    x_grid = np.linspace(sub_tab["L"].min(), sub_tab["L"].max(), 50)
                    fig_dp_time.add_trace(go.Scatter(
                        x=x_grid, y=popt[0] * x_grid**2,
                        mode="lines", line=dict(dash="dash"),
                        name=f"Fit: {popt[0]:.2e} · L²"
                    ))
                except Exception:
                    pass

            sub_rec = df_dp[df_dp["Метод"] == "1. Наивная рекурсия O(2^L)"]
            if len(sub_rec) >= 2:
                try:
                    popt_r, _ = curve_fit(lambda x, c0, a: c0 * (a ** x), sub_rec["L"].values, sub_rec["Время (мс)"].values, p0=[1e-4, 2.0])
                    x_r = np.linspace(sub_rec["L"].min(), sub_rec["L"].max(), 30)
                    fig_dp_time.add_trace(go.Scatter(
                        x=x_r, y=popt_r[0] * (popt_r[1] ** x_r),
                        mode="lines", line=dict(dash="dot"),
                        name=f"Fit рекурсии: {popt_r[0]:.2e} · {popt_r[1]:.2f}^L"
                    ))
                except Exception:
                    pass

            fig_dp_time.update_layout(
                title="График 3: Время T(L) в полулогарифмическом масштабе + Fitting",
                xaxis_title="Длина последовательности, L (символов)",
                yaxis_title="Время выполнения, T (мс, Log)",
                yaxis_type="log"
            )
            st.plotly_chart(fig_dp_time, use_container_width=True)

            # График 4: Профилирование памяти (tracemalloc)
            fig_mem = go.Figure()
            for m_name in ["2. Табличное 2D-ДП O(L²)", "3. Сжатое ДП O(L) памяти"]:
                sub = df_dp[(df_dp["Метод"] == m_name) & (df_dp["Пиковая память (КБ)"] > 0)]
                if not sub.empty:
                    fig_mem.add_trace(go.Scatter(
                        x=sub["L"], y=sub["Пиковая память (КБ)"],
                        mode="lines+markers", name=m_name
                    ))
            fig_mem.update_layout(
                title="График 4: Профилирование пиковой памяти (tracemalloc, Log-Log)",
                xaxis_title="Длина последовательности, L (Log)",
                yaxis_title="Пиковая память, M_peak (КБ, Log)",
                xaxis_type="log", yaxis_type="log"
            )
            st.plotly_chart(fig_mem, use_container_width=True)

''' ------------------------------------------
визуал 
------------------------------------------'''
with tab3:
    st.subheader("Пошаговая визуализация КМП и таблицы 2D-ДП для LCS")
    vis_col1, vis_col2 = st.columns(2)

    with vis_col1:
        st.markdown("### 1. Визуализация префикс-функции и КМП")
        v_text = st.text_input("Текст (N <= 30):", value="ababcabcabababd", max_chars=30)
        v_pat = st.text_input("Паттерн (M <= 10):", value="ababd", max_chars=10)

        if v_pat:
            pi_arr, _ = compute_prefix_function(v_pat)
            occ, total_cmp = kmp_search(v_text, v_pat)
            st.write(f"**Префикс-функция π для `{v_pat}`:** `{pi_arr}`")
            st.write(f"**Найденные индексы вхождений:** `{occ}` (всего сравнений: **{total_cmp}**)")

            pi_df = pd.DataFrame([list(v_pat), pi_arr], index=["Символ", "π[i]"])
            st.dataframe(pi_df, use_container_width=True)

    with vis_col2:
        st.markdown("### 2. Тепловая карта 2D-ДП и путь восстановления LCS")
        s1_vis = st.text_input("Последовательность 1 (L <= 12):", value="ABCBDAB", max_chars=12)
        s2_vis = st.text_input("Последовательность 2 (L <= 12):", value="BDCABA", max_chars=12)

        if s1_vis and s2_vis:
            lcs_len, lcs_str, ops_v = lcs_dp_2d(s1_vis, s2_vis)
            st.success(f"**Длина НОП:** {lcs_len} | **Сама НОП:** `{lcs_str}` | **Ячеек вычислено:** {ops_v}")

            n_v, m_v = len(s1_vis), len(s2_vis)
            dp_mat = [[0] * (m_v + 1) for _ in range(n_v + 1)]
            for r in range(1, n_v + 1):
                for c in range(1, m_v + 1):
                    if s1_vis[r - 1] == s2_vis[c - 1]:
                        dp_mat[r][c] = dp_mat[r - 1][c - 1] + 1
                    else:
                        dp_mat[r][c] = max(dp_mat[r - 1][c], dp_mat[r][c - 1])

            path_set = set()
            r, c = n_v, m_v
            while r > 0 and c > 0:
                path_set.add((r, c))
                if s1_vis[r - 1] == s2_vis[c - 1]:
                    r -= 1
                    c -= 1
                elif dp_mat[r - 1][c] >= dp_mat[r][c - 1]:
                    r -= 1
                else:
                    c -= 1

            row_labels = ["Ø"] + list(s1_vis)
            col_labels = ["Ø"] + list(s2_vis)

            text_annotations = []
            for r in range(n_v + 1):
                row_txt = []
                for c in range(m_v + 1):
                    val = str(dp_mat[r][c])
                    if (r, c) in path_set:
                        val = f"[{val}]"
                    row_txt.append(val)
                text_annotations.append(row_txt)

            fig_heat = go.Figure(data=go.Heatmap(
                z=dp_mat,
                x=[f"{c}_{ch}" for c, ch in enumerate(col_labels)],
                y=[f"{r}_{ch}" for r, ch in enumerate(row_labels)],
                text=text_annotations,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False
            ))
            fig_heat.update_layout(
                title="Таблица DP (в квадратных скобках [ ] — путь traceback)",
                yaxis=dict(autorange="reversed"),
                height=380
            )
            st.plotly_chart(fig_heat, use_container_width=True)
