from typing import List, Tuple
from models import ObjectiveFunction, Constraint

EPS = 1e-9

def fix_basis(var_names: List[str],
              tableau: List[List[float]],
              basis_names: List[str]) -> Tuple[List[str], List[List[float]], List[str]]:
    """
    Приводит строки с '?k' в допустимый базис.
    Делает по каждой такой строке элементарные преобразования строк
    (нормализация pivot-столбца и зануление в остальных строках).

    ВАЖНО:
    - Работает только с ограничениями (tableau[1:], без строки C).
    - Строку C (tableau[0]) не трогаем.
    - Столбец 'b' — последний столбец.

    Возвращает обновлённые (var_names, tableau, basis_names).
    """
    num_rows_total = len(tableau)  # включая C
    num_rows_constraints = num_rows_total - 1
    num_cols_with_b = len(tableau[0])  # включая b
    num_cols = num_cols_with_b - 1  # только переменные x*

    # 1. какие переменные уже в базе (типа 'x5', 'x6'), без ?k
    used_basis_vars = set(
        name for name in basis_names
        if not name.startswith("?")
    )

    # 2. идём по каждой строке-ограничению
    for row_i in range(num_rows_constraints):
        if not basis_names[row_i].startswith("?"):
            # тут уже нормальный базис (x5, x6, ...)
            continue

        # нужно подобрать pivot-столбец
        pivot_col = None
        for j in range(num_cols):  # по всем переменным x*
            candidate_var = var_names[j]
            if candidate_var in used_basis_vars:
                continue  # эта переменная уже чья-то базисная
            val = tableau[row_i + 1][j]  # значение в этой строке
            if abs(val) > 1e-9:
                pivot_col = j
                break

        if pivot_col is None:
            # не нашли кандидата для этой строки -> оставить ?k как есть
            # (в нормальном алгоритме тут бы пришлось вводить искусственную переменную,
            # но ты пока этого не просил)
            continue

        # 3. нормализуем строку row_i по pivot_col
        pivot_val = tableau[row_i + 1][pivot_col]
        if abs(pivot_val) < 1e-12:
            continue  # защитка от деления на 0

        for c in range(num_cols_with_b):
            tableau[row_i + 1][c] /= pivot_val

        # теперь в этой строке pivot_col == 1

        # 4. обнулим pivot_col в других строках ограничений
        for other_row_i in range(num_rows_constraints):
            if other_row_i == row_i:
                continue
            factor = tableau[other_row_i + 1][pivot_col]
            if abs(factor) < 1e-12:
                continue
            for c in range(num_cols_with_b):
                tableau[other_row_i + 1][c] -= factor * tableau[row_i + 1][c]

        # (по методичке часто НЕ трогают строку C на этом шаге —
        # мы тоже не трогаем. Корректировку строки C будем делать на фазе симплекса)

        # 5. обновляем имя базиса
        basis_names[row_i] = var_names[pivot_col]
        used_basis_vars.add(var_names[pivot_col])

    return var_names, tableau, basis_names

def build_initial_tableau(obj: ObjectiveFunction, cons: List[Constraint]):
    """
    Строит стартовую симплекс-таблицу в учебном формате:
    - переменные называются x1, x2, ..., xk (включая добавленные)
    - для ограничения <= добавляем +1 (новую переменную)
    - для ограничения >= добавляем -1 (новую переменную), затем умножаем ВЕСЬ ряд на -1
      (это нужно чтобы получить вид как в примере: ... +1 у новой переменной и отрицательный RHS)
    - для ограничения = не добавляем переменных

    Возвращает:
        var_names      -> ['x1','x2',...,'xk']
        tableau        -> список строк чисел: [C-строка, затем ограничения], каждая со столбцом b в конце
        basis_names    -> имена переменных базиса для каждой строки ограничения ('x5' или '?1' и т.д.)
    """
    # 1. базовые переменные решения (x1..xn)
    n_original = len(obj.expression.coefficients)
    var_names = [f"x{i + 1}" for i in range(n_original)]

    # 2. подготовим коэффициенты ограничений и правые части
    constraints_coeffs = [c.coefficients[:] for c in cons]  # копия списков
    rhs_values = [c.rhs for c in cons]

    # 3. добавляем дополнительные переменные в зависимости от типа ограничения
    for row_idx, c in enumerate(cons):
        relation = c.relation  # '<=', '>=', '='

        if relation == "<=":
            # добавляем новую переменную x_k c коэффициентом +1 в этой строке
            new_col = [0.0] * len(cons)
            new_col[row_idx] = 1.0

            var_names.append(f"x{len(var_names) + 1}")

            # проталкиваем столбец ко всем строкам
            for ridx in range(len(cons)):
                constraints_coeffs[ridx].append(new_col[ridx])

        elif relation == ">=":
            # добавляем новую переменную x_k с коэффициентом -1 в этой строке
            new_col = [0.0] * len(cons)
            new_col[row_idx] = -1.0

            var_names.append(f"x{len(var_names) + 1}")

            for ridx in range(len(cons)):
                constraints_coeffs[ridx].append(new_col[ridx])

            # а ТЕПЕРЬ ВАЖНО:
            # умножаем ВСЮ строку на -1 (включая RHS), чтобы получить вид как в твоей таблице
            constraints_coeffs[row_idx] = [-val for val in constraints_coeffs[row_idx]]
            rhs_values[row_idx] = -rhs_values[row_idx]

        else:  # relation == "="
            # ничего не добавляем
            pass

    total_vars = len(var_names)

    # 4. строка C (коэффициенты целевой функции)
    #    просто подставляем коэффициенты исходной цели,
    #    для добавленных переменных коэффициент = 0.
    c_row = [0.0] * total_vars
    for j, coeff in enumerate(obj.expression.coefficients):
        c_row[j] = coeff
    c_row_with_b = c_row + [0.0]  # в столбце b для строки C стоит 0

    # 5. строки ограничений
    table_rows = []
    for i in range(len(cons)):
        row = constraints_coeffs[i][:]

        # если вдруг строка короче (на всякий случай добить нулями)
        while len(row) < total_vars:
            row.append(0.0)

        row_with_b = row + [rhs_values[i]]
        table_rows.append(row_with_b)

    # полная таблица: сначала C, потом ограничения
    tableau = [c_row_with_b] + table_rows

    # 6. определяем базис
    # пытаемся найти для каждой строки ограничения переменную-единичный столбец
    basis_names: List[str] = []
    unknown_counter = 1

    for i in range(len(cons)):
        basis_for_row = None

        for col_idx in range(total_vars):
            # берем колонку по всем строкам-ограничениям (без строки C)
            col_vals = [table_rows[r][col_idx] for r in range(len(cons))]

            # условие "базисная переменная":
            # в этой строке 1, во всех остальных 0
            if (
                abs(col_vals[i] - 1.0) < 1e-9 and
                all(abs(col_vals[r]) < 1e-9 for r in range(len(cons)) if r != i)
            ):
                basis_for_row = var_names[col_idx]
                break

        if basis_for_row is None:
            basis_for_row = f"?{unknown_counter}"
            unknown_counter += 1

        basis_names.append(basis_for_row)

    return var_names, tableau, basis_names


def print_tableau_like_methodic(var_names, tableau, basis_names):
    """
    Красиво печатает симплекс-таблицу в стиле методички:

        C  | x1 | x2 | ... | b
        ----------------------
        C  | ...
        ----------------------
        x5 | ...
        x1 | ...
        x6 | ...
    """

    # формируем заголовок
    header = ["C"] + var_names + ["b"]

    # считаем ширины колонок: максимум из длины заголовка и форматированного значения
    # для этого пробежимся по tableau
    # tableau[0] -- строка C, tableau[1:] -- ограничения
    # каждая строка в tableau имеет вид [..vars.., b]
    str_tableau_for_width = []

    # подготовим строки как текст (с форматированием чисел), чтобы мерить ширину.
    # строка C:
    c_row_formatted = ["C"] + [f"{v:.3f}" for v in tableau[0][:-1]] + [f"{tableau[0][-1]:.3f}"]
    str_tableau_for_width.append(c_row_formatted)

    # строки ограничений:
    for idx, row in enumerate(tableau[1:]):
        basis_name = basis_names[idx]
        row_formatted = [basis_name] + [f"{v:.3f}" for v in row[:-1]] + [f"{row[-1]:.3f}"]
        str_tableau_for_width.append(row_formatted)

    # считаем ширину по колонкам
    num_cols_total = len(header)
    widths = []
    for col in range(num_cols_total):
        col_header_len = len(header[col])
        col_cells_len = max(len(r[col]) for r in str_tableau_for_width)
        widths.append(max(4, col_header_len, col_cells_len))

    # удобная функция форматирования строки по рассчитанным ширинам
    def fmt_row(cells):
        return " | ".join(f"{val:>{w}}" for val, w in zip(cells, widths))

    # печать
    print()
    print("Начальная симплекс-таблица")
    print()
    # заголовок
    print(fmt_row(header))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))

    # строка C
    print(fmt_row(c_row_formatted := ["C"] + [f"{v:.3f}" for v in tableau[0][:-1]] + [f"{tableau[0][-1]:.3f}"]))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))

    # строки ограничений
    for idx, row in enumerate(tableau[1:]):
        basis_name = basis_names[idx]
        row_cells = [basis_name] + [f"{v:.3f}" for v in row[:-1]] + [f"{row[-1]:.3f}"]
        print(fmt_row(row_cells))
    print()

def fix_negative_b(var_names: List[str],
                   tableau: List[List[float]],
                   basis_names: List[str],
                   verbose: bool = True) -> Tuple[bool, List[str], List[List[float]], List[str]]:
    """
    Убирает отрицательные значения в столбце b (в строках ограничений) по алгоритму с методички:

    1) Если есть b < 0, выбираем строку i с максимальным |b| среди отрицательных (экв. самый отрицательный b).
    2) В этой строке выбираем pivot-элемент: отрицательный коэффициент с максимальным |a_ij|.
    3) Делим строку i на pivot.
    4) Из остальных строк ограничений вычитаем pivot-строку, умноженную на элемент в pivot-столбце.
    5) Обновляем базис: basis_names[i] = var_names[pivot_col]
    6) После каждой итерации печатаем таблицу.

    Строку C (tableau[0]) НЕ трогаем (как на скрине).
    Возвращает (ok, var_names, tableau, basis_names).
    ok=False если для выбранной строки с b<0 нет отрицательных коэффициентов -> так исправить нельзя.
    """
    m = len(tableau) - 1           # число ограничений
    n = len(tableau[0]) - 1        # число переменных (без b)

    iteration = 1
    while True:
        b_vals = [tableau[i + 1][-1] for i in range(m)]
        neg_rows = [i for i, b in enumerate(b_vals) if b < -EPS]
        if not neg_rows:
            return True, var_names, tableau, basis_names

        # строка с самым отрицательным b (макс |b| среди отрицательных)
        pivot_row = min(neg_rows, key=lambda i: b_vals[i])

        row = tableau[pivot_row + 1]

        # pivot столбец: среди ОТРИЦАТЕЛЬНЫХ коэффициентов берём максимальный по модулю
        candidates = [j for j in range(n) if row[j] < -EPS]
        if not candidates:
            # не можем выбрать pivot, чтобы при делении на отрицательное сделать b положительным
            return False, var_names, tableau, basis_names

        pivot_col = max(candidates, key=lambda j: abs(row[j]))
        pivot_val = row[pivot_col]

        # 1) нормализация pivot-строки
        for c in range(n + 1):  # включая b
            row[c] /= pivot_val  # pivot_val < 0 => b станет "положительнее" по знаку

        # 2) зануление pivot-столбца в остальных строках ограничений
        for i in range(m):
            if i == pivot_row:
                continue
            factor = tableau[i + 1][pivot_col]
            if abs(factor) < EPS:
                continue
            for c in range(n + 1):
                tableau[i + 1][c] -= factor * row[c]

        # 3) обновляем базис
        basis_names[pivot_row] = var_names[pivot_col]

        if verbose:
            print(f"Итерация {iteration}: устраняем отрицательный b (строка {pivot_row + 1}, столбец {pivot_col + 1})\n")
            print_tableau_like_methodic(var_names, tableau, basis_names)

        iteration += 1

def compute_deltas(var_names, tableau, basis_names):
    """
    Δ_j = sum(C_basis_i * a_ij) - C_j
    Δ_b = sum(C_basis_i * b_i) - C_b(=0)
    где C_j берём из tableau[0] (строка C).
    """
    m = len(tableau) - 1          # число ограничений
    n = len(var_names)            # число переменных
    c = tableau[0][:-1]           # C1..Cn
    cb_col = tableau[0][-1]       # обычно 0

    # стоимость базисных переменных (из строки C)
    cost_map = {var_names[j]: c[j] for j in range(n)}
    Cb = [cost_map.get(basis_names[i], 0.0) for i in range(m)]

    deltas = []
    for j in range(n):
        z_j = sum(Cb[i] * tableau[i + 1][j] for i in range(m))
        deltas.append(z_j - c[j])

    z_b = sum(Cb[i] * tableau[i + 1][-1] for i in range(m))
    delta_b = z_b - cb_col

    return deltas + [delta_b]


def is_optimal(obj_type: str, deltas, eps: float = 1e-9):
    """
    Как в методичке:
    - для MIN: оптимально, если нет положительных Δ (все Δ <= 0)
    - для MAX (при той же формуле Δ = z - c): оптимально, если нет отрицательных Δ (все Δ >= 0)
    """
    core = deltas[:-1]  # без Δ_b
    if obj_type == "min":
        return max(core) <= eps
    else:  # "max"
        return min(core) >= -eps


def print_tableau_with_deltas(var_names, tableau, basis_names, deltas):
    """
    Печать как print_tableau_like_methodic, но добавляет строку Δ внизу.
    """
    header = ["C"] + var_names + ["b"]

    # строка C
    c_row_formatted = ["C"] + [f"{v:.3f}" for v in tableau[0][:-1]] + [f"{tableau[0][-1]:.3f}"]

    # строки ограничений
    rows_formatted = []
    for idx, row in enumerate(tableau[1:]):
        basis_name = basis_names[idx]
        rows_formatted.append([basis_name] + [f"{v:.3f}" for v in row[:-1]] + [f"{row[-1]:.3f}"])

    # строка Δ
    delta_row_formatted = ["Δ"] + [f"{v:.3f}" for v in deltas[:-1]] + [f"{deltas[-1]:.3f}"]

    # ширины колонок
    all_rows_for_width = [c_row_formatted] + rows_formatted + [delta_row_formatted]
    widths = []
    for col in range(len(header)):
        widths.append(max(4, len(header[col]), max(len(r[col]) for r in all_rows_for_width)))

    def fmt_row(cells):
        return " | ".join(f"{val:>{w}}" for val, w in zip(cells, widths))

    print()
    print("Симплекс-таблица с дельтами")
    print()
    print(fmt_row(header))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))
    print(fmt_row(c_row_formatted))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))
    for r in rows_formatted:
        print(fmt_row(r))
    print("-" * (sum(widths) + 3 * (len(widths) - 1)))
    print(fmt_row(delta_row_formatted))
    print()

def pivot_on(tableau, pivot_row_i, pivot_col_j):
    """
    pivot_row_i — индекс строки ограничения (0..m-1) (т.е. tableau[pivot_row_i+1])
    pivot_col_j — индекс переменной (0..n-1)
    Строку C (tableau[0]) не трогаем.
    """
    m = len(tableau) - 1
    n_plus_b = len(tableau[0])  # n + 1 (вкл. b)

    r = pivot_row_i + 1
    pivot_val = tableau[r][pivot_col_j]
    if abs(pivot_val) < EPS:
        raise ZeroDivisionError("Pivot is zero")

    # 1) нормируем pivot-строку
    for c in range(n_plus_b):
        tableau[r][c] /= pivot_val

    # 2) зануляем pivot-столбец в остальных строках ограничений
    for i in range(m):
        if i == pivot_row_i:
            continue
        rr = i + 1
        factor = tableau[rr][pivot_col_j]
        if abs(factor) < EPS:
            continue
        for c in range(n_plus_b):
            tableau[rr][c] -= factor * tableau[r][c]


def simplex_iterations(obj_type, var_names, tableau, basis_names,
                       max_iters=50, verbose=True):
    """
    Делает итерации симплекс-метода до оптимальности.
    Для MIN: план оптимален, если нет положительных Δ (все Δ <= 0).
    Для MAX: (при той же формуле Δ = z - c) оптимален, если нет отрицательных Δ (все Δ >= 0).

    Возвращает (status, var_names, tableau, basis_names)
    status: "optimal" | "unbounded" | "iter_limit"
    """
    for it in range(1, max_iters + 1):
        deltas = compute_deltas(var_names, tableau, basis_names)

        if verbose:
            print(f"\nИтерация {it}: таблица с дельтами")
            print_tableau_with_deltas(var_names, tableau, basis_names, deltas)

        # проверка оптимальности
        if is_optimal(obj_type, deltas):
            if verbose:
                print("Проверяем план на оптимальность: план оптимален.")
            return "optimal", var_names, tableau, basis_names

        # выбираем разрешающий столбец
        if obj_type == "min":
            # максимальная положительная Δ
            enter_col = max(range(len(var_names)), key=lambda j: deltas[j])
            if deltas[enter_col] <= EPS:
                # формально уже оптимально, но на всякий случай
                return "optimal", var_names, tableau, basis_names
        else:
            # для max — самая отрицательная Δ
            enter_col = min(range(len(var_names)), key=lambda j: deltas[j])
            if deltas[enter_col] >= -EPS:
                return "optimal", var_names, tableau, basis_names

        # считаем Q = b/a только для a > 0
        Q = [None] * (len(tableau) - 1)
        for i in range(len(tableau) - 1):
            a = tableau[i + 1][enter_col]
            b = tableau[i + 1][-1]
            if a > EPS:
                Q[i] = b / a

        # выбираем минимальный Q
        candidates = [(i, q) for i, q in enumerate(Q) if q is not None]
        if not candidates:
            if verbose:
                print(f"Разрешающий столбец: {var_names[enter_col]}, но нет строк с a>0 => задача неограничена.")
            return "unbounded", var_names, tableau, basis_names

        pivot_row = min(candidates, key=lambda t: t[1])[0]

        if verbose:
            print(f"Разрешающий столбец: {var_names[enter_col]} (Δ = {deltas[enter_col]:.6f})")
            for i, q in enumerate(Q):
                q_str = "-" if q is None else f"{q:.6f}"
                print(f"Q[{i+1}] = {q_str}")
            print(f"Минимальное Q => строка {pivot_row + 1}, pivot = a[{pivot_row+1},{enter_col+1}] = {tableau[pivot_row+1][enter_col]:.6f}")
            print(f"Базис: {basis_names[pivot_row]} -> {var_names[enter_col]}\n")

        # pivot
        pivot_on(tableau, pivot_row, enter_col)
        basis_names[pivot_row] = var_names[enter_col]

        # дальше цикл: снова Δ и проверка (в следующей итерации)

    return "iter_limit", var_names, tableau, basis_names


def extract_solution(var_names, tableau, basis_names):
    """
    Возвращает словарь {xj: value} по текущему базису.
    """
    sol = {v: 0.0 for v in var_names}
    for i, bvar in enumerate(basis_names):
        sol[bvar] = tableau[i + 1][-1]
    return sol