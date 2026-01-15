import re
from parser import parse_objective, parse_constraint
from math_utils import (
    build_initial_tableau, fix_basis, fix_negative_b,
    print_tableau_like_methodic,
    compute_deltas, print_tableau_with_deltas, is_optimal,
    simplex_iterations, extract_solution
)

def main():
    # читаем файл
    with open("data.txt", "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # парсим переменные и ЗЛП
    n_vars = max(int(i) for i in re.findall(r'x(\d+)', " ".join(lines)))

    obj = parse_objective(lines[0], n_vars)
    cons = [parse_constraint(line, n_vars) for line in lines[1:]]

    # строим "начальную симплекс-таблицу" как в методичке
    var_names, tableau, basis_names = build_initial_tableau(obj, cons)

    # печать
    # заголовок
    print("Начальная симплекс-таблица\n")

    header = ["C"] + var_names + ["b"]
    widths = [max(4, len(h)) for h in header]

    def fmt_row(cells):
        return " | ".join(f"{val:>{w}}" for val, w in zip(cells, widths))

    print_tableau_like_methodic(var_names, tableau, basis_names)

    var_names, tableau, basis_names = fix_basis(var_names, tableau, basis_names)

    # дальше печатаем
    print("Начальная симплекс-таблица (после приведения базиса)\n")
    print_tableau_like_methodic(var_names, tableau, basis_names)

    ok, var_names, tableau, basis_names = fix_negative_b(var_names, tableau, basis_names, verbose=True)

    if not ok:
        print("Невозможно убрать отрицательные значения в b выбранным алгоритмом: "
              "в строке с b<0 нет отрицательных коэффициентов. "
              "Дальше нужен этап вспомогательной задачи (искусственные переменные).")
        return

    status, var_names, tableau, basis_names = simplex_iterations(
        obj.objective, var_names, tableau, basis_names,
        max_iters=50, verbose=True
    )

    if status == "optimal":
        sol = extract_solution(var_names, tableau, basis_names)

        # значение целевой функции по исходным коэффициентам (только x1..xn исходные!)
        n_original = len(obj.expression.coefficients)
        z = 0.0
        for j in range(n_original):
            z += obj.expression.coefficients[j] * sol.get(f"x{j + 1}", 0.0)

        print("\n--- ОТВЕТ ---")
        print("Оптимальная точка:")
        for j in range(n_original):
            print(f"x{j + 1} = {sol.get(f'x{j + 1}', 0.0):.6f}")
        print(f"Z = {z:.6f}")

    elif status == "unbounded":
        print("\nЗадача неограничена: для выбранного разрешающего столбца нет строк с a_ij > 0.")
    else:
        print("\nДостигнут лимит итераций (max_iters).")

main()