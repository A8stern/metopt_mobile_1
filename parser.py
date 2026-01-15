import re
from typing import List
from models import LinearExpression, ObjectiveFunction, Constraint

def extract_coefficients(expr_str: str, n_vars: int) -> List[float]:
    coeffs = [0.0] * n_vars
    terms = re.findall(r'([+-]?\s*\d*)x(\d+)', expr_str)
    for coeff_str, var_index in terms:
        coeff_str = coeff_str.replace(" ", "")
        coeff = float(coeff_str) if coeff_str not in ("", "+", "-") else (1.0 if coeff_str != "-" else -1.0)
        i = int(var_index) - 1
        if i < n_vars:
            coeffs[i] = coeff
    return coeffs

def parse_objective(line: str, n_vars: int) -> ObjectiveFunction:
    line = line.strip()
    if line.lower().startswith("min"):
        objective = "min"
        line = re.sub(r'(?i)min', '', line, count=1).strip()
    elif line.lower().startswith("max"):
        objective = "max"
        line = re.sub(r'(?i)max', '', line, count=1).strip()
    else:
        objective = "min"

    match = re.match(r'([A-Za-z]+)\s*=\s*(.+)', line)
    if not match:
        raise ValueError(f"Неверный формат целевой функции: {line}")

    name, expr_str = match.groups()
    coeffs = extract_coefficients(expr_str, n_vars)
    return ObjectiveFunction(name=name.strip(), expression=LinearExpression(coeffs), objective=objective)

def parse_constraint(line: str, n_vars: int) -> Constraint:
    if "<=" in line:
        left, right = line.split("<=")
        relation = "<="
    elif ">=" in line:
        left, right = line.split(">=")
        relation = ">="
    elif "=" in line:
        left, right = line.split("=")
        relation = "="
    else:
        raise ValueError(f"Неизвестный формат ограничения: {line}")

    coeffs = extract_coefficients(left, n_vars)
    rhs = float(right.strip())
    return Constraint(coefficients=coeffs, relation=relation, rhs=rhs)