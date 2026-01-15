from dataclasses import dataclass
from typing import List, Literal

@dataclass
class LinearExpression:
    coefficients: List[float]

@dataclass
class ObjectiveFunction:
    name: str
    expression: LinearExpression
    objective: Literal["min", "max"]

@dataclass
class Constraint:
    coefficients: List[float]
    relation: Literal["<=", "=", ">="]
    rhs: float  # правая часть (right-hand side)