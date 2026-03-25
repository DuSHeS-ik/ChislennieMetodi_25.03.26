import numpy as np

def solve_by_simple_iteration(A, b, initial_guess, tol=1e-6, max_iter=1000):
    D = np.diag(np.diag(A))
    R = A - D

    inv_D = np.linalg.inv(D)
    C = np.dot(inv_D, R)
    d = np.dot(inv_D, b)

    x_k = initial_guess.copy()

    for iter_num in range(max_iter):
        x_next = np.dot(C, x_k) + d

        if np.linalg.norm(x_next - x_k) < tol:
            return x_next

        x_k = x_next

    raise ValueError("Итерации не сходятся!")


def input_system():
    n = int(input("Введите размерность системы (количество уравнений): "))

    A = []
    print("\nВведите коэффициенты матрицы A (через пробел):")
    for i in range(n):
        row = list(map(float, input(f"Уравнение {i + 1}: ").split()))
        A.append(row[:n])

    b = []
    print("\nВведите свободные члены (через пробел):")
    b = list(map(float, input().split()))[:n]

    initial_guess = []
    print("\nВведите начальное приближение (через пробел):")
    initial_guess = list(map(float, input().split()))[:n]

    return np.array(A), np.array(b), np.array(initial_guess)

A, b, initial_guess = input_system()

try:
    solution = solve_by_simple_iteration(A, b, initial_guess)
    print("\nРешение системы:", solution)
except ValueError as e:
    print(e)