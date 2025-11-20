"""
spectral_variant1_commented_ru.py

Программа для выполнения спектрального разложения (вариант 1) с русскими комментариями
и простым консольным интерфейсом для взаимодействия.

Запуск:
    python spectral_variant1_commented_ru.py

Функции:
- Просмотр исходной матрицы
- Ввод собственной матрицы вручную
- Выполнение спектрального разложения (собственные значения/векторы)
- Сохранение результатов в файл (JSON)
"""

import numpy as np
import json
from pathlib import Path

# --- Вспомогательная функция: убирает малые мнимые части, возникающие из-за численных ошибок ---
def make_real_if_close(x, tol=1e-10):
    """
    Если у элементов массива мнимая часть меньше tol, приводим массив к вещественному.
    Это нужно, потому что np.linalg.eig иногда возвращает комплексные числа с нулевой
    мнимой частью в результате погрешностей вычислений.
    """
    x = np.array(x)
    if np.all(np.abs(np.imag(x)) < tol):
        return np.real(x)
    return x

# --- Стандартная матрица (Вариант 1) ---
DEFAULT_A = np.array([
    [1, 2, 2],
    [4, 4, 2],
    [2, 1, 3]
], dtype=float)

# --- Функция выполнения спектрального разложения ---
def spectral_decomposition(A):
    """
    Возвращает: eigenvalues, eigenvectors (столбцы матрицы Q),
    обратную Q^{-1} и восстановленную матрицу A_rec = Q Λ Q^{-1}.
    Все результирующие матрицы приводятся к вещественному виду при необходимости.
    """
    eigvals, eigvecs = np.linalg.eig(A)
    Q = eigvecs
    Lambda = np.diag(eigvals)
    Qinv = np.linalg.inv(Q)
    A_reconstructed = Q @ Lambda @ Qinv

    eigvals_clean = make_real_if_close(eigvals)
    Q_clean = make_real_if_close(Q)
    Lambda_clean = np.diag(eigvals_clean)
    Qinv_clean = make_real_if_close(Qinv)
    A_rec_clean = make_real_if_close(A_reconstructed)

    return eigvals_clean, Q_clean, Lambda_clean, Qinv_clean, A_rec_clean

# --- Функция аккуратного вывода матрицы ---
def pretty_print_matrix(name, M):
    print(f"\n{name}:")
    # Используем округление для читабельности
    try:
        arr = np.array(M, dtype=float)
        with np.printoptions(precision=8, suppress=True):
            print(arr)
    except Exception:
        # Если матрица комплексная или иного типа
        print(M)

# --- Функция для чтения матрицы от пользователя ---
def input_matrix():
    print("\nВвод матрицы вручную.")
    while True:
        try:
            n = int(input("Введите размер матрицы n (например, 3): ").strip())
            if n <= 0:
                print("Размер должен быть положительным целым числом.")
                continue
            break
        except ValueError:
            print("Неверный ввод. Введите целое число.")

    print(f"Введите {n} строк(и). В каждой строке число(а) через пробел (например: 1 2 3).")
    rows = []
    for i in range(n):
        while True:
            row_str = input(f"Строка {i+1}: ").strip()
            parts = row_str.split()
            if len(parts) != n:
                print(f"Ожидается {n} чисел в строке. Попробуйте ещё раз.")
                continue
            try:
                row = [float(x) for x in parts]
                rows.append(row)
                break
            except ValueError:
                print("Все элементы должны быть числами. Попробуйте ещё раз.")
    A = np.array(rows, dtype=float)
    return A

# --- Функция сохранения результатов в JSON-файл ---
def save_results(path, A, eigvals, Q, Lambda, Qinv, A_rec):
    out = {
        "A": np.array(A).tolist(),
        "eigenvalues": np.array(eigvals).tolist(),
        "Q": np.array(Q).tolist(),
        "Lambda": np.array(Lambda).tolist(),
        "Qinv": np.array(Qinv).tolist(),
        "A_reconstructed": np.array(A_rec).tolist()
    }
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nРезультаты сохранены в файл: {path}")

# --- Основной интерактивный интерфейс ---
def main():
    print("=== Спектральное разложение — Вариант 1 ===")
    A = DEFAULT_A.copy()

    while True:
        print("\nМеню:")
        print("1) Показать текущую матрицу A (по умолчанию — вариант 1)")
        print("2) Ввести матрицу вручную")
        print("3) Выполнить спектральное разложение и показать результаты")
        print("4) Сохранить последние вычисленные результаты в файл (JSON)")
        print("5) Выйти")
        choice = input("Выберите опцию (1-5): ").strip()

        if choice == "1":
            pretty_print_matrix("Матрица A", A)
        elif choice == "2":
            try:
                A = input_matrix()
                print("Матрица успешно введена.")
            except KeyboardInterrupt:
                print("\nВвод прерван, оставлена предыдущая матрица.")
        elif choice == "3":
            try:
                eigvals, Q, Lambda, Qinv, A_rec = spectral_decomposition(A)
                pretty_print_matrix("Матрица A", A)
                pretty_print_matrix("Собственные значения (λ)", eigvals)
                pretty_print_matrix("Матрица Q (столбцы — собственные векторы)", Q)
                pretty_print_matrix("Матрица Λ (диагональная)", Lambda)
                pretty_print_matrix("Q^{-1}", Qinv)
                pretty_print_matrix("Восстановленная A (Q Λ Q^{-1})", A_rec)
                ok = np.allclose(A, A_rec, atol=1e-8)
                print(f"\nВосстановление совпадает с исходной матрицей (np.allclose): {ok}")

                print("\nПроверка пар (A v = λ v):")
                for i in range(len(eigvals)):
                    lhs = A @ Q[:, i]
                    rhs = eigvals[i] * Q[:, i]
                    ok_pair = np.allclose(lhs, rhs, atol=1e-8)
                    print(f"Пара {i+1}: {ok_pair}")
                # Сохраним последние результаты в переменных для опции 4
                last_results = (A, eigvals, Q, Lambda, Qinv, A_rec)
            except Exception as e:
                print("Ошибка при вычислении спектрального разложения:", e)
        elif choice == "4":
            try:
                target = input("Введите имя файла для сохранения (по умолчанию spectral_results.json): ").strip()
                if target == "":
                    target = "spectral_results.json"
                # Если у нас нет last_results — предупредим
                if 'last_results' not in locals() and 'last_results' not in globals():
                    print("Сначала выполните опцию 3 для вычисления результатов.")
                else:
                    A_, eigvals_, Q_, Lambda_, Qinv_, A_rec_ = last_results
                    save_results(target, A_, eigvals_, Q_, Lambda_, Qinv_, A_rec_)
            except Exception as e:
                print("Ошибка при сохранении:", e)
        elif choice == "5":
            print("Выход. До свидания!")
            break
        else:
            print("Неверный выбор. Введите число от 1 до 5.")

if __name__ == '__main__':
    main()
