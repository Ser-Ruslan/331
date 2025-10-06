"""
random_numbers_perf.py
Исправленная версия вашего скрипта:
- Убрана внешняя зависимость transformations.process_array (реализовано локально)
- Улучшена генерация уникальных случайных чисел (используется random.sample когда возможно)
- Исправлены вычисления доступного количества четных/нечетных чисел
- Защита от переполнения при вычислении произведения 
- Общие устойчивые проверки и обработка ошибок
"""

import csv
import random
import time
from typing import List, Tuple, Optional, Any, Dict
import statistics
import math

import numpy as np


def write_list_to_csv(data: List[int], filename: str) -> None:
    """Записывает список чисел в CSV файл."""
    with open(filename, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['number'])
        for item in data:
            writer.writerow([int(item)])


def _count_parity_in_range(a: int, b: int, even: bool) -> int:
    """Возвращает количество четных/нечетных целых чисел в диапазоне [a, b]."""
    if b < a:
        return 0
    if even:
        first = a if a % 2 == 0 else a + 1
    else:
        first = a if a % 2 != 0 else a + 1
    if first > b:
        return 0
    # шаг 2
    return ((b - first) // 2) + 1


def generate_random_numbers_list(n: int, a: int, b: int, even_only: bool = True) -> List[int]:
    """
    Генерирует список уникальных случайных чисел без повторов.
    Использует random.sample для производительности, когда пространство позволяет.
    """
    if b < a:
        raise ValueError("Верхняя граница меньше нижней.")
    total_available = _count_parity_in_range(a, b, even_only)
    if n > total_available:
        raise RuntimeError(f"Недостаточно {'четных' if even_only else 'нечетных'} чисел в диапазоне: нужно {n}, доступно {total_available}")

    
    max_explicit = 1_000_000
    if total_available <= max_explicit:
        # Создаем явный список чисел с шагом 2
        if even_only:
            start = a if a % 2 == 0 else a + 1
        else:
            start = a if a % 2 != 0 else a + 1
        candidates = list(range(start, b + 1, 2))
        return random.sample(candidates, k=n)
    else:
        # Когда пространство огромно, используем набор и случайный подбор (с ограничением попыток)
        numbers = set()
        attempts = 0
        max_attempts = n * 100
        while len(numbers) < n and attempts < max_attempts:
            num = random.randint(a, b)
            attempts += 1
            if even_only and num % 2 == 0:
                numbers.add(num)
            elif not even_only and num % 2 != 0:
                numbers.add(num)
        if len(numbers) < n:
            raise RuntimeError("Не удалось сгенерировать требуемое количество чисел (попытки исчерпаны).")
        return list(numbers)


def generate_random_numbers_set(n: int, a: int, b: int, even_only: bool = True) -> List[int]:
    """
    Альтернативная версия — использует set / random.sample на промежутке.
    Возвращает список уникальных чисел (порядок не гарантирован).
    """
    if b < a:
        raise ValueError("Верхняя граница меньше нижней.")
    total_available = _count_parity_in_range(a, b, even_only)
    if n > total_available:
        raise RuntimeError(f"Недостаточно {'четных' if even_only else 'нечетных'} чисел в диапазоне: нужно {n}, доступно {total_available}")

    
    if total_available <= 1_000_000:
        if even_only:
            start = a if a % 2 == 0 else a + 1
        else:
            start = a if a % 2 != 0 else a + 1
        candidates = list(range(start, b + 1, 2))
        return random.sample(candidates, k=n)
    else:
       
        numbers = set()
        attempts = 0
        max_attempts = n * 100
        while len(numbers) < n and attempts < max_attempts:
            num = random.randint(a, b)
            attempts += 1
            if even_only and num % 2 == 0:
                numbers.add(num)
            elif not even_only and num % 2 != 0:
                numbers.add(num)
        if len(numbers) < n:
            raise RuntimeError("Не удалось сгенерировать требуемое количество чисел (попытки исчерпаны).")
        return list(numbers)


def generate_random_numbers_numpy(n: int, a: int, b: int, even_only: bool = True) -> List[int]:
    """
    Генерирует список уникальных случайных чисел без повторов используя numpy.
    Быстро и без циклов при разумном размере пространства.
    """
    if b < a:
        raise ValueError("Верхняя граница меньше нижней.")
    if even_only:
        start = a if a % 2 == 0 else a + 1
    else:
        start = a if a % 2 != 0 else a + 1
    if start > b:
        raise RuntimeError(f"Недостаточно {'четных' if even_only else 'нечетных'} чисел в диапазоне")

    all_numbers = np.arange(start, b + 1, 2)
    if len(all_numbers) < n:
        raise RuntimeError(f"Недостаточно {'четных' if even_only else 'нечетных'} чисел в диапазоне")
    selected = np.random.choice(all_numbers, size=n, replace=False)
    return selected.tolist()


def measure_execution_time_precise(func, *args, runs: int = 10) -> Tuple[Any, float]:
    """
    Измеряет время выполнения функции, возвращает (результат_последнего_запуска, среднее_время).
    Убираем самый быстрый и самый медленный замер (если runs >=3).
    """
    if runs < 1:
        raise ValueError("runs должен быть >= 1")
    times = []
    result = None
    for _ in range(runs):
        start = time.perf_counter()
        result = func(*args)
        end = time.perf_counter()
        times.append(end - start)
    if len(times) >= 3:
        times_sorted = sorted(times)
        trimmed = times_sorted[1:-1]
    else:
        trimmed = times
    avg_time = statistics.mean(trimmed) if trimmed else 0.0
    return result, avg_time



def _safe_product(arr: np.ndarray) -> float:
    """
    Безопасно вычисляет произведение элементов массива.
    Если в массиве есть 0 => 0.
    Для маленьких/больших величин используем сумму логарифмов.
    """
    if arr.size == 0:
        return 1.0
    if np.any(arr == 0):
        return 0.0
    
    logs = np.log(np.abs(arr.astype(np.float64)))
    sign = np.prod(np.sign(arr.astype(np.float64)))
    log_sum = np.sum(logs)
    # проверка переполнения/подполнения
    if log_sum > np.log(np.finfo(np.float64).max):
        # слишком большой результат — вернуть inf
        return math.inf if sign >= 0 else -math.inf
    if log_sum < np.log(np.finfo(np.float64).tiny):
        # очень маленький 
        return 0.0
    prod = math.exp(log_sum) * sign
    return prod


def process_array(arr: np.ndarray, transformation: str) -> Tuple[float, float]:
    """
    Применяет заданное преобразование к массиву и возвращает (sum, product).
    Поддерживаемые трансформации:
      'sigmoid', 'relu', 'tanh', 'softmax', 'normalize', 'standardize', 'softplus', 'gaussian'
    """
    if arr.size == 0:
        return 0.0, 1.0

    x = arr.astype(np.float64)

    if transformation == 'sigmoid':
        # sigmoid numerically stable
        out = 1.0 / (1.0 + np.exp(-x))
    elif transformation == 'relu':
        out = np.maximum(0, x)
    elif transformation == 'tanh':
        out = np.tanh(x)
    elif transformation == 'softmax':
        # смещаем для устойчивости
        shifted = x - np.max(x)
        exps = np.exp(shifted)
        out = exps / np.sum(exps)
    elif transformation == 'normalize':
        mn = np.min(x)
        mx = np.max(x)
        if mx == mn:
            out = np.zeros_like(x)
        else:
            out = (x - mn) / (mx - mn)
    elif transformation == 'standardize':
        mu = np.mean(x)
        sigma = np.std(x)
        if sigma == 0:
            out = np.zeros_like(x)
        else:
            out = (x - mu) / sigma
    elif transformation == 'softplus':
        out = np.log1p(np.exp(x))  # stable softplus
    elif transformation == 'gaussian':
        # gaussian-like: exp(-x^2)
        out = np.exp(-np.square(x))
    else:
        raise ValueError(f"Неизвестная трансформация: {transformation}")

    total_sum = float(np.sum(out))
    total_prod = _safe_product(out)
    return total_sum, total_prod


def run_comparison_test(n: int, a: int, b: int, even_only: bool = True) -> Tuple[float, float, float, List[int], List[int], List[int]]:
    """
    Запускает тест сравнения производительности всех трёх методов.
    Возвращает времена (list, set, numpy) и соответствующие результаты.
    """
    if b < a:
        raise ValueError("Верхняя граница меньше нижней.")

    print(f"\nТест для n={n}, диапазон ({a}, {b}), {'четные' if even_only else 'нечетные'} числа:")
    # определяем runs в зависимости от n (устойчиво)
    runs = max(3, min(100, 200 if n < 100 else 20))
    print(f"Количество прогонов для усреднения: {runs}")

    time_list = float('inf')
    result_list: List[int] = []
    try:
        result_list, time_list = measure_execution_time_precise(generate_random_numbers_list, n, a, b, even_only, runs=runs)
        print(f"List метод: {time_list:.6f} секунд (среднее)")
        write_list_to_csv(result_list, f"random_numbers_list_{n}.csv")
    except Exception as e:
        print(f"List метод: Ошибка - {e}")

    time_set = float('inf')
    result_set: List[int] = []
    try:
        result_set, time_set = measure_execution_time_precise(generate_random_numbers_set, n, a, b, even_only, runs=runs)
        print(f"Set метод: {time_set:.6f} секунд (среднее)")
        write_list_to_csv(result_set, f"random_numbers_set_{n}.csv")
    except Exception as e:
        print(f"Set метод: Ошибка - {e}")

    time_numpy = float('inf')
    result_numpy: List[int] = []
    try:
        result_numpy, time_numpy = measure_execution_time_precise(generate_random_numbers_numpy, n, a, b, even_only, runs=runs)
        print(f"NumPy метод: {time_numpy:.6f} секунд (среднее)")
        write_list_to_csv(result_numpy, f"random_numbers_numpy_{n}.csv")
    except Exception as e:
        print(f"NumPy метод: Ошибка - {e}")

    return time_list, time_set, time_numpy, result_list, result_set, result_numpy


def write_performance_report(results: List[Tuple[int, Tuple[float, float, float]]], even_only: bool) -> None:
    """Записывает markdown-отчёт о результатах."""
    with open("performance_report.md", "w", encoding="utf-8") as f:
        f.write("# Отчет о производительности генерации случайных чисел\n\n")
        f.write(f"Тип чисел: {'четные' if even_only else 'нечетные'}\n\n")
        f.write("## Результаты тестирования\n\n")
        f.write("| n | List (мкс) | Set (мкс) | NumPy (мкс) | Быстрейший |\n")
        f.write("|---|------------|-----------|-------------|-------------|\n")

        for n, (time_list, time_set, time_numpy) in results:
            list_micro = time_list * 1_000_000 if time_list != float('inf') else float('inf')
            set_micro = time_set * 1_000_000 if time_set != float('inf') else float('inf')
            numpy_micro = time_numpy * 1_000_000 if time_numpy != float('inf') else float('inf')

            times_dict = {'List': time_list, 'Set': time_set, 'NumPy': time_numpy}
            valid_times = {k: v for k, v in times_dict.items() if v != float('inf')}
            fastest = min(valid_times.keys(), key=lambda k: valid_times[k]) if valid_times else "N/A"

            list_str = f"{list_micro:.1f}" if list_micro != float('inf') else "∞"
            set_str = f"{set_micro:.1f}" if set_micro != float('inf') else "∞"
            numpy_str = f"{numpy_micro:.1f}" if numpy_micro != float('inf') else "∞"

            f.write(f"| {n} | {list_str} | {set_str} | {numpy_str} | **{fastest}** |\n")

        f.write("\n## Анализ результатов\n\n")
        if results:
            for n, (time_list, time_set, time_numpy) in results:
                times = {'List': time_list, 'Set': time_set, 'NumPy': time_numpy}
                valid_times = {k: v for k, v in times.items() if v != float('inf')}
                if valid_times:
                    fastest = min(valid_times.keys(), key=lambda k: valid_times[k])
                    slowest = max(valid_times.keys(), key=lambda k: valid_times[k])
                    f.write(f"**n={n}**: Быстрейший - {fastest}, медленнейший - {slowest}\n")
                    if len(valid_times) >= 2:
                        ratio = valid_times[slowest] / valid_times[fastest] if valid_times[fastest] > 0 else float('inf')
                        f.write(f"  - {slowest} медленнее {fastest} в {ratio:.1f} раз\n")
                f.write("\n")


def process_and_save_results(arr: np.ndarray, n: int) -> None:
    """Обрабатывает массив всеми преобразованиями и сохраняет результаты в Markdown."""
    transformations = [
        'sigmoid', 'relu', 'tanh', 'softmax',
        'normalize', 'standardize', 'softplus', 'gaussian'
    ]

    results: Dict[str, Tuple[float, float]] = {}
    for transformation in transformations:
        try:
            sum_val, product_val = process_array(arr, transformation)
            results[transformation] = (sum_val, product_val)
            print(f"{transformation}: сумма = {sum_val}, произведение = {product_val}")
        except Exception as e:
            print(f"Ошибка при обработке {transformation}: {e}")
            results[transformation] = (float('nan'), float('nan'))

    with open(f"processing_results_{n}.md", "w", encoding="utf-8") as f:
        f.write("# Результаты обработки массива\n\n")
        f.write(f"Размер массива: {n} элементов\n")
        f.write(f"Диапазон значений: [{np.min(arr)}, {np.max(arr)}]\n")
        f.write(f"Среднее значение: {np.mean(arr):.6f}\n")
        f.write(f"Стандартное отклонение: {np.std(arr):.6f}\n\n")
        f.write("## Результаты преобразований\n\n")
        f.write("| Преобразование | Сумма | Произведение |\n")
        f.write("|----------------|-------|--------------|\n")
        for transformation, (sum_val, product_val) in results.items():
            # форматируем аккуратно
            sum_str = f"{sum_val:.6e}" if (abs(sum_val) > 1e6 or (sum_val != 0 and abs(sum_val) < 1e-6)) else f"{sum_val:.6f}"
            if math.isinf(product_val):
                product_str = "inf"
            else:
                product_str = f"{product_val:.6e}" if (abs(product_val) > 1e6 or (product_val != 0 and abs(product_val) < 1e-6)) else f"{product_val:.6f}"
            f.write(f"| {transformation} | {sum_str} | {product_str} |\n")


def main() -> None:
    """Основная функция программы."""
    print("Генерация случайных чисел без повторов (исправленная версия)")

    try:
        n = int(input("Введите количество чисел: "))
        a = int(input("Введите нижнюю границу интервала: "))
        b = int(input("Введите верхнюю границу интервала: "))
        variant = input("Введите вариант (четный/нечетный): ").lower().strip()
        even_only = variant.startswith('ч') or variant.startswith('c')  # 'ч' или 'c' (rus/eng)

        if b < a:
            print("❌ Ошибка: верхняя граница меньше нижней.")
            return

        available_numbers = _count_parity_in_range(a, b, even_only)
        print(f"В диапазоне [{a}, {b}] доступно {available_numbers} {'четных' if even_only else 'нечетных'} чисел")

        if n > available_numbers:
            print(f"\n❌ Ошибка: недостаточно чисел в диапазоне")
            print("💡 Попробуйте: уменьшить n или расширить диапазон")
            return

        results: List[Tuple[int, Tuple[float, float, float]]] = []
        time_list, time_set, time_numpy, result_list, result_set, result_numpy = run_comparison_test(n, a, b, even_only)
        results.append((n, (time_list, time_set, time_numpy)))

        # Выбираем лучший массив для последующей обработки (предпочтение NumPy -> set -> list)
        array_to_process = None
        if not math.isinf(time_numpy) and len(result_numpy) > 0:
            array_to_process = np.array(result_numpy, dtype=float)
            print(f"Используем NumPy-массив для обработки ({len(array_to_process)} элементов)")
        elif not math.isinf(time_set) and len(result_set) > 0:
            array_to_process = np.array(result_set, dtype=float)
            print(f"Используем Set-массив для обработки ({len(array_to_process)} элементов)")
        elif len(result_list) > 0:
            array_to_process = np.array(result_list, dtype=float)
            print(f"Используем List-массив для обработки ({len(array_to_process)} элементов)")
        else:
            print("❌ Нет доступных результатов для обработки.")
            return

        process_and_save_results(array_to_process, n)
        print(f"Результаты обработки сохранены в processing_results_{n}.md")

        # Дополнительные тесты при достаточно большой области
        if available_numbers >= 1000:
            additional_tests = [100, 500, 1000, 5000]
            for test_n in additional_tests:
                if test_n <= available_numbers and test_n != n:
                    t_list, t_set, t_numpy, _, _, _ = run_comparison_test(test_n, a, b, even_only)
                    results.append((test_n, (t_list, t_set, t_numpy)))

        write_performance_report(results, even_only)
        print("\n📊 Результаты сохранены в файл 'performance_report.md'")

    except Exception as e:
        print(f"❌ Ошибка: {e}")


if __name__ == "__main__":
    main()
