import numpy as np
from typing import Tuple

def compute_svd(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Вычисляет сингулярное разложение матрицы A без использования встроенной функции SVD.
    """
    m, n = A.shape
    
    # Шаг 1: Вычисляем A^T * A
    ATA = np.dot(A.T, A)
    
    # Шаг 2: Находим собственные значения и векторы A^T * A
    eig_result = np.linalg.eig(ATA)
    eigenvalues_ATA = np.real(eig_result[0])
    eigenvectors_ATA = np.real(eig_result[1])
    
    # Сортируем собственные значения и векторы по убыванию
    idx = np.argsort(eigenvalues_ATA)[::-1]
    eigenvalues_ATA = eigenvalues_ATA[idx]
    eigenvectors_ATA = eigenvectors_ATA[:, idx]
    
    # Шаг 3: Вычисляем сингулярные числа
    singular_values = np.sqrt(np.maximum(eigenvalues_ATA, 0))
    
    # Шаг 4: Строим матрицу Sigma
    Sigma = np.zeros((m, n))
    min_dim = min(m, n)
    for i in range(min_dim):
        Sigma[i, i] = singular_values[i]
    
    # Шаг 5: Правые сингулярные векторы (V)
    V = eigenvectors_ATA
    
    # Шаг 6: Вычисляем левые сингулярные векторы (U)
    U = np.zeros((m, m))
    
    # Вычисляем ранг
    rank = np.sum(singular_values > 1e-10)
    r_int = int(rank)
    
    # Вычисляем U через формулу U_i = (A * V_i) / sigma_i
    for i in range(r_int):
        U[:, i] = np.dot(A, V[:, i]) / singular_values[i]
    
    # Ортонормируем U с помощью QR-разложения
    if m > 0:
        Q, R = np.linalg.qr(U)
        U = Q
    
    # Шаг 7: Вычисляем A * A^T для альтернативного способа
    AAT = np.dot(A, A.T)
    eig_result_AAT = np.linalg.eig(AAT)
    eigenvalues_AAT = np.real(eig_result_AAT[0])
    eigenvectors_AAT = np.real(eig_result_AAT[1])
    
    # Сортируем
    idx_AAT = np.argsort(eigenvalues_AAT)[::-1]
    eigenvalues_AAT = eigenvalues_AAT[idx_AAT]
    U_alt = eigenvectors_AAT[:, idx_AAT]
    
    # Сравниваем два способа и выбираем лучший
    error1 = np.linalg.norm(A - np.dot(U, np.dot(Sigma, V.T)))
    error2 = np.linalg.norm(A - np.dot(U_alt, np.dot(Sigma, V.T)))
    
    if error2 < error1:
        U = U_alt
    
    # Корректировка знаков
    for i in range(min(m, n)):
        if singular_values[i] > 1e-10:
            projection = np.dot(A, V[:, i])
            expected = U[:, i] * singular_values[i]
            
            if np.dot(projection, expected) < 0:
                U[:, i] = -U[:, i]
    
    return U, Sigma, V.T

def verify_svd(A: np.ndarray, U: np.ndarray, Sigma: np.ndarray, Vt: np.ndarray) -> bool:
    """
    Проверяет корректность сингулярного разложения.
    """
    reconstruction = np.dot(U, np.dot(Sigma, Vt))
    error = np.linalg.norm(A - reconstruction)
    print(f"Ошибка восстановления: {error:.10f}")
    print(f"Исходная матрица:\n{A}")
    print(f"Восстановленная матрица:\n{np.round(reconstruction, 10)}")
    # Явно преобразуем numpy.bool_ в Python bool
    return bool(error < 1e-10)

def manual_matrix_multiply(U: np.ndarray, Sigma: np.ndarray, Vt: np.ndarray) -> np.ndarray:
    """
    Ручное умножение матриц для избежания проблем с оператором @
    """
    temp = np.dot(U, Sigma)
    return np.dot(temp, Vt)

# Примеры использования
if __name__ == "__main__":
    print("=" * 60)
    print("СИНГУЛЯРНОЕ РАЗЛОЖЕНИЕ МАТРИЦ")
    print("=" * 60)
    
    # Пример 1 из лекции
    print("\nПример 1 из лекции:")
    A1 = np.array([[0, 1, 3],
                   [2, 0, 3],
                   [0, 3, 2]], dtype=float)
    
    print("Исходная матрица A:")
    print(A1)
    
    U1, Sigma1, Vt1 = compute_svd(A1)
    
    print("\nМатрица U:")
    print(U1)
    print("\nМатрица Sigma:")
    print(Sigma1)
    print("\nМатрица Vt:")
    print(Vt1)
    
    is_correct1 = verify_svd(A1, U1, Sigma1, Vt1)
    print(f"\nРезультат верен: {is_correct1}")
    
    print("\n" + "=" * 60)
    
    # Пример 2 из лекции
    print("\nПример 2 из лекции:")
    A2 = np.array([[2, 2, 1, 0],
                   [3, 0, 0, 0],
                   [0, 0, 0, 1]], dtype=float)
    
    print("Исходная матрица A:")
    print(A2)
    
    U2, Sigma2, Vt2 = compute_svd(A2)
    
    print("\nМатрица U:")
    print(U2)
    print("\nМатрица Sigma:")
    print(Sigma2)
    print("\nМатрица Vt:")
    print(Vt2)
    
    is_correct2 = verify_svd(A2, U2, Sigma2, Vt2)
    print(f"\nРезультат верен: {is_correct2}")
    
    print("\n" + "=" * 60)
    
    # Тест с прямоугольной матрицей
    print("\nТест с прямоугольной матрицей 4x3:")
    np.random.seed(42)
    A3 = np.random.rand(4, 3)
    
    print("Исходная матрица A:")
    print(A3)
    
    U3, Sigma3, Vt3 = compute_svd(A3)
    
    print("\nМатрица U (4x4):")
    print(U3)
    print("\nМатрица Sigma (4x3):")
    print(Sigma3)
    print("\nМатрица Vt (3x3):")
    print(Vt3)
    
    is_correct3 = verify_svd(A3, U3, Sigma3, Vt3)
    print(f"\nРезультат верен: {is_correct3}")