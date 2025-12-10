import numpy as np
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import time
from typing import Optional, List

class SVDIterativeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SVD - Метод простых итераций")
        self.root.geometry("1200x800")
        
        # Основные переменные
        self.A: Optional[np.ndarray] = None
        self.sigma_values: List[float] = []
        self.Q_vectors: List[np.ndarray] = []
        self.P_vectors: List[np.ndarray] = []
        self.results: dict = {}
        
        self.create_widgets()
        
    def create_widgets(self):
        # Панель ввода матрицы
        input_frame = ttk.LabelFrame(self.root, text="Входные данные", padding=10)
        input_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Размеры матрицы
        ttk.Label(input_frame, text="Размеры матрицы:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Label(input_frame, text="Строки (m):").grid(row=1, column=0, sticky=tk.W)
        self.rows_entry = ttk.Entry(input_frame, width=10)
        self.rows_entry.grid(row=1, column=1, pady=5)
        self.rows_entry.insert(0, "3")
        
        ttk.Label(input_frame, text="Столбцы (n):").grid(row=2, column=0, sticky=tk.W)
        self.cols_entry = ttk.Entry(input_frame, width=10)
        self.cols_entry.grid(row=2, column=1, pady=5)
        self.cols_entry.insert(0, "4")
        
        # Генерация/ввод матрицы
        ttk.Button(input_frame, text="Создать матрицу", command=self.create_matrix).grid(row=3, column=0, columnspan=2, pady=10)
        
        # Поле для ввода матрицы
        ttk.Label(input_frame, text="Матрица A (вводите построчно, через пробел):").grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=5)
        self.matrix_text = scrolledtext.ScrolledText(input_frame, width=40, height=10)
        self.matrix_text.grid(row=5, column=0, columnspan=2, pady=5)
        
        # Пример матрицы
        example_matrix = """1 2 3 4
5 6 7 8
9 10 11 12"""
        self.matrix_text.insert(tk.END, example_matrix)
        
        # Параметры алгоритма
        params_frame = ttk.LabelFrame(input_frame, text="Параметры алгоритма", padding=10)
        params_frame.grid(row=6, column=0, columnspan=2, pady=10, sticky=tk.EW)
        
        ttk.Label(params_frame, text="Точность (ε):").grid(row=0, column=0, sticky=tk.W)
        self.epsilon_entry = ttk.Entry(params_frame, width=15)
        self.epsilon_entry.grid(row=0, column=1, pady=5)
        self.epsilon_entry.insert(0, "1e-6")
        
        ttk.Label(params_frame, text="Макс. внешних итераций:").grid(row=1, column=0, sticky=tk.W)
        self.max_outer_entry = ttk.Entry(params_frame, width=15)
        self.max_outer_entry.grid(row=1, column=1, pady=5)
        self.max_outer_entry.insert(0, "50")
        
        ttk.Label(params_frame, text="Макс. внутренних итераций:").grid(row=2, column=0, sticky=tk.W)
        self.max_inner_entry = ttk.Entry(params_frame, width=15)
        self.max_inner_entry.grid(row=2, column=1, pady=5)
        self.max_inner_entry.insert(0, "1000")
        
        # Кнопки управления
        ttk.Button(input_frame, text="Вычислить SVD", command=self.compute_svd).grid(row=7, column=0, pady=15)
        ttk.Button(input_frame, text="Очистить", command=self.clear_all).grid(row=7, column=1, pady=15)
        
        # Правая панель - результаты
        result_frame = ttk.LabelFrame(self.root, text="Результаты", padding=10)
        result_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Вкладки для результатов
        self.notebook = ttk.Notebook(result_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Вкладка с сингулярными значениями
        self.sigma_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.sigma_tab, text="Σ - Сингулярные значения")
        self.sigma_text = scrolledtext.ScrolledText(self.sigma_tab, width=60, height=10)
        self.sigma_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Вкладка с левыми сингулярными векторами
        self.Q_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.Q_tab, text="Q - Левые векторы")
        self.Q_text = scrolledtext.ScrolledText(self.Q_tab, width=60, height=10)
        self.Q_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Вкладка с правыми сингулярными векторами
        self.P_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.P_tab, text="P - Правые векторы")
        self.P_text = scrolledtext.ScrolledText(self.P_tab, width=60, height=10)
        self.P_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Вкладка с информацией
        self.info_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.info_tab, text="Информация")
        self.info_text = scrolledtext.ScrolledText(self.info_tab, width=60, height=10)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Вкладка с графиком
        self.plot_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.plot_tab, text="График сходимости")
        self.canvas_frame = ttk.Frame(self.plot_tab)
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Кнопка сравнения с numpy SVD
        ttk.Button(result_frame, text="Сравнить с numpy.linalg.svd", command=self.compare_with_numpy).pack(pady=10)
        
    def create_matrix(self):
        try:
            m = int(self.rows_entry.get())
            n = int(self.cols_entry.get())
            
            # Создаем случайную матрицу
            np.random.seed(42)  # Для воспроизводимости
            A = np.random.randn(m, n) * 2 + 1
            
            # Очищаем и заполняем текстовое поле
            self.matrix_text.delete(1.0, tk.END)
            for i in range(m):
                row = " ".join([f"{val:.4f}" for val in A[i]])
                self.matrix_text.insert(tk.END, row + "\n")
                
        except ValueError:
            messagebox.showerror("Ошибка", "Некорректные размеры матрицы")
    
    def parse_matrix(self) -> Optional[np.ndarray]:
        try:
            text = self.matrix_text.get(1.0, tk.END).strip()
            rows = text.split('\n')
            matrix = []
            
            for row in rows:
                if row.strip():
                    values = [float(x) for x in row.split()]
                    matrix.append(values)
            
            if not matrix:
                raise ValueError("Матрица пуста")
            
            # Проверяем, что все строки одинаковой длины
            n_cols = len(matrix[0])
            for row in matrix:
                if len(row) != n_cols:
                    raise ValueError("Все строки должны иметь одинаковое количество элементов")
            
            return np.array(matrix)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Некорректный формат матрицы: {str(e)}")
            return None
    
    def compute_svd(self):
        # Парсим матрицу
        A = self.parse_matrix()
        if A is None:
            return
        
        self.A = A  # Сохраняем матрицу
        
        # Получаем параметры
        try:
            epsilon = float(self.epsilon_entry.get())
            max_outer_iter = int(self.max_outer_entry.get())
            max_inner_iter = int(self.max_inner_entry.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Некорректные параметры алгоритма")
            return
        
        m, n = A.shape
        
        # Очищаем предыдущие результаты
        self.sigma_values = []
        self.Q_vectors = []
        self.P_vectors = []
        self.results = {}
        
        start_time = time.time()
        
        # Основной алгоритм SVD методом простых итераций
        A_k = A.copy()
        frobenius_norms = []
        iteration_info = []
        
        for k in range(max_outer_iter):
            # Сохраняем исходную A_k для вычисления нормы
            A_current = A_k.copy()
            
            # 1. Выбираем начальный вектор U единичной длины
            U = np.random.randn(m)
            U = U / np.linalg.norm(U)
            
            # Внутренние итерации для нахождения U и V
            prev_f_value = float('inf')
            inner_iter = 0
            
            for inner in range(max_inner_iter):
                # Вычисляем V при фиксированном U
                V = A_k.T @ U
                
                # Вычисляем U при фиксированном V
                U_new = A_k @ V
                v_norm_sq = V.T @ V
                if v_norm_sq != 0:
                    U_new = U_new / v_norm_sq
                
                # Вычисляем функцию f(U, V)
                W = np.outer(U_new, V)  # Матрица W = U * V^T
                f_value = 0.5 * np.sum((A_k - W) ** 2)
                
                # Проверка сходимости внутренних итераций
                if abs(prev_f_value - f_value) < epsilon or np.linalg.norm(U_new - U) < epsilon:
                    U_norm_new = np.linalg.norm(U_new)
                    if U_norm_new != 0:
                        U = U_new / U_norm_new
                    else:
                        U = U_new
                    break
                
                prev_f_value = f_value
                U_norm = np.linalg.norm(U_new)
                if U_norm != 0:
                    U = U_new / U_norm
                else:
                    U = U_new
                inner_iter += 1
            
            # Пересчитываем V для окончательного U
            V = A_k.T @ U
            
            # Вычисляем матрицу W_k
            W_k = np.outer(U, V)
            
            # Вычисляем сингулярное значение и преобразуем в Python float
            sigma_k = float(np.linalg.norm(U) * np.linalg.norm(V))
            
            # Нормируем векторы для получения сингулярных векторов
            U_norm = np.linalg.norm(U)
            V_norm = np.linalg.norm(V)
            
            if U_norm != 0:
                Q_k = U / U_norm
            else:
                Q_k = U
                
            if V_norm != 0:
                P_k = V / V_norm
            else:
                P_k = V
            
            # Сохраняем результаты
            self.sigma_values.append(sigma_k)
            self.Q_vectors.append(Q_k)
            self.P_vectors.append(P_k)
            
            # Вычисляем норму Фробениуса W_k
            w_norm = np.linalg.norm(W_k, 'fro')
            frobenius_norms.append(float(w_norm))
            
            # Сохраняем информацию об итерации
            iteration_info.append({
                'k': k + 1,
                'sigma': sigma_k,
                'w_norm': float(w_norm),
                'inner_iter': inner_iter,
                'f_value': float(f_value) if 'f_value' in locals() else 0.0
            })
            
            # Обновляем A_k для следующей итерации
            A_k = A_k - W_k
            
            # Проверка условия остановки
            if w_norm < epsilon or k >= min(m, n) - 1:
                break
        
        end_time = time.time()
        computation_time = end_time - start_time
        
        # Сохраняем результаты
        self.results = {
            'sigma': np.array(self.sigma_values, dtype=float),
            'Q': np.column_stack(self.Q_vectors) if self.Q_vectors else None,
            'P': np.column_stack(self.P_vectors) if self.P_vectors else None,
            'iterations': iteration_info,
            'time': computation_time,
            'frobenius_norms': frobenius_norms
        }
        
        # Отображаем результаты
        self.display_results()
        
        # Строим график сходимости
        self.plot_convergence()
    
    def display_results(self):
        # Очищаем текстовые поля
        self.sigma_text.delete(1.0, tk.END)
        self.Q_text.delete(1.0, tk.END)
        self.P_text.delete(1.0, tk.END)
        self.info_text.delete(1.0, tk.END)
        
        # Проверяем, что матрица существует
        if self.A is None:
            self.info_text.insert(tk.END, "Ошибка: матрица не загружена\n")
            return
        
        A = self.A  # Используем локальную переменную
        
        # Отображаем сингулярные значения
        self.sigma_text.insert(tk.END, "Сингулярные значения (σ_k):\n")
        self.sigma_text.insert(tk.END, "=" * 50 + "\n")
        for i, sigma in enumerate(self.sigma_values):
            self.sigma_text.insert(tk.END, f"σ_{i+1} = {sigma:.8f}\n")
        
        # Отображаем левые сингулярные векторы
        if self.Q_vectors:
            self.Q_text.insert(tk.END, "Левые сингулярные векторы (столбцы матрицы Q):\n")
            self.Q_text.insert(tk.END, "=" * 50 + "\n")
            Q_matrix = np.column_stack(self.Q_vectors)
            m, k = Q_matrix.shape
            for i in range(m):
                row_str = "  ".join([f"{Q_matrix[i,j]:.6f}" for j in range(k)])
                self.Q_text.insert(tk.END, f"{row_str}\n")
        
        # Отображаем правые сингулярные векторы
        if self.P_vectors:
            self.P_text.insert(tk.END, "Правые сингулярные векторы (столбцы матрицы P):\n")
            self.P_text.insert(tk.END, "=" * 50 + "\n")
            P_matrix = np.column_stack(self.P_vectors)
            n, k = P_matrix.shape
            for i in range(n):
                row_str = "  ".join([f"{P_matrix[i,j]:.6f}" for j in range(k)])
                self.P_text.insert(tk.END, f"{row_str}\n")
        
        # Отображаем информацию об итерациях
        self.info_text.insert(tk.END, "Информация об итерациях:\n")
        self.info_text.insert(tk.END, "=" * 50 + "\n")
        self.info_text.insert(tk.END, f"Исходная матрица: {A.shape[0]}x{A.shape[1]}\n")
        self.info_text.insert(tk.END, f"Найдено сингулярных значений: {len(self.sigma_values)}\n")
        self.info_text.insert(tk.END, f"Время вычисления: {self.results['time']:.4f} сек\n\n")
        
        self.info_text.insert(tk.END, "Детали итераций:\n")
        for info in self.results['iterations']:
            self.info_text.insert(tk.END, 
                f"Итерация {info['k']}: σ={info['sigma']:.6f}, "
                f"||W||={info['w_norm']:.6f}, "
                f"внутр.итер={info['inner_iter']}\n")
        
        # Приближение исходной матрицы
        if self.sigma_values and self.Q_vectors and self.P_vectors:
            k = len(self.sigma_values)
            Sigma = np.diag(self.sigma_values)
            Q = np.column_stack(self.Q_vectors)
            P = np.column_stack(self.P_vectors)
            
            A_approx = Q @ Sigma @ P.T
            error = np.linalg.norm(A - A_approx, 'fro')
            a_norm = np.linalg.norm(A, 'fro')
            
            self.info_text.insert(tk.END, "\n" + "=" * 50 + "\n")
            self.info_text.insert(tk.END, f"Приближение матрицы A:\n")
            self.info_text.insert(tk.END, f"Норма ошибки (Фробениуса): {error:.8f}\n")
            if a_norm != 0:
                self.info_text.insert(tk.END, f"Относительная ошибка: {error/a_norm:.8f}\n")
    
    def plot_convergence(self):
        # Очищаем предыдущий график
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        
        if not self.results.get('frobenius_norms') or not self.sigma_values:
            return
        
        # Создаем график
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        
        # График норм Фробениуса
        iterations = range(1, len(self.results['frobenius_norms']) + 1)
        ax1.plot(iterations, self.results['frobenius_norms'], 'b-o', linewidth=2, markersize=4)
        ax1.set_xlabel('Номер итерации (k)')
        ax1.set_ylabel('Норма Фробениуса ||W_k||')
        ax1.set_title('Сходимость нормы матрицы W_k')
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')
        
        # График сингулярных значений
        ax2.plot(iterations, self.sigma_values, 'r-s', linewidth=2, markersize=4)
        ax2.set_xlabel('Номер сингулярного значения')
        ax2.set_ylabel('Величина σ_k')
        ax2.set_title('Найденные сингулярные значения')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Встраиваем график в Tkinter
        canvas = FigureCanvasTkAgg(fig, self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def compare_with_numpy(self):
        if self.A is None:
            messagebox.showwarning("Предупреждение", "Сначала вычислите SVD методом простых итераций")
            return
        
        A = self.A  # Используем локальную переменную
        
        try:
            # Вычисляем SVD с помощью numpy
            U_np, S_np, Vt_np = np.linalg.svd(A, full_matrices=False)
            
            # Создаем новое окно для сравнения
            compare_window = tk.Toplevel(self.root)
            compare_window.title("Сравнение с numpy.linalg.svd")
            compare_window.geometry("1000x700")
            
            # Создаем текстовые поля для сравнения
            notebook = ttk.Notebook(compare_window)
            notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            # Вкладка сингулярных значений
            sigma_frame = ttk.Frame(notebook)
            notebook.add(sigma_frame, text="Сингулярные значения")
            
            sigma_text = scrolledtext.ScrolledText(sigma_frame, width=80, height=15)
            sigma_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            
            sigma_text.insert(tk.END, "Сравнение сингулярных значений:\n")
            sigma_text.insert(tk.END, "=" * 70 + "\n")
            sigma_text.insert(tk.END, f"{'Метод':<20} {'numpy.linalg.svd':<20} {'Разница':<20} {'Отн.ошибка':<20}\n")
            sigma_text.insert(tk.END, "-" * 70 + "\n")
            
            min_len = min(len(self.sigma_values), len(S_np))
            for i in range(min_len):
                diff = abs(self.sigma_values[i] - S_np[i])
                rel_error = diff / S_np[i] if S_np[i] != 0 else 0
                sigma_text.insert(tk.END, 
                    f"σ_{i+1}: {self.sigma_values[i]:<18.6f} {S_np[i]:<18.6f} "
                    f"{diff:<18.6f} {rel_error:<18.6f}\n")
            
            # Вкладка ошибок
            error_frame = ttk.Frame(notebook)
            notebook.add(error_frame, text="Ошибки приближения")
            
            error_text = scrolledtext.ScrolledText(error_frame, width=80, height=15)
            error_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            
            # Вычисляем приближения
            if self.sigma_values and self.Q_vectors and self.P_vectors:
                k = len(self.sigma_values)
                Sigma_our = np.diag(self.sigma_values)
                Q_our = np.column_stack(self.Q_vectors)
                P_our = np.column_stack(self.P_vectors)
                A_approx_our = Q_our @ Sigma_our @ P_our.T
                
                # Приближение numpy
                Sigma_np = np.diag(S_np)
                A_approx_np = U_np @ Sigma_np @ Vt_np
                
                # Ошибки
                error_our = np.linalg.norm(A - A_approx_our, 'fro')
                error_np = np.linalg.norm(A - A_approx_np, 'fro')
                a_norm = np.linalg.norm(A, 'fro')
                
                error_text.insert(tk.END, "Сравнение ошибок приближения:\n")
                error_text.insert(tk.END, "=" * 50 + "\n")
                error_text.insert(tk.END, f"Метод простых итераций:\n")
                error_text.insert(tk.END, f"  Норма ошибки: {error_our:.8f}\n")
                if a_norm != 0:
                    error_text.insert(tk.END, f"  Относительная ошибка: {error_our/a_norm:.8f}\n\n")
                error_text.insert(tk.END, f"numpy.linalg.svd:\n")
                error_text.insert(tk.END, f"  Норма ошибки: {error_np:.8f}\n")
                if a_norm != 0:
                    error_text.insert(tk.END, f"  Относительная ошибка: {error_np/a_norm:.8f}\n\n")
                
                # Разница между приближениями
                diff_approx = np.linalg.norm(A_approx_our - A_approx_np, 'fro')
                error_text.insert(tk.END, f"Разница между приближениями:\n")
                error_text.insert(tk.END, f"  ||A_approx(наш) - A_approx(numpy)|| = {diff_approx:.8f}\n")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при сравнении: {str(e)}")
    
    def clear_all(self):
        # Очищаем все поля
        self.matrix_text.delete(1.0, tk.END)
        self.sigma_text.delete(1.0, tk.END)
        self.Q_text.delete(1.0, tk.END)
        self.P_text.delete(1.0, tk.END)
        self.info_text.delete(1.0, tk.END)
        
        # Очищаем график
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        
        # Сбрасываем переменные
        self.A = None
        self.sigma_values = []
        self.Q_vectors = []
        self.P_vectors = []
        self.results = {}

def main():
    root = tk.Tk()
    app = SVDIterativeApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()