import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

class QRAlgorithmApp:
    def __init__(self, root):
        self.root = root
        self.root.title("QR-алгоритм - Вычисление собственных значений")
        
        self.setup_ui()
        
    def setup_ui(self):
        # Фрейм ввода матрицы
        input_frame = ttk.Frame(self.root, padding="10")
        input_frame.grid(row=0, column=0, sticky="wens")
        
        ttk.Label(input_frame, text="Ввод матрицы (5×5):").grid(row=0, column=0, columnspan=6, pady=5)
        
        self.matrix_entries = []
        for i in range(5):
            row_entries = []
            for j in range(5):
                entry = ttk.Entry(input_frame, width=8)
                entry.grid(row=i+1, column=j, padx=2, pady=2)
                row_entries.append(entry)
            self.matrix_entries.append(row_entries)
        
        # Фрейм кнопок
        button_frame = ttk.Frame(self.root, padding="10")
        button_frame.grid(row=1, column=0, sticky="we")
        
        ttk.Button(button_frame, text="Вычислить собственные значения", 
                  command=self.calculate_eigenvalues).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Очистить", 
                  command=self.clear_matrix).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Тестовые примеры", 
                  command=self.show_test_examples).pack(side=tk.LEFT, padx=5)
        
        # Фрейм результатов
        results_frame = ttk.Frame(self.root, padding="10")
        results_frame.grid(row=2, column=0, sticky="wens")
        
        ttk.Label(results_frame, text="Результаты:").grid(row=0, column=0, sticky="w", pady=5)
        
        self.result_text = tk.Text(results_frame, height=8, width=60)
        self.result_text.grid(row=1, column=0, sticky="wens")
        
        scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=self.result_text.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.result_text.configure(yscrollcommand=scrollbar.set)
        
        # Настройка весов сетки
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(1, weight=1)
    
    def qr_decomposition(self, A):
        n = A.shape[0]
        Q = A.astype(float).copy()
        R = np.zeros((n, n))
        
        for j in range(n):
            # Вычисление нормы j-го столбца
            norm = np.sqrt(np.sum(Q[:, j]**2))
            R[j, j] = norm
            
            # Нормализация j-го столбца Q
            if norm != 0:
                Q[:, j] = Q[:, j] / norm
            else:
                Q[:, j] = 0
            
            # Ортогонализация оставшихся столбцов
            for k in range(j+1, n):
                R[j, k] = np.dot(Q[:, j], Q[:, k])
                Q[:, k] = Q[:, k] - Q[:, j] * R[j, k]
        
        return Q, R
    
    def qr_algorithm(self, A, iterations=300):
        current_A = A.astype(float).copy()
        
        for i in range(iterations):
            Q, R = self.qr_decomposition(current_A)
            current_A = R @ Q
        
        # Извлечение собственных значений из диагонали
        eigenvalues = np.diag(current_A)
        
        # Сортировка по убыванию
        eigenvalues = np.sort(eigenvalues)[::-1]
        
        return eigenvalues, current_A
    
    def calculate_eigenvalues(self):
        try:
            # Чтение матрицы из полей ввода
            matrix = []
            for i in range(5):
                row = []
                for j in range(5):
                    value = self.matrix_entries[i][j].get()
                    if value == "":
                        messagebox.showerror("Ошибка", f"Пустая ячейка в позиции ({i+1}, {j+1})")
                        return
                    row.append(float(value))
                matrix.append(row)
            
            A = np.array(matrix)
            
            # Вычисление собственных значений с помощью QR-алгоритма
            eigenvalues, final_matrix = self.qr_algorithm(A)
            
            # Вывод результатов
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "Приближенные собственные значения:\n")
            for i, val in enumerate(eigenvalues, 1):
                self.result_text.insert(tk.END, f"λ{i} = {val:.6f}\n")
            
            self.result_text.insert(tk.END, "\nФинальная матрица (после 300 итераций):\n")
            for row in final_matrix:
                self.result_text.insert(tk.END, " ".join([f"{x:10.6f}" for x in row]) + "\n")
                
        except ValueError as e:
            messagebox.showerror("Ошибка", "Пожалуйста, введите корректные числа во все ячейки")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Произошла ошибка: {str(e)}")
    
    def clear_matrix(self):
        for i in range(5):
            for j in range(5):
                self.matrix_entries[i][j].delete(0, tk.END)
        self.result_text.delete(1.0, tk.END)
    
    def show_test_examples(self):
        examples_window = tk.Toplevel(self.root)
        examples_window.title("Тестовые примеры")
        examples_window.geometry("450x350")
        
        examples = [
            ("Пример 1", [
                [2, 2, 2, 1, 2],
                [2, 0, 2, 1, 1],
                [1, 0, 1, 1, 0],
                [1, 0, 2, 2, 2],
                [1, 0, 0, 2, 2]
            ], [6, 2, 1, -1, -1]),
            
            ("Пример 2", [
                [2, 0, 0, 1, 0],
                [3, 3, 1, 1, 2],
                [1, 0, 0, 2, 2],
                [1, 0, 0, 2, 0],
                [0, 0, 1, 2, 1]
            ], [3, 3, 2, 1, -1]),
            
            ("Пример 3", [
                [3, 0, 0, 0, 0],
                [2, 2, 0, 1, 2],
                [3, 0, 2, 3, 3],
                [0, 0, 0, 1, 0],
                [3, 1, 0, 0, 3]
            ], [4, 3, 2, 1, 1]),
            
            ("Пример 4", [
                [1, 2, 0, 3, 0],
                [1, 1, 1, 3, 2],
                [0, 1, 1, 0, 3],
                [3, 3, 3, 2, 3],
                [0, 1, 0, 0, 0]
            ], [7, 1, -1, -1, -1])
        ]
        
        ttk.Label(examples_window, text="Выберите тестовый пример для загрузки:", 
                 font=("Arial", 10, "bold")).pack(pady=10)
        
        for idx, (name, matrix, expected) in enumerate(examples):
            frame = ttk.Frame(examples_window, padding="5")
            frame.pack(fill=tk.X, padx=10, pady=3)
            
            ttk.Label(frame, text=name, font=("Arial", 9, "bold")).pack(anchor=tk.W)
            ttk.Button(frame, text="Загрузить", 
                      command=lambda m=matrix: self.load_matrix(m)).pack(side=tk.RIGHT)
            
            expected_str = ", ".join([f"{x}" for x in expected])
            ttk.Label(frame, text=f"Ожидаемые значения: [{expected_str}]", 
                     font=("Arial", 8)).pack(anchor=tk.W)
    
    def load_matrix(self, matrix):
        self.clear_matrix()
        for i in range(5):
            for j in range(5):
                self.matrix_entries[i][j].insert(0, str(matrix[i][j]))
        
        # Показать сообщение об успешной загрузке
        messagebox.showinfo("Успех", "Матрица успешно загружена!\nНажмите 'Вычислить собственные значения' для расчета.")

def main():
    root = tk.Tk()
    app = QRAlgorithmApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()