import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

class MetricTensorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Метрический тензор - Лабораторная работа")
        self.root.geometry("900x700")
        
        # Стиль
        style = ttk.Style()
        style.configure('TLabel', font=('Arial', 10))
        style.configure('TButton', font=('Arial', 10))
        
        # Создаем основную структуру
        self.create_widgets()
        
    def create_widgets(self):
        # Заголовок
        title_label = ttk.Label(self.root, text="Вычисление метрического тензора и скалярного произведения", 
                                font=('Arial', 14, 'bold'))
        title_label.pack(pady=10)
        
        # Основной фрейм
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Левая панель - ввод данных
        left_frame = ttk.LabelFrame(main_frame, text="Входные данные", padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Вектор A
        ttk.Label(left_frame, text="Вектор A в ортонормированном базисе:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.a_entries = []
        for i in range(3):
            entry = ttk.Entry(left_frame, width=10)
            entry.grid(row=0, column=i+1, padx=2)
            self.a_entries.append(entry)
        
        # Вектор B
        ttk.Label(left_frame, text="Вектор B в ортонормированном базисе:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.b_entries = []
        for i in range(3):
            entry = ttk.Entry(left_frame, width=10)
            entry.grid(row=1, column=i+1, padx=2)
            self.b_entries.append(entry)
        
        # Базисные векторы нового базиса
        ttk.Label(left_frame, text="Новый базис в ортонормированном базисе:", 
                 font=('Arial', 9, 'bold')).grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(15, 5))
        
        labels = ["E₁' =", "E₂' =", "E₃' ="]
        self.basis_entries = []
        
        for i in range(3):
            ttk.Label(left_frame, text=labels[i]).grid(row=i+3, column=0, sticky=tk.W, pady=5)
            row_entries = []
            for j in range(3):
                entry = ttk.Entry(left_frame, width=10)
                entry.grid(row=i+3, column=j+1, padx=2)
                row_entries.append(entry)
            self.basis_entries.append(row_entries)
        
        # Кнопка вычисления
        ttk.Button(left_frame, text="Вычислить", command=self.calculate).grid(row=6, column=0, columnspan=4, pady=20)
        
        # Кнопка примера из лабораторной
        ttk.Button(left_frame, text="Загрузить пример из ЛР", command=self.load_example).grid(row=7, column=0, columnspan=4, pady=5)
        
        # Правая панель - результаты
        right_frame = ttk.LabelFrame(main_frame, text="Результаты", padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Матрица перехода E
        ttk.Label(right_frame, text="Матрица перехода E:", font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        self.e_matrix_text = tk.Text(right_frame, height=4, width=40, font=('Courier', 10))
        self.e_matrix_text.pack(fill=tk.X, pady=(0, 10))
        
        # Метрический тензор G
        ttk.Label(right_frame, text="Метрический тензор G = EᵀE:", font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        self.g_matrix_text = tk.Text(right_frame, height=4, width=40, font=('Courier', 10))
        self.g_matrix_text.pack(fill=tk.X, pady=(0, 10))
        
        # Скалярное произведение
        ttk.Label(right_frame, text="Скалярное произведение:", font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        
        self.result_frame = ttk.Frame(right_frame)
        self.result_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(self.result_frame, text="A · B в старом базисе:").grid(row=0, column=0, sticky=tk.W)
        self.old_dot_product = ttk.Label(self.result_frame, text="", font=('Courier', 10))
        self.old_dot_product.grid(row=0, column=1, padx=10)
        
        ttk.Label(self.result_frame, text="A · B в новом базисе:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.new_dot_product = ttk.Label(self.result_frame, text="", font=('Courier', 10, 'bold'))
        self.new_dot_product.grid(row=1, column=1, padx=10, pady=5)
        
        # Проверка линейной независимости
        self.independence_label = ttk.Label(right_frame, text="", font=('Arial', 10))
        self.independence_label.pack(anchor=tk.W, pady=10)
        
        # Текстовое поле для подробного вывода
        ttk.Label(right_frame, text="Подробные вычисления:", font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=(10, 5))
        self.detailed_text = tk.Text(right_frame, height=10, width=50, font=('Courier', 9))
        self.detailed_text.pack(fill=tk.BOTH, expand=True)
        
        # Полоса прокрутки для подробного текста
        scrollbar = ttk.Scrollbar(self.detailed_text)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.detailed_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.detailed_text.yview)
    
    def load_example(self):
        """Загружает пример из лабораторной работы"""
        # Векторы из примера
        a_values = ["7", "6", "5"]
        b_values = ["1", "2", "3"]
        
        # Новый базис из примера
        basis_values = [
            ["-7", "2", "1"],
            ["6", "-2", "1"],
            ["-4", "1", "2"]
        ]
        
        # Заполняем поля ввода
        for i in range(3):
            self.a_entries[i].delete(0, tk.END)
            self.a_entries[i].insert(0, a_values[i])
            
            self.b_entries[i].delete(0, tk.END)
            self.b_entries[i].insert(0, b_values[i])
            
            for j in range(3):
                self.basis_entries[i][j].delete(0, tk.END)
                self.basis_entries[i][j].insert(0, basis_values[i][j])
    
    def calculate(self):
        """Выполняет вычисления"""
        try:
            # Получаем данные из полей ввода
            A = np.array([float(entry.get()) for entry in self.a_entries])
            B = np.array([float(entry.get()) for entry in self.b_entries])
            
            # Получаем новый базис
            basis_matrix = []
            for i in range(3):
                row = [float(entry.get()) for entry in self.basis_entries[i]]
                basis_matrix.append(row)
            
            basis_matrix = np.array(basis_matrix).T  # Транспонируем, чтобы столбцы были базисными векторами
            
            # Проверяем линейную независимость
            det = np.linalg.det(basis_matrix)
            
            if abs(det) < 1e-10:
                self.independence_label.config(text=f"Векторы линейно зависимы! det = {det:.6f}", foreground="red")
                messagebox.showerror("Ошибка", "Векторы нового базиса линейно зависимы! Выберите другой базис.")
                return
            else:
                self.independence_label.config(text=f"Векторы линейно независимы. det = {det:.6f}", foreground="green")
            
            # 1. Находим матрицу перехода E (обратную к матрице нового базиса)
            E = np.linalg.inv(basis_matrix)
            
            # 2. Вычисляем метрический тензор G = Eᵀ * E
            G = E.T @ E
            
            # 3. Вычисляем скалярное произведение в старом базисе
            dot_old = np.dot(A, B)
            
            # 4. Вычисляем скалярное произведение в новом базисе: Aᵀ * G * B
            dot_new = A.T @ G @ B
            
            # Форматируем вывод матриц
            def format_matrix(matrix):
                return '\n'.join([' '.join([f'{val:10.4f}' for val in row]) for row in matrix])
            
            # Выводим результаты
            self.e_matrix_text.delete(1.0, tk.END)
            self.e_matrix_text.insert(1.0, format_matrix(E))
            
            self.g_matrix_text.delete(1.0, tk.END)
            self.g_matrix_text.insert(1.0, format_matrix(G))
            
            self.old_dot_product.config(text=f"{dot_old:.4f}")
            self.new_dot_product.config(text=f"{dot_new:.4f}")
            
            # Подробные вычисления
            self.detailed_text.delete(1.0, tk.END)
            details = "="*60 + "\n"
            details += "ПОДРОБНЫЕ ВЫЧИСЛЕНИЯ:\n"
            details += "="*60 + "\n\n"
            
            details += "1. ИСХОДНЫЕ ДАННЫЕ:\n"
            details += f"   Вектор A = {A}\n"
            details += f"   Вектор B = {B}\n\n"
            details += "   Новый базис (столбцы):\n"
            for i in range(3):
                details += f"   E{i+1}' = {basis_matrix[:, i]}\n"
            
            details += f"\n2. ОПРЕДЕЛИТЕЛЬ МАТРИЦЫ БАЗИСА: {det:.6f}\n"
            
            details += "\n3. МАТРИЦА ПЕРЕХОДА E (обратная к матрице базиса):\n"
            for i in range(3):
                details += "   " + " ".join([f"{val:8.4f}" for val in E[i]]) + "\n"
            
            details += "\n4. МЕТРИЧЕСКИЙ ТЕНЗОР G = EᵀE:\n"
            for i in range(3):
                details += "   " + " ".join([f"{val:8.4f}" for val in G[i]]) + "\n"
            
            details += f"\n5. СКАЛЯРНОЕ ПРОИЗВЕДЕНИЕ В СТАРОМ БАЗИСЕ:\n"
            details += f"   A·B = {dot_old:.4f}\n\n"
            
            details += f"6. СКАЛЯРНОЕ ПРОИЗВЕДЕНИЕ В НОВОМ БАЗИСЕ:\n"
            details += f"   A'·B' = Aᵀ * G * B = {dot_new:.4f}\n\n"
            
            details += "="*60
            
            self.detailed_text.insert(1.0, details)
            
        except np.linalg.LinAlgError as e:
            messagebox.showerror("Ошибка вычислений", f"Ошибка при вычислениях: {str(e)}")
        except ValueError:
            messagebox.showerror("Ошибка ввода", "Пожалуйста, введите корректные числовые значения во все поля!")

def main():
    root = tk.Tk()
    app = MetricTensorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()