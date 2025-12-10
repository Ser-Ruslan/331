import itertools
import tkinter as tk
from tkinter import ttk, messagebox
from typing import List, Tuple, Optional


class KemenyMedianApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Медиана Кемени - Экспертные оценки")
        self.root.geometry("900x700")
        
        # Переменные
        self.num_experts = tk.IntVar(value=3)
        self.num_options = tk.IntVar(value=5)
        self.expert_entries: List[List[tk.Entry]] = []
        self.result_text: Optional[tk.Text] = None
        
        self.create_widgets()
        
    def create_widgets(self):
        # Заголовок
        title_label = tk.Label(
            self.root, 
            text="МАТЕМАТИКА ЭКСПЕРТНЫХ ОЦЕНОК\nРасчет медианы Кемени",
            font=("Arial", 16, "bold"),
            justify=tk.CENTER
        )
        title_label.pack(pady=10)
        
        # Фрейм для ввода параметров
        param_frame = tk.Frame(self.root)
        param_frame.pack(pady=10, padx=20, fill=tk.X)
        
        tk.Label(param_frame, text="Количество экспертов (m):", font=("Arial", 10)).grid(row=0, column=0, sticky=tk.W, padx=5)
        experts_spin = tk.Spinbox(param_frame, from_=2, to=10, textvariable=self.num_experts, width=10)
        experts_spin.grid(row=0, column=1, padx=5)
        
        tk.Label(param_frame, text="Количество вариантов (n):", font=("Arial", 10)).grid(row=0, column=2, sticky=tk.W, padx=20)
        options_spin = tk.Spinbox(param_frame, from_=2, to=8, textvariable=self.num_options, width=10)
        options_spin.grid(row=0, column=3, padx=5)
        
        # Кнопка создания таблицы
        create_btn = tk.Button(
            param_frame, 
            text="Создать таблицу", 
            command=self.create_ranking_table,
            bg="#4CAF50", fg="white", font=("Arial", 10, "bold")
        )
        create_btn.grid(row=0, column=4, padx=5)
        
        # Кнопка загрузки примера из лекции
        example_btn = tk.Button(
            param_frame, 
            text="Загрузить пример из лекции", 
            command=self.load_lecture_example,
            bg="#FF9800", fg="white", font=("Arial", 10, "bold")
        )
        example_btn.grid(row=0, column=5, padx=5)
        
        # Кнопка очистки
        clear_btn = tk.Button(
            param_frame, 
            text="Очистить все", 
            command=self.clear_all,
            bg="#f44336", fg="white", font=("Arial", 10, "bold")
        )
        clear_btn.grid(row=0, column=6, padx=5)
        
        # Фрейм для таблицы ранжировок
        self.table_frame = tk.Frame(self.root)
        self.table_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        # Фрейм для результатов
        result_frame = tk.Frame(self.root)
        result_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        tk.Label(result_frame, text="Результаты:", font=("Arial", 12, "bold")).pack(anchor=tk.W)
        
        # Инициализируем result_text
        self.result_text = tk.Text(result_frame, height=15, width=80, font=("Consolas", 10))
        scrollbar = tk.Scrollbar(result_frame, command=self.result_text.yview)
        self.result_text.config(yscrollcommand=scrollbar.set)
        
        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Кнопка расчета
        calc_btn = tk.Button(
            self.root, 
            text="РАССЧИТАТЬ МЕДИАНУ КЕМЕНИ", 
            command=self.calculate_kemeny_median,
            bg="#2196F3", fg="white", font=("Arial", 12, "bold"),
            height=2, width=30
        )
        calc_btn.pack(pady=15)
        
        # Загружаем пример из лекции при запуске
        self.load_lecture_example()
    
    def create_ranking_table(self):
        # Очищаем предыдущую таблицу
        for widget in self.table_frame.winfo_children():
            widget.destroy()
        
        m = self.num_experts.get()
        n = self.num_options.get()
        
        # Создаем заголовок таблицы
        headers = ["Эксперт"] + [f"Вар. {i+1}" for i in range(n)]
        
        for col, header in enumerate(headers):
            label = tk.Label(self.table_frame, text=header, font=("Arial", 10, "bold"), 
                           borderwidth=1, relief="solid", width=15, height=2)
            label.grid(row=0, column=col, sticky="nsew")
        
        # Создаем строки для экспертов
        self.expert_entries = []
        for row in range(m):
            row_entries = []
            # Номер эксперта
            exp_label = tk.Label(self.table_frame, text=f"Эксп. {row+1}", 
                               font=("Arial", 10), borderwidth=1, relief="solid", width=15)
            exp_label.grid(row=row+1, column=0, sticky="nsew")
            
            # Поля ввода для каждого варианта
            for col in range(n):
                entry = tk.Entry(self.table_frame, font=("Arial", 10), justify="center", width=15)
                entry.grid(row=row+1, column=col+1, sticky="nsew", padx=1, pady=1)
                row_entries.append(entry)
            
            self.expert_entries.append(row_entries)
        
        # Настраиваем веса колонок
        for i in range(n+1):
            self.table_frame.grid_columnconfigure(i, weight=1)
    
    def load_lecture_example(self):
        """Загружает пример данных из лекции (3 эксперта, 5 вариантов)"""
        # Данные из лекции (стр. 1-2 PDF)
        lecture_example = {
            "num_experts": 3,
            "num_options": 5,
            "rankings": [
                [4, 1, 2, 3, 5],  # Эксперт 1
                [5, 1, 2, 4, 3],  # Эксперт 2
                [4, 2, 3, 5, 1]   # Эксперт 3
            ]
        }
        
        # Устанавливаем параметры
        self.num_experts.set(lecture_example["num_experts"])
        self.num_options.set(lecture_example["num_options"])
        
        # Создаем таблицу
        self.create_ranking_table()
        
        # Заполняем таблицу данными из лекции
        for i, expert_ranking in enumerate(lecture_example["rankings"]):
            for j, value in enumerate(expert_ranking):
                if i < len(self.expert_entries) and j < len(self.expert_entries[i]):
                    self.expert_entries[i][j].delete(0, tk.END)
                    self.expert_entries[i][j].insert(0, str(value))
        
        # Добавляем информацию в результаты
        if self.result_text:
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "="*80 + "\n")
            self.result_text.insert(tk.END, "ЗАГРУЖЕН ПРИМЕР ИЗ ЛЕКЦИИ\n")
            self.result_text.insert(tk.END, "="*80 + "\n\n")
            self.result_text.insert(tk.END, "Параметры:\n")
            self.result_text.insert(tk.END, f"• Количество экспертов (m): {lecture_example['num_experts']}\n")
            self.result_text.insert(tk.END, f"• Количество вариантов (n): {lecture_example['num_options']}\n\n")
            
            self.result_text.insert(tk.END, "Данные экспертов:\n")
            self.result_text.insert(tk.END, "-"*40 + "\n")
            
            expert_names = ["Эксперт 1", "Эксперт 2", "Эксперт 3"]
            for i, (name, ranking) in enumerate(zip(expert_names, lecture_example["rankings"])):
                self.result_text.insert(tk.END, f"{name}: {ranking}\n")
                # Расшифровка ранжировки
                self.result_text.insert(tk.END, f"  (1 - лучший, 5 - худший)\n")
                for j, rank in enumerate(ranking):
                    if rank == 1:
                        self.result_text.insert(tk.END, f"    Вариант {j+1} → ранг {rank} (самый лучший)\n")
                    elif rank == lecture_example["num_options"]:
                        self.result_text.insert(tk.END, f"    Вариант {j+1} → ранг {rank} (самый худший)\n")
                self.result_text.insert(tk.END, "\n")
            
            self.result_text.insert(tk.END, "Ожидаемый результат из лекции (стр. 3 PDF):\n")
            self.result_text.insert(tk.END, "-"*40 + "\n")
            self.result_text.insert(tk.END, "• Медиана Кемени: мнение Эксперта 2 [5, 1, 2, 4, 3]\n")
            self.result_text.insert(tk.END, "• Лучший вариант: Вариант 2 (имеет ранг 1)\n")
            self.result_text.insert(tk.END, "• Расстояния между экспертами:\n")
            self.result_text.insert(tk.END, "  d(Эксперт1, Эксперт2) = 4\n")
            self.result_text.insert(tk.END, "  d(Эксперт1, Эксперт3) = 10\n")
            self.result_text.insert(tk.END, "  d(Эксперт2, Эксперт3) = 6\n\n")
            self.result_text.insert(tk.END, "Нажмите 'РАССЧИТАТЬ МЕДИАНУ КЕМЕНИ' для проверки.\n")
    
    def clear_all(self):
        """Очищает все поля ввода и результаты"""
        # Создаем чистую таблицу
        self.create_ranking_table()
        
        # Очищаем результаты
        if self.result_text:
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "Все поля очищены.\n")
            self.result_text.insert(tk.END, "Введите новые данные или загрузите пример из лекции.\n")
    
    def get_rankings(self) -> Optional[List[List[int]]]:
        """Получает ранжировки от экспертов"""
        m = self.num_experts.get()
        n = self.num_options.get()
        
        rankings = []
        for i in range(m):
            expert_ranking = []
            for j in range(n):
                try:
                    value = int(self.expert_entries[i][j].get())
                    expert_ranking.append(value)
                except ValueError:
                    messagebox.showerror("Ошибка", f"Некорректное значение у эксперта {i+1}, вариант {j+1}")
                    return None
            
            # Проверяем, что это перестановка чисел 1..n
            if sorted(expert_ranking) != list(range(1, n+1)):
                messagebox.showerror("Ошибка", 
                    f"У эксперта {i+1} ранжировка должна содержать все числа от 1 до {n} без повторений")
                return None
            
            rankings.append(expert_ranking)
        
        return rankings
    
    def ranking_to_preference_matrix(self, ranking: List[int]) -> List[List[int]]:
        """Преобразует ранжировку в матрицу предпочтений"""
        n = len(ranking)
        matrix = [[0] * n for _ in range(n)]
        
        # Создаем словарь: вариант -> ранг
        rank_dict = {i+1: ranking[i] for i in range(n)}
        
        # Заполняем матрицу предпочтений
        for i in range(1, n+1):
            for j in range(1, n+1):
                if i != j:
                    # 1 если вариант i лучше (имеет меньший ранг) варианта j
                    matrix[i-1][j-1] = 1 if rank_dict[i] < rank_dict[j] else 0
        
        return matrix
    
    def kemeny_distance(self, matrix1: List[List[int]], matrix2: List[List[int]]) -> int:
        """Вычисляет расстояние Кемени между двумя матрицами"""
        n = len(matrix1)
        distance = 0
        for i in range(n):
            for j in range(n):
                distance += abs(matrix1[i][j] - matrix2[i][j])
        return distance
    
    def calculate_kemeny_median(self):
        """Основной расчет медианы Кемени"""
        # Проверяем, что result_text инициализирован
        if self.result_text is None:
            return
        
        # Получаем ранжировки
        rankings = self.get_rankings()
        if rankings is None:
            return
        
        m = len(rankings)
        n = len(rankings[0])
        
        # Преобразуем ранжировки экспертов в матрицы предпочтений
        expert_matrices = [self.ranking_to_preference_matrix(r) for r in rankings]
        
        # Очищаем результаты
        self.result_text.delete(1.0, tk.END)
        
        # Выводим введенные данные
        self.result_text.insert(tk.END, "="*80 + "\n")
        self.result_text.insert(tk.END, "ВВЕДЕННЫЕ ДАННЫЕ\n")
        self.result_text.insert(tk.END, "="*80 + "\n\n")
        
        for i, ranking in enumerate(rankings):
            self.result_text.insert(tk.END, f"Эксперт {i+1}: {ranking}\n")
        
        # Вычисляем расстояния между экспертными матрицами
        self.result_text.insert(tk.END, "\n" + "="*80 + "\n")
        self.result_text.insert(tk.END, "РАССТОЯНИЯ КЕМЕНИ МЕЖДУ ЭКСПЕРТАМИ\n")
        self.result_text.insert(tk.END, "="*80 + "\n\n")
        
        distances = []
        for i in range(m):
            for j in range(i+1, m):
                d = self.kemeny_distance(expert_matrices[i], expert_matrices[j])
                distances.append((i, j, d))
                self.result_text.insert(tk.END, f"d(Эксперт{i+1}, Эксперт{j+1}) = {d}\n")
        
        # Генерируем все возможные ранжировки (все перестановки)
        self.result_text.insert(tk.END, "\n" + "="*80 + "\n")
        self.result_text.insert(tk.END, "ПОИСК МЕДИАНЫ КЕМЕНИ\n")
        self.result_text.insert(tk.END, "="*80 + "\n\n")
        
        self.result_text.insert(tk.END, f"Генерируем все {n}! = {self.factorial(n)} возможных ранжировок...\n")
        
        all_rankings = list(itertools.permutations(range(1, n+1)))
        
        # Ищем медиану Кемени
        min_distance = float('inf')
        median_rankings = []
        
        for candidate_ranking in all_rankings:
            candidate_matrix = self.ranking_to_preference_matrix(list(candidate_ranking))
            
            # Сумма расстояний до всех экспертов
            total_distance = 0
            for expert_matrix in expert_matrices:
                total_distance += self.kemeny_distance(candidate_matrix, expert_matrix)
            
            if total_distance < min_distance:
                min_distance = total_distance
                median_rankings = [candidate_ranking]
            elif total_distance == min_distance:
                median_rankings.append(candidate_ranking)
        
        # Выводим результаты
        self.result_text.insert(tk.END, f"\nМинимальная сумма расстояний: {min_distance}\n")
        self.result_text.insert(tk.END, f"Найдено оптимальных ранжировок: {len(median_rankings)}\n\n")
        
        self.result_text.insert(tk.END, "МЕДИАННЫЕ РАНЖИРОВКИ КЕМЕНИ:\n")
        self.result_text.insert(tk.END, "-"*40 + "\n")
        
        for i, ranking in enumerate(median_rankings, 1):
            self.result_text.insert(tk.END, f"{i}. {ranking}\n")
        
        # Определяем лучший вариант
        if median_rankings:
            best_option = median_rankings[0].index(1) + 1  # Находим вариант с рангом 1
            self.result_text.insert(tk.END, "\n" + "="*80 + "\n")
            self.result_text.insert(tk.END, "РЕКОМЕНДАЦИЯ ДЛЯ ЛПР\n")
            self.result_text.insert(tk.END, "="*80 + "\n\n")
            self.result_text.insert(tk.END, f"На основе медианы Кемени рекомендуется выбрать:\n")
            self.result_text.insert(tk.END, f"✓ ВАРИАНТ №{best_option} (имеет ранг 1 в медианной ранжировке)\n")
            
            # Выводим полную ранжировку
            self.result_text.insert(tk.END, f"\nПолная медианная ранжировка: {median_rankings[0]}\n")
            self.result_text.insert(tk.END, "где: 1 - лучший, " + f"{n} - худший\n")
            
            # Сравниваем с ожидаемым результатом из лекции
            if m == 3 and n == 5:
                self.result_text.insert(tk.END, "\n" + "="*80 + "\n")
                self.result_text.insert(tk.END, "СРАВНЕНИЕ С ЛЕКЦИЕЙ\n")
                self.result_text.insert(tk.END, "="*80 + "\n")
                self.result_text.insert(tk.END, "Ожидаемый результат (стр. 3 PDF):\n")
                self.result_text.insert(tk.END, "• Медиана Кемени: мнение Эксперта 2 [5, 1, 2, 4, 3]\n")
                self.result_text.insert(tk.END, "• Лучший вариант: Вариант 2\n")
                self.result_text.insert(tk.END, "• Сумма расстояний: 10\n")
                
                # Проверяем совпадение
                if list(median_rankings[0]) == [5, 1, 2, 4, 3]:
                    self.result_text.insert(tk.END, "\n✓ Результат совпадает с лекцией!\n")
                else:
                    self.result_text.insert(tk.END, "\n⚠ Результат отличается от лекции\n")
    
    def factorial(self, n: int) -> int:
        """Вычисляет факториал"""
        result = 1
        for i in range(1, n+1):
            result *= i
        return result


def main():
    root = tk.Tk()
    app = KemenyMedianApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()