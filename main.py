import numpy as np
import random
import math

class ArtificialBeeColony:
    def __init__(self, objective_func, bounds, num_scouts=50, radius=0.5, 
                 best_sites=10, best_bees=15, persp_sites=15, persp_bees=5, 
                 max_iter=100, convergence_threshold=1e-6):
        """
        Инициализация алгоритма пчелиного роя
        
        Parameters:
        objective_func: целевая функция для минимизации
        bounds: границы области поиска [(min1, max1), (min2, max2), ...]
        num_scouts: количество разведчиков (S)
        radius: начальный радиус окрестности (R)
        best_sites: количество лучших участков (N)
        persp_sites: количество перспективных участков (M)
        best_bees: количество пчел для лучших участков (L)
        persp_bees: количество пчел для перспективных участков (P)
        max_iter: максимальное количество итераций
        convergence_threshold: порог сходимости
        """
        self.objective_func = objective_func
        self.bounds = bounds
        self.dimension = len(bounds)
        self.num_scouts = num_scouts
        self.radius = radius
        self.best_sites = best_sites
        self.persp_sites = persp_sites
        self.best_bees = best_bees
        self.persp_bees = persp_bees
        self.max_iter = max_iter
        self.convergence_threshold = convergence_threshold
        
        # Проверка корректности параметров
        assert best_sites + persp_sites <= num_scouts, "N + M должно быть <= S"
        
        # Лучшее решение
        self.best_solution = None
        self.best_fitness = float('inf')
        
    def initialize_population(self):
        """Инициализация начальной популяции разведчиков"""
        population = []
        for _ in range(self.num_scouts):
            individual = []
            for bound in self.bounds:
                individual.append(random.uniform(bound[0], bound[1]))
            population.append(individual)
        return population
    
    def evaluate_population(self, population):
        """Вычисление значений целевой функции для популяции"""
        return [self.objective_func(ind) for ind in population]
    
    def generate_neighbor(self, center, radius):
        """Генерация точки в окрестности центра"""
        neighbor = []
        for i, (min_val, max_val) in enumerate(self.bounds):
            # Генерация в гиперкубе вокруг центра
            lower_bound = max(min_val, center[i] - radius)
            upper_bound = min(max_val, center[i] + radius)
            neighbor.append(random.uniform(lower_bound, upper_bound))
        return neighbor
    
    def should_merge_sites(self, site1, site2, radius):
        """Проверка, нужно ли объединять два участка"""
        distance = np.linalg.norm(np.array(site1) - np.array(site2))
        return distance <= 2 * radius
    
    def optimize(self):
        """Основной алгоритм оптимизации"""
        # Шаг 1: Инициализация
        population = self.initialize_population()
        fitness = self.evaluate_population(population)
        
        # Запоминаем лучшее решение
        best_idx = np.argmin(fitness)
        self.best_solution = population[best_idx]
        self.best_fitness = fitness[best_idx]
        
        prev_best_fitness = self.best_fitness
        radius = self.radius
        
        for iteration in range(self.max_iter):
            # Шаг 2: Сортировка участков по качеству
            sorted_indices = np.argsort(fitness)
            sorted_population = [population[i] for i in sorted_indices]
            sorted_fitness = [fitness[i] for i in sorted_indices]
            
            # Выбор лучших и перспективных участков
            best_sites_pop = sorted_population[:self.best_sites]
            persp_sites_pop = sorted_population[self.best_sites:self.best_sites + self.persp_sites]
            
            new_population = []
            new_fitness = []
            
            # Шаг 3: Исследование лучших участков
            for site in best_sites_pop:
                site_fitness = self.objective_func(site)
                best_in_neighborhood = site
                best_neighbor_fitness = site_fitness
                
                # Генерация пчел в окрестности
                for _ in range(self.best_bees):
                    neighbor = self.generate_neighbor(site, radius)
                    neighbor_fitness = self.objective_func(neighbor)
                    
                    if neighbor_fitness < best_neighbor_fitness:
                        best_in_neighborhood = neighbor
                        best_neighbor_fitness = neighbor_fitness
                
                new_population.append(best_in_neighborhood)
                new_fitness.append(best_neighbor_fitness)
            
            # Шаг 4: Исследование перспективных участков
            for site in persp_sites_pop:
                site_fitness = self.objective_func(site)
                best_in_neighborhood = site
                best_neighbor_fitness = site_fitness
                
                # Генерация пчел в окрестности
                for _ in range(self.persp_bees):
                    neighbor = self.generate_neighbor(site, radius)
                    neighbor_fitness = self.objective_func(neighbor)
                    
                    if neighbor_fitness < best_neighbor_fitness:
                        best_in_neighborhood = neighbor
                        best_neighbor_fitness = neighbor_fitness
                
                new_population.append(best_in_neighborhood)
                new_fitness.append(best_neighbor_fitness)
            
            # Шаг 5: Добавление оставшихся участков (без исследования)
            remaining_sites = sorted_population[self.best_sites + self.persp_sites:]
            remaining_fitness = sorted_fitness[self.best_sites + self.persp_sites:]
            
            new_population.extend(remaining_sites)
            new_fitness.extend(remaining_fitness)
            
            # Шаг 6: Объединение пересекающихся участков
            merged_population = []
            merged_fitness = []
            
            for i in range(len(new_population)):
                site = new_population[i]
                site_fitness = new_fitness[i]
                should_add = True
                
                for j in range(len(merged_population)):
                    merged_site = merged_population[j]
                    if self.should_merge_sites(site, merged_site, radius):
                        # Объединяем, оставляя лучший участок
                        if site_fitness < merged_fitness[j]:
                            merged_population[j] = site
                            merged_fitness[j] = site_fitness
                        should_add = False
                        break
                
                if should_add:
                    merged_population.append(site)
                    merged_fitness.append(site_fitness)
            
            population = merged_population
            fitness = merged_fitness
            
            # Обновление лучшего решения
            current_best_idx = np.argmin(fitness)
            current_best_fitness = fitness[current_best_idx]
            
            if current_best_fitness < self.best_fitness:
                self.best_solution = population[current_best_idx]
                self.best_fitness = current_best_fitness
            
            # Шаг 7: Уменьшение радиуса
            radius = self.radius * (1 - iteration / self.max_iter)
            
            # Шаг 8: Проверка условий остановки
            if iteration > 0:
                # Проверка изменения целевой функции
                if abs(self.best_fitness - prev_best_fitness) < self.convergence_threshold:
                    print(f"Сходимость достигнута на итерации {iteration}")
                    break
                
                # Проверка уменьшения популяции до одного участка
                if len(population) <= 1:
                    print(f"Остался один участок на итерации {iteration}")
                    break
            
            prev_best_fitness = self.best_fitness
            
            if iteration % 10 == 0:
                print(f"Итерация {iteration}, Лучшее значение: {self.best_fitness:.6f}")
        
        return self.best_solution, self.best_fitness

# ТЕСТОВЫЕ ФУНКЦИИ

def rastrigin_function(x):
    """Функция Растригина"""
    n = len(x)
    return 10 * n + sum(x_i**2 - 10 * np.cos(2 * np.pi * x_i) for x_i in x)

def schwefel_function(x):
    """Функция Швеффеля"""
    n = len(x)
    return 418.9829 * n - sum(x_i * np.sin(np.sqrt(abs(x_i))) for x_i in x)

def egg_holder_function(x):
    """Функция 'ячеек для яиц' (для 2D)"""
    if len(x) != 2:
        raise ValueError("Функция Egg Holder определена только для 2D")
    x_val, y_val = x
    term1 = -(y_val + 47) * np.sin(np.sqrt(abs(x_val/2 + y_val + 47)))
    term2 = -x_val * np.sin(np.sqrt(abs(x_val - y_val - 47)))
    return term1 + term2

def salomon_function(x):
    """Функция Саломона"""
    norm = np.sqrt(sum(x_i**2 for x_i in x))
    return 1 - np.cos(2 * np.pi * norm) + 0.1 * norm

def sargans_function(x):
    """Функция Саргана"""
    n = len(x)
    result = 0
    for i in range(n):
        result += x[i]**2
        for j in range(n):
            if i != j:
                result += 0.4 * x[i] * x[j]
    return result

# ДЕМОНСТРАЦИЯ РАБОТЫ АЛГОРИТМА

if __name__ == "__main__":
    # Выбор тестовой функции
    print("Доступные тестовые функции:")
    print("1. Функция Растригина (2D)")
    print("2. Функция Швеффеля (2D)")
    print("3. Функция 'ячеек для яиц' (2D)")
    print("4. Функция Саломона (2D)")
    print("5. Функция Саргана (2D)")
    
    choice = input("Выберите функцию (1-5): ")
    
    if choice == "1":
        objective_func = rastrigin_function
        bounds = [(-5.12, 5.12), (-5.12, 5.12)]
        func_name = "Растригина"
    elif choice == "2":
        objective_func = schwefel_function
        bounds = [(-500, 500), (-500, 500)]
        func_name = "Швеффеля"
    elif choice == "3":
        objective_func = egg_holder_function
        bounds = [(-512, 512), (-512, 512)]
        func_name = "'ячеек для яиц'"
    elif choice == "4":
        objective_func = salomon_function
        bounds = [(-100, 100), (-100, 100)]
        func_name = "Саломона"
    elif choice == "5":
        objective_func = sargans_function
        bounds = [(-10, 10), (-10, 10)]
        func_name = "Саргана"
    else:
        print("Неверный выбор. Используется функция Растригина по умолчанию.")
        objective_func = rastrigin_function
        bounds = [(-5.12, 5.12), (-5.12, 5.12)]
        func_name = "Растригина"
    
    print(f"\nМинимизация функции {func_name}")
    
    # Создание и запуск алгоритма
    abc = ArtificialBeeColony(
        objective_func=objective_func,
        bounds=bounds,
        num_scouts=30,
        radius=1.0,
        best_sites=8,
        best_bees=10,
        persp_sites=10,
        persp_bees=4,
        max_iter=100
    )
    
    best_solution, best_fitness = abc.optimize()
    
    print(f"\nРезультаты оптимизации:")
    print(f"Лучшее решение: {best_solution}")
    print(f"Лучшее значение функции: {best_fitness:.6f}")
    
    # Для известных минимумов покажем точность
    if choice == "1":  # Растригин
        true_minimum = 0.0
        true_solution = [0.0, 0.0]
        error = abs(best_fitness - true_minimum)
        print(f"Истинный минимум: {true_minimum}")
        print(f"Погрешность: {error:.6f}")
    
    elif choice == "2":  # Швеффель
        true_minimum = 0.0
        true_solution = [420.9687, 420.9687]
        error = abs(best_fitness - true_minimum)
        print(f"Истинный минимум: {true_minimum}")
        print(f"Погрешность: {error:.6f}")