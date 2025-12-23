import os
import cv2
import csv
import yaml
import numpy as np
import sys
import math
import random
from pathlib import Path

# Configuración de importación
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from python_motion_planning.utils import Grid
except ImportError:
    class Grid:
        def __init__(self, w, h): self.obstacles = set()
        def update(self, obs): self.obstacles = obs

# ==========================================
# 1. CLASE RRT (CON VERIFICACIÓN DENSA)
# ==========================================
class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.path_x = []
        self.path_y = []
        self.parent = None

class RRT_Grid:
    def __init__(self, start, goal, env, width, height, step_size=5.0, max_iter=5000, goal_sample_rate=0.10):
        self.start = Node(start[0], start[1])
        self.goal = Node(goal[0], goal[1])
        self.env = env
        self.width = width
        self.height = height
        self.step_size = step_size
        self.max_iter = max_iter
        self.goal_sample_rate = goal_sample_rate
        self.node_list = [self.start]

    def plan(self):
        print(f"   -> RRT buscando camino (Max iter: {self.max_iter})...")
        for i in range(self.max_iter):
            rnd_node = self.get_random_node()
            nearest_ind = self.get_nearest_node_index(self.node_list, rnd_node)
            nearest_node = self.node_list[nearest_ind]

            # Intentar avanzar hacia el punto random
            new_node = self.steer(nearest_node, rnd_node, self.step_size)

            if self.is_safe(new_node):
                self.node_list.append(new_node)
                
                # Chequear si llegamos cerca de la meta
                dx = new_node.x - self.goal.x
                dy = new_node.y - self.goal.y
                d = math.hypot(dx, dy)

                if d <= self.step_size:
                    print(f"   -> ¡Meta RRT encontrada en iteración {i}!")
                    final_node = self.steer(new_node, self.goal, self.step_size)
                    if self.is_safe(final_node):
                        return self.generate_final_course(len(self.node_list) - 1)
        
        print("   -> ❌ RRT no encontró camino (Intenta subir max_iter)")
        return None

    def is_safe(self, node):
        """Revisa CADA pixel guardado en el path_x/y del nodo"""
        for x, y in zip(node.path_x, node.path_y):
            ix, iy = int(round(x)), int(round(y))
            # 1. Límites
            if ix < 0 or ix >= self.width or iy < 0 or iy >= self.height:
                return False
            # 2. Obstáculos
            if (ix, iy) in self.env.obstacles:
                return False
        return True

    def steer(self, from_node, to_node, extend_length=float('inf')):
        """
        CORRECCIÓN CRÍTICA: Avanzamos pixel por pixel (resolución fina)
        para llenar path_x y path_y, asegurando que no saltamos muros.
        """
        new_node = Node(from_node.x, from_node.y)
        d, theta = self.calc_dist_angle(new_node, to_node)

        new_node.path_x = [new_node.x]
        new_node.path_y = [new_node.y]

        if extend_length > d:
            extend_length = d

        # --- CAMBIO IMPORTANTE ---
        # En lugar de dar un solo salto grande, damos "micropasos" de 0.5 pixeles
        # para verificar colisiones en cada milímetro de la línea.
        collision_check_step = 0.5 
        n_expand = int(extend_length / collision_check_step)

        current_x = new_node.x
        current_y = new_node.y

        for _ in range(n_expand):
            current_x += collision_check_step * math.cos(theta)
            current_y += collision_check_step * math.sin(theta)
            new_node.path_x.append(current_x)
            new_node.path_y.append(current_y)

        # Actualizamos la posición final del nodo
        new_node.x = current_x
        new_node.y = current_y
        new_node.parent = from_node
        return new_node

    def generate_final_course(self, goal_ind):
        path = [(self.goal.x, self.goal.y)]
        node = self.node_list[goal_ind]
        while node.parent is not None:
            path.append((node.x, node.y))
            node = node.parent
        path.append((self.start.x, self.start.y))
        return path 

    def calc_dist_angle(self, from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        d = math.hypot(dx, dy)
        theta = math.atan2(dy, dx)
        return d, theta

    def get_random_node(self):
        if random.random() > self.goal_sample_rate:
            rnd = Node(random.uniform(0, self.width), random.uniform(0, self.height))
        else:
            rnd = Node(self.goal.x, self.goal.y)
        return rnd

    @staticmethod
    def get_nearest_node_index(node_list, rnd_node):
        dlist = [(node.x - rnd_node.x)**2 + (node.y - rnd_node.y)**2 for node in node_list]
        min_ind = dlist.index(min(dlist))
        return min_ind

# ==========================================
# 2. FUNCIONES DE UTILIDAD
# ==========================================
def resample_path_by_distance(path_grid, spacing_meters, resolution, origin, image_height):
    if not path_grid: return []
    path_world = []
    for p in path_grid:
        px, py = p[0], p[1]
        x_w, y_w = map_to_world(px, py, resolution, origin, image_height)
        path_world.append(np.array([x_w, y_w]))

    new_path = [path_world[0]]
    for i in range(len(path_world) - 1):
        p1 = path_world[i]
        p2 = path_world[i+1]
        dist = np.linalg.norm(p2 - p1)
        if dist > spacing_meters:
            num_steps = int(np.ceil(dist / spacing_meters))
            vector = p2 - p1
            for k in range(1, num_steps + 1):
                new_pt = p1 + vector * (k / num_steps)
                new_path.append(new_pt)
        else:
            new_path.append(p2)
    return new_path

def load_map(yaml_path, downsample_factor=1):
    yaml_path = Path(yaml_path) 
    with yaml_path.open('r') as f:
        map_config = yaml.safe_load(f)

    img_path = Path(map_config['image'])
    if not img_path.is_absolute():
        img_path = (yaml_path.parent / img_path).resolve()
    map_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    resolution = map_config['resolution']
    origin = map_config['origin']

    map_bin = np.zeros_like(map_img, dtype=np.uint8)
    map_bin[map_img < 230] = 1 # Umbral ajustado para seguridad

    # --- CORRECCIÓN DE DILATACIÓN ---
    # Forzamos una dilatación fuerte (5x5) siempre, para engrosar paredes
    kernel = np.ones((5, 5), np.uint8)
    map_bin = cv2.dilate(map_bin, kernel, iterations=1)

    # Downsampling
    map_bin = map_bin.astype(np.float32)
    h, w = map_bin.shape
    new_h, new_w = h // downsample_factor, w // downsample_factor
    # Usamos INTER_AREA para no perder paredes finas al reducir
    map_bin = cv2.resize(map_bin, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Re-binarizar con umbral bajo para conservar paredes tenues
    map_bin = (map_bin > 0.1).astype(np.uint8)
    resolution *= downsample_factor

    return map_bin, resolution, origin

def grid_from_map(map_bin):
    h, w = map_bin.shape
    env = Grid(w, h)
    obstacles = {(x, h - 1 - y) for y in range(h) for x in range(w) if map_bin[y, x] == 1}
    env.update(obstacles)
    return env

def world_to_map(x_world, y_world, resolution, origin):
    x_map = int((x_world - origin[0]) / resolution)
    y_map = int((y_world - origin[1]) / resolution)
    return (x_map, y_map)

def map_to_world(x_map, y_map, resolution, origin, image_height):
    x_world = x_map * resolution + origin[0]
    y_world = y_map * resolution + origin[1]
    return (x_world, y_world)

def save_final_csv(path_in_meters, filename):
    with open(filename, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        for p in path_in_meters:
            writer.writerow([p[0], p[1]])
    print(f"✅ Guardado: {filename} ({len(path_in_meters)} waypoints)")

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    HERE = Path(__file__).resolve().parent
    yaml_path = HERE.parent / "Mapas-F1Tenth" / "Oschersleben_map.yaml"
    
    # Reducir un poco el downsample si las paredes desaparecen
    downsample_factor = 4 
    
    # Step Size puede ser grande (5.0) porque ahora "steer" verifica internamente cada 0.5
    step_size_pixels = 8.0 
    max_iterations = 20000 

    # Coordenadas Lejanas
    x_start, y_start = -5.0, 0.0
    x_goal, y_goal = 5.0, 5.0

    print("--- Cargando Mapa ---")
    map_bin, resolution, origin = load_map(yaml_path, downsample_factor)
    env = grid_from_map(map_bin)

    start = world_to_map(x_start, y_start, resolution, origin)
    goal = world_to_map(x_goal, y_goal, resolution, origin)
    
    # Verificar validez de Start/Goal
    if start in env.obstacles:
        print(f"❌ ERROR: Start {start} cae en obstáculo (Muro).")
        # Intento de corrección automática simple (mover 1 pixel)
        sys.exit()
    if goal in env.obstacles:
        print(f"❌ ERROR: Goal {goal} cae en obstáculo (Muro).")
        sys.exit()

    print(f"Start (grid): {start}, Goal (grid): {goal}")
    print("\n🔹 Ejecutando RRT (Blindado contra paredes)...")
    
    h_map, w_map = map_bin.shape
    rrt = RRT_Grid(
        start=start, 
        goal=goal, 
        env=env, 
        width=w_map, 
        height=h_map, 
        step_size=step_size_pixels, 
        max_iter=max_iterations
    )
    
    path_rrt = rrt.plan()

    if path_rrt:
        path_rrt = list(reversed(path_rrt))
        
        rrt_05 = resample_path_by_distance(path_rrt, 0.5, resolution, origin, map_bin.shape[0])
        save_final_csv(rrt_05, "trayectoria_rrt_05.csv")
        
        rrt_10 = resample_path_by_distance(path_rrt, 1.0, resolution, origin, map_bin.shape[0])
        save_final_csv(rrt_10, "trayectoria_rrt_10.csv")

        # Visualización
        print("\n📊 Abriendo gráfico...")
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 8))
            plt.imshow(1 - map_bin, cmap='gray', origin='lower')
            plt.plot(start[0], start[1], "og", markersize=10, label="Start")
            plt.plot(goal[0], goal[1], "xb", markersize=10, label="Goal")
            
            rx = [p[0] for p in path_rrt]
            ry = [p[1] for p in path_rrt]
            plt.plot(rx, ry, "-r", linewidth=1.5, label="RRT Path")
                
            plt.legend()
            plt.title("RRT (Corrección de Muros)")
            plt.show()
        except ImportError:
            print("❌ Instala matplotlib: pip install matplotlib")

    else:
        print("❌ RRT falló. Intenta cambiar start/goal.")