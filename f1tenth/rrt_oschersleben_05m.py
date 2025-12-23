import os
import cv2
import csv
import yaml
import numpy as np
import math
import random
import time
import resource
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. FUNCIONES DE CONVERSIÓN
# ==========================================
def world_to_map(x, y, resolution, origin):
    mx = int((x - origin[0]) / resolution)
    my = int((y - origin[1]) / resolution)
    return mx, my

def map_to_world(mx, my, resolution, origin):
    wx = mx * resolution + origin[0]
    wy = my * resolution + origin[1]
    return wx, wy

# ==========================================
# 2. CLASE RRT ESTÁNDAR (ANIMADA)
# ==========================================
class RRT:
    class Node:
        def __init__(self, x, y):
            self.x = x
            self.y = y
            self.parent = None

    def __init__(self, start, goal, map_bin, resolution, origin, expand_dis=1.0, goal_sample_rate=5, max_iter=300000, visualize=False, ax=None):
        self.start = self.Node(start[0], start[1])
        self.goal = self.Node(goal[0], goal[1])
        self.map_bin = map_bin
        self.resolution = resolution
        self.origin = origin
        self.height, self.width = map_bin.shape
        
        self.expand_dis = expand_dis        
        self.goal_sample_rate = goal_sample_rate 
        self.max_iter = max_iter
        self.visualize = visualize
        self.ax = ax
        
        self.node_list = [self.start]
        self.free_indices = np.argwhere(self.map_bin == 0)

    def plan(self):
        print(f"RRT Estándar: Iniciando animación en tiempo real...")
        
        # --- VELOCIDAD DE ANIMACIÓN ---
        # 1 = Dibuja TODO (Muy lento)
        # 50 = Fluido (Recomendado)
        # 1000 = A saltos (Rápido)
        DRAW_INTERVAL = 50 

        for i in range(self.max_iter):
            # 1. Generar nodo
            rnd_node = self.get_random_node()

            # 2. Buscar cercano
            nearest_ind = self.get_nearest_node_index(self.node_list, rnd_node)
            nearest_node = self.node_list[nearest_ind]

            # 3. Avanzar
            new_node = self.steer(nearest_node, rnd_node, self.expand_dis)

            # 4. Chequear colisión
            if not self.check_collision(new_node, nearest_node):
                self.node_list.append(new_node)
                
                # --- AQUÍ OCURRE LA MAGIA EN TIEMPO REAL ---
                if self.visualize and self.ax and i % DRAW_INTERVAL == 0:
                    # Dibujamos la rama nueva inmediatamente
                    self.draw_segment(nearest_node, new_node, 'b') 
                    
                    # Actualizamos título
                    if i % (DRAW_INTERVAL*10) == 0: # Actualizar texto menos frecuente para no laggear
                        self.ax.set_title(f"RRT Creciendo... Nodos: {len(self.node_list)}")
                    
                    # Pausa imperceptible para refrescar la ventana
                    plt.pause(0.0001)

                # 5. Chequear Meta
                dist_to_goal = math.hypot(new_node.x - self.goal.x, new_node.y - self.goal.y)
                if dist_to_goal <= self.expand_dis:
                    if not self.check_collision(new_node, self.goal):
                        print(f"--> ¡Meta encontrada en iteración {i}!")
                        final_node = self.Node(self.goal.x, self.goal.y)
                        final_node.parent = new_node
                        
                        if self.visualize:
                            # Dibujar conexión final en verde
                            self.draw_connection(new_node, final_node)
                            plt.pause(0.5)
                            
                        return self.generate_final_course(final_node)

        return None

    # --- DIBUJO DE RAMAS ---
    def draw_segment(self, n1, n2, color):
        p1x, p1y = world_to_map(n1.x, n1.y, self.resolution, self.origin)
        p2x, p2y = world_to_map(n2.x, n2.y, self.resolution, self.origin)
        # Línea fina azul
        self.ax.plot([p1x, p2x], [p1y, p2y], color=color, linestyle='-', linewidth=0.6, alpha=0.6)
        # Punto pequeño
        self.ax.plot(p2x, p2y, color=color, marker='.', markersize=2, alpha=0.6)

    def draw_connection(self, n1, n2):
        p1x, p1y = world_to_map(n1.x, n1.y, self.resolution, self.origin)
        p2x, p2y = world_to_map(n2.x, n2.y, self.resolution, self.origin)
        self.ax.plot([p1x, p2x], [p1y, p2y], color='lime', linestyle='-', linewidth=3, alpha=1.0)

    def steer(self, from_node, to_node, extend_length=float("inf")):
        new_node = self.Node(from_node.x, from_node.y)
        d, theta = self.calc_distance_and_angle(from_node, to_node)
        if extend_length > d: extend_length = d
        new_node.x += extend_length * math.cos(theta)
        new_node.y += extend_length * math.sin(theta)
        new_node.parent = from_node
        return new_node

    def get_random_node(self):
        if random.randint(0, 100) > self.goal_sample_rate:
            idx = random.randint(0, len(self.free_indices) - 1)
            y_sample, x_sample = self.free_indices[idx]
            wx, wy = map_to_world(x_sample, y_sample, self.resolution, self.origin)
            wx += random.uniform(-0.5, 0.5) 
            wy += random.uniform(-0.5, 0.5)
            return self.Node(wx, wy)
        else:
            return self.Node(self.goal.x, self.goal.y)

    def get_nearest_node_index(self, node_list, rnd_node):
        dlist = [(node.x - rnd_node.x)**2 + (node.y - rnd_node.y)**2 for node in node_list]
        minind = dlist.index(min(dlist))
        return minind

    def check_collision(self, node_curr, node_prev):
        dist = math.hypot(node_curr.x - node_prev.x, node_curr.y - node_prev.y)
        steps = int(dist / self.resolution) + 1
        for i in range(steps + 1):
            t = i / steps
            ix = node_prev.x + (node_curr.x - node_prev.x) * t
            iy = node_prev.y + (node_curr.y - node_prev.y) * t
            mx, my = world_to_map(ix, iy, self.resolution, self.origin)
            if 0 <= mx < self.width and 0 <= my < self.height:
                if self.map_bin[my, mx] == 1: return True
            else:
                return True
        return False

    def generate_final_course(self, goal_node):
        path = [[goal_node.x, goal_node.y]]
        node = goal_node
        while node.parent is not None:
            node = node.parent
            path.append([node.x, node.y])
        return path 

    def calc_distance_and_angle(self, from_node, to_node):
        dx = to_node.x - from_node.x
        dy = to_node.y - from_node.y
        d = math.hypot(dx, dy)
        theta = math.atan2(dy, dx)
        return d, theta
    
    def path_smoothing(self, path, max_iter=200):
        if not path or len(path) < 3: return path
        print("Suavizando ruta...")
        path = list(path)
        for _ in range(max_iter):
            if len(path) < 3: break
            idx1 = random.randint(0, len(path) - 2)
            idx2 = random.randint(idx1 + 1, len(path) - 1)
            p1 = self.Node(path[idx1][0], path[idx1][1])
            p2 = self.Node(path[idx2][0], path[idx2][1])
            if not self.check_collision(p2, p1):
                path = path[:idx1+1] + path[idx2:]
        return path

# ==========================================
# 3. UTILS
# ==========================================
def load_map_dynamic(yaml_path, internal_resolution):
    yaml_path = Path(yaml_path)
    with yaml_path.open('r') as f:
        map_config = yaml.safe_load(f)
    img_path = Path(map_config['image'])
    if not img_path.is_absolute():
        img_path = (yaml_path.parent / img_path).resolve()
    map_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    
    original_res = map_config['resolution']
    origin = map_config['origin']
    downsample_factor = int(internal_resolution / original_res)
    if downsample_factor < 1: downsample_factor = 1
    print(f"--> Mapa RRT: {internal_resolution} m/px (Factor: {downsample_factor})")

    map_bin = np.zeros_like(map_img, dtype=np.uint8)
    map_bin[map_img < 230] = 1 
    if downsample_factor > 1:
        map_bin = cv2.dilate(map_bin, np.ones((3, 3), np.uint8), iterations=1)

    map_bin = map_bin.astype(np.float32)
    h, w = map_bin.shape
    new_h, new_w = h // downsample_factor, w // downsample_factor
    map_bin = cv2.resize(map_bin, (new_w, new_h), interpolation=cv2.INTER_AREA)
    map_bin = (map_bin > 0.2).astype(np.uint8)
    final_resolution = original_res * downsample_factor
    return map_bin, final_resolution, origin

def filter_path_by_distance(path_world, min_dist_meters):
    if not path_world: return []
    path_ordered = path_world[::-1] 
    filtered_path = [path_ordered[0]] 
    last_saved = path_ordered[0]
    for pt in path_ordered[1:]:
        dist = math.hypot(pt[0] - last_saved[0], pt[1] - last_saved[1])
        if dist >= min_dist_meters:
            filtered_path.append(pt)
            last_saved = pt
    if filtered_path[-1] != path_ordered[-1]:
         filtered_path.append(path_ordered[-1])
    return filtered_path

def save_csv(filtered_path, filename):
    full_path = os.path.abspath(filename)
    with open(full_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        for wx, wy in filtered_path:
            writer.writerow([wx, wy])
    return full_path

# ==========================================
# 4. MAIN
# ==========================================
if __name__ == "__main__":
    INTERNAL_RESOLUTION = 0.2     
    REQUIRED_SPACING = 0.5
    ANIMATION_MODE = True
    PATH_THICKNESS = 6.0 
    
    x_start, y_start = 0.5, 18.5
    x_goal, y_goal = -1.5, 18.0
    
    HERE = Path(__file__).resolve().parent
    yaml_path = HERE.parent / "Mapas-F1Tenth" / "Oschersleben_map.yaml"
    
    try:
        if yaml_path.exists():
            map_bin, resolution, origin = load_map_dynamic(yaml_path, INTERNAL_RESOLUTION)
            h, w = map_bin.shape
            
            sx_px, sy_px = world_to_map(x_start, y_start, resolution, origin)
            gx_px, gy_px = world_to_map(x_goal, y_goal, resolution, origin)
            cv2.circle(map_bin, (sx_px, sy_px), 2, 0, -1) 
            cv2.circle(map_bin, (gx_px, gy_px), 2, 0, -1)

            ax = None
            if ANIMATION_MODE:
                plt.ion()
                fig, ax = plt.subplots(figsize=(12, 10)) 
                ax.imshow(1 - map_bin, cmap='gray', origin='upper')
                
                # Puntos Iniciales
                ax.plot(sx_px, sy_px, 'go', markersize=8, label='Inicio')
                ax.plot(gx_px, gy_px, color='gold', marker='o', markersize=10, markeredgecolor='black', label='Meta')
                
                plt.show() 
                plt.pause(0.5)

            start_time = time.time()  
            
            rrt = RRT(start=[x_start, y_start], 
                      goal=[x_goal, y_goal],
                      map_bin=map_bin,
                      resolution=resolution,
                      origin=origin,
                      expand_dis=1.0,        
                      goal_sample_rate=5,
                      max_iter=300000,       
                      visualize=ANIMATION_MODE,
                      ax=ax)
            
            path = rrt.plan()
            
            if path:
                smoothed_path = rrt.path_smoothing(path)
                final_waypoints = filter_path_by_distance(smoothed_path, min_dist_meters=REQUIRED_SPACING)
                csv_name = f"rrt_standard_{REQUIRED_SPACING}m.csv"
                saved_path = save_csv(final_waypoints, csv_name)
                end_time = time.time()
                
                # Costos
                usage = resource.getrusage(resource.RUSAGE_SELF)
                ram_peak_mb = usage.ru_maxrss / 1024.0 
                total_dist = 0
                for i in range(len(final_waypoints)-1):
                    total_dist += math.hypot(final_waypoints[i][0]-final_waypoints[i+1][0], 
                                             final_waypoints[i][1]-final_waypoints[i+1][1])

                print(f"\n✅ REPORTE FINAL")
                print(f"========================================")
                print(f"📏 Distancia Total:  {total_dist:.2f} metros")
                print(f"⏱️ Tiempo Ejecución: {end_time - start_time:.4f} s")
                print(f"💾 Costo Memoria:    {ram_peak_mb:.2f} MB")
                print(f"📍 Waypoints:        {len(final_waypoints)}")
                print(f"💾 CSV Guardado:     {saved_path}")
                print(f"========================================")

                if ANIMATION_MODE:
                    # En este punto el árbol YA está dibujado por la animación en tiempo real.
                    # Solo nos falta dibujar la ruta final roja encima.
                    
                    # RUTA FINAL (ROJA)
                    sx_px = [world_to_map(p[0], p[1], resolution, origin)[0] for p in smoothed_path]
                    sy_px = [world_to_map(p[0], p[1], resolution, origin)[1] for p in smoothed_path]
                    ax.plot(sx_px, sy_px, color='red', linestyle='-', linewidth=PATH_THICKNESS, alpha=1.0, label='Ruta Final', zorder=10)
                    
                    # WAYPOINTS
                    wx_px = [world_to_map(p[0], p[1], resolution, origin)[0] for p in final_waypoints]
                    wy_px = [world_to_map(p[0], p[1], resolution, origin)[1] for p in final_waypoints]
                    ax.plot(wx_px, wy_px, color='yellow', marker='o', markersize=5, markeredgecolor='black', linestyle='None', label='Waypoints', zorder=11)
                    
                    ax.set_title(f"RRT Estándar Finalizado | Costo: {total_dist:.1f}m")
                    ax.legend()
                    plt.ioff()
                    plt.show()
            else:
                print("❌ RRT Falló.")
                plt.ioff()
                plt.show()

    except Exception as e:
        print(f"Error: {e}")
        plt.ioff()
        plt.show()
