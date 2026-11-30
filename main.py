import os
import math
import numpy as np
import pygame


TRACK_FILE = "track-basic.png"
BRAIN_FILE = "best_brain.npz"
WAVE_INTERVAL = 60.0
MIN_SPEED = 1.5
SLOW_LIMIT = 1.5

pygame.init()

screen = pygame.display.set_mode((1300, 800))
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 30)
btn_font = pygame.font.SysFont(None, 26)

wipe_btn_rect = pygame.Rect(1135, 12, 150, 34)


def load_track(path):
    img = pygame.image.load(path).convert()
    return pygame.transform.scale(img, (1300, 800))


track_img = load_track(TRACK_FILE)

SPAWN_X = 105
SPAWN_Y = 340
SPAWN_ANGLE = 270

RAY_ANGLES = [-90, -45, 0, 45, 90]
MAX_RAY_DIST = 250

POP_SIZE = 50
INPUT_SIZE = len(RAY_ANGLES)
HIDDEN_SIZE = 8
OUTPUT_SIZE = 2

rng = np.random.default_rng()
generation = 1
total_deaths = 0
wave_timer = 0.0
all_time_best_fitness = -float("inf")


def copy_brain(car_or_dict):
    return {
        "w1": car_or_dict["w1"].copy(),
        "b1": car_or_dict["b1"].copy(),
        "w2": car_or_dict["w2"].copy(),
        "b2": car_or_dict["b2"].copy(),
    }


def save_brain(brain, fitness_score):
    np.savez(
        BRAIN_FILE,
        w1=brain["w1"],
        b1=brain["b1"],
        w2=brain["w2"],
        b2=brain["b2"],
        fitness=np.array([fitness_score], dtype=np.float64),
    )


def load_brain():
    global all_time_best_fitness
    if os.path.exists(BRAIN_FILE):
        data = np.load(BRAIN_FILE)
        if (
            data["w1"].shape == (INPUT_SIZE, HIDDEN_SIZE)
            and data["b1"].shape == (1, HIDDEN_SIZE)
            and data["w2"].shape == (HIDDEN_SIZE, OUTPUT_SIZE)
            and data["b2"].shape == (1, OUTPUT_SIZE)
        ):
            if "fitness" in data and len(data["fitness"]) > 0:
                all_time_best_fitness = float(data["fitness"][0])
            return {
                "w1": data["w1"].astype(np.float64),
                "b1": data["b1"].astype(np.float64),
                "w2": data["w2"].astype(np.float64),
                "b2": data["b2"].astype(np.float64),
            }
    return None


def make_car(parent_brain=None, mutation_rate=0.25):
    if parent_brain is None:
        w1 = rng.normal(0, 0.8, (INPUT_SIZE, HIDDEN_SIZE))
        b1 = np.zeros((1, HIDDEN_SIZE))
        w2 = rng.normal(0, 0.8, (HIDDEN_SIZE, OUTPUT_SIZE))
        b2 = np.zeros((1, OUTPUT_SIZE))
    else:
        w1 = parent_brain["w1"] + rng.normal(0, mutation_rate, parent_brain["w1"].shape)
        b1 = parent_brain["b1"] + rng.normal(0, mutation_rate * 0.5, parent_brain["b1"].shape)
        w2 = parent_brain["w2"] + rng.normal(0, mutation_rate, parent_brain["w2"].shape)
        b2 = parent_brain["b2"] + rng.normal(0, mutation_rate * 0.5, parent_brain["b2"].shape)

    return {
        "x": float(SPAWN_X),
        "y": float(SPAWN_Y),
        "angle": float(SPAWN_ANGLE),
        "speed": 0.0,
        "alive": True,
        "fitness": 0.0,
        "anchor_x": float(SPAWN_X),
        "anchor_y": float(SPAWN_Y),
        "timer": 0.0,
        "slow_timer": 0.0,
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
    }


saved_memory = load_brain()
memory_brain = copy_brain(saved_memory) if saved_memory is not None else None


def build_population(seed_brain=None):
    pool = []
    if seed_brain is not None:
        elite = make_car(parent_brain=None, mutation_rate=0.0)
        elite.update(copy_brain(seed_brain))
        pool.append(elite)
        for _ in range(POP_SIZE - 1):
            pool.append(make_car(parent_brain=seed_brain, mutation_rate=0.25))
    else:
        for _ in range(POP_SIZE):
            pool.append(make_car(parent_brain=None))
    return pool


cars = build_population(memory_brain)


def wipe_memory():
    global memory_brain, all_time_best_fitness, generation, total_deaths, wave_timer, cars
    if os.path.exists(BRAIN_FILE):
        os.remove(BRAIN_FILE)
    memory_brain = None
    all_time_best_fitness = -float("inf")
    generation = 1
    total_deaths = 0
    wave_timer = 0.0
    cars = build_population(None)


def think(ray_vals, car):
    x = np.array(ray_vals, dtype=np.float32).reshape(1, INPUT_SIZE)
    h = np.tanh(x @ car["w1"] + car["b1"])
    out = np.tanh(h @ car["w2"] + car["b2"])[0]
    return float(out[0]), float(out[1])


def sync_memory_from_pool():
    global memory_brain, all_time_best_fitness
    best_car = max(cars, key=lambda c: c["fitness"])
    if best_car["fitness"] > all_time_best_fitness:
        all_time_best_fitness = best_car["fitness"]
        memory_brain = copy_brain(best_car)
        save_brain(memory_brain, all_time_best_fitness)
    elif memory_brain is None:
        memory_brain = copy_brain(best_car)


def next_generation(advance_gen=True):
    global cars, generation, wave_timer
    sync_memory_from_pool()
    if advance_gen:
        generation += 1
    wave_timer = 0.0
    cars = build_population(memory_brain)


def cast_ray(x, y, angle_deg):
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = math.sin(rad)

    for dist in range(1, MAX_RAY_DIST + 1, 4):
        rx = int(x + dx * dist)
        ry = int(y + dy * dist)

        if rx < 0 or rx >= 1300 or ry < 0 or ry >= 800:
            return dist, (rx, ry)

        pixel = track_img.get_at((rx, ry))
        if pixel.b > 150 and pixel.r < 80:
            return dist, (rx, ry)

    end_x = int(x + dx * MAX_RAY_DIST)
    end_y = int(y + dy * MAX_RAY_DIST)
    return MAX_RAY_DIST, (end_x, end_y)


running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            sync_memory_from_pool()
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if wipe_btn_rect.collidepoint(event.pos):
                wipe_memory()
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
            wipe_memory()

    dt = clock.get_time() / 1000.0
    wave_timer += dt

    if wave_timer >= WAVE_INTERVAL:
        next_generation(advance_gen=False)

    screen.blit(track_img, (0, 0))

    alive_count = 0

    for idx, car in enumerate(cars):
        if not car["alive"]:
            continue

        alive_count += 1

        ray_distances = []
        for offset in RAY_ANGLES:
            dist, hit_pos = cast_ray(car["x"], car["y"], car["angle"] + offset)
            ray_distances.append(dist / MAX_RAY_DIST)
            if idx == 0:
                pygame.draw.line(screen, (0, 255, 120), (car["x"], car["y"]), hit_pos, 2)
                pygame.draw.circle(screen, (255, 60, 60), hit_pos, 4)

        turn_cmd, throttle_cmd = think(ray_distances, car)

        if throttle_cmd > 0:
            car["speed"] += 0.25 * throttle_cmd
        else:
            car["speed"] += 0.15 * throttle_cmd
        car["speed"] *= 0.96

        if abs(car["speed"]) > 0.1:
            car["angle"] += turn_cmd * 3.5

        rad = math.radians(car["angle"])
        car["x"] += math.cos(rad) * car["speed"]
        car["y"] += math.sin(rad) * car["speed"]
        car["fitness"] += max(0.0, car["speed"]) - abs(turn_cmd) * 0.25

        if car["speed"] < MIN_SPEED:
            car["slow_timer"] += dt
        else:
            car["slow_timer"] = 0.0

        if car["slow_timer"] >= SLOW_LIMIT:
            car["alive"] = False
            total_deaths += 1
            continue

        car["timer"] += dt
        dist_from_anchor = math.hypot(car["x"] - car["anchor_x"], car["y"] - car["anchor_y"])

        if dist_from_anchor >= 120.0:
            car["fitness"] += dist_from_anchor
            car["anchor_x"] = car["x"]
            car["anchor_y"] = car["y"]
            car["timer"] = 0.0
        elif car["timer"] >= 5.0:
            car["alive"] = False
            total_deaths += 1
            continue

        hit_wall = False
        check_points = [
            (car["x"], car["y"]),
            (car["x"] + math.cos(rad) * 16, car["y"] + math.sin(rad) * 16),
            (car["x"] - math.cos(rad) * 16, car["y"] - math.sin(rad) * 16),
        ]

        for px, py in check_points:
            ix, iy = int(px), int(py)
            if ix < 0 or ix >= 1300 or iy < 0 or iy >= 800:
                hit_wall = True
                break
            pixel = track_img.get_at((ix, iy))
            if pixel.b > 150 and pixel.r < 80:
                hit_wall = True
                break

        if hit_wall:
            car["alive"] = False
            total_deaths += 1
            continue

        car_surf = pygame.Surface((40, 20), pygame.SRCALPHA)
        pygame.draw.rect(car_surf, (255, 255, 255), (0, 0, 40, 20))
        pygame.draw.rect(car_surf, (40, 40, 40), (24, 3, 10, 14))
        rotated_car = pygame.transform.rotate(car_surf, -car["angle"])
        rect = rotated_car.get_rect(center=(car["x"], car["y"]))
        screen.blit(rotated_car, rect)

    if alive_count == 0:
        next_generation(advance_gen=True)

    time_left = max(0.0, WAVE_INTERVAL - wave_timer)
    hud_text = font.render(
        f"Gen: {generation} | Alive: {alive_count}/{POP_SIZE} | Deaths: {total_deaths} | Reset in: {time_left:.1f}s | Track: {TRACK_FILE}",
        True,
        (255, 255, 255),
    )
    screen.blit(hud_text, (15, 15))

    mouse_pos = pygame.mouse.get_pos()
    btn_color = (200, 50, 50) if wipe_btn_rect.collidepoint(mouse_pos) else (150, 35, 35)
    pygame.draw.rect(screen, btn_color, wipe_btn_rect, border_radius=6)
    pygame.draw.rect(screen, (255, 255, 255), wipe_btn_rect, width=2, border_radius=6)
    btn_label = btn_font.render("Wipe Memory", True, (255, 255, 255))
    screen.blit(btn_label, btn_label.get_rect(center=wipe_btn_rect.center))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()