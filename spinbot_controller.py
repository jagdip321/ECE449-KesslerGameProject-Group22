# SpinBotController for the Kessler Game using genetic fuzzy logic
# Implemented by Jagdip Singh Brar, David Oluwatobiloba Ola and Harshit Singla from Group #22

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from kesslergame import KesslerController

BEST_GENOME = (0.337, 0.837, 0.707, 0.891, 1, 0, 0.402, 0.485, 0.592)  # After 20 generations of the GA at the bottom of this file

class SpinBotController(KesslerController):
    def __init__(self, g=None):
        """
        This controller uses fuzzy logic similar to lab 4.
        angle_to_turn is in degrees and represents the angle the ship should turn.
        turn_rate is in degrees per second and represents how fast the ship should turn.
        ship_fire is decides whether the ship should fire or not.

        """
        # Define fuzzy logic variables for angle to turn, turn rate, and shooting decision.
        g = g if g is not None else BEST_GENOME
        angle_to_turn = ctrl.Antecedent(np.arange(-180, 181, 1), 'angle_to_turn')
        turn_rate = ctrl.Consequent(np.arange(-180, 181, 1), 'turn_rate')
        ship_fire = ctrl.Consequent(np.linspace(0, 1, 101), 'ship_fire')

        # Define fuzzy logic membership functions for angle to turn, turn rate, and shooting decision.
        w = 2 + g[4] * 8  # "aligned" half-width in degrees
        angle_to_turn['left'] = fuzz.trapmf(angle_to_turn.universe, [-180, -180, -w, 0])
        angle_to_turn['aligned'] = fuzz.trimf(angle_to_turn.universe, [-w, 0, w])
        angle_to_turn['right'] = fuzz.trapmf(angle_to_turn.universe, [0, w, 180, 180])

        # Spin near maximum speed when turning; slow down when aligned.
        turn_rate['left'] = fuzz.trimf(turn_rate.universe, [-180, -180, -150])
        turn_rate['straight'] = fuzz.trimf(turn_rate.universe, [-10, 0, 10])
        turn_rate['right'] = fuzz.trimf(turn_rate.universe, [150, 180, 180])

        # Define fuzzy logic membership functions for shooting decision.
        ship_fire['no'] = fuzz.trimf(ship_fire.universe, [0, 0, 0.5])
        ship_fire['yes'] = fuzz.trimf(ship_fire.universe, [0.5, 1, 1])

        # Define fuzzy logic rules for turning and shooting decisions.
        rule1 = ctrl.Rule(angle_to_turn['left'], (turn_rate['left'], ship_fire['no']))
        rule2 = ctrl.Rule(angle_to_turn['aligned'], (turn_rate['straight'], ship_fire['yes']))
        rule3 = ctrl.Rule(angle_to_turn['right'], (turn_rate['right'], ship_fire['no']))

        self.shooting_control = ctrl.ControlSystem([rule1, rule2, rule3])
        self.bullet_speed = 800.0
        self.fire_threshold = 0.3 + g[5] * 0.4
        self.collision_lookahead = 1.5 + g[8] * 3.0  # Only target threats within this many seconds.
        self.collision_margin = 20.0  # Extra clearance around the combined radii, in metres.

        # Define fuzzy logic variables for movement thrust and rotation.
        self.max_movement_dist = 500.0
        asteroid_distance = ctrl.Antecedent(np.arange(0, 501, 5), 'asteroid_distance')
        asteroid_angle = ctrl.Antecedent(np.arange(-180, 181, 1), 'asteroid_angle')
        ship_thrust = ctrl.Consequent(np.arange(-150, 151, 5), 'ship_thrust')
        move_turn = ctrl.Consequent(np.arange(-180, 181, 1), 'move_turn')

        # Membership functions for distance and relative angle to the nearest asteroid.
        asteroid_distance['close'] = fuzz.trapmf(asteroid_distance.universe, [0, 0, 60 + g[6] * 60, 130 + g[6] * 60])
        asteroid_distance['medium'] = fuzz.trimf(asteroid_distance.universe, [100, 225, 350])
        asteroid_distance['far'] = fuzz.trapmf(asteroid_distance.universe, [280, 380, 500, 500])

        asteroid_angle['back_left'] = fuzz.trapmf(asteroid_angle.universe, [-180, -180, -135, -90])
        asteroid_angle['left'] = fuzz.trimf(asteroid_angle.universe, [-135, -90, -30])
        asteroid_angle['front'] = fuzz.trimf(asteroid_angle.universe, [-60, 0, 60])
        asteroid_angle['right'] = fuzz.trimf(asteroid_angle.universe, [30, 90, 135])
        asteroid_angle['back_right'] = fuzz.trapmf(asteroid_angle.universe, [90, 135, 180, 180])

        # Membership functions for thrust and movement turn rate.
        ship_thrust['reverse'] = fuzz.trimf(ship_thrust.universe, [-150, -150, -50])
        ship_thrust['none'] = fuzz.trimf(ship_thrust.universe, [-20, 0, 20])
        ship_thrust['cruise'] = fuzz.trimf(ship_thrust.universe, [10, 30 + g[7] * 60, 90])
        ship_thrust['forward'] = fuzz.trimf(ship_thrust.universe, [60, 150, 150])

        move_turn['left'] = fuzz.trimf(move_turn.universe, [-180, -180, -90])
        move_turn['straight'] = fuzz.trimf(move_turn.universe, [-20, 0, 20])
        move_turn['right'] = fuzz.trimf(move_turn.universe, [90, 180, 180])

        # Rules for dodging close asteroids and turning toward further ones.
        move_rules = [
            ctrl.Rule(asteroid_distance['close'] & asteroid_angle['front'], (ship_thrust['reverse'], move_turn['straight'])),
            ctrl.Rule(asteroid_distance['close'] & asteroid_angle['left'], (ship_thrust['cruise'], move_turn['right'])),
            ctrl.Rule(asteroid_distance['close'] & asteroid_angle['right'], (ship_thrust['cruise'], move_turn['left'])),
            ctrl.Rule(asteroid_distance['close'] & (asteroid_angle['back_left'] | asteroid_angle['back_right']), (ship_thrust['forward'], move_turn['straight'])),

            ctrl.Rule(asteroid_distance['medium'] & asteroid_angle['front'], (ship_thrust['none'], move_turn['straight'])),
            ctrl.Rule(asteroid_distance['medium'] & (asteroid_angle['left'] | asteroid_angle['back_left']), (ship_thrust['none'], move_turn['left'])),
            ctrl.Rule(asteroid_distance['medium'] & (asteroid_angle['right'] | asteroid_angle['back_right']), (ship_thrust['none'], move_turn['right'])),

            ctrl.Rule(asteroid_distance['far'] & asteroid_angle['front'], (ship_thrust['cruise'], move_turn['straight'])),
            ctrl.Rule(asteroid_distance['far'] & (asteroid_angle['left'] | asteroid_angle['back_left']), (ship_thrust['none'], move_turn['left'])),
            ctrl.Rule(asteroid_distance['far'] & (asteroid_angle['right'] | asteroid_angle['back_right']), (ship_thrust['none'], move_turn['right'])),
        ]

        self.movement_control = ctrl.ControlSystem(move_rules)
        self.movement_sim = ctrl.ControlSystemSimulation(self.movement_control)
        self.build_mine_fis(g)

    def find_closest_asteroid(self, ship_state: Dict, asteroids: List[Dict]) -> Tuple[Dict, float]:
        """Return the closest asteroid and its distance from the ship."""
        distances = self.calculate_all_asteroid_distance(ship_state, asteroids)
        closest_idx = int(np.argmin(distances))
        return asteroids[closest_idx], distances[closest_idx]

    def movement_actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool]:
        """Returns thrust, movement turn rate, and mine drop decision."""
        asteroids = game_state['asteroids']
        if not asteroids:
            return 0.0, 0.0, False

        closest_asteroid, closest_dist = self.find_closest_asteroid(ship_state, asteroids)
        ship_x, ship_y = ship_state['position']
        ast_x, ast_y = closest_asteroid['position']

        angle_to_asteroid = math.degrees(math.atan2(ast_y - ship_y, ast_x - ship_x))
        rel_angle = (angle_to_asteroid - ship_state['heading'] + 180) % 360 - 180
        clamped_dist = min(closest_dist, self.max_movement_dist)

        self.movement_sim.input['asteroid_distance'] = clamped_dist
        self.movement_sim.input['asteroid_angle'] = rel_angle
        self.movement_sim.compute()

        thrust = float(self.movement_sim.output['ship_thrust'])
        movement_turn = float(self.movement_sim.output['move_turn'])

        dists = self.calculate_all_asteroid_distance(ship_state, asteroids)
        self.mine_sim.input['near_dist'] = min(closest_dist, 400)
        self.mine_sim.input['crowd'] = min(sum(d < 250 for d in dists), 10)
        self.mine_sim.compute()
        speed = math.hypot(*ship_state['velocity'])
        drop_mine = bool(self.mine_sim.output['drop'] > self.mine_threshold
                         and ship_state['can_deploy_mine'] and speed > self.mine_speed_gate)

        return thrust, movement_turn, drop_mine

    def calculate_all_asteroid_distance(self, ship_state: Dict, asteroids: List[Dict]) -> List[float]:
        """Return distances in the same order as the asteroids list."""
        ship_x, ship_y = ship_state['position']
        distances = []
        for asteroid in asteroids:
            asteroid_x, asteroid_y = asteroid['position']
            distance = math.hypot(asteroid_x - ship_x, asteroid_y - ship_y)
            distances.append(distance)
        return distances

    def find_collision_threat(self, ship_state: Dict, asteroids: List[Dict]) -> Optional[Dict]:
        """Find the soonest predicted collision, assuming straight-line motion."""
        ship_x, ship_y = ship_state['position']
        ship_vx, ship_vy = ship_state['velocity']
        distances = self.calculate_all_asteroid_distance(ship_state, asteroids)
        target = None
        soonest_collision = float('inf')

        for asteroid, distance in zip(asteroids, distances):
            # Relative position of the asteroid with respect to the ship.
            dx = asteroid['position'][0] - ship_x
            dy = asteroid['position'][1] - ship_y
            # Relative velocity accounts for the ship moving too
            vx = asteroid['velocity'][0] - ship_vx
            vy = asteroid['velocity'][1] - ship_vy
            # safe distance to avoid collision with this asteroid.
            safe_distance = ship_state['radius'] + asteroid['radius'] + self.collision_margin

            # If already within the safe distance, consider it an immediate collision.
            if distance <= safe_distance:
                collision_time = 0.0
            else:
                speed_squared = vx * vx + vy * vy
                if speed_squared <= 1e-12:
                    continue  # No relative movement, so the gap will not close.
                closest_time = -(dx * vx + dy * vy) / speed_squared
                if closest_time <= 0:
                    continue  # Moving away from the ship.

                # When they are at the closest, calculate the separation distance.
                closest_x = dx + vx * closest_time
                closest_y = dy + vy * closest_time
                separation_squared = closest_x * closest_x + closest_y * closest_y
                # Check if the separation at closest approach is within the safe distance.
                if separation_squared > safe_distance * safe_distance:
                    continue  # Passes beside the ship without a collision.

                # First entry into the safety radius occurs before closest approach.
                collision_time = closest_time - math.sqrt(
                    (safe_distance * safe_distance - separation_squared) / speed_squared)

            if collision_time <= self.collision_lookahead and collision_time < soonest_collision:
                target = asteroid
                soonest_collision = collision_time

        return target

    def shooting_actions(self, ship_state: Dict, game_state: Dict) -> Tuple[Optional[float], bool]:
        """Aim at an imminent collision threat; otherwise leave turning to movement."""
        asteroids = game_state['asteroids']
        if not asteroids:
            return None, False

        target = self.find_collision_threat(ship_state, asteroids)
        if target is None:
            return None, False

        ship_x, ship_y = ship_state['position']
        target_x, target_y = target['position']
        target_velocity_x, target_velocity_y = target['velocity']

        # Basic lead estimate, not an exact intercept or a wrapped-map solver.
        travel_time = math.hypot(target_x - ship_x, target_y - ship_y) / self.bullet_speed
        target_x += target_velocity_x * travel_time
        target_y += target_velocity_y * travel_time
        target_angle = math.degrees(math.atan2(target_y - ship_y, target_x - ship_x))
        angle_to_turn = (target_angle - ship_state['heading'] + 180) % 360 - 180

        shooting = ctrl.ControlSystemSimulation(self.shooting_control)
        shooting.input['angle_to_turn'] = angle_to_turn
        shooting.compute()

        aiming_turn = float(shooting.output['turn_rate'])
        fire = bool(shooting.output['ship_fire'] > self.fire_threshold)
        return aiming_turn, fire

    def actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool, bool]:
        thrust, movement_turn, drop_mine = self.movement_actions(ship_state, game_state)
        aiming_turn, fire = self.shooting_actions(ship_state, game_state)

        # Shooting overrides movement turning only while targeting a collision threat.
        turn_rate = aiming_turn if aiming_turn is not None else movement_turn
        return thrust, turn_rate, fire, drop_mine

    def build_mine_fis(self, g=None):
        """Mine FIS. Uses genes g[0]..g[3] in [0, 1], tuned by the GA (see BEST_GENOME)."""
        g = g if g is not None else BEST_GENOME

        near = ctrl.Antecedent(np.arange(0, 401, 1), 'near_dist')  # nearest asteroid, m
        crowd = ctrl.Antecedent(np.arange(0, 11, 1), 'crowd')  # asteroids within 250 m
        drop = ctrl.Consequent(np.linspace(0, 1, 101), 'drop')
        c, n = 100 + g[0] * 200, 1 + g[1] * 2  # "close" cutoff, "many" cutoff

        near['close'] = fuzz.trimf(near.universe, [0, 0, c])
        near['far'] = fuzz.trapmf(near.universe, [0, c, 400, 400])

        crowd['few'] = fuzz.trimf(crowd.universe, [0, 0, n])
        crowd['many'] = fuzz.trapmf(crowd.universe, [0, n, 10, 10])

        drop['no'] = fuzz.trimf(drop.universe, [0, 0, 0.5])
        drop['yes'] = fuzz.trimf(drop.universe, [0.5, 1, 1])

        self.mine_control = ctrl.ControlSystem([
            ctrl.Rule(near['close'] & crowd['many'], drop['yes']),
            ctrl.Rule(near['close'] & crowd['few'], drop['no']),
            ctrl.Rule(near['far'], drop['no'])])

        self.mine_sim = ctrl.ControlSystemSimulation(self.mine_control)
        self.mine_threshold = 0.2 + g[2] * 0.4
        self.mine_speed_gate = 10 + g[3] * 60

    @property
    def name(self) -> str:
        return "SpinBot"


# ---------------------------------------------------------------------------
# Genetic algorithm (training only). Run this file directly to train:
#     python spinbot_controller.py
# Nothing below runs when the file is imported as a controller.
# ---------------------------------------------------------------------------
import random

N_GENES, POP, GENS, RUNS = 9, 20, 20, 4
BASELINE = [0.384, 0.728, 0.459, 0.932, 0.375, 0.5, 0.333, 0.333, 0.5]


def make_scenario():
    from kesslergame import Scenario
    return Scenario(name='GA Scenario',
                    num_asteroids=10,
                    ship_states=[
                        {'position': (400, 400), 'angle': 90, 'lives': 3, 'team': 1, 'mines_remaining': 3},
                        {'position': (400, 600), 'angle': 90, 'lives': 3, 'team': 2, 'mines_remaining': 3},
                    ],
                    map_size=(1000, 800),
                    time_limit=120,
                    ammo_limit_multiplier=0,
                    stop_if_no_ammo=False)


def play(job):
    """One game: (genome, seed) -> fitness. Higher is better."""
    from kesslergame import TrainerEnvironment
    from test_controller import TestController  # only needed for training
    genome, seed = job
    random.seed(seed)
    env = TrainerEnvironment(settings={'perf_tracker': False, 'frequency': 30})
    score, _ = env.run(scenario=make_scenario(),
                       controllers=[SpinBotController(tuple(genome)), TestController()])
    me, opp = score.teams[0], score.teams[1]
    return (me.asteroids_hit - opp.asteroids_hit) - 10 * me.deaths


_cache = {}


def evaluate(pop, pool):
    """Fitness of each genome = sum over RUNS seeds. Cached by genome."""
    todo = [g for g in {tuple(g) for g in pop} if g not in _cache]
    jobs = [(g, s) for g in todo for s in range(RUNS)]
    results = pool.map(play, jobs, chunksize=1)
    for i, g in enumerate(todo):
        _cache[g] = sum(results[i * RUNS:(i + 1) * RUNS])
    return [_cache[tuple(g)] for g in pop]


def run_ga():
    from multiprocessing import Pool
    clamp = lambda x: min(1.0, max(0.0, x))
    pop = [list(BASELINE)] + [[random.random() for _ in range(N_GENES)] for _ in range(POP - 1)]
    with Pool() as pool:
        for gen in range(GENS):
            fit = evaluate(pop, pool)
            ranked = sorted(zip(fit, pop), key=lambda t: t[0], reverse=True)
            print(gen, ranked[0][0], [round(x, 3) for x in ranked[0][1]], flush=True)
            new = [list(g) for _, g in ranked[:2]]  # elitism
            while len(new) < POP:
                a = max(random.sample(ranked, 3), key=lambda t: t[0])[1]  # tournament
                b = max(random.sample(ranked, 3), key=lambda t: t[0])[1]
                child = []
                for x, y in zip(a, b):
                    w = random.random()
                    child.append(clamp(w * x + (1 - w) * y + random.gauss(0, 0.1)))
                new.append(child)
            pop = new
        fit = evaluate(pop, pool)
    best = max(zip(fit, pop), key=lambda t: t[0])[1]
    print('BEST_GENOME =', tuple(round(x, 3) for x in best))


if __name__ == '__main__':
    run_ga()