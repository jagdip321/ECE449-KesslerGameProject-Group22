import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from kesslergame import KesslerController


class SpinBotController(KesslerController):
    def __init__(self):
        """
        This controller uses fuzzy logic similar to lab 4.
        angle_to_turn is in degrees and represents the angle the ship should turn.
        turn_rate is in degrees per second and represents how fast the ship should turn.
        ship_fire is decides whether the ship should fire or not.

        """ 
        # Define fuzzy logic variables for angle to turn, turn rate, and shooting decision.
        angle_to_turn = ctrl.Antecedent(np.arange(-180, 181, 1), 'angle_to_turn')
        turn_rate = ctrl.Consequent(np.arange(-180, 181, 1), 'turn_rate')
        ship_fire = ctrl.Consequent(np.linspace(0, 1, 101), 'ship_fire')

        # Define fuzzy logic membership functions for angle to turn, turn rate, and shooting decision.
        angle_to_turn['left'] = fuzz.trapmf(angle_to_turn.universe, [-180, -180, -5, 0])
        angle_to_turn['aligned'] = fuzz.trimf(angle_to_turn.universe, [-5, 0, 5])
        angle_to_turn['right'] = fuzz.trapmf(angle_to_turn.universe, [0, 5, 180, 180])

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
        self.fire_threshold = 0.5
        self.collision_lookahead = 3.0  # Only target threats within this many seconds.
        self.collision_margin = 20.0  # Extra clearance around the combined radii, in metres.

    def movement_actions(self, ship_state: Dict, game_state: Dict) -> Tuple[float, float, bool]:
        """Returns thrust, movement turn rate, and mine drop decision."""
        thrust = 0.0
        movement_turn = 0.0
        drop_mine = False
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

    @property
    def name(self) -> str:
        return "SpinBot"
