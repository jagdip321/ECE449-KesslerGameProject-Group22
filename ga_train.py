import random
from multiprocessing import Pool
from kesslergame import Scenario, TrainerEnvironment
from test_controller import TestController
from spinbot_controller import SpinBotController

N_GENES, POP, GENS, RUNS = 4, 16, 10, 3

def make_scenario():
    return Scenario(name='GA', num_asteroids=10, map_size=(1000, 800), time_limit=120,
        ammo_limit_multiplier=0, stop_if_no_ammo=False,
        ship_states=[{'position': (400, 400), 'angle': 90, 'lives': 3, 'team': 1, 'mines_remaining': 3},
                     {'position': (400, 600), 'angle': 90, 'lives': 3, 'team': 2, 'mines_remaining': 3}])

def play(job):
    genome, seed = job
    random.seed(seed)                     # same seeds for every genome = fair comparison
    env = TrainerEnvironment(settings={'perf_tracker': False, 'frequency': 30})
    score, _ = env.run(scenario=make_scenario(),
                       controllers=[SpinBotController(genome), TestController()])
    me, opp = score.teams[0], score.teams[1]
    return (me.asteroids_hit - opp.asteroids_hit) - 10 * me.deaths

def evaluate(pop, pool):
    res = pool.map(play, [(g, s) for g in pop for s in range(RUNS)])
    return [sum(res[i * RUNS:(i + 1) * RUNS]) for i in range(len(pop))]

if __name__ == '__main__':
    pop = [[random.random() for _ in range(N_GENES)] for _ in range(POP)]
    with Pool() as pool:
        for gen in range(GENS):
            fit = evaluate(pop, pool)
            order = sorted(range(POP), key=lambda i: fit[i], reverse=True)
            print(gen, fit[order[0]], [round(x, 2) for x in pop[order[0]]], flush=True)
            nxt = [pop[i] for i in order[:2]]                       # elitism
            while len(nxt) < POP:
                a, b = (pop[max(random.sample(range(POP), 3), key=lambda i: fit[i])] for _ in range(2))
                child = [(x + y) / 2 + random.gauss(0, 0.1) for x, y in zip(a, b)]
                nxt.append([min(1, max(0, x)) for x in child])
            pop = nxt
        fit = evaluate(pop, pool)
        best = pop[max(range(POP), key=lambda i: fit[i])]
        print('BEST_GENOME =', tuple(round(x, 3) for x in best))