from ga_train import play

old = (0.384, 0.728, 0.459, 0.932, 0.375, 0.5, 0.333, 0.333, 0.5)
new = (0.337, 0.837, 0.707, 0.891, 1, 0, 0.402, 0.485, 0.592)

for name, g in [('old', old), ('new', new)]:
    print(name, 'train seeds', sum(play((g, s)) for s in range(4)),
                'new seeds', sum(play((g, s)) for s in range(100, 105)), flush=True)