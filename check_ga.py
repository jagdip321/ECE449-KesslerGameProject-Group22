from ga_train import play

default = (0.5, 0.5, 0.5, 0.5)
best = (0.384, 0.728, 0.459, 0.932)

for name, g in [('default', default), ('best', best)]:
    print(name, 'train seeds', sum(play((g, s)) for s in range(3)),
                'new seeds', sum(play((g, s)) for s in range(100, 105)), flush=True)