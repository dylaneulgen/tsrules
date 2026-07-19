import numpy as np


class Fitness:
    def __init__(self, func):
        self.func = func

    def score(self, signal, target):
        return float(self.func(signal, target))


class Presets:

    class Lift(Fitness):
        def __init__(self, min_support=0):
            self.min_support = min_support

        def score(self, signal, target):
            fired = signal.sum()
            base = target.mean()
            if fired <= self.min_support or base == 0:
                return 0.0
            return float((signal & target).sum() / fired / base)

    class Accuracy(Fitness):
        def __init__(self):
            pass

        def score(self, signal, target):
            return float((signal == target).mean())