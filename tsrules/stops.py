import random


class Stop:
    def __init__(self, func):
        self.func = func

    def __call__(self, path):
        return self.stop(path)

    def stop(self, path):
        return bool(self.func(path))


class Presets:

    class Depth(Stop):
        def __init__(self, limit):
            self.limit = limit

        def stop(self, path):
            return len(path) >= self.limit
