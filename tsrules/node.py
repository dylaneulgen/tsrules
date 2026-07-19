class Node:
    def __init__(self):
        self._cache_key = None
        self._cache_value = None

    def evaluate(self, features):
        key = id(features)
        if key != self._cache_key:
            self._cache_value = self._compute(features)
            self._cache_key = key
        return self._cache_value


class Leaf(Node):
    def __init__(self, feature):
        super().__init__()
        self.feature = feature

    def _compute(self, features):
        return features[self.feature]

    def __repr__(self):
        return self.feature


class Gate(Node):
    def __init__(self, family, gate, left, right=None):
        super().__init__()
        self.family = family
        self.gate = gate
        self.left = left
        self.right = right

    def _compute(self, features):
        if self.right is None:
            return getattr(self.family, self.gate)(self.left.evaluate(features))
        return getattr(self.family, self.gate)(self.left.evaluate(features), self.right.evaluate(features))

    def __repr__(self):
        if self.right is None:
            return f"{self.gate}({repr(self.left)})"
        return f"{self.gate}({repr(self.left)}, {repr(self.right)})"
