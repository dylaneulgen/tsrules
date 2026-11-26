import inspect
import random
import numpy as np

from tsrules.gates import ALL


def depth(limit):
    return lambda path: len(path) >= limit


def chance(p, max_depth=None):
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1")
    if max_depth is not None and max_depth < 0:
        raise ValueError("max_depth must be >= 0")

    def stop(path):
        if max_depth is not None and len(path) >= max_depth:
            return True
        return random.random() < p

    return stop


def _prep(signal, target):
    s = np.asarray(signal, dtype=bool)
    t = np.asarray(target, dtype=bool)
    if len(s) != len(t):
        raise ValueError("signal and target must have the same length")
    return s, t


def _precision(s, t, min_support):
    if len(t) == 0:
        return 0.0
    fired = s.sum()
    if fired <= min_support:
        return 0.0
    return float((s & t).sum() / fired)


def precision(min_support=0):
    def score(signal, target):
        s, t = _prep(signal, target)
        return _precision(s, t, min_support)
    return score


def lift(min_support=0):
    def score(signal, target):
        s, t = _prep(signal, target)
        p = _precision(s, t, min_support)
        if p == 0.0:
            return 0.0
        return float(p / t.mean())
    return score


def accuracy(signal, target):
    s, t = _prep(signal, target)
    if len(t) == 0:
        return 0.0
    return float((s == t).mean())


def _arity(fn):
    return sum(
        1 for p in inspect.signature(fn).parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )


def _resolve_gates(gates):
    if gates is None:
        gates = ALL
    if isinstance(gates, dict):
        items = gates.items()
    elif hasattr(gates, "__iter__"):
        items = ((fn.__name__, fn) for fn in gates)
    else:
        items = (
            (name, getattr(gates, name))
            for name in dir(gates)
            if not name.startswith("_") and callable(getattr(gates, name))
        )
    resolved = {}
    for name, fn in items:
        arity = _arity(fn)
        if arity not in (1, 2):
            raise ValueError(f"unsupported gate arity {arity} for {name}")
        resolved[name] = (arity, fn)
    return resolved


class Leaf:

    def __init__(self, feature):
        self.feature = feature

    def evaluate(self, features, memo=None):
        arr = features[self.feature]
        if not isinstance(arr, np.ndarray) or arr.dtype != np.bool_:
            return np.asarray(arr, dtype=bool)
        return arr

    def __repr__(self):
        return self.feature


class Gate:

    def __init__(self, name, fn, left, right=None):
        self.gate = name
        self.fn = fn
        self.left = left
        self.right = right

    def evaluate(self, features, memo=None):
        if memo is None:
            memo = {}
        key = id(self)
        if key in memo:
            return memo[key]
        a = self.left.evaluate(features, memo)
        val = self.fn(a) if self.right is None else self.fn(a, self.right.evaluate(features, memo))
        memo[key] = val
        return val

    def __repr__(self):
        if self.right is None:
            return f"{self.gate}({self.left!r})"
        return f"{self.gate}({self.left!r}, {self.right!r})"


class Tree:

    def __init__(self, features=None, gates=None, stop=None, fitness=None, root=None):
        self.features = features
        self.feature_names = list(features) if features is not None else []
        self._gates = _resolve_gates(gates)
        self.arities = {name: arity for name, (arity, _) in self._gates.items()}
        self.gate_names = list(self._gates)
        self.stop = depth(stop) if isinstance(stop, int) and not isinstance(stop, bool) else stop
        self.fitness = fitness
        self.root = root

    def leaf(self, feature):
        return Leaf(feature)

    def gate(self, name, left, right=None):
        arity, fn = self._gates[name]
        if (arity == 1) != (right is None):
            raise ValueError(f"{name} takes {arity} child(ren)")
        return Gate(name, fn, left, right)

    def arity(self, name):
        return self.arities[name]

    def grow(self, path=()):
        if self.stop is None:
            raise ValueError("grow needs a stop condition: pass stop= to Tree()")
        if not self.feature_names:
            raise ValueError("grow needs non-empty features")
        node = self._grow(path)
        if not path:
            self.root = node
        return node

    def _grow(self, path):
        if self.stop(path):
            return Leaf(random.choice(self.feature_names))
        if not self.gate_names:
            raise ValueError("grow needs at least one gate")
        name = random.choice(self.gate_names)
        arity, fn = self._gates[name]
        next_path = path + (name,)
        left = self._grow(next_path)
        return Gate(name, fn, left) if arity == 1 else Gate(name, fn, left, self._grow(next_path))

    def nodes(self, node=None, path=()):
        if node is None:
            node = self.root
        if node is None:
            return []
        found = [(node, path)]
        if isinstance(node, Leaf):
            return found
        next_path = path + (node.gate,)
        found += self.nodes(node.left, next_path)
        if node.right is not None:
            found += self.nodes(node.right, next_path)
        return found

    def features_of(self, node=None):
        return {n.feature for n, _ in self.nodes(node) if isinstance(n, Leaf)}

    def replace(self, old, new):
        self.root = self._replace(self.root, old, new)
        return self.root

    def _replace(self, root, old, new):
        if root is None:
            return None
        if root is old:
            return new
        if isinstance(root, Leaf):
            return root
        left = self._replace(root.left, old, new)
        right = self._replace(root.right, old, new) if root.right is not None else None
        if left is root.left and right is root.right:
            return root
        return Gate(root.gate, root.fn, left, right)

    def swap_gate(self, node, name):
        if not isinstance(node, Gate):
            raise TypeError("swap_gate requires a Gate node")
        if name not in self._gates:
            raise KeyError(f"unknown gate: {name}")
        arity, fn = self._gates[name]
        if arity == 1:
            return self.replace(node, Gate(name, fn, node.left))
        if node.right is None:
            raise ValueError(f"{name} needs two children: {node.gate} has one")
        return self.replace(node, Gate(name, fn, node.left, node.right))

    def swap_leaf(self, node, feature):
        if not isinstance(node, Leaf):
            raise TypeError("swap_leaf requires a Leaf node")
        if self.feature_names and feature not in self.feature_names:
            raise KeyError(f"unknown feature: {feature}")
        return self.replace(node, Leaf(feature))

    def copy(self, node=None):
        cloned = Tree.__new__(Tree)
        cloned.features = self.features
        cloned.feature_names = self.feature_names
        cloned._gates = self._gates
        cloned.arities = self.arities
        cloned.gate_names = self.gate_names
        cloned.stop = self.stop
        cloned.fitness = self.fitness
        cloned.root = self.root if node is None else node
        return cloned

    def evaluate(self, features=None, node=None):
        node = self.root if node is None else node
        if node is None:
            raise ValueError("tree has no root: call grow() or pass node=")
        target_features = self.features if features is None else features
        if target_features is None:
            raise ValueError("evaluate needs features: pass features= to evaluate() or Tree()")
        return node.evaluate(target_features, {})

    def score(self, target, features=None, node=None):
        if self.fitness is None:
            raise ValueError("score needs a fitness: pass fitness= to Tree()")
        return float(self.fitness(self.evaluate(features, node), target))

    def __repr__(self):
        return repr(self.root)
