import inspect
import random

from tsrules.node import Leaf, Gate


class Tree:

    def __init__(self, family, features=None, stop=None, fitness=None, root=None):
        self.family = family
        self.features = features
        self.feature_names = list(features) if features is not None else []
        self.stop = stop
        self.fitness = fitness
        self.root = root
        self.arities = {
            name: len(inspect.signature(getattr(family, name)).parameters)
            for name in dir(family)
            if not name.startswith("_") and callable(getattr(family, name))
        }
        self.gate_names = list(self.arities)

    def leaf(self, feature):
        return Leaf(feature)

    def gate(self, gate, left, right=None):
        return Gate(self.family, gate, left, right)

    def grow(self, path=()):
        if self.stop is None:
            raise ValueError("grow needs a stop condition: pass stop= to the tree")
        node = self._grow(path)
        if not path:
            self.root = node
        return node

    def _grow(self, path):
        if self.stop(path):
            return self.leaf(random.choice(self.feature_names))
        gate_name = random.choice(self.gate_names)
        path += (gate_name,)
        left = self._grow(path)
        if self.arity(gate_name) == 1:
            return self.gate(gate_name, left)
        return self.gate(gate_name, left, self._grow(path))

    def arity(self, gate_name):
        return self.arities[gate_name]

    def nodes(self, node=None, path=()):
        if node is None:
            node = self.root
        found = [(node, path)]
        if isinstance(node, Leaf):
            return found
        path += (node.gate,)
        found += self.nodes(node.left, path)
        if node.right is not None:
            found += self.nodes(node.right, path)
        return found

    def features_of(self, node=None):
        return {n.feature for n, _ in self.nodes(node) if isinstance(n, Leaf)}

    def replace(self, old, new):
        self.root = self._replace(self.root, old, new)
        return self.root

    def _replace(self, root, old, new):
        if root is old:
            return new
        if isinstance(root, Leaf):
            return root
        left = self._replace(root.left, old, new)
        right = self._replace(root.right, old, new) if root.right is not None else None
        if left is root.left and right is root.right:
            return root
        return self.gate(root.gate, left, right)

    def swap_gate(self, node, gate_name):
        if self.arity(gate_name) == 1:
            return self.replace(node, self.gate(gate_name, node.left))
        if node.right is None:
            raise ValueError(f"{gate_name} needs two children: {node.gate} has one")
        return self.replace(node, self.gate(gate_name, node.left, node.right))

    def swap_leaf(self, node, feature):
        return self.replace(node, self.leaf(feature))

    def copy(self, node=None):
        return Tree(self.family, self.features, self.stop, self.fitness, root=self.root if node is None else node)

    def evaluate(self, features=None, node=None):
        node = self.root if node is None else node
        return node.evaluate(self.features if features is None else features)

    def score(self, target, features=None, node=None):
        return self.fitness.score(self.evaluate(features, node), target)

    def __repr__(self):
        return repr(self.root)
