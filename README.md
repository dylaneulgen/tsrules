# tsrules

Simple boolean rule discovery for time series. Build expression trees of boolean and temporal gates over boolean numpy arrays, and score them against a target signal.

## Install

```bash
pip install git+https://github.com/dylaneulgen/tsrules.git
```

For local development:

```bash
git clone https://github.com/dylaneulgen/tsrules.git
cd tsrules
pip install -e .
```

Requires Python 3.12+ and `numpy`.

## Example

```python
import numpy as np
from tsrules import Tree, lift, accuracy

rng = np.random.default_rng(0)
n = 1000
features = {
    "a": rng.random(n) < 0.4,
    "b": rng.random(n) < 0.3,
    "c": rng.random(n) < 0.2,
}
target = rng.random(n) < 0.15

train_x = {k: v[:800] for k, v in features.items()}
train_y = target[:800]
test_x = {k: v[800:] for k, v in features.items()}
test_y = target[800:]

pool = []
for _ in range(200):
    t = Tree(train_x, stop=3, fitness=lift(min_support=20))
    t.grow()
    pool.append(t)

best = max(pool, key=lambda t: t.score(train_y))

print("Rule:", best)
print("Train lift:", round(best.score(train_y), 3))
print("Test lift:", round(best.score(test_y, test_x), 3))
print("Test accuracy:", round(accuracy(best.evaluate(test_x), test_y), 3))
```

## API

### Stops
- `depth(limit)` (or pass an integer like `stop=3`) — stop growing when depth reaches `limit`.
- `chance(p, max_depth=None)` — stop with probability `p` at each node, optionally capped at `max_depth`.

### Fitness
- `lift(min_support=0)` — precision divided by target base rate (`0.0` if triggered steps `<= min_support` or target is never `True`).
- `precision(min_support=0)` — fraction of triggered steps where target is `True` (`0.0` if triggered steps `<= min_support`).
- `accuracy(signal, target)` — fraction of steps where signal equals target (pass `fitness=accuracy`).

### Gates
Pass `gates=ALL` (default), `BOOLEAN`, `TEMPORAL`, or your own dict/list of 1- or 2-arg numpy functions. All gates are causal (no future lookahead).

- `BOOLEAN`: `NOT`, `AND`, `OR`, `NAND`, `NOR`, `XOR`, `XNOR`
- `TEMPORAL`: `PREVIOUS`, `ONCE`, `HISTORICALLY`, `SINCE`

### Tree helpers
- `tree.grow()` — build a random tree from `stop`
- `tree.evaluate(features=None)` — return the boolean signal array
- `tree.score(target, features=None)` — evaluate and score with `fitness`
- `tree.nodes()`, `tree.features_of()` — inspect nodes and used features
- `tree.replace(old, new)`, `tree.swap_gate(node, name)`, `tree.swap_leaf(node, feature)`, `tree.copy()` — edit or clone trees
