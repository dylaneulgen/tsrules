# tsrules

Boolean rule discovery for time series. A rule is an expression tree of hard
boolean gates over named boolean feature arrays; a Tree grows itself and gives
you full read/write access to rearrange it. It is an engine only.

## Scope

This is a limited public release, cut down to protect intellectual property.
It does what it says on the tin -- grow trees to depth `k`, score them by
lift -- and no more. The stop conditions, fitness functions, and validation
machinery that make up the rest of the engine are not included here, and
neither is any of the search built on top of it.

## Model

- Features are a dict of `name -> numpy bool array`, all on one timeline.
- A gate family is any object; every public method on it is a gate,
  discovered by name, arity read from the signature. Compose your whitelist
  by subclassing the built-in families, or assign just the methods you want
  onto your own class.
- A `Tree` holds a family, features, a stop, and a fitness. `tree.grow()`
  builds the whole tree per the stop; `tree.nodes()`/`replace()`/`swap_gate()`
  read and rewire it; `tree.score(target)` scores it. `repr(tree)` prints the
  rule.
- A stop decides when growth halts: any callable over the path of gate names
  above the current node.
- A fitness maps `(signal, target) -> float`.

## Gates

`UnaryGates`: NOT. `BinaryGates`: AND, OR. `UnaryTemporalGates`: PREVIOUS
(prior bar's value, False at bar 0). `BinaryTemporalGates`: SINCE (`a` has
held since the most recent `b` -- sets on `b`, drops on the first `~a`
after it; False before the first `b`). All gates are causal: none reads a
future bar.

## Presets

Stops (`tsrules.stops.Presets`): `Depth(limit)` -- path length reaches
`limit`.

Fitnesses (`tsrules.fitness.Presets`): `Lift(min_support=0)` -- precision
over the target's base rate, so 1.0 is no better than guessing and 2.0 is
twice the hit rate you would get by firing at random; 0 unless the signal
fires on more than `min_support` bars, or the target never fires at all.
`Accuracy()` -- fraction of bars where signal matches target.

## Use

```python
import numpy as np
from tsrules import Tree, UnaryGates, BinaryGates
from tsrules.stops import Presets as Stops
from tsrules.fitness import Presets as Fitnesses

class Gates(UnaryGates, BinaryGates):
    pass

features = {"above_average": ..., "below_average": ...}
target = ...

pool = []
for _ in range(200):
    tree = Tree(Gates(), features, stop=Stops.Depth(3), fitness=Fitnesses.Lift(min_support=100))
    tree.grow()
    pool.append(tree)
best = max(pool, key=lambda t: t.score(target))
```

Keep your own archive. Score holdout the same way: `best.score(holdout_target, holdout_features)`.

## Surgery

- `tree.grow()` -- build the whole tree per the stop (sets `tree.root`);
  `tree.grow(path)` grows a fragment as if already under `path`, for
  depth-budgeted mutation
- `tree.nodes()` -- every `(node, path)` in the tree
- `tree.replace(old, new)` -- swap a branch in place; unchanged branches are
  shared, so grafting a branch from another tree leaves that tree intact
- `tree.swap_gate(node, "OR")` -- change one gate, keep its children
- `tree.swap_leaf(node, "feature")` -- change one leaf's feature
- `tree.copy(node)` -- a new Tree rooted at any node (default: the root),
  sharing structure; surgery on the copy leaves the original intact
- `tree.evaluate(node=n)` / `tree.score(target, node=n)` -- signal and score
  of any subtree, not just the root
- `tree.features_of()`, `tree.arity(name)`, `tree.feature_names`,
  `tree.gate_names`

## Extending

Three seams, all by subclassing: a tree overrides `grow()` (custom search) or
`leaf()`/`gate()` (custom node types); a stop overrides `stop(path)` (or pass
`Stop(func)`, or any bare callable); a fitness overrides `score(signal, target)`
(or pass `Fitness(func)`).

## Rules

- Keep each features dict alive as long as its results matter: node caches
  key on the dict's identity, and a freshly built dict can reuse a dead
  one's address and return stale values.
- Rewire trees only through `replace()`/`swap_gate()`/`swap_leaf()`. Assigning
  `node.left`/`node.right` in place leaves stale caches upstream.
- `replace()` does not re-check the stop, so grafts can build trees deeper
  than the growth limit; police depth in your loop if you care.
- Force features to real booleans (`.to_numpy(dtype=bool)`); object-dtype
  columns silently break `~`.
