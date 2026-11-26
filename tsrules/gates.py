import numpy as np


def NOT(a):
    return ~a


def AND(a, b):
    return a & b


def OR(a, b):
    return a | b


def NAND(a, b):
    return ~(a & b)


def NOR(a, b):
    return ~(a | b)


def XOR(a, b):
    return a ^ b


def XNOR(a, b):
    return ~(a ^ b)


def PREVIOUS(a):
    result = np.zeros_like(a)
    result[1:] = a[:-1]
    return result


def ONCE(a):
    return np.logical_or.accumulate(a)


def HISTORICALLY(a):
    return np.logical_and.accumulate(a)


def SINCE(a, b):
    bars = np.arange(len(a))
    last_b = np.maximum.accumulate(np.where(b, bars, -1))
    last_not_a = np.maximum.accumulate(np.where(~a, bars, -1))
    return (last_b >= 0) & (last_not_a <= last_b)


BOOLEAN = {fn.__name__: fn for fn in (NOT, AND, OR, NAND, NOR, XOR, XNOR)}
TEMPORAL = {fn.__name__: fn for fn in (PREVIOUS, ONCE, HISTORICALLY, SINCE)}
ALL = {**BOOLEAN, **TEMPORAL}
