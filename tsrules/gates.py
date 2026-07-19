import numpy as np

class UnaryGates:

    def NOT(self, a):
        return ~a


class BinaryGates:

    def AND(self, a, b):
        return a & b

    def OR(self, a, b):
        return a | b


class UnaryTemporalGates:

    def PREVIOUS(self, a):
        result = np.zeros_like(a)
        result[1:] = a[:-1]
        return result


class BinaryTemporalGates:

    def SINCE(self, a, b):
        bars = np.arange(len(a))
        last_b = np.maximum.accumulate(np.where(b, bars, -1))
        last_not_a = np.maximum.accumulate(np.where(~a, bars, -1))
        return (last_b >= 0) & (last_not_a <= last_b)

