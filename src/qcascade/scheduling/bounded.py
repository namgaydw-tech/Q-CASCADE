"""Shared bound and binding rules for statically sized Qiskit for-loops."""

from itertools import islice


MAX_STATIC_ITERATIONS = 16
MAX_EXPANSION = 64


def iterations(operation, budget):
    """Return bound loop bodies and the remaining nested expansion budget."""
    indices,param,body = operation.params
    values = tuple(islice(indices,MAX_STATIC_ITERATIONS+1))
    if len(values)>MAX_STATIC_ITERATIONS or len(values)>budget:
        raise ValueError('static for-loop exceeds the verified iteration bound')
    if not values:
        return (),budget
    blocks = tuple(body.assign_parameters({param:k}) if param in body.parameters else body for k in values)
    return blocks,budget//len(values)
