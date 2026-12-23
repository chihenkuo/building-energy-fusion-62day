"""Fixed H4 assembly used in the existing manuscript's strongest ASHRAE arm.

No weights learned here. Both target datasets receive the same half-hurdle
formula. Expert training, eligibility fallback and input availability belong to
the separately pinned expert recipes.
"""
import numpy as np

def half_hurdle_equal4(equal4,hurdle):
    four=np.asarray(equal4,dtype='float64');zero_aware=np.asarray(hurdle,dtype='float64')
    if four.ndim!=1 or four.shape!=zero_aware.shape or not len(four):
        raise ValueError('Aligned nonempty forecast vectors required')
    if not np.isfinite(four).all() or not np.isfinite(zero_aware).all() or (four<0).any() or (zero_aware<0).any():
        raise ValueError('Every expert forecast must be finite and nonnegative')
    return .5*four+.5*zero_aware
