import numpy as np
import pytest

from qcascade.statistics import holm_adjust, paired_hierarchical_interval, paired_signflip


def test_holm_and_exact_signflip_known_values():
    assert holm_adjust([.03,.01,.04]).tolist()==pytest.approx([.06,.03,.06])
    assert paired_signflip([1,1,1,1])==.125
    assert paired_signflip([0,0,0])==1


def test_hierarchical_resampling_preserves_cluster_weight_and_pairing():
    centers,interval=paired_hierarchical_interval([np.zeros(6),np.full(2,2.)],seed=172)
    assert centers==1 and interval.tolist()==[0,2]
    centers,interval=paired_hierarchical_interval([np.zeros(4),np.zeros(8)],seed=234)
    assert centers==0 and np.array_equal(interval,[0,0])
