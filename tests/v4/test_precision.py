from pathlib import Path

import numpy as np


def test_fixed_sample_gate_withholds_shortfall(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts'))
    from run_v4_wide import precision

    cfg = dict(levels=[.1,.25],max_histories=100,min_effective_tail=10,
               bootstrap_seed=7,bootstrap_draws=80,widths=[8],
               maximum_half_width=.04,maximum_split_gap=.02)
    rows = [[i,[.6,.6],[.65,.65],[.64,.64]] for i in range(100)]
    partial = precision(rows[:-1],cfg,8)
    assert all(r['effect'] is None for r in partial.values())
    fixed = precision(rows,cfg,8)
    assert np.isclose(fixed['0.1']['effect'],.05)
    assert np.isclose(fixed['0.25']['effect'],.05)
    assert fixed['0.1']['effective_tail']==10


def test_split_history_gate_withholds_inconsistent_inner_draws(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts'))
    from run_v4_wide import precision

    cfg = dict(levels=[.1],max_histories=100,min_effective_tail=10,
               bootstrap_seed=7,bootstrap_draws=80,widths=[8],
               maximum_half_width=.04,maximum_split_gap=.02)
    result = precision([[i,[.6,.6],[.7,.6],[.64,.64]] for i in range(100)],cfg,8)['0.1']
    assert result['half_width']<.04
    assert result['split_gap']>.02
    assert result['effect'] is None and result['interval'] is None
