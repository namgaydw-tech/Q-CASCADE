from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from qcascade.circuits.model import Circuit, Operation
from qcascade.noise.evolution import DURATIONS, Scenario
from qcascade.v4_serving import Ranker, Request, feature_key


def test_cache_identity_includes_every_condition():
    root = Circuit(2,(Operation('X',(0,)),))
    case = Request(root,(root,),Scenario(.02,.02,.01,4,.2),((0,1),),tuple(DURATIONS.items()),42)
    key = feature_key(case,root,'model-a')
    for alternate in (replace(case,root=Circuit(2)), replace(case,arcs=((1,0),)),
                      replace(case,durations=(('x',2),)), replace(case,history_seed=43),
                      replace(case,conditioned=False),
                      replace(case,scenario=replace(case.scenario,spatial=.3))):
        assert feature_key(alternate,root,'model-a')!=key
    assert feature_key(case,Circuit(2),'model-a')!=key
    assert feature_key(case,root,'model-b')!=key
    assert feature_key(case,root,'model-a','changed-version')!=key


def test_padding_and_feature_hits_preserve_rank_values():
    root = Circuit(2,(Operation('X',(0,)),Operation('CX',(0,1))))
    longer = root.with_operations((*root.operations,Operation('X',(1,)),Operation('X',(1,))))
    case = Request(root,(root,longer),Scenario(.02,.02,.01,4,.2),((0,1),),tuple(DURATIONS.items()),42)
    checkpoint = Path('artifacts/continuation_qsgt/conditioned.pt')
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='digest mismatch'):
        Ranker(checkpoint,'0'*64)
    service = Ranker(checkpoint,digest,cache_entries=2)
    scalar = service.rank(case,batch=False,inference=False)
    batched = service.rank(case)
    invalidated = service.rank(replace(case,history_seed=93))
    assert (scalar['cache_hits'],batched['cache_hits'],invalidated['cache_hits'])==(0,2,0)
    assert len(service.cache)==2
    np.testing.assert_allclose(scalar['values'],batched['values'],rtol=1e-5,atol=1e-6)
