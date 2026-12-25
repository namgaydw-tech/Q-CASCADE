from qcascade.scheduling import schedule_asap


def test_asap_schedule_uses_qubit_availability_and_parallelism():
    schedule = schedule_asap(
        [("x", (0,)), ("x", (1,)), ("cx", (0, 1)), ("x", (2,))],
        {"x": 10.0, "cx": 30.0},
    )
    assert [item.start for item in schedule] == [0.0, 0.0, 10.0, 0.0]
    assert schedule[2].end == 40.0

