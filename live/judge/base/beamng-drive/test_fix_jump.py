import drive


def state(t, x, vx):
    return dict(time=t, x=x, y=0.0, psi=0.0, vx=vx, vy=0.0, r=0.0, delta=0.0)


def test_small_jump_stops():
    safety = drive.Safety()
    safety.state(state(0.0, 0.0, 13.9))
    assert safety.state(state(0.05, 2.5, 13.9)) == "state_lost: position jumped"


def test_driving_at_the_cap_does_not():
    safety = drive.Safety()
    for i in range(200):
        assert safety.state(state(i * 0.05, i * 0.05 * 13.9, 13.9)) is None
