"""Station planner: every planned station is reachable, visible and correctly labelled."""
import numpy as np
import pytest

import plan_stations
from handeye import franka, geometry as g, solve, stations as st
from handeye.board import FLANGE_BOARD, TABLE_BOARD

CASES = [(solve.EYE_TO_HAND, FLANGE_BOARD), (solve.EYE_IN_HAND, TABLE_BOARD)]


@pytest.fixture(scope='module', params=CASES, ids=['head', 'wrist'])
def small_plan(request):
    setup, spec = request.param
    return setup, spec, st.plan(setup, spec, n_fit=5, n_holdout=1, n_candidates=48,
                                max_feasible=14)


def test_stations_are_consistent(small_plan):
    setup, spec, stations = small_plan
    if setup == solve.EYE_TO_HAND:
        T_base_cam, T_fb = st.head_scene(spec)
    else:
        T_fc, T_bb = st.table_scene()
    for s in stations:
        assert g.difference(franka.flange(s.q), s.T_base_flange)[0] < 1e-5  # IK is exact
        assert np.all(s.q > franka.Q_MIN) and np.all(s.q < franka.Q_MAX)
        assert np.all(st.joint_positions(s.q)[2:, 2] > st.MIN_HEIGHT)
        B = (g.invert(T_base_cam) @ s.T_base_flange @ T_fb if setup == solve.EYE_TO_HAND
             else g.invert(s.T_base_flange @ T_fc) @ T_bb)
        assert g.difference(B, s.T_cam_board)[0] < 1e-9
        assert st._accepted(spec, s.T_cam_board, st.synthetic.K_D435, st.synthetic.SIZE_D435)


def test_roles_and_repeat(small_plan):
    _, _, stations = small_plan
    assert [s.role for s in stations] == ['fit'] * 5 + ['holdout', 'repeat']
    assert np.array_equal(stations[-1].q, stations[0].q)
    assert [s.index for s in stations] == list(range(1, 8))


def test_outputs_render(small_plan):
    setup, spec, stations = small_plan
    text = plan_stations.describe(setup, stations[0], spec)
    assert 'Board centre at' in text
    data = plan_stations.station_json(setup, stations, spec)
    assert data['stations'][0]['id'] == 'S01' and len(data['stations'][0]['q_hint_deg']) == 7
    html = plan_stations.section(setup, stations, spec, 'x', '', {'k': 'v'})
    assert html.count('class="card"') == len(stations)


def test_select_spreads_out():
    A = [g.make_transform(np.eye(3), (x, 0.0, 0.0)) for x in np.linspace(0, 1, 11)]
    cands = [(None, a, None, {}) for a in A]
    picked = [c[1][0, 3] for c in st.select(cands, 3)]
    assert sorted(picked) == pytest.approx([0.0, 0.5, 1.0])
    with pytest.raises(RuntimeError):
        st.select(cands, 12)
