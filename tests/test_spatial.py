import numpy as np

from pyarma.core.spatial import GridIndex


def brute(x, z, box):
    return np.flatnonzero((x >= box[0]) & (x <= box[2]) & (z >= box[1]) & (z <= box[3]))


def test_empty():
    g = GridIndex(np.zeros(0), np.zeros(0))
    assert g.query_box(0, 0, 10, 10).size == 0


def test_matches_brute_force():
    rng = np.random.default_rng(0)
    x = rng.uniform(-50, 1000, 5000)
    z = rng.uniform(0, 700, 5000)
    g = GridIndex(x, z, cell=37.0)
    for _ in range(50):
        a = rng.uniform(-100, 1100, 2)
        b = rng.uniform(-100, 800, 2)
        box = (a.min(), b.min(), a.max(), b.max())
        assert np.array_equal(g.query_box(*box), brute(x, z, box))


def test_radius_and_fixed_bounds():
    x = np.array([0.0, 5.0, 10.0, 100.0])
    z = np.array([0.0, 0.0, 0.0, 100.0])
    g = GridIndex(x, z, cell=10.0, bounds=(0, 0, 50, 50))  # last point outside bounds
    assert g.query_radius(0, 0, 6).tolist() == [0, 1]
    assert g.query_box(90, 90, 110, 110).tolist() == [3]
    assert g.query_box(-5, -5, 500, 500).tolist() == [0, 1, 2, 3]


def test_capraia_objects(capraia_tb):
    pos = capraia_tb.positions
    g = GridIndex(pos[:, 0], pos[:, 2], cell=100.0)
    box = (5200.0, 8900.0, 5400.0, 9100.0)
    got = g.query_box(*box)
    assert np.array_equal(got, brute(pos[:, 0], pos[:, 2], box))
    assert got.size > 0
