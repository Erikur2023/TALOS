import numpy as np
from talos2.recon_g1.rooms import segment_free, segment_grid


def test_two_rooms_joined_by_narrow_door():
    free = np.zeros((100, 60), bool)
    free[5:48, 5:55] = True
    free[52:95, 5:55] = True
    free[48:52, 25:35] = True
    result = segment_free(free)
    assert len(result.rooms) == 2
    assert len(result.doors) == 1
    assert result.labels[20, 20] != result.labels[80, 20]
    assert np.all(result.labels[free] > 0)
    assert np.all(result.labels[~free] == 0)
    assert sum(r['area_m2'] for r in result.rooms) == np.count_nonzero(free) * .1 ** 2


def test_disconnected_and_narrow_spaces_are_preserved():
    free = np.zeros((40, 40), bool)
    free[2:5, 2:10] = True
    free[20:35, 20:35] = True
    class Grid:
        def free(self):
            return free
    result = segment_grid(Grid())
    assert len(result.rooms) == 2
    assert not result.doors
    assert np.all(result.labels[free] > 0)


def test_empty_grid():
    result = segment_free(np.zeros((8, 8), bool))
    assert not result.rooms and not result.doors
