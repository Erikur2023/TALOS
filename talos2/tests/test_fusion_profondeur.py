import numpy as np
from talos2.poignee.fusion import detection_distance_ok


def test_rejette_detections_proches_et_profondeurs_invalides():
    p = np.zeros(3)
    assert not detection_distance_ok(None)
    assert not detection_distance_ok((p, .499))
    assert detection_distance_ok((p, .5))
    assert not detection_distance_ok((p, float('nan')))
    assert not detection_distance_ok((p, 5.5))
