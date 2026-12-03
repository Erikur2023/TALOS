import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from talos2.recon_g1.pieces import load_grid, merge_small, nearest_room, omit_small_isolates, process


FIXTURE = Path(__file__).parent / 'data' / 'fouille_exemple' / 'seed_0'
ARLANN_EXPORT = Path(__file__).parents[1] / 'results' / 'recon_g1_pieces' / 'export_arlann_court'


def test_pipeline_groups_detections_using_position_not_truth_name(tmp_path):
    shutil.copytree(FIXTURE, tmp_path / 'seed_0')
    folder = tmp_path / 'seed_0'
    result = process(folder)
    assert len(result['pieces']) == 2
    assert len(result['passages']) == 1
    assert result['couverture_pct'] is None
    assert sum(len(r['objets']) for r in result['pieces']) == 2
    assert len(result['objets_non_attribues']) == 1
    assert sum(len(r['detections_sans_image']) for r in result['pieces']) == 1
    assert (folder / 'pieces.json').exists() and (folder / 'pieces.png').exists()
    room_a = next(r for r in result['pieces'] if 'images/a.png' in r['objets'])
    room_b = next(r for r in result['pieces'] if 'images/b.png' in r['objets'])
    assert room_a['id'] != room_b['id']


def test_small_fragment_merges_only_with_adjacent_free_region():
    labels = np.zeros((14, 14), dtype=int)
    labels[1:9, 1:9] = 1
    labels[9:11, 3:5] = 2
    labels[12, 12] = 3
    merged = merge_small(labels, resolution=.2, min_area=.3)
    assert merged[9, 3] == merged[2, 2]
    assert merged[12, 12] != merged[2, 2]
    assert merged[11, 11] == 0
    cleaned, omitted = omit_small_isolates(merged, .2, np.array([0., 0.]), min_area=.3)
    assert cleaned[12, 12] == 0 and cleaned[2, 2] > 0
    assert len(omitted) == 1 and omitted[0]['surface_m2'] == .04


def test_ambiguous_point_is_not_assigned():
    labels = np.array([[1], [0], [2]])
    assert nearest_room(labels, [1.5, .5], np.array([0., 0.]), 1., max_distance=2.) is None


def test_invalid_grid_rejected(tmp_path):
    np.savez(tmp_path / 'grille.npz', free=np.ones((2, 2), bool), occupied=np.ones((2, 2), bool),
             seen=np.ones((2, 2), bool), resolution=.1, origine=[0., 0.], pose='slam')
    with pytest.raises(ValueError):
        load_grid(tmp_path / 'grille.npz')


def test_coverage_uses_reference_mask_only_for_reporting(tmp_path):
    shutil.copytree(FIXTURE, tmp_path / 'seed_0')
    folder = tmp_path / 'seed_0'
    with np.load(folder / 'grille.npz', allow_pickle=False) as data:
        grid = {key: data[key].copy() for key in data.files}
    grid['reference_libre'] = grid['free'].copy()
    np.savez_compressed(folder / 'grille.npz', **grid)
    result = process(folder)
    assert 0 < result['couverture_pct'] < 100
    assert len(result['pieces']) == 2


def test_report_uses_detected_rooms_and_handles_absent_3d(tmp_path):
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('rapport_pieces', Path(__file__).parents[1] / 'ihm' / 'generate.py')
    report = module_from_spec(spec); spec.loader.exec_module(report)
    shutil.copytree(FIXTURE, tmp_path / 'seed_0')
    folder = tmp_path / 'seed_0'
    process(folder)
    report.generate(folder, tmp_path / 'rapport.html')
    content = (tmp_path / 'rapport.html').read_text(encoding='utf-8')
    assert 'Carte 3D indisponible' in content
    assert 'data:image/png;base64,' in content
    assert 'nom secret du plan' not in content
    assert 'pièce 1' in content and 'pièce 2' in content
    assert 'Non attribué' in content and 'Non disponible' in content
    assert 'sans photo' in content and 'Image indisponible' in content
    assert '<td>pièce 1</td><td>sans photo</td>' in content


def test_slam_does_not_plot_true_trajectory_when_estimate_is_absent(tmp_path, monkeypatch):
    import talos2.recon_g1.pieces as mod
    shutil.copytree(FIXTURE, tmp_path / 'seed_0')
    folder = tmp_path / 'seed_0'
    with np.load(folder / 'grille.npz', allow_pickle=False) as data:
        grid = {key: data[key].copy() for key in data.files}
    grid['pose'] = 'slam'
    np.savez_compressed(folder / 'grille.npz', **grid)
    observed = []
    monkeypatch.setattr(mod, 'draw_map', lambda output, labels, grid, description, detections, trajectory: observed.append(trajectory))
    mod.process(folder)
    assert len(observed) == 1 and observed[0].shape == (0, 2)


def test_arlann_mission_export_compatibility(tmp_path):
    shutil.copytree(ARLANN_EXPORT, tmp_path / 'maison_0')
    folder = tmp_path / 'maison_0'
    with np.load(folder / 'trajectoire.npz', allow_pickle=False) as data:
        assert data['est'].ndim == 2 and data['est'].shape[1] == 3
    result = process(folder)
    assert result['pieces'] and (folder / 'pieces.png').is_file()
    assert result['couverture_pct'] is None
