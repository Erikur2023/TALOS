import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('rapport', Path(__file__).parents[1] / 'ihm' / 'generate.py')
rapport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rapport)


def test_autonomous_report_escapes_text_and_embeds_images(tmp_path):
    (tmp_path / 'carte.png').write_bytes(b'fake png')
    (tmp_path / 'photo.jpg').write_bytes(b'fake jpeg')
    (tmp_path / 'detections.json').write_text(json.dumps({
        'metriques': {'objets_trouves': 1},
        'objets_par_piece': {'nom-verite-terrain': [{'classe': '<script>', 'image': 'photo.jpg'}]},
        'evenements': [{'evenement': 'alerte', 't': 3}], 'trajectoire': [[0, 0]]
    }), encoding='utf-8')
    out = tmp_path / 'rapport.html'
    rapport.generate(tmp_path, out)
    html = out.read_text(encoding='utf-8')
    assert '&lt;script&gt;' in html and '<script>' not in html
    assert 'data:image/jpeg;base64,' in html
    assert 'nom-verite-terrain' not in html
    assert 'alerte' in html and '1 points de trajectoire' in html


def test_image_outside_mission_is_not_read(tmp_path):
    mission = tmp_path / 'mission'
    mission.mkdir()
    (tmp_path / 'secret.jpg').write_bytes(b'secret')
    assert rapport.image_data(mission, '../secret.jpg') is None
