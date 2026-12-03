"""Construit un rapport HTML autonome : python ihm/generate.py DOSSIER_MISSION."""
import argparse
import base64
import html
import json
import mimetypes
import os
from pathlib import Path
from urllib.parse import quote


def esc(value):
    return html.escape(str(value))


def image_data(base, name):
    if not name or not isinstance(name, str):
        return None
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        return None
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in ('image/png', 'image/jpeg', 'image/gif', 'image/webp'):
        return None
    return 'data:' + mime + ';base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


def metric(value, suffix=''):
    return 'Non disponible' if value is None else esc(value) + suffix


def object_key(obj):
    return (obj.get('classe'), obj.get('x'), obj.get('y'))


def generate(mission, output):
    mission, output = Path(mission), Path(output)
    data = json.loads((mission / 'detections.json').read_text(encoding='utf-8'))
    metrics = data.get('metriques', {})
    piece_path = mission / 'pieces.json'
    pieces = json.loads(piece_path.read_text(encoding='utf-8')) if piece_path.is_file() else {}
    assigned = {}
    assigned_no_image = {}
    room_order = {}
    for room in pieces.get('pieces', []):
        name = room.get('nom', f"pièce {room.get('id', '?')}")
        room_order[name] = len(room_order)
        for image in room.get('objets', []):
            assigned[image] = name
        for obj in room.get('detections_sans_image', []):
            assigned_no_image[object_key(obj)] = name
    rows = []
    for group in data.get('objets_par_piece', {}).values():
        for obj in group:
            picture = image_data(mission, obj.get('image'))
            photo = f'<img class="photo" src="{picture}" alt="Photo de {esc(obj.get("classe", "objet"))}">' if picture else 'Image indisponible'
            room = (assigned.get(obj.get('image'), 'Non attribué') if obj.get('image')
                    else assigned_no_image.get(object_key(obj), 'Non attribué'))
            alert = obj.get('alerte', obj.get('alert'))
            alert_text = ('Oui' if alert else 'Non') if isinstance(alert, bool) else 'Non renseignée'
            rows.append((room_order.get(room, len(room_order)),
                         f'<tr><td>{esc(room)}</td><td>{esc(obj.get("classe", "Objet"))}</td>'
                         f'<td>{metric(obj.get("score_moyen"))}</td><td>{photo}</td><td>{alert_text}</td></tr>'))
    table = ('<table><thead><tr><th>Pièce</th><th>Classe</th><th>Score</th><th>Photo</th><th>Alerte</th></tr></thead><tbody>'
             + ''.join(row for _, row in sorted(rows, key=lambda item: item[0])) + '</tbody></table>') if rows else '<p>Aucun objet enregistré.</p>'
    map2 = image_data(mission, 'pieces.png')
    map3 = image_data(mission, 'carte_3d.png')
    map2_html = f'<img class="map" src="{map2}" alt="Carte 2D et pièces">' if map2 else '<p>Carte des pièces indisponible.</p>'
    map3_html = f'<img class="map" src="{map3}" alt="Carte 3D">' if map3 else '<p>Carte 3D indisponible.</p>'
    ply = mission / 'carte_3d.ply'
    ply_html = ''
    if ply.is_file():
        relative = os.path.relpath(ply.resolve(), output.parent.resolve()).replace('\\', '/')
        ply_html = f'<p><a href="{esc(quote(relative, safe="/"))}">Télécharger le nuage PLY</a></p>'
    else:
        ply_html = '<p>Nuage PLY indisponible.</p>'
    coverage = pieces.get('couverture_pct')
    known_coverage = pieces.get('couverture_sol_connu_pct')
    odometry = metrics.get('odometrie', {})
    if not isinstance(odometry, dict): odometry = {}
    header = [('Maison', metrics.get('plan', mission.name), ''), ('Durée', metrics.get('duree_s'), ' s'),
              ('Distance', metrics.get('distance_m'), ' m'), ('Chutes', metrics.get('chutes'), ''),
              ('Couverture de la maison', coverage, ' %'), ('Localisation', metrics.get('pose'), '')]
    quality = [('Objets trouvés', metrics.get('objets_trouves'), ''), ('Objets posés', metrics.get('objets_poses'), ''),
               ('Rappel', metrics.get('rappel'), ''), ('Précision', metrics.get('precision'), ''),
               ('Fausses alertes / faux positifs', metrics.get('faux_positifs'), ''),
               ('Erreur médiane de localisation', odometry.get('ape_mediane_m'), ' m'),
               ('Erreur finale de localisation', odometry.get('erreur_finale_m'), ' m'),
               ('Sol vu parmi le sol libre connu', known_coverage, ' %')]
    def cards(items):
        return ''.join(f'<div><span>{esc(label)}</span><strong>{metric(value, suffix)}</strong></div>' for label, value, suffix in items)
    missing_pieces = '' if pieces else '<p>Pièces non disponibles : les objets ne sont pas attribués à une pièce.</p>'
    events = data.get('evenements', [])
    alerts = [e for e in events if any(word in str(e.get('evenement', '')).lower() for word in ('alerte', 'chute', 'contact'))]
    event_html = ''.join(f'<li>{esc(e.get("evenement"))} — {esc(e.get("t", "?"))} s</li>' for e in alerts) or '<li>Aucune alerte enregistrée.</li>'
    trajectory = data.get('trajectoire', [])
    page = f'''<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Rapport TALOS</title><style>
    *{{box-sizing:border-box}} body{{margin:0;background:#f2f5f6;color:#172c35;font:16px system-ui,sans-serif}} header{{background:#163b49;color:white;padding:2rem max(5vw,1rem)}} main{{max-width:1200px;margin:auto;padding:1rem}} h1{{margin:.2rem 0}} h2{{margin-top:2rem}} .metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem}} .metrics>div{{background:white;border:1px solid #d5e0e3;border-radius:10px;padding:1rem}} .metrics span{{display:block;color:#52666d;font-size:.85rem}} .metrics strong{{font-size:1.2rem}} .map{{max-width:100%;height:auto;background:white}} table{{width:100%;border-collapse:collapse;background:white}} th,td{{padding:.6rem;border:1px solid #d5e0e3;text-align:left}} .photo{{max-width:180px;max-height:120px}} </style></head><body><header><small>TALOS · SIMULATION</small><h1>Rapport de mission</h1><p>{esc(mission.name)}</p></header><main>
    <h2>1. Mission</h2><div class="metrics">{cards(header)}</div>
    <h2>2. Carte 2D et pièces</h2><p>{len(trajectory)} points de trajectoire enregistrés.</p>{map2_html}
    <h2>3. Carte 3D</h2>{map3_html}{ply_html}
    <h2>4. Objets et alertes par pièce</h2>{missing_pieces}{table}<h3>Événements</h3><ul>{event_html}</ul>
    <h2>5. Chiffres de l'évaluation</h2><div class="metrics">{cards(quality)}</div>
    <h2>6. Limites</h2><p>Simulation MuJoCo uniquement ; aucun résultat ne valide un fonctionnement sur robot réel. La fouille utilise le G1 12 articulations ; la démonstration de porte fermée utilise un autre modèle à 29 articulations et reste séparée. Les passages de la fouille sont ouverts. Les détecteurs peuvent produire des fausses alertes. La vérité du simulateur sert uniquement aux chiffres d'évaluation.</p>
    <p>Les pièces et passages sont des estimations et peuvent être fragmentés. Les fragments isolés de moins de 2 m² ne sont pas comptés : de petites pièces réelles peuvent être omises. Les objets non attribués ou sans photo sont conservés dans le tableau. La couverture de la maison est indisponible si son masque de sol libre de référence manque.</p></main></body></html>'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mission', type=Path)
    parser.add_argument('-o', '--output', type=Path, help='Fichier HTML (défaut : rapport.html dans la mission)')
    args = parser.parse_args()
    generate(args.mission, args.output or args.mission / 'rapport.html')


if __name__ == '__main__':
    main()
