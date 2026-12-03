"""Trace les journaux JSONL disponibles : python -m talos2.poignee.courbes."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', type=Path, default=Path('results/poignee'))
    args = p.parse_args()
    names = [('v1', 'entrainement_log.txt'), ('v3', 'entrainement_v3_log.txt'), ('Dex5', 'entrainement_dex5_log.txt')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for label, name in names:
        path = args.dir / name
        if not path.exists():
            print(f'Journal absent : {path}')
            continue
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not rows:
            print(f'Journal vide : {path}')
            continue
        for ax, key in zip(axes, ('succes_pop', 'succes_best', 'chutes_pop')):
            ax.plot([row['gen'] for row in rows], [100 * row[key] for row in rows], marker='o', label=label)
    for ax, title in zip(axes, ('Réussite population', 'Réussite meilleur', 'Chutes population')):
        ax.set_title(title); ax.set_xlabel('Génération'); ax.grid(alpha=.25); ax.set_ylim(0, 100)
    axes[0].set_ylabel('Pourcentage (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    if handles: fig.legend(handles, labels, loc='upper center', ncol=3)
    fig.suptitle('Entraînement à l’ouverture de porte', y=1.03, fontsize=17)
    fig.tight_layout(); args.dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.dir / 'courbes.png', dpi=160, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
