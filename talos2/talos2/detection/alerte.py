"""Niveau d'alerte d'une détection du détecteur D-FINE-S OI11 (le robot signale, un humain décide).

Seuils validés le 3/12 (voir nuit/NOTES_detection.md) : aucune fausse alerte « arme » sur 867 images rendues de
maisons jamais utilisées pour le réglage (graines 6–15), au prix d'un rappel réduit sur Open Images test
(pistolet 0,77 → 0,73, fusil 0,50 → 0,35, couteau 0,69 → 0,30). Entre 0,5 et le seuil : « a_verifier » (image
montrée à l'opérateur sans alarme), pour ne pas perdre ces détections.
"""
ARMES_A_FEU = {"Handgun", "Rifle", "Shotgun", "Weapon"}   # regroupées : classes imbriquées dans Open Images
ARMES_BLANCHES = {"Knife"}
SEUIL_ALERTE = {"arme_a_feu": 0.60, "arme_blanche": 0.80}
SEUIL_A_VERIFIER = 0.50


def famille(classe: str) -> str | None:
    if classe in ARMES_A_FEU:
        return "arme_a_feu"
    if classe in ARMES_BLANCHES:
        return "arme_blanche"
    return None


def niveau(classe: str, score: float) -> str:
    """'alerte', 'a_verifier' ou 'objet' (non menaçant) ; 'ignore' sous le seuil d'affichage."""
    if score < SEUIL_A_VERIFIER:
        return "ignore"
    f = famille(classe)
    if f is None:
        return "objet"
    return "alerte" if score >= SEUIL_ALERTE[f] else "a_verifier"
