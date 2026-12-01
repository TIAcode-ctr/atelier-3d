"""
Lecture et application du checkpoint du module 5 (point_e_meilleur_ajustement.pt).

Ce fichier ne contient PAS tout le modèle : seulement la couche de sortie ajustée
(`projection_state_dict`) et son nom (`projection`). Pour reconstruire le modèle
ajusté, il faut charger les poids officiels de Point-E puis remplacer cette couche.
Ce module n'importe pas torch : il se teste sans GPU.
"""

CLES_REQUISES = ("modele", "projection", "projection_state_dict")


def verifier(checkpoint, nom_modele_attendu):
    """Valide la structure du checkpoint et retourne ses métadonnées lisibles."""
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint illisible : un dictionnaire est attendu.")
    manquantes = [c for c in CLES_REQUISES if c not in checkpoint]
    if manquantes:
        raise RuntimeError(
            "Ce fichier n'est pas un checkpoint du module 5 (clés absentes : "
            + ", ".join(manquantes) + "). Utilisez point_e_meilleur_ajustement.pt."
        )
    if checkpoint["modele"] != nom_modele_attendu:
        raise RuntimeError(
            f"Le checkpoint a été ajusté pour « {checkpoint['modele']} », "
            f"pas pour « {nom_modele_attendu} »."
        )
    perte = checkpoint.get("meilleure_perte_val")
    return {
        "epoque": int(checkpoint["epoque"]) if "epoque" in checkpoint else None,
        "perte_validation": float(perte) if perte is not None else None,
        "couche": checkpoint["projection"],
    }


def appliquer_projection(modele, checkpoint):
    """Remplace la couche ajustée dans `modele` (à partir des poids d'origine)."""
    couches = dict(modele.named_modules())
    nom = checkpoint["projection"]
    if nom not in couches:
        raise RuntimeError("Couche du checkpoint introuvable dans le modèle : " + nom)
    couches[nom].load_state_dict(checkpoint["projection_state_dict"], strict=True)
