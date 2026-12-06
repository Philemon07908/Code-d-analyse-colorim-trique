import cv2
import numpy as np


# --- percentile -------------------------------------------------
def masque_ligne(zone, fraction=0.01):
    """Masque des pixels de la ligne, par seuil à mi-hauteur sur le gris inversé.

    Le seuil est relatif au signal lui-même : fond + fraction * (pic - fond).
    Il ne dépend donc pas de la quantité de blanc dans la sélection (contrairement
    à un percentile fixe). fraction=0.01 -> largeur à mi-hauteur de la ligne.
    """
    gris_inv = (255 - cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)).astype(float)
    fond = np.percentile(gris_inv, 5)  # niveau du blanc
    pic = np.percentile(gris_inv, 99)  # sommet de la ligne
    masque = gris_inv > fond + fraction * (pic - fond)
    return masque if masque.any() else np.ones_like(masque)

# --- Le script avec le percentile --------------------------------
def colorimetrie(source, color, fraction=0.5):
    image = cv2.imread(source)
    if image is None:
        print("Erreur : Impossible de charger l'image. Vérifiez le chemin.")
        return None

    image_reduite = cv2.resize(image, (0, 0), fx=1, fy=1)
    print("Sélectionnez une zone avec votre souris, puis appuyez sur Entrée ou Espace.")
    roi = cv2.selectROI("Selectionner une zone (RGB)", image_reduite, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()

    if roi[2] == 0 or roi[3] == 0:
        print("Aucune zone sélectionnée.")
        return None

    x, y, w, h = roi
    zone = image_reduite[y:y + h, x:x + w]
    canaux = dict(zip("BGR", cv2.split(zone)))  # OpenCV : ordre BGR, valeurs d'origine

    # Un seul masque (les pixels les plus sombres, donc la ligne), appliqué aux 3 canaux :
    # le blanc de la sélection est écarté et on mesure les mêmes pixels partout.
    masque = masque_ligne(zone, fraction)
    stats = {k: [float(np.mean(canaux[k])), float(np.max(canaux[k])), float(np.min(canaux[k])),
                 float(np.mean(canaux[k][masque]))]
             for k in canaux}
    #for k, s in stats.items():
    #    print(f"{k} -> Moyenne: {s[0]:.2f} | Max: {s[1]} | Min: {s[2]} | Ligne: {s[3]:.2f}")

    cle = {"BLUE": "B", "GREEN": "G", "RED": "R"}.get(str(color).upper(), str(color).upper())
    return stats[cle] if cle in stats else [stats["B"], stats["G"], stats["R"]]


# --- Ratio T/C + concentration ---------------------------------------------
def mesurer_absorbance(source, color="G", fraction=0.5, seuil_min=0.05):
    valeurs = {}
    for nom in ("F (Fond)", "T (test)"):
        print(f"\n>>> Sélectionnez la zone : {nom}")
        mesure = colorimetrie(source, color, fraction)
        if mesure is None:
            return None, f"Zone {nom} non sélectionnée"
        valeurs[nom] = mesure

    # Récupération via numpy (si colorimetrie renvoie des tableaux ou des listes)
    fond = np.array(valeurs["F (Fond)"][0])
    t_intensite = np.array(valeurs["T (test)"][3])

    absorbance_t = np.log10(fond / t_intensite)


    print(f"""Absorbance T : {absorbance_t}
          Ratio   : {fond / t_intensite}""")
    return absorbance_t

def analyser_echantillon(source, color="G", fraction=0.5):
    """Mesure le ratio T/C d'une image puis en déduit la concentration.

    params : coefficients renvoyés par ajuster_courbe (ta courbe de calibration).
    """
    params = [0.04578125,-0.010]
    absorbance = mesurer_absorbance(source, color, fraction)
    concentration = float(np.exp(np.polyval(params, np.log(absorbance))))
    print(f"\nRatio T/C = {absorbance:.2f}  ->  concentration estimée = {concentration:.2f}")
    return concentration
