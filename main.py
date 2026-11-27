
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog


# 1. Sélection d'une image réelle
path = "test_images_real/solidWhiteRight.jpg"

if not path:
    print("Aucune image sélectionnée.")
    raise SystemExit

image = cv2.imread(path)

if image is None:
    print("Erreur de chargement de l'image.")
    raise SystemExit


# 2. Conversion en niveaux de gris
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# 3. Filtrage gaussien
blur = cv2.GaussianBlur(gray, (5, 5), 0)


# 4. Seuillage et détection des contours
edges = cv2.Canny(blur, 50, 150)


# 5. Région d'intérêt (ROI)
height, width = gray.shape

mask = np.zeros_like(edges)

polygon = np.array([[
    (int(width * 0.10), height - 1),
    (int(width * 0.45), int(height * 0.60)),
    (int(width * 0.55), int(height * 0.60)),
    (int(width * 0.95), height - 1)
]], dtype=np.int32)

cv2.fillPoly(mask, polygon, 255)

roi = cv2.bitwise_and(edges, mask)


# 6. Transformée de Hough probabiliste
lines = cv2.HoughLinesP(
    roi,
    rho=1,
    theta=np.pi / 180,
    threshold=40,
    minLineLength=30,
    maxLineGap=100
)


# 7. Dessin des lignes détectées
result = image.copy()
line_count = 0

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line.reshape(-1)

        if x2 == x1:
            continue

        slope = (y2 - y1) / (x2 - x1)

        # Élimination des lignes presque horizontales
        if 0.4 <= abs(slope) <= 5:
            cv2.line(
                result,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                5
            )
            line_count += 1


# 8. Affichage des étapes de traitement
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

fig.suptitle(
    "Détection des lignes de voie",
    fontsize=18,
    fontweight="bold"
)

stages = [
    (cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
     "1. Image originale"),

    (gray, "2. Niveaux de gris"),

    (blur, "3. Filtrage gaussien"),

    (edges, "4. Contours Canny"),

    (roi, "5. Région d'intérêt"),

    (cv2.cvtColor(result, cv2.COLOR_BGR2RGB),
     "6. Transformée de Hough")
]

for ax, (img, title) in zip(axes.ravel(), stages):
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig("resultat_detection.png", dpi=200)

print("Traitement terminé.")
print("Segments détectés :", line_count)
print("Résultat enregistré : resultat_detection.png")

plt.show()


# 9. Analyse spectrale FFT 2D

def calculer_fft(img):
    fft = np.fft.fft2(img)
    fft_shift = np.fft.fftshift(fft)
    return 20 * np.log10(1 + np.abs(fft_shift))


spectre_original = calculer_fft(gray)
spectre_filtre = calculer_fft(blur)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

fig.suptitle("Analyse spectrale FFT 2D", fontsize=18)

vmax = spectre_original.max()

axes[0, 0].imshow(gray, cmap="gray")
axes[0, 0].set_title("Image avant filtrage")

axes[0, 1].imshow(blur, cmap="gray")
axes[0, 1].set_title("Image après filtrage")

axes[1, 0].imshow(spectre_original, cmap="inferno",
                  vmin=0, vmax=vmax)
axes[1, 0].set_title("Spectre avant filtrage")

axes[1, 1].imshow(spectre_filtre, cmap="inferno",
                  vmin=0, vmax=vmax)
axes[1, 1].set_title("Spectre après filtrage")

for ax in axes.ravel():
    ax.axis("off")

plt.tight_layout()
plt.savefig("analyse_fft.png", dpi=200)
plt.show()



# 10. Comparaison des filtres numériques

moyenneur = cv2.blur(gray, (5, 5))
gaussien = cv2.GaussianBlur(gray, (5, 5), 0)
median = cv2.medianBlur(gray, 5)

filtres = [
    ("Image originale", gray),
    ("Filtre moyenneur", moyenneur),
    ("Filtre gaussien", gaussien),
    ("Filtre médian", median)
]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

fig.suptitle(
    "Comparaison des filtres numériques",
    fontsize=18,
    fontweight="bold"
)

for i, (nom, img) in enumerate(filtres):

    contours = cv2.Canny(img, 50, 150)

    axes[0, i].imshow(img, cmap="gray",
                      vmin=0, vmax=255)
    axes[0, i].set_title(nom)

    axes[1, i].imshow(contours, cmap="gray",
                      vmin=0, vmax=255)
    axes[1, i].set_title("Contours Canny")

    axes[0, i].axis("off")
    axes[1, i].axis("off")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("comparaison_filtres.png", dpi=200)
plt.show()


# 11. Etude de quantification

def quantifier(img, bits):
    niveaux = 2 ** bits

    q = np.round(
        img.astype(np.float64) * (niveaux - 1) / 255
    )

    return np.round(
        q * 255 / (niveaux - 1)
    ).astype(np.uint8)


bits_list = [8, 4, 2, 1]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

fig.suptitle(
    "Etude de quantification",
    fontsize=18,
    fontweight="bold"
)

for i, bits in enumerate(bits_list):

    image_q = quantifier(gray, bits)

    image_filtre = cv2.GaussianBlur(
        image_q, (5, 5), 0
    )

    contours = cv2.Canny(image_filtre, 50, 150)

    mse = np.mean(
        (gray.astype(float) - image_q.astype(float)) ** 2
    )

    axes[0, i].imshow(
        image_q, cmap="gray", vmin=0, vmax=255
    )

    axes[0, i].set_title(
        f"{bits} bits - {2**bits} niveaux\nMSE = {mse:.2f}"
    )

    axes[1, i].imshow(
        contours, cmap="gray", vmin=0, vmax=255
    )

    axes[1, i].set_title("Contours Canny")

    axes[0, i].axis("off")
    axes[1, i].axis("off")

    print(f"Quantification {bits} bits : MSE = {mse:.2f}")

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("quantification.png", dpi=200)
plt.show()



# 12. Amelioration de la detection

left_points = []
right_points = []

if lines is not None:

    for line in lines:
        x1, y1, x2, y2 = line.reshape(-1)

        if x2 == x1:
            continue

        slope = (y2 - y1) / (x2 - x1)

        if -5 <= slope <= -0.4:
            left_points.extend([(x1, y1), (x2, y2)])

        elif 0.4 <= slope <= 5:
            right_points.extend([(x1, y1), (x2, y2)])


def calculer_ligne(points):

    if len(points) < 2:
        return None

    points = np.array(points)

    y = points[:, 1]
    x = points[:, 0]

    if np.ptp(y) == 0:
        return None

    a, b = np.polyfit(y, x, 1)

    y1 = height - 1
    y2 = int(height * 0.60)

    x1 = int(a * y1 + b)
    x2 = int(a * y2 + b)

    return (x1, y1), (x2, y2)


left_lane = calculer_ligne(left_points)
right_lane = calculer_ligne(right_points)

final_result = image.copy()

if left_lane is not None and right_lane is not None:

    overlay = image.copy()

    polygon_lane = np.array([
        left_lane[0],
        left_lane[1],
        right_lane[1],
        right_lane[0]
    ], dtype=np.int32)

    cv2.fillPoly(overlay, [polygon_lane], (0, 255, 0))

    final_result = cv2.addWeighted(
        image, 0.65, overlay, 0.35, 0
    )

    cv2.line(
        final_result,
        left_lane[0], left_lane[1],
        (0, 255, 0), 6
    )

    cv2.line(
        final_result,
        right_lane[0], right_lane[1],
        (0, 255, 0), 6
    )

    print("Voie detectee avec succes.")

else:
    print("Detection incomplete de la voie.")


fig, axes = plt.subplots(1, 2, figsize=(15, 7))

fig.suptitle(
    "Amelioration de la detection des lignes",
    fontsize=18,
    fontweight="bold"
)

axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
axes[0].set_title("Image originale")

axes[1].imshow(
    cv2.cvtColor(final_result, cv2.COLOR_BGR2RGB)
)
axes[1].set_title("Voie detectee")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("detection_finale.png", dpi=200)
plt.show()
