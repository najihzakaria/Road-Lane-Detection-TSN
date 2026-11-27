
import cv2
import numpy as np
from tkinter import Tk, filedialog


def detecter_voie(image):

    height, width = image.shape[:2]

    # Conversion en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Filtrage gaussien
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detection des contours
    edges = cv2.Canny(blur, 50, 150)

    # Region d'interet
    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(width * 0.10), height - 1),
        (int(width * 0.45), int(height * 0.60)),
        (int(width * 0.55), int(height * 0.60)),
        (int(width * 0.95), height - 1)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)
    roi = cv2.bitwise_and(edges, mask)

    # Transformee de Hough
    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=30,
        maxLineGap=100
    )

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

        return (
            (int(a * y1 + b), y1),
            (int(a * y2 + b), y2)
        )

    left = calculer_ligne(left_points)
    right = calculer_ligne(right_points)

    result = image.copy()

    if left is not None and right is not None:

        if left[0][0] < right[0][0] and left[1][0] < right[1][0]:

            overlay = image.copy()

            polygon_lane = np.array([
                left[0], left[1],
                right[1], right[0]
            ], dtype=np.int32)

            cv2.fillPoly(
                overlay, [polygon_lane], (0, 255, 0)
            )

            result = cv2.addWeighted(
                image, 0.65, overlay, 0.35, 0
            )

            cv2.line(result, left[0], left[1], (0, 255, 0), 5)
            cv2.line(result, right[0], right[1], (0, 255, 0), 5)

            cv2.putText(
                result, "VOIE DETECTEE",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2
            )

    return result


# Selection de la video
root = Tk()
root.withdraw()
root.attributes("-topmost", True)

path = filedialog.askopenfilename(
    title="Selectionner une video",
    initialdir="test_videos_real",
    filetypes=[("Videos", "*.mp4 *.avi *.mov")]
)

root.destroy()

if not path:
    raise SystemExit

cap = cv2.VideoCapture(path)

if not cap.isOpened():
    print("Erreur de chargement de la video.")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)
delay = max(1, int(1000 / fps)) if fps > 0 else 33

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    result = detecter_voie(frame)

    cv2.imshow("Detection des lignes de voie", result)

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
