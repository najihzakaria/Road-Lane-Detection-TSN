
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt


# ==========================================
# 1. ALGORITHME DE DETECTION
# ==========================================

def detecter_voie(image):

    h, w = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)

    polygon = np.array([[
        (int(w * 0.10), h - 1),
        (int(w * 0.45), int(h * 0.60)),
        (int(w * 0.55), int(h * 0.60)),
        (int(w * 0.95), h - 1)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)
    roi = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        roi, 1, np.pi / 180, 40,
        minLineLength=30,
        maxLineGap=100
    )

    gauche = []
    droite = []

    if lines is not None:
        for line in lines:

            x1, y1, x2, y2 = line.reshape(-1)

            if x2 == x1:
                continue

            pente = (y2 - y1) / (x2 - x1)

            if -5 <= pente <= -0.4:
                gauche.extend([(x1, y1), (x2, y2)])

            elif 0.4 <= pente <= 5:
                droite.extend([(x1, y1), (x2, y2)])

    def calculer_ligne(points):

        if len(points) < 2:
            return None

        points = np.array(points)

        y = points[:, 1]
        x = points[:, 0]

        if np.ptp(y) == 0:
            return None

        a, b = np.polyfit(y, x, 1)

        y1 = h - 1
        y2 = int(h * 0.60)

        return (
            (int(a * y1 + b), y1),
            (int(a * y2 + b), y2)
        )

    left = calculer_ligne(gauche)
    right = calculer_ligne(droite)

    result = image.copy()
    detected = False

    if left is not None and right is not None:

        if left[0][0] < right[0][0] and left[1][0] < right[1][0]:

            overlay = image.copy()

            zone = np.array([
                left[0], left[1],
                right[1], right[0]
            ], dtype=np.int32)

            cv2.fillPoly(overlay, [zone], (0, 255, 0))

            result = cv2.addWeighted(
                image, 0.65, overlay, 0.35, 0
            )

            cv2.line(result, left[0], left[1], (0, 255, 0), 5)
            cv2.line(result, right[0], right[1], (0, 255, 0), 5)

            detected = True

    return result, gray, blur, edges, roi, detected


# ==========================================
# 2. INTERFACE GRAPHIQUE
# ==========================================

class LaneDetectionApp:

    def __init__(self, root):

        self.root = root

        root.title("Road Lane Detection - TSN")
        root.geometry("1280x800")
        root.configure(bg="#111827")

        self.image = None
        self.result = None
        self.cap = None
        self.running = False
        self.job = None

        header = tk.Label(
            root,
            text="ROAD LANE DETECTION",
            font=("Arial", 25, "bold"),
            bg="#111827",
            fg="white"
        )
        header.pack(pady=(15, 5))

        subtitle = tk.Label(
            root,
            text="Traitement du Signal Numerique",
            font=("Arial", 13),
            bg="#111827",
            fg="#94a3b8"
        )
        subtitle.pack(pady=(0, 15))

        container = tk.Frame(root, bg="#111827")
        container.pack(fill="both", expand=True, padx=15)

        sidebar = tk.Frame(
            container, bg="#1e293b", width=260
        )
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        sidebar.pack_propagate(False)

        buttons = [
            ("Charger une image", self.open_image),
            ("Charger une video", self.open_video),
            ("Demarrer webcam", self.webcam),
            ("Arreter", self.stop),
            ("Etapes de traitement", self.pipeline),
            ("Analyse FFT 2D", self.fft_analysis),
            ("Comparaison des filtres", self.compare_filters),
            ("Quantification", self.quantification),
            ("Enregistrer resultat", self.save_result)
        ]

        for text, command in buttons:

            tk.Button(
                sidebar,
                text=text,
                command=command,
                font=("Arial", 11, "bold"),
                bg="#2563eb",
                fg="white",
                activebackground="#1d4ed8",
                activeforeground="white",
                relief="flat",
                cursor="hand2",
                pady=6
        ).pack(fill="x", padx=12, pady=4)

        content = tk.Frame(container, bg="#111827")
        content.pack(side="right", fill="both", expand=True)

        self.status = tk.Label(
            content,
            text="En attente d'une image ou video",
            font=("Arial", 15, "bold"),
            bg="#111827",
            fg="#fbbf24"
        )
        self.status.pack(pady=10)

        self.display = tk.Label(
            content,
            text="Aucune source selectionnee",
            font=("Arial", 16),
            bg="#030712",
            fg="#94a3b8"
        )
        self.display.pack(fill="both", expand=True)

        footer = tk.Label(
            root,
            text="Python | OpenCV | NumPy | Matplotlib | Tkinter",
            bg="#111827",
            fg="#94a3b8",
            font=("Arial", 10)
        )
        footer.pack(pady=10)

        root.protocol("WM_DELETE_WINDOW", self.close)


    # ======================================
    # 3. AFFICHAGE ET ACQUISITION
    # ======================================

    def process(self, image):

        self.image = image.copy()

        self.result, self.gray, self.blur, \
            self.edges, self.roi, detected = detecter_voie(image)

        rgb = cv2.cvtColor(self.result, cv2.COLOR_BGR2RGB)

        img = Image.fromarray(rgb)

        width = max(self.display.winfo_width(), 300)
        height = max(self.display.winfo_height(), 200)

        img.thumbnail((width, height))

        photo = ImageTk.PhotoImage(img)

        self.display.configure(image=photo, text="")
        self.display.image = photo

        if detected:
            self.status.configure(
                text="VOIE DETECTEE",
                fg="#22c55e"
            )
        else:
            self.status.configure(
                text="Detection incomplete",
                fg="#fbbf24"
            )


    def open_image(self):

        self.stop()

        path = filedialog.askopenfilename(
            title="Choisir une image",
            initialdir="test_images_real",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )

        if path:
            image = cv2.imread(path)

            if image is not None:
                self.process(image)
            else:
                messagebox.showerror("Erreur", "Image illisible")


    def open_video(self):

        self.stop()

        path = filedialog.askopenfilename(
            title="Choisir une video",
            initialdir="test_videos_real",
            filetypes=[("Videos", "*.mp4 *.avi *.mov")]
        )

        if path:
            self.start_capture(path)


    def webcam(self):

        self.stop()
        self.start_capture(0)


    def start_capture(self, source):

        self.cap = cv2.VideoCapture(source)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            messagebox.showerror("Erreur", "Source inaccessible")
            return

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.delay = max(1, int(1000 / fps)) if fps > 0 else 33

        self.running = True
        self.update_video()


    def update_video(self):

        self.job = None

        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()

        if ret:
            self.process(frame)

            self.job = self.root.after(
                self.delay, self.update_video
            )
        else:
            self.stop()


    def stop(self):

        self.running = False

        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None


    def check_image(self):

        if self.image is None:
            messagebox.showwarning(
                "Attention",
                "Chargez d'abord une image ou une video."
            )
            return False

        return True


    # ======================================
    # 4. ETAPES DE TRAITEMENT
    # ======================================

    def pipeline(self):

        if not self.check_image():
            return

        stages = [
            ("Image originale",
             cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)),
            ("Niveaux de gris", self.gray),
            ("Filtrage gaussien", self.blur),
            ("Contours Canny", self.edges),
            ("Region d'interet", self.roi),
            ("Detection finale",
             cv2.cvtColor(self.result, cv2.COLOR_BGR2RGB))
        ]

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))

        fig.suptitle("Etapes de traitement", fontsize=18)

        for ax, (title, img) in zip(axes.ravel(), stages):

            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
            ax.set_title(title)
            ax.axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.show(block=False)


    # ======================================
    # 5. ANALYSE FFT
    # ======================================

    def fft_analysis(self):

        if not self.check_image():
            return

        def fft(img):

            f = np.fft.fftshift(np.fft.fft2(img))
            return 20 * np.log10(1 + np.abs(f))

        s1 = fft(self.gray)
        s2 = fft(self.blur)

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        fig.suptitle("Analyse spectrale FFT 2D", fontsize=18)

        axes[0, 0].imshow(self.gray, cmap="gray")
        axes[0, 0].set_title("Avant filtrage")

        axes[0, 1].imshow(self.blur, cmap="gray")
        axes[0, 1].set_title("Apres filtrage")

        axes[1, 0].imshow(
            s1, cmap="inferno", vmin=0, vmax=s1.max()
        )
        axes[1, 0].set_title("Spectre avant filtrage")

        axes[1, 1].imshow(
            s2, cmap="inferno", vmin=0, vmax=s1.max()
        )
        axes[1, 1].set_title("Spectre apres filtrage")

        for ax in axes.ravel():
            ax.axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.show(block=False)


    # ======================================
    # 6. COMPARAISON DES FILTRES
    # ======================================

    def compare_filters(self):

        if not self.check_image():
            return

        filtres = [
            ("Originale", self.gray),
            ("Moyenneur", cv2.blur(self.gray, (5, 5))),
            ("Gaussien", cv2.GaussianBlur(self.gray, (5, 5), 0)),
            ("Median", cv2.medianBlur(self.gray, 5))
        ]

        fig, axes = plt.subplots(2, 4, figsize=(15, 7))

        fig.suptitle("Comparaison des filtres numeriques")

        for i, (name, img) in enumerate(filtres):

            contours = cv2.Canny(img, 50, 150)

            axes[0, i].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[0, i].set_title(name)

            axes[1, i].imshow(contours, cmap="gray")
            axes[1, i].set_title("Contours Canny")

            axes[0, i].axis("off")
            axes[1, i].axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.show(block=False)


    # ======================================
    # 7. QUANTIFICATION
    # ======================================

    def quantification(self):

        if not self.check_image():
            return

        fig, axes = plt.subplots(2, 4, figsize=(15, 7))

        fig.suptitle("Etude de quantification")

        for i, bits in enumerate([8, 4, 2, 1]):

            n = 2 ** bits

            q = np.round(
                self.gray.astype(float) * (n - 1) / 255
            )

            q = np.round(
                q * 255 / (n - 1)
            ).astype(np.uint8)

            mse = np.mean(
                (self.gray.astype(float) - q.astype(float)) ** 2
            )

            blur = cv2.GaussianBlur(q, (5, 5), 0)
            contours = cv2.Canny(blur, 50, 150)

            axes[0, i].imshow(
                q, cmap="gray", vmin=0, vmax=255
            )

            axes[0, i].set_title(
                f"{bits} bits - {n} niveaux\nMSE = {mse:.2f}"
            )

            axes[1, i].imshow(contours, cmap="gray")
            axes[1, i].set_title("Contours Canny")

            axes[0, i].axis("off")
            axes[1, i].axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.show(block=False)


    # ======================================
    # 8. ENREGISTREMENT
    # ======================================

    def save_result(self):

        if not self.check_image():
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG", "*.png"),
                ("JPEG", "*.jpg")
            ]
        )

        if path:
            if cv2.imwrite(path, self.result):
                messagebox.showinfo(
                    "Succes", "Resultat enregistre."
                )
            else:
                messagebox.showerror(
                    "Erreur", "Echec de l'enregistrement."
                )


    def close(self):

        self.stop()
        plt.close("all")
        self.root.destroy()


# ==========================================
# 9. LANCEMENT DE L'APPLICATION
# ==========================================

if __name__ == "__main__":

    root = tk.Tk()
    app = LaneDetectionApp(root)
    root.mainloop()
