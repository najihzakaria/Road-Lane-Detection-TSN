
# Road Lane Detection
## Détection des lignes de voie par traitement du signal numérique

Projet académique — Master Ingénierie Informatique et Systèmes Embarqués (IISE).

**Module : Traitement du Signal Numérique (TSN)**

## 1. Présentation du projet

Ce projet consiste à développer une application de détection automatique des lignes de voie sur des images, des vidéos et un flux webcam.

Il repose sur des techniques classiques de traitement numérique des images et de vision par ordinateur, sans recours au Deep Learning.

L'objectif est d'identifier les limites de la voie et de visualiser le corridor de circulation à l'aide d'une superposition verte.

## 2. Objectifs

- Appliquer les concepts du traitement du signal numérique aux images.
- Réduire le bruit par filtrage numérique.
- Analyser les fréquences spatiales avec la FFT 2D.
- Étudier l'influence de la quantification.
- Comparer différents filtres numériques.
- Détecter les contours et les lignes de voie.
- Développer une interface graphique interactive.

## 3. Chaîne de traitement

```mermaid
flowchart TD
    A[Image / Video / Webcam] --> B[Conversion en niveaux de gris]
    B --> C[Filtrage gaussien]
    C --> D[Detection des contours Canny]
    D --> E[Region d'interet ROI]
    E --> F[Transformee de Hough]
    F --> G[Selection et estimation des lignes]
    G --> H[Visualisation de la voie detectee]
```

## 4. Fonctionnalités

- Chargement et traitement d'une image.
- Détection des lignes sur une vidéo.
- Acquisition et traitement via webcam.
- Affichage des étapes de traitement.
- Analyse spectrale FFT 2D.
- Comparaison des filtres numériques.
- Étude de la quantification.
- Calcul de l'erreur quadratique moyenne (MSE).
- Visualisation du corridor de circulation.
- Arrêt du traitement vidéo.
- Enregistrement du résultat final.

## 5. Résultats expérimentaux

### 5.1. Étapes de détection

La chaîne de traitement comprend la conversion en niveaux de gris, le filtrage gaussien, la détection des contours par Canny, la sélection de la région d'intérêt et la transformée de Hough.

![Étapes de détection](resultat_detection.png)

### 5.2. Analyse spectrale FFT 2D

La transformée de Fourier rapide bidimensionnelle permet d'analyser les fréquences spatiales de l'image avant et après filtrage.

Le filtre gaussien atténue les hautes fréquences et réduit les variations rapides d'intensité.

![Analyse spectrale](analyse_fft.png)

### 5.3. Comparaison des filtres numériques

Trois filtres sont étudiés :

| Filtre | Principe |
|---|---|
| Moyenneur | Moyenne des pixels voisins |
| Gaussien | Moyenne pondérée selon une distribution gaussienne |
| Médian | Remplacement par la médiane des pixels voisins |

Le filtre gaussien est retenu dans la chaîne principale pour réduire le bruit tout en conservant suffisamment les contours utiles.

![Comparaison des filtres](comparaison_filtres.png)

### 5.4. Étude de la quantification

La quantification consiste à réduire le nombre de niveaux de gris d'une image.

Le nombre de niveaux est donné par :

L = 2^b

où b représente le nombre de bits.

| Nombre de bits | Niveaux de gris | MSE |
|---|---:|---:|
| 8 bits | 256 | 0.00 |
| 4 bits | 16 | 26.71 |
| 2 bits | 4 | 256.55 |
| 1 bit | 2 | 7891.84 |

Ces résultats correspondent à l'image utilisée lors de notre expérimentation.

La diminution du nombre de bits entraîne une perte d'information et une augmentation de l'erreur quadratique moyenne (MSE).

![Quantification](quantification.png)

### 5.5. Amélioration de la détection

Les lignes détectées sont estimées et prolongées afin de délimiter le corridor de circulation.

![Détection améliorée](detection_finale.png)

### 5.6. Résultat final

![Résultat final](resultat_final.jpg)

## 6. Technologies utilisées

- Python
- OpenCV
- NumPy
- Matplotlib
- Pillow
- SciPy
- Tkinter
- Git et GitHub

## 7. Installation

### Prérequis

- Python 3.12 recommandé.
- Git.
- Webcam facultative.

### Création de l'environnement virtuel

```bash
python -m venv venv
```

Activation sous Windows :

```bash
venv\Scripts\activate
```

Installation des dépendances :

```bash
pip install -r requirements.txt
```

## 8. Utilisation

### Interface graphique principale

```bash
python app.py
```

L'interface permet de charger des images et des vidéos, de démarrer la webcam et d'accéder aux différentes analyses numériques.

### Traitement et analyse des images

```bash
python main.py
```

### Détection sur vidéo

```bash
python video_detection.py
```

## 9. Structure du projet

| Fichier | Description |
|---|---|
| app.py | Interface graphique principale |
| main.py | Traitement d'image et analyses numériques |
| video_detection.py | Détection des lignes sur vidéo |
| lane_detection.py | Pipeline de détection initial |
| make_test_image.py | Génération d'une image synthétique |
| requirements.txt | Dépendances Python |
| test_images_real/ | Images de test |
| test_videos_real/ | Vidéos de test |
| analyse_fft.png | Résultat de l'analyse spectrale |
| comparaison_filtres.png | Comparaison des filtres |
| quantification.png | Résultat de la quantification |
| resultat_detection.png | Étapes de détection |
| detection_finale.png | Détection améliorée |
| resultat_final.jpg | Résultat enregistré |
| README.md | Documentation du projet |

## 10. Limites du système

La qualité de la détection dépend notamment :

- Des conditions d'éclairage.
- De la visibilité des marquages routiers.
- De la position et de l'orientation de la caméra.
- De la présence de virages prononcés.
- Des obstacles et des ombres sur la chaussée.

Ce projet constitue un prototype pédagogique et non un système de conduite autonome validé pour une utilisation réelle.

## 11. Perspectives

- Amélioration de la détection dans les virages.
- Adaptation automatique des seuils de détection.
- Amélioration de la stabilité temporelle.
- Intégration sur un système embarqué Raspberry Pi ou NVIDIA Jetson.
- Développement d'un système d'alerte de franchissement de ligne.

## 12. Sources

- Documentation OpenCV : https://docs.opencv.org/
- Documentation NumPy : https://numpy.org/doc/
- Documentation Matplotlib : https://matplotlib.org/
- Udacity CarND Lane Lines : https://github.com/udacity/CarND-LaneLines-P1

## 13. Conclusion

Ce projet met en pratique les principales notions du traitement du signal numérique appliquées à la vision par ordinateur.

Les résultats obtenus illustrent l'intérêt du filtrage numérique, de l'analyse fréquentielle, de la quantification et de la détection des contours dans une application de détection des lignes de voie.

L'interface graphique facilite l'exploitation et la visualisation des différentes étapes de traitement.


## 14. Modélisation et simulation sous MATLAB/Simulink

Afin de compléter l'implémentation Python, une chaîne de traitement numérique des images a été réalisée sous MATLAB Online R2026b et Simulink.

### Chaîne de traitement

Image RGB → Niveaux de gris → Filtrage gaussien → Contours Canny → Région d'intérêt (ROI) → Transformée de Hough → Résultat final.

### Paramètres de simulation

| Paramètre | Valeur |
|---|---|
| Résolution de l'image | 960 × 540 pixels |
| Quantification | 8 bits par canal |
| Noyau gaussien | 5 × 5 |
| Sigma | 1,5 |
| Seuils Canny | 0,1 et 0,3 |
| Nombre maximal de pics de Hough | 20 |
| FillGap | 100 pixels |
| MinLength | 20 pixels |

### Exécution

Ouvrir le dossier `simulink` dans MATLAB, puis exécuter le script `run_simulation.m`.

### Résultat de simulation

![Résultat Simulink](simulink/resultat_simulink.png)

### Comparaison Python / Simulink

Les deux implémentations reposent sur une chaîne de traitement similaire. L'application Python permet de reconstruire et de colorer la voie complète, tandis que le modèle Simulink permet de détecter et de visualiser les segments de droite correspondant aux marquages routiers.

La simulation a été exécutée avec succès. La détection partielle de la ligne gauche constitue une limite du modèle actuel.

### Fichiers Simulink

- `Lane_Detection_Simulation.slx` : modèle Simulink.
- `run_simulation.m` : script de lancement et de visualisation.
- `solidWhiteRight.jpg` : image de test.
- `resultat_simulink.png` : résultat de la simulation.