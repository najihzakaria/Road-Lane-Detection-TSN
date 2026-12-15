% Road Lane Detection - TSN
% Simulation et affichage des resultats

clear;
clc;
close all;

% Se placer dans le dossier du script
cd(fileparts(mfilename('fullpath')));

% Charger l'image originale
img = imread('solidWhiteRight.jpg');

% Lancer la simulation Simulink
mdl = 'Lane_Detection_Simulation';
load_system(mdl);
out = sim(mdl);

% Recuperer les lignes detectees
resultat = squeeze(out.resultat_sim);

% Epaissir les lignes
mask = imdilate(logical(resultat), strel('disk',3));

% Superposer les lignes vertes
overlay = img;

R = overlay(:,:,1);
G = overlay(:,:,2);
B = overlay(:,:,3);

R(mask) = 0;
G(mask) = 255;
B(mask) = 0;

overlay(:,:,1) = R;
overlay(:,:,2) = G;
overlay(:,:,3) = B;

% Afficher les resultats
figure('Name','Road Lane Detection');

subplot(1,3,1);
imshow(img);
title('Image originale');

subplot(1,3,2);
imshow(resultat);
title('Lignes detectees');

subplot(1,3,3);
imshow(overlay);
title('Resultat final');

% Enregistrer le resultat
imwrite(overlay,'resultat_simulink.png');

disp('Simulation terminee avec succes');