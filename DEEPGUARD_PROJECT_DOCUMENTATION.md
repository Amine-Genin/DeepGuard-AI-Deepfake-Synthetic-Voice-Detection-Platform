# DeepGuard AI — Documentation Complète du Projet

**Projet Académique :** Master 2 M2I — Cybersécurité & CEH (Mini-Projet Groupe 9)  
**Auteurs & Rôles :**
- **Amine Genin** : Conception Full-Stack, Architecture logicielle, Contrôles de sécurité CEH, Prétraitements des flux et Pipelines ML.
- **Aymane Bensaadoun** : Collecte et organisation des Datasets, Entraînement et Évaluation des Modèles Deep Learning.

---

## 1. Objectif Global du Projet

**DeepGuard AI** est une plateforme web d'analyse forensique et de cybersécurité conçue pour détecter les attaques fondées sur l'intelligence artificielle générative :
1. **Images manipulées (Deepfakes faciaux)** : Permutations de visages (*FaceSwap*), altérations d'expressions (*Face2Face*), synthèses complètes de visages réalistes.
2. **Vidéos manipulées** : Synchronisation labiale artificielle (*lip-sync*), ré-animation faciale, trucages vidéo image par image.
3. **Voix synthétiques et audio cloné (*Voice Spoofing*)** : Clonage vocal basé sur des modèles texte-parole (TTS) et conversion de voix (VC).

### Principes Directeurs et Intégrité Académique
* **Aucune falsification de métriques** : La plateforme n'affiche aucun score inventé ou pré-calculé artificiellement. Tant qu'un modèle n'est pas entraîné et évalué, le système refuse de simuler de faux scores en production (`HTTP 503 Service Unavailable`).
* **Double mode d'exploitation** :
  * **Mode Production (Inférence réelle)** : Vérifie la présence physique des checkpoints PyTorch (`models/{modality}/best_model.pth`). Lorsqu'ils sont présents, les réseaux de neurones s'exécutent en direct sur GPU (CUDA) ou CPU.
  * **Mode Développement (Simulation explicite)** : Permet de valider l'ergonomie, les contrôles de sécurité et l'enregistrement en base sans modèle entraîné, chaque résultat étant estampillé de manière transparente `SIMULATED (DEV MODE)`.
* **Explicabilité forensique** : Au-delà d'un simple verdict binaire, le système fournit des visualisations explicatives : détection des visages par boîte englobante, cartes thermiques ELA (*Error Level Analysis*), métriques de cohérence temporelle inter-trames, et spectrogrammes Mel colorisés.

---

## 2. Ce Qui a Été Réalisé (Vue d'Ensemble du Système)

Le projet forme une solution logicielle complète articulée autour de 4 composants majeurs :

```
DeepGuard-AI-Platform/
├── frontend/          # Application web React 18, TypeScript, Tailwind CSS, Recharts
├── backend/           # API REST FastAPI, SQLAlchemy 2.0, Base SQLite, Sécurité CEH
├── ml/                # Pipelines modulaires Machine Learning (Image, Vidéo, Audio)
├── models/            # Dépôt des checkpoints entraînés, configurations et métriques réelles
├── datasets/          # Splits prétraités (train/val/test) partitionnés par identité
├── docs/              # Spécifications d'architecture, guides de transfert et API
└── scripts/           # Utilitaires de préparation des données et d'importation
```

### Fonctionnalités Techniques Implémentées :
1. **Frontend Interactif Cybernétique** :
   - Centre de détection multi-modalité avec zone de glisser-déposer (*Drag & Drop*).
   - Jauge de suspicion dynamique graduée avec intervalle d'incertitude `[38%, 62%]`.
   - Visualiseur forensique : zoom sur visage recadré, heatmap ELA, visualiseur de trames vidéo, spectrogramme inferno audio.
   - Tableau de bord en temps réel alimenté par la base de données SQLite.
   - Historique complet avec filtres, recherche plein-texte, tri et suppression.
   - Page d'évaluation comparative affichant les benchmarks réels (ROC, matrices de confusion).
   - Page d'état des modèles avec détection GPU CUDA automatique.
2. **Backend Sécurisé & Résistant aux Attaques (Normes CEH)** :
   - Validation du type MIME réel par inspection des octets magiques (*Magic Bytes*) pour neutraliser les contournements d'extension (ex: exécutable renommé en `.png`).
   - Assainissement strict des noms de fichiers contre le *Path Traversal*.
   - Calcul d'empreinte cryptographique SHA-256 pour chaque fichier soumis.
   - Stockage éphémère sécurisé sous context manager (`tempfile` auto-purgé).
   - Limitation de débit adaptative en mémoire (*Rate Limiter* à 120 requêtes/minute).
3. **Moteur d'Inférence Unifié (`DetectionService`)** :
   - Découverte et chargement automatique des poids PyTorch au démarrage ou à chaud.
   - Gestion stricte des seuils d'incertitude évitant les faux positifs ou négatifs abrupts.

---

## 3. Détail Approfondi du Dossier `ml/` (Pipelines d'Apprentissage)

Le dossier `ml/` regroupe l'ensemble du code source d'ingénierie des caractéristiques, d'entraînement, d'évaluation et d'inférence, découpé en trois sous-dossiers indépendants :

### A. Pipeline Image (`ml/image/`)
* **`preprocessing.py`** :
  * Détection de visage via classificateur en cascade de Haar OpenCV (`cv2.CascadeClassifier`) avec mise en cache mémoire de l'instance pour éviter la réinstanciation à chaque requête.
  * Recadrage automatique centré sur le visage principal avec marge de sécurité contextuelle de 20%, redimensionné en `224x224` pixels.
  * Génération de l'Error Level Analysis (ELA) : ré-encodage JPEG à 90% de qualité et calcul de la différence absolue des pixels mise à l'échelle ($x15$) pour faire ressortir les artéfacts de retouche et compressions multiples.
* **`models.py` & `model.py`** :
  * Implémentation des architectures supportées :
    * **`EfficientNet-B0`** : Modèle convolutif léger avec mise à l'échelle composée (*Compound Scaling*), pré-entraîné sur ImageNet, tête finale modifiée avec couche dense `Linear(1280, 1)`.
    * **`ResNet-50`** : Réseau résiduel profond à 50 couches avec blocs goulot d'étranglement (*Bottleneck Blocks*), tête `Linear(2048, 1)`.
  * Fonction de validation et chargement sécurisé des checkpoints (`validate_and_load_checkpoint`).
* **`dataset.py`** :
  * Classe PyTorch `ImageDeepfakeDataset` supportant l'extraction de visages à la volée ou la lecture directe de visages pré-alignés.
  * Normalisation standardisée ImageNet ($\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$).
* **`train.py`** :
  * Boucle d'entraînement optimisée GPU supportant la précision mixte automatique (`torch.amp.GradScaler`).
  * Optimiseur AdamW avec décroissance de poids (*Weight Decay*) et ordonnanceur de taux d'apprentissage cosinusoïdal (`CosineAnnealingLR`).
  * Sauvegarde automatique du meilleur checkpoint basée sur la perte de validation minimale (`val_loss`).
* **`evaluate.py`** :
  * Script d'évaluation sur le jeu de test tenu à l'écart (*held-out test set*).
  * Calcule : Exactitude (Accuracy), Précision, Rappel, F1-Score, Courbe ROC et Aire sous la courbe (ROC-AUC), ainsi que la matrice de confusion ($TN, FP, FN, TP$).
* **`inference.py`** :
  * Classe `ImageDeepfakeDetector` assurant la transition entre le fichier image brut et le format de réponse API JSON.

---

### B. Pipeline Vidéo (`ml/video/`)
* **`preprocessing.py`** :
  * Extraction et décodage des flux vidéo (MP4, AVI, MOV) via OpenCV `VideoCapture`.
  * Échantillonnage temporel uniforme jusqu'à un maximum de 16 trames réparties équitablement sur toute la durée de la vidéo.
  * Détection et extraction des visages trame par trame.
  * Calcul de métriques de variance inter-trames pour détecter le scintillement (*flickering*) caractéristique des vidéos deepfakes mal stabilisées.
* **`model.py`** :
  * Agrégateur temporel de trames : combine les représentations de caractéristiques visuelles extraites de chaque visage pour produire un score vidéo unifié.
* **`train.py` & `evaluate.py`** :
  * Entraînement et benchmark sur des séquences vidéo de test partitionnées par identité.
* **`inference.py`** :
  * Classe `VideoDeepfakeDetector` assurant le pipeline complet : extraction des trames clés, analyse de suspicion, calcul du score global et génération des imagettes de prévisualisation avec boîtes de détection.

---

### C. Pipeline Audio (`ml/audio/`)
* **`preprocessing.py`** :
  * Décodage et standardisation des signaux sonores (WAV, MP3, FLAC, OGG) via Librosa :
    * Rééchantillonnage systématique à **16 000 Hz (mono)**.
    * Normalisation d'amplitude crête (*Peak Normalization*).
    * Découpage/remplissage temporel fixe à **4,0 secondes (64 000 échantillons)**.
  * **Extraction de caractéristiques acoustiques bimodales** :
    1. **Log-Mel Spectrogramme 2D** : Transformée de Fourier à court terme (STFT, `n_fft=1024`, `hop_length=256`), 64 bandes Mel, conversion en décibels. Forme du tenseur : `(1, 64, 251)`.
    2. **Vecteur acoustique 10D** :
       - Moyenne et écart-type du centroïde spectral (*Spectral Centroid*).
       - Moyenne et écart-type de la platitude spectrale (*Spectral Flatness*).
       - Ratio énergétique haute fréquence des vocodeurs (HF energy ratio, détectant les résidus de synthèse).
       - Coefficient de variation de l'enveloppe syllabique.
       - Écart-type temporel des MFCC d'ordre élevé.
       - Flux d'énergie delta-MFCC.
       - Taux de passage par zéro (ZCR : moyenne et écart-type).
  * Génération automatique d'un aperçu visuel du spectrogramme colorisé en palette thermique *Inferno/Magma* encodé en Base64 pour l'interface graphique.
* **`models.py` & `model.py`** :
  * **`SpecCNN2D`** : Architecture hybride comprenant deux branches :
    1. Une branche convolutionnelle 2D (3 blocs Conv2D + BatchNorm + ReLU + MaxPool2D) pour traiter le spectrogramme temps-fréquence.
    2. Une branche perceptron multicouche (MLP) pour ingérer le vecteur acoustique 10D.
    3. Concaténation des deux vecteurs d'encodage et passage dans une couche dense finale de classification.
  * **`AudioResNet1D`** : Architecture alternative résiduelle 1D conçue pour opérer directement sur les séries temporelles audio.
* **`train.py`** :
  * Entraînement avec régularisations avancées :
    - *SpecAugment* : masquage aléatoire de bandes fréquentielles et temporelles sur le spectrogramme à l'entraînement.
    - Variations légères de gain et ajout de bruit gaussien faible pour casser la dépendance aux bruits de fond.
    - Lissage des étiquettes (*Label Smoothing*, ex: $\alpha = 0.1$).
* **`evaluate.py`** :
  * Évaluation sur les partitions test held-out avec support des arguments `--checkpoint`, `--output`, `--split`, et résolution automatique des chemins relatifs/absolus (`ROOT`).

---

### D. Configurations et Benchmarks Globaux
* **`ml/configs/`** :
  * `image.yaml` : Configuration du modèle EfficientNet-B0 image (taux d'apprentissage $10^{-4}$, 15 époques, taille de lot 32).
  * `image-resnet50.yaml` : Configuration ResNet-50.
  * `video.yaml` : Configuration vidéo.
  * `audio.yaml` : Configuration SpecCNN-2D standard.
  * `audio-nomp3.yaml` : Configuration d'expérimentation isolée sans biais MP3.
* **`ml/evaluation/run_full_benchmark.py`** :
  * Script d'orchestration global qui exécute l'évaluation de toutes les modalités disponibles et produit un rapport d'évaluation consolidé.

---

## 4. Détail Approfondi du Dossier `datasets/` (Données Forensiques)

Le dossier `datasets/` contient l'arborescence des jeux de données, les manifestes de découpage et les échantillons de démonstration. Les jeux de données bruts de plusieurs dizaines de gigaoctets sont volontairement exclus du contrôle de version Git via `.gitignore`.

### A. Jeux de Données de Référence Utilisés
1. **FaceForensics++ (ICCV 2019)** : Base de référence mondiale pour la détection de manipulations faciales vidéo (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
2. **Kaggle 140k Real and Fake Faces** : 140 000 visages haute résolution composés de vraies photos (Flickr Faces HQ - FFHQ) et de faux générés par GAN (*ThisPersonDoesNotExist* / StyleGAN).
3. **Deepfake Detection Challenge (DFDC - Meta / AWS)** : Milliers de vidéos avec acteurs réels et manipulations diverses de voix et visages.
4. **ASVspoof 2019 / 2021 (Logical Access - LA)** : Benchmark international de détection de voix synthétiques (algorithmes TTS et conversion vocale).

---

### B. Inventaire Exact des Données Prétraitées (`datasets/processed/`)

Chaque modalité est organisée selon la structure standardisée :  
`datasets/processed/{modality}/{split}/{class}/` où `split` $\in \{\text{train}, \text{val}, \text{test}\}$ et `class` $\in \{\text{real}, \text{fake}\}$.

Voici le décompte exact des fichiers présents sur la plateforme :

| Modalité | Partition (*Split*) | Échantillons Réels (`real`) | Échantillons Faux (`fake`) | Total Partition | Source / Type |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Image** | **Train** | 4 000 | 4 000 | **8 000** | Visages Kaggle 140k (PNG/JPG, $224 \times 224$) |
| **Image** | **Validation** | 4 000 | 4 000 | **8 000** | Visages Kaggle 140k |
| **Image** | **Test** (*held-out*) | 4 000 | 4 000 | **8 000** | Visages Kaggle 140k (Jeu d'évaluation strict) |
| *Total Image* | | *12 000* | *12 000* | **24 000** | |
| **Vidéo** | **Train** | 4 173 | 4 156 | **8 329** | Trames vidéo DFDC / FaceForensics++ |
| **Vidéo** | **Validation** | 837 | 839 | **1 676** | Trames vidéo |
| **Vidéo** | **Test** (*held-out*) | 838 | 840 | **1 678** | Trames vidéo (Jeu d'évaluation strict) |
| *Total Vidéo* | | *5 848* | *5 835* | **11 683** | |
| **Audio (Standard)** | **Train** | 4 000 | 4 000 | **8 000** | ASVspoof LA (WAV 16 kHz 4.0s) |
| **Audio (Standard)** | **Validation** | 1 000 | 1 000 | **2 000** | ASVspoof LA |
| **Audio (Standard)** | **Test** (*held-out*) | 544 | 544 | **1 088** | ASVspoof LA (Jeu d'évaluation strict) |
| *Total Audio* | | *5 544* | *5 544* | **11 088** | |
| **Audio No-MP3** | **Train** | 397 | 397 | **794** | Sous-ensemble audio épuré sans compression MP3 |
| **Audio No-MP3** | **Validation** | 102 | 102 | **204** | Sous-ensemble audio épuré |
| **Audio No-MP3** | **Test** | 544 | 544 | **1 088** | Test audio held-out |

---

### C. Règle d'Isolation par Identité (*Identity-Disjoint Splitting*)
Afin d'éviter tout phénomène de mémorisation de l'apparence des personnes (*Data Leakage*), l'utilitaire `scripts/prepare_datasets.py` assure que tous les échantillons appartenant à une même personne physique (*identity_id*) ou vidéo source sont affectés **exclusivement à une seule partition** (70% train, 15% validation, 15% test). Le modèle ne peut donc pas "reconnaître" une personne vue à l'entraînement lors de son évaluation sur le test set.

---

### D. Le Diagnostic Forensique sur le Dataset Audio (*Shortcut Learning*)
Lors des évaluations approfondies, le projet a mis en lumière un phénomène classique et instructif en Machine Learning :
- **Le problème** : Dans le dataset ASVspoof d'entraînement brut, ~90% des faux audios avaient été convertis depuis des formats MP3 avec perte (fichiers nommés `*.mp3.wav_*`), alors que 100% des vrais audios provenaient de WAV natifs non compressés.
- **La conséquence** : Le modèle SpecCNN initial a appris à détecter les artéfacts de compression MP3 (coupure spectrale à 16 kHz) au lieu des spécificités acoustiques des voix synthétiques.
- **Le résultat** : 99.6% d'exactitude en validation (où les fakes étaient aussi en MP3), mais 50.9% sur le test set où les faux audios étaient en WAV natif pur (le modèle prédisait tout en "Réel").
- **La traçabilité** : Ce phénomène a été isolé et documenté scientifiquement grâce à la création du sous-ensemble témoin `datasets/processed/audio_nomp3`.

---

## 5. Détail Approfondi du Dossier `models/` (Poids & Résultats)

Le dossier `models/` sert de répertoire d'intégration directe pour les checkpoints PyTorch entraînés. Dès qu'un fichier `best_model.pth` et son rapport `evaluation_metrics.json` y sont déposés, la plateforme web active automatiquement l'inférence réelle et les graphiques d'évaluation.

### Structure des Sous-Dossiers de Modèles

```
models/
├── image/                 # Modèle de production Image (EfficientNet-B0)
│   ├── best_model.pth     # Poids PyTorch sérialisés (16,8 Mo)
│   ├── config.yaml        # Paramètres d'architecture
│   ├── training_metrics.json # Historique d'entraînement (perte, exactitude par epoch)
│   └── evaluation_metrics.json # Métriques de test certifiées (8 000 échantillons)
├── image_resnet50/        # Modèle alternatif Image (ResNet-50)
│   ├── best_model.pth     # Poids PyTorch (90,1 Mo)
│   ├── config.yaml
│   ├── training_metrics.json
│   └── evaluation_metrics.json # Métriques de test certifiées (8 000 échantillons)
├── video/                 # Modèle de production Vidéo (Frame Aggregator)
│   ├── best_model.pth     # Poids PyTorch (16,8 Mo)
│   ├── config.yaml
│   ├── training_metrics.json
│   └── evaluation_metrics.json # Métriques de test certifiées (1 678 échantillons)
├── audio/                 # Modèle de production Audio (SpecCNN-2D)
│   ├── best_model.pth     # Poids PyTorch (266 Ko)
│   ├── config.yaml
│   ├── eval_val_check.json # Évaluation sur validation (99.55%)
│   ├── training_metrics.json # Historique d'entraînement
│   └── evaluation_metrics.json # Métriques de test tenues à l'écart (1 088 échantillons)
├── audio_C/               # Expérimentation Audio SpecCNN-2D sur dataset sans MP3
├── audio_D/               # Expérimentation Audio AudioResNet-1D sur dataset sans MP3
└── audio_run1/            # Archive de sauvegarde de la première passe audio
```

---

### Synthèse des Performances Évaluées sur les Jeux de Test Held-Out

Les métriques ci-dessous proviennent exclusivement de l'exécution des scripts `evaluate.py` sur les échantillons du jeu de test (aucun échantillon n'a été vu pendant l'entraînement) :

| Modèle & Modalité | Architecture | Échantillons de Test ($n$) | Exactitude (*Accuracy*) | Précision (*Precision*) | Rappel (*Recall*) | F1-Score | Aire ROC-AUC | Matrice de Confusion ($TN / FP / FN / TP$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Image (Production)** | `efficientnet_b0` | **8 000** | **97.85 %** | 97.73 % | 97.98 % | **0.9785** | **0.9980** | $TN=3909, FP=91$<br>$FN=81, TP=3919$ |
| **Image (Alternative)** | `resnet50` | **8 000** | **98.80 %** | 98.80 % | 98.80 % | **0.9880** | **0.9991** | $TN=3952, FP=48$<br>$FN=48, TP=3952$ |
| **Vidéo (Production)** | `efficientnet_b0` | **1 678** | **78.49 %** | 78.71 % | 77.26 % | **0.7797** | **0.8795** | $TN=668, FP=170$<br>$FN=191, TP=649$ |
| **Audio (Production)** | `speccnn_2d` | **1 088** | **50.92 %** *(99.6% val)* | 81.25 % | 2.39 % | 0.0464 | **0.6917** | $TN=541, FP=3$<br>$FN=531, TP=13$ |
| **Audio (Exp. C)** | `speccnn_2d` | **1 088** | **50.00 %** *(100% val)* | 0.00 % | 0.00 % | 0.0000 | 0.4675 | $TN=544, FP=0$<br>$FN=544, TP=0$ |
| **Audio (Exp. D)** | `audioresnet_1d` | **1 088** | **49.82 %** *(100% val)* | 0.00 % | 0.00 % | 0.0000 | 0.5766 | $TN=542, FP=2$<br>$FN=544, TP=0$ |

---

### Format des Fichiers dans `models/`
1. **Checkpoint PyTorch (`best_model.pth`)** :
   Dictionnaire Python sérialisé via `torch.save` contenant :
   - `modality` : `"image"`, `"video"` ou `"audio"`.
   - `architecture` : identifiant de l'architecture (`"efficientnet_b0"`, `"speccnn_2d"`, etc.).
   - `version` : version de build (ex: `"1.0.0"`).
   - `model_state_dict` : poids et biais tensoriels de chaque couche du réseau.
   - `epoch` : époque exacte où la perte de validation a atteint son minimum.
   - `val_loss` et `val_acc` : performances de validation lors de la capture du checkpoint.
   - `config` : copie de la configuration d'entraînement associée.
2. **Rapport d'Évaluation (`evaluation_metrics.json`)** :
   Fichier JSON consommé par la route `/api/v1/models/evaluation` et affiché sur le frontend. Il consigne l'horodatage ISO-8601 `evaluated_at`, les scores scalaires, la matrice de confusion à 4 quadrants, ainsi que la liste des points de coordonnées `(fpr, tpr)` permettant de tracer la courbe ROC exacte.

---

## 6. Architecture Backend & Sécurité (`backend/`)

Le backend repose sur **FastAPI** et **SQLAlchemy 2.0** avec une base relationnelle **SQLite** locale (`backend/deepguard.db`).

### A. Contrôles de Sécurité Appliqués (`backend/app/core/security.py`)
- **Inspection des Magic Bytes** : Les 512 premiers octets de chaque upload sont analysés pour confirmer leur signature binaire réelle :
  - Images autorisées : JPEG (`\xFF\xD8\xFF`), PNG (`\x89PNG\r\n\x1a\n`), WebP (`RIFF....WEBP`).
  - Vidéos autorisées : MP4 (`ftyp`), AVI (`RIFF....AVI `), QuickTime MOV.
  - Audio autorisé : WAV (`RIFF....WAVE`), MP3 (`ID3` ou `\xFF\xFB`), FLAC (`fLaC`), OGG (`OggS`).
- **Limites de Taille de Fichier** :
  - Images : 15 Mo maximum.
  - Vidéos : 100 Mo maximum.
  - Audio : 30 Mo maximum.
- **Sanitisation et Isolation** : Utilisation de `secure_filename` pour supprimer les caractères illégaux ou séquences d'évasion `../` ; écriture dans un fichier temporaire isolé détruit dès la fin de l'analyse.
- **Protection Anti-DDoS / Brute-Force** : Fenêtre glissante limitant chaque adresse IP à 120 requêtes par minute.

### B. Endpoints de l'API REST v1 (`backend/app/api/routes.py`)
- **Détection & Analyse Forensique** :
  - `POST /api/v1/detection/image` : Analyse une image téléversée (recadrage, inférence, ELA).
  - `POST /api/v1/detection/video` : Analyse une vidéo (échantillonnage de trames, cohérence temporelle).
  - `POST /api/v1/detection/audio` : Analyse un enregistrement vocal (caractéristiques 10D, spectrogramme).
- **Statut & Évaluation des Modèles** :
  - `GET /api/v1/models/status` : Indique si chaque checkpoint est entraîné ou absent, le mode opératoire (Production ou Dev) et la disponibilité du GPU CUDA.
  - `GET /api/v1/models/evaluation` : Renvoie les métriques de test réelles chargées depuis `models/*/evaluation_metrics.json` avec en-têtes anti-cache (`Cache-Control: no-store`).
- **Télémétrie & Historique** :
  - `GET /api/v1/dashboard/stats` : Synthèse globale calculée depuis les enregistrements SQLite (taux d'authentiques, faux, suspects, répartition par média).
  - `GET /api/v1/analyses` : Liste paginée des analyses avec recherche, filtres et tri.
  - `GET /api/v1/analyses/{id}` & `DELETE /api/v1/analyses/{id}` : Consultation détaillée et suppression d'un enregistrement.
- **Paramètres Dynamiques** :
  - `GET /api/v1/settings` & `PUT /api/v1/settings` : Consultation et modification à chaud des seuils d'incertitude (bas et haut), du nombre de trames vidéo analysées et de l'activation du mode mock.

---

## 7. Interface Graphique Frontend (`frontend/`)

Le frontend a été conçu sous forme de Single Page Application (SPA) en **React 18** avec **TypeScript**, propulsée par l'outillage moderne **Vite** et stylisée avec **Tailwind CSS**.

### Navigation & Écrans Disponibles :
1. **Tableau de Bord (`/`)** :
   - Cartes statistiques globales (Total analyses, Médias réels vérifiés, Deepfakes neutralisés, Verdicts incertains).
   - Graphiques de distribution par modalité (Diagramme en barres) et répartition des verdicts (Diagramme en anneau Recharts).
   - Tableau récapitulatif des performances des modèles entraînés.
   - Liste des analyses récentes avec statuts colorisés.
2. **Centre de Détection (`/detect`)** :
   - Sélecteur d'onglets de modalité (Image, Vidéo, Audio).
   - Zone de glisser-déposer de fichiers avec validation interactive de l'extension et du poids.
   - Sélecteur de modèle optionnel (ex: EfficientNet-B0 vs ResNet-50 pour l'image).
   - Bouton de bascule Mode Réel / Mode Simulation Dev.
3. **Page de Résultats Détaillés (`/results/:id`)** :
   - Jauge de suspicion semi-circulaire animée avec indicateur d'incertitude.
   - Détails techniques du fichier (Taille, empreinte SHA-256, durée de traitement en ms, modèle utilisé).
   - Vues forensiques interactives : visage original recadré, carte ELA, spectrogramme sonore haute résolution.
4. **Historique des Analyses (`/history`)** :
   - Table d'audit complète permettant de filtrer par modalité (Image/Vidéo/Audio), par label (Réel/Faux/Incertain), par recherche textuelle (nom de fichier ou SHA-256), avec pagination et suppression sécurisée.
5. **Évaluation des Modèles (`/evaluation`)** :
   - Graphique de comparaison multi-critères des modèles (Accuracy, Précision, Rappel, F1-Score).
   - Cartes de sélection individuelle par modèle avec **sélection automatique du modèle le plus récemment évalué**.
   - Badge "Récemment évalué" et date/heure précise d'évaluation.
   - Matrice de confusion à 4 blocs ($TN, FP, FN, TP$) avec mise en valeur chromatique.
   - Bouton de rafraîchissement dynamique des métriques évitant tout problème de cache navigateur.
6. **Statut des Modèles (`/models-status`)** :
   - Carte de diagnostic général : Mode d'opération actif, statut CUDA, carte graphique détectée (ex: NVIDIA GeForce RTX 4060 Ti).
   - État individuel de chaque détecteur : présence du checkpoint sur disque, chemin du fichier, architecture active.
7. **Paramètres Système (`/settings`)** :
   - Réglage des seuils d'incertitude (Seuil bas par défaut: 38.0%, Seuil haut: 62.0%).
   - Configuration du nombre maximum de trames vidéo à échantillonner (16 par défaut).
   - Interrupteur d'autorisation du mode simulé.

---

## 8. Guide d'Exécution et Commandes Essentielles

### Pré-requis
- Système d'exploitation : Windows (PowerShell) ou Linux/macOS.
- Python 3.10+ avec environnement virtuel `.venv`.
- Node.js 18+ et npm.
- Accélération GPU NVIDIA CUDA (optionnelle mais recommandée).

### Démarrage des Services

#### 1. Backend FastAPI
```powershell
# Dans le terminal racine (avec .venv activé) :
$env:PYTHONPATH = "."
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
*API Base :* `http://127.0.0.1:8000/api/v1`  
*Documentation Swagger UI :* `http://127.0.0.1:8000/docs`

#### 2. Frontend React / Vite
```powershell
# Dans un second terminal :
cd frontend
npm install
npm run dev
```
*Application Web :* `http://localhost:5173`

---

### Commandes d'Entraînement des Modèles

Toutes les commandes d'entraînement s'exécutent depuis la racine du projet avec `$env:PYTHONPATH = "."` :

```powershell
# 1. Entraînement du modèle Image (EfficientNet-B0) :
python ml/image/train.py --config ml/configs/image.yaml --epochs 15 --batch-size 32

# 2. Entraînement du modèle Image (ResNet-50) :
python ml/image/train.py --config ml/configs/image-resnet50.yaml --epochs 15 --batch-size 32

# 3. Entraînement du modèle Audio (SpecCNN-2D) :
python ml/audio/train.py --config ml/configs/audio.yaml --epochs 20 --batch-size 16 --augment --smooth 0.1

# 4. Entraînement du modèle Vidéo :
python ml/video/train.py --config ml/configs/video.yaml --epochs 15 --batch-size 16
```

---

### Commandes d'Évaluation sur Jeu de Test

L'exécution de ces scripts régénère automatiquement les fichiers `evaluation_metrics.json` affichés dans l'application :

```powershell
# Évaluation Image :
python ml/image/evaluate.py --checkpoint models/image/best_model.pth --output models/image/evaluation_metrics.json

# Évaluation Vidéo :
python ml/video/evaluate.py --checkpoint models/video/best_model.pth --output models/video/evaluation_metrics.json

# Évaluation Audio (depuis la racine ou depuis ml/audio) :
python ml/audio/evaluate.py --checkpoint models/audio/best_model.pth --output models/audio/evaluation_metrics.json
```

---

### Exécution des Tests Automatisés

Le projet intègre une suite de tests unitaires et d'intégration validant la conformité des API, les contrôles de sécurité et le chargement des modèles :

```powershell
# Tests Backend & Sécurité (Pytest) :
$env:PYTHONPATH = "."
python -m pytest backend/tests tests -v

# Tests Frontend (Vitest) :
cd frontend
npm test
```

---

## 9. Synthèse Finale

Le projet **DeepGuard AI** constitue une solution complète, rigoureuse et conforme aux exigences industrielles et académiques en matière d'IA et de cybersécurité :
1. **Robustesse logicielle** : Contrôles binaires stricts au niveau de l'API, traçabilité cryptographique SHA-256, base de données relationnelle auditée et interface web réactive.
2. **Modularité ML** : Découpage clair entre les trois modalités (Image, Vidéo, Audio), architectures modernes (EfficientNet-B0, ResNet-50, SpecCNN-2D, AudioResNet-1D), pipelines de prétraitement avancés (ELA, FFT Mel-Spectrogram).
3. **Transparence scientifique** : Datasets documentés, séparation stricte par identité (*identity-disjoint*), mise en évidence documentée des biais de compression (*shortcut learning*), et affichage exclusif de métriques réelles sur jeux de test isolés.
