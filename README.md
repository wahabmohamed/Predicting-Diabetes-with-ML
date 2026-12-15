# Prédiction du diabète par Machine Learning

Classification binaire (diabétique / non diabétique) sur 100 000 dossiers patients. Le projet compare **KNN, SVM, arbre de décision, Random Forest**, une régression logistique (baseline) et **HistGradientBoosting**, avec un protocole d'évaluation sans fuite de données, adapté aux classes déséquilibrées.

> 📓 L'analyse complète, commentée et exécutée, se trouve dans [`notebooks/diabetes_prediction.ipynb`](notebooks/diabetes_prediction.ipynb).

### En bref

- **Meilleur modèle** : HistGradientBoosting optimisé, PR-AUC **0,882** et ROC-AUC **0,977** sur un jeu de test jamais vu pendant l'entraînement.
- **Évaluation rigoureuse** : pipelines sans fuite de données, validation croisée stratifiée, intervalles de confiance par bootstrap.
- **Choix du seuil selon l'usage** : en mode dépistage, le rappel passe de 70 % à **89 %**.
- **Esprit critique** : l'audit montre que le dataset est synthétique et que la cible suit des règles fixes. Le gain réel du ML est mesuré là où ces règles ne suffisent pas.

## Contexte

Ce projet a été réalisé dans le cadre de mon **stage au sein d'un laboratoire médical**. Il s'agissait d'évaluer dans quelle mesure des données cliniques courantes (âge, IMC, antécédents, HbA1c, glycémie) permettent d'identifier les patients diabétiques, et quels algorithmes de Machine Learning sont les plus adaptés à ce type de données.

Au-delà de la comparaison des modèles, le travail met l'accent sur la **rigueur de l'évaluation** : audit de la qualité des données, protocole sans fuite de données, métriques adaptées aux classes déséquilibrées, choix du seuil selon l'usage clinique (diagnostic ou dépistage), et lecture critique des résultats.

## Résultats clés

| Modèle | PR-AUC (test) | ROC-AUC (test) | Temps CV 5 folds |
|---|---|---|---|
| **HistGradientBoosting (optimisé)** | **0,882** [IC 95 % 0,870–0,894] | **0,977** | ~4 s |
| Random Forest | 0,866 | 0,967 | ~25 s |
| Arbre de décision (profondeur 6) | 0,824 | 0,961 | ~1 s |
| SVM (RBF) | 0,819 | 0,934 | ~140 s |
| Régression logistique | 0,814 | 0,960 | ~4 s |
| KNN (k = 15) | 0,789 | 0,940 | ~48 s |
| *Hasard* | *0,088* | *0,500* | — |

![Comparaison des modèles en validation croisée](figures/04_model_comparison_cv.png)

### Ce que l'analyse révèle

**1. La cible est en grande partie déterministe.** Dans ce dataset, une HbA1c ≥ 6,8 ou une glycémie ≥ 220 correspond à **100 %** de diabétiques, soit deux tiers des cas. Sous HbA1c 5,7 ou glycémie 126, on trouve **0 %**. Entre les deux, une « zone grise » (36 % des patients) a un taux plat d'environ 8 %. Ces marches parfaites, les valeurs discrétisées et les 25 % d'IMC imputés indiquent un **dataset synthétique**.

![Taux de diabète par valeur d'HbA1c et de glycémie](figures/03_diagnostic_thresholds.png)

**2. Une simple règle égale les modèles au seuil 0,5.** « HbA1c ≥ 6,8 ou glucose ≥ 220 » donne F1 = 0,809, contre 0,813 pour le meilleur modèle. Le ML apporte sa valeur **dans la zone grise** : PR-AUC de 0,264 contre 0,079 pour le hasard, grâce à l'âge et à l'IMC.

**3. Le seuil de décision est un choix métier.** Le modèle donne une probabilité, et le seuil fixe à partir de quelle probabilité un patient est classé diabétique. Les trois seuils comparés ont chacun une justification :

| Seuil | D'où il vient | Précision | Rappel | Diabétiques manqués (test) |
|---|---|---|---|---|
| **0,50** | valeur par défaut de scikit-learn, sans optimisation | 98 % | 70 % | 518 |
| **0,42** | celui qui maximise le F1 (équilibre précision/rappel) | 95 % | 71 % | 494 |
| **0,11** | le plus haut seuil qui garantit un rappel ≥ 90 % (dépistage) | 52 % | 89 % | 182 |

Les seuils 0,42 et 0,11 ont été calculés sur les **prédictions out-of-fold du jeu d'entraînement**. Le jeu de test n'a servi qu'à vérifier le résultat. En dépistage, rater un diabétique coûte plus cher qu'un examen de confirmation inutile, d'où le seuil bas.

![Matrices de confusion selon le seuil](figures/07_confusion_matrices.png)

**4. SMOTE et `class_weight` n'améliorent pas les modèles.** Le PR-AUC et le ROC-AUC sont inchangés : ces techniques déplacent seulement le compromis précision/rappel, ce que le réglage du seuil fait plus simplement.

**5. Sans prise de sang**, avec seulement l'âge, l'IMC, l'hypertension, les maladies cardiaques, le sexe et le tabagisme, le modèle garde un ROC-AUC de 0,82 et un PR-AUC de 0,31 (3,5 fois le hasard). C'est un cas d'usage plus réaliste : prioriser qui doit faire une analyse.

## Méthodologie

1. **Audit de qualité** : doublons (3,9 %), valeurs manquantes déguisées (`No Info` à 36 %, IMC imputé à 25 %), discrétisation.
2. **Nettoyage** : suppression des doublons, regroupement des modalités de tabagisme, indicateur `bmi_imputed`, valeurs extrêmes conservées (après justification).
3. **Analyse exploratoire** : distributions par classe, taux par modalité, effets de seuil, corrélations de Spearman.
4. **Protocole** : split train/test 80/20 stratifié. Le test est utilisé une seule fois. `StratifiedKFold(5)` sur le train, et tout le prétraitement est dans des `Pipeline` scikit-learn, donc sans fuite.
5. **Comparaison de 8 modèles**, avec suivi de l'écart train/validation pour détecter le surapprentissage.
6. **Déséquilibre** : aucune correction, `class_weight` et SMOTE (dans un pipeline `imblearn`).
7. **Optimisation** : `RandomizedSearchCV` sur HistGradientBoosting et Random Forest.
8. **Seuil de décision** choisi sur les prédictions out-of-fold : F1 maximal, ou rappel ≥ 90 %.
9. **Évaluation finale** : courbes ROC et PR, IC 95 % par bootstrap, matrices de confusion, performance par zone.
10. **Interprétabilité** : importance par permutation.
11. **Expérience** : modèle sans HbA1c ni glycémie.

## Structure du projet

```
├── data/
│   └── diabetes_prediction_dataset.csv
├── figures/                      # figures générées par le notebook
├── notebooks/
│   └── diabetes_prediction.ipynb # analyse complète
├── requirements.txt
└── README.md
```

## Reproduire l'analyse

```bash
git clone https://github.com/wahabmohamed/Predicting-Diabetes-with-ML.git
cd Predicting-Diabetes-with-ML
python -m venv .venv
# Windows : .venv\Scripts\activate   |   macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/diabetes_prediction.ipynb
```

L'exécution complète prend environ 10 minutes sur un ordinateur portable (SVM et la recherche d'hyperparamètres sont les étapes les plus longues). Tous les résultats sont reproductibles (`random_state = 42`).

## Limites

- Données **vraisemblablement synthétiques** : les performances ne sont pas transposables à une population clinique sans validation externe.
- Le modèle détecte un diabète **présent**, il ne prédit pas un diabète **futur** (pas de suivi temporel).
- Facteurs de risque absents : antécédents familiaux, tour de taille, activité physique…
- Calibration des probabilités non évaluée.

**Pistes :** validation externe (ex. NHANES), calibration, SHAP, analyse d'équité par sexe et par âge, comparaison du modèle sans prise de sang avec des scores cliniques comme FINDRISC.

## Données

[Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset), publié sur Kaggle par `iammustafatz` : 100 000 patients, variables `gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level` et la cible `diabetes`.

## Compétences mises en œuvre

- **Qualité des données** : détection de doublons, de valeurs manquantes déguisées et de valeurs imputées.
- **Modélisation** : comparaison de 8 modèles, recherche d'hyperparamètres, gestion du déséquilibre (SMOTE, `class_weight`).
- **Évaluation** : métriques adaptées aux classes rares (PR-AUC), intervalles de confiance, analyse du surapprentissage.
- **Lien avec le métier** : seuil adapté à l'usage clinique, modèle sans prise de sang pour prioriser les analyses.
- **Communication** : visualisations claires et interprétation critique des résultats.

## Stack

Python · pandas · NumPy · scikit-learn · imbalanced-learn · matplotlib · seaborn · Jupyter
