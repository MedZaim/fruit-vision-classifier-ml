# Fruit Vision Classification – FSDM 2025–2026

Competition: https://www.kaggle.com/competitions/fsdm-classification-2025-2026-fruit-vision  
Professor / Encadrant: [Sabri Abdelouahed](https://www.researchgate.net/profile/Sabri-My-Abdelouahed)  
Objective: Binary classification of fruit images (`apple` vs `malay_apple`) using ONLY classical computer vision + machine learning (no deep learning).

##  Participant / Auteur — À propos | About
Nom / Name: Mohamed ZAIM  
Email: mohammed.zaim3@usmba.ac.ma  
Kaggle Username: medzaim  
Kaggle Profil: https://www.kaggle.com/medzaim  
LinkedIn: https://www.linkedin.com/in/mohamed-zaim-a68a602bb/  
Message de participation (FR):
> Ce projet constitue ma participation individuelle à la compétition Fruit Vision FSDM 2025–2026. J'adopte une approche strictement sans deep learning, fondée sur des descripteurs classiques (couleur, texture, HOG, SIFT) et sur un rééchantillonnage adaptatif des exemples difficiles afin de renforcer la capacité de généralisation du modèle. Le journal d'expériences trace l'évolution de mes essais et des performances.

Participation note (EN):
> This project is my individual entry in the Fruit Vision FSDM 2025–2026 competition. It uses a strictly non–deep-learning approach based on classical descriptors (color, texture, HOG, SIFT) and adaptive re-weighting of hard examples to strengthen the model's generalization. The experiment log tracks the progression of trials and performance.


---
## 1. Overview / Vue d'ensemble
This repository implements a feature-based pipeline:
1. Load images from `train/`, `val/`, `test/` folders.
2. Extract multiple hand-crafted features (color, texture, HOG, SIFT aggregated stats, etc.).
3. Standardize features.
4. Train classical ML models (SVM, RandomForest, etc.).
5. Hard sample mining (iterative reweighting) to focus on misclassified / low-confidence samples.
6. Evaluate and submit predictions to Kaggle.

Aucune couche de deep learning n'est utilisée. Tout repose sur des descripteurs classiques.

---
## 2. Folder Structure / Structure des dossiers
```
Fruit_dataset_2 classes/
  train/
    apple/
    malay_apple/
  val/
    apple/
    malay_apple/
  test/            # images non étiquetées pour soumission Kaggle
  startnotebook .ipynb
  README.md
```
Note: Spaces in the root folder name are acceptable, but keep consistent paths in scripts.

---
## 3. Installation / Installation
Use Python ≥ 3.10. On Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install numpy opencv-python scikit-learn scikit-image Pillow tqdm matplotlib seaborn pandas scipy
```
To export environment (optional):
```powershell
pip freeze > requirements.txt
```

---
## 4. Feature Extraction / Extraction de caractéristiques
We rely on fixed-length vectors from each extractor. Combine them horizontally (concatenate columns). Each function must always return a 1D array of constant length.

### 4.1 Utility
```python
def normalize_features(vec):
    vec = np.asarray(vec, dtype=np.float32)
    m, s = vec.mean(), vec.std()
    return (vec - m) / s if s > 1e-8 else vec - m
```
### 4.2 Color (HSV mean + std)
```python
import cv2, numpy as np

def extract_color_features(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    means = hsv.mean(axis=(0,1))
    stds  = hsv.std(axis=(0,1))
    feats = np.concatenate([means, stds])  # length 6
    return normalize_features(feats)
```
### 4.3 Texture (GLCM)
```python
from skimage.feature import graycomatrix, graycoprops

def extract_texture_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))
    glcm = graycomatrix(gray, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
    feats = [
        graycoprops(glcm, 'contrast')[0,0],
        graycoprops(glcm, 'dissimilarity')[0,0],
        graycoprops(glcm, 'homogeneity')[0,0],
        graycoprops(glcm, 'energy')[0,0],
        graycoprops(glcm, 'correlation')[0,0],
        graycoprops(glcm, 'ASM')[0,0]
    ]  # length 6
    return normalize_features(feats)
```
### 4.4 HOG
```python
from skimage.feature import hog

def extract_hog_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128,128))
    feats = hog(gray, pixels_per_cell=(8,8), cells_per_block=(2,2), orientations=9, block_norm='L2-Hys')
    return normalize_features(feats)  # fixed length depending on params
```
### 4.5 SIFT Aggregated Stats (NO deep learning)
```python
def extract_sift_features(image, max_keypoints=256):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()  # requires opencv-contrib-python
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(desc) == 0:
        # fallback zero vector (match chosen length of stats)
        return np.zeros(10, dtype=np.float32)
    if len(desc) > max_keypoints:
        desc = desc[:max_keypoints]
    # stats
    mu = desc.mean(axis=0)
    sd = desc.std(axis=0)
    # reduce dimension: take first 4 of mean + first 4 of std + counts
    feats = np.concatenate([
        mu[:4], sd[:4], [len(kps), desc.var()]
    ])  # length 10
    return normalize_features(feats)
```
### 4.6 Building the Feature Matrix
```python
EXTRACTORS = [extract_color_features, extract_texture_features, extract_hog_features, extract_sift_features]

feature_blocks = []
for func in EXTRACTORS:
    block = []
    for path in train_image_paths:  # list of file paths
        img = cv2.imread(path)
        feats = func(img)
        block.append(feats)
    block = np.array(block, dtype=np.float32)
    feature_blocks.append(block)

X_train = np.concatenate(feature_blocks, axis=1)
```
Ensure validation and test sets repeat the identical order of extractors for consistent columns.

---
## 5. Correlation With Target / Corrélation
Use point-biserial correlation to rank features.
```python
import pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from scipy.stats import pointbiserialr

def compute_feature_target_correlation(X, y, feature_names=None, plot=True):
    X = np.asarray(X); y = np.asarray(y)
    if feature_names is None:
        feature_names = [f'f{i}' for i in range(X.shape[1])]
    rows=[]
    for i,name in enumerate(feature_names):
        r,p = pointbiserialr(y, X[:,i])
        rows.append((name,r,p))
    df = pd.DataFrame(rows, columns=['feature','correlation','p_value'])
    if plot:
        plt.figure(figsize=(min(14,0.4*len(rows)),4))
        sns.barplot(data=df.sort_values('correlation', ascending=False), x='feature', y='correlation')
        plt.xticks(rotation=90); plt.tight_layout(); plt.show()
    return df
```
Select top-N features to reduce noise:
```python
corr_df = compute_feature_target_correlation(X_train, y_train)
keep = corr_df.nlargest(50, 'correlation')['feature']
indices = [int(f[1:]) for f in keep]
X_train_sel = X_train[:, indices]; X_val_sel = X_val[:, indices]; X_test_sel = X_test[:, indices]
```

---
## 6. Scaling / Normalisation
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_sel)
X_val_scaled   = scaler.transform(X_val_sel)
X_test_scaled  = scaler.transform(X_test_sel)
```
Guard against empty arrays:
```python
assert X_train_scaled.ndim == 2 and X_train_scaled.shape[0] > 0
```

---
## 7. Hard Sample Mining / Rééchantillonnage adaptatif
Iteratively reweight difficult samples to improve focus.
```python
from sklearn.metrics import accuracy_score

def train_with_hard_mining(make_estimator, X_train, y_train, X_val=None, y_val=None,
                           rounds=6, gamma=2.5, beta=0.8, min_weight=1e-6, early_stop_patience=3):
    n = len(X_train); w = np.ones(n)/n
    best_model, best_val = None, -1; history=[]; no_improve=0
    for r in range(1, rounds+1):
        model = make_estimator()
        try: model.fit(X_train, y_train, sample_weight=w)
        except TypeError: model.fit(X_train, y_train)
        y_pred = model.predict(X_train)
        tr_acc = accuracy_score(y_train, y_pred)
        val_acc = None
        if X_val is not None:
            val_acc = accuracy_score(y_val, model.predict(X_val))
            if val_acc > best_val: best_val, best_model, no_improve = val_acc, model, 0
            else: no_improve += 1
        else: best_model = model
        if hasattr(model, 'predict_proba'):
            p_true = model.predict_proba(X_train)[np.arange(n), y_train]
            mult = 1 + beta*(1 - p_true); mult = np.clip(mult, 1.0, gamma)
        else:
            mult = np.where(y_pred != y_train, gamma, 1.0)
        w *= mult; w = np.maximum(w, min_weight); w /= w.sum()
        history.append({'round':r,'train_acc':tr_acc,'val_acc':val_acc})
        print(f"[Round {r}] train_acc={tr_acc:.4f}" + (f" | val_acc={val_acc:.4f}" if val_acc is not None else ''))
        if early_stop_patience and no_improve >= early_stop_patience: break
    return best_model, history, w
```
Usage examples:
```python
from sklearn.svm import SVC
make_svc = lambda: SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
svc_model, svc_hist, svc_w = train_with_hard_mining(make_svc, X_train_scaled, y_train, X_val_scaled, y_val, rounds=10)

from sklearn.ensemble import RandomForestClassifier
make_rf = lambda: RandomForestClassifier(n_estimators=400, max_depth=None, random_state=42, n_jobs=-1)
rf_model, rf_hist, rf_w = train_with_hard_mining(make_rf, X_train_scaled, y_train, X_val_scaled, y_val, rounds=6)
```
If later rounds collapse to ~50% accuracy (random guessing), reduce `gamma`, reduce number of rounds, or apply feature selection.

---
## 8. Additional Classical Models
- `GradientBoostingClassifier`
- `ExtraTreesClassifier`
- `LogisticRegression` (after PCA)
- `VotingClassifier` (soft voting among SVC, RF, GB)

Example Voting:
```python
from sklearn.ensemble import VotingClassifier, GradientBoostingClassifier
voter = VotingClassifier(estimators=[
    ('svc', make_svc()),
    ('rf', make_rf()),
    ('gb', GradientBoostingClassifier(random_state=42))
], voting='soft')
voter.fit(X_train_scaled, y_train)
val_acc = accuracy_score(y_val, voter.predict(X_val_scaled))
print('Voting val_acc:', val_acc)
```

---
## 9. Submission / Soumission Kaggle
```python
import pandas as pd
# test_preds: predicted numeric labels (0/1)
# test_filenames: list of file names
mapping = {0:'apple', 1:'malay_apple'}
submission = pd.DataFrame({
  'id': test_filenames,
  'class': [mapping[p] for p in test_preds]
})
submission.to_csv('submission.csv', index=False)
print('Saved submission.csv')
```
Upload `submission.csv` to Kaggle competition page.

---
## 10. Common Errors / Erreurs Courantes
| Problem | Cause | Fix |
|---------|-------|-----|
| `ValueError: Expected 2D array, got 1D array instead: array=[]` | Empty features (no images read or extractor returned variable length) | Verify folder paths, ensure each extractor returns fixed length, print shapes. |
| All accuracies ~0.5 | Non-discriminative features or label mismatch | Add texture/HOG/SIFT, verify label encoding (0/1), check class balance. |
| SIFT returns None | No keypoints detected (uniform image) | Fallback zero vector already implemented. |
| Scaling mismatch | Fitted scaler on val/test | Fit only on train, transform val/test. |

Debug checklist:
- `print(len(train_image_paths), len(val_image_paths), len(test_image_paths))`
- `print(X_train.shape, X_val.shape, X_test.shape)`
- `assert not np.isnan(X_train).any()`

---
## 11. Improving Accuracy / Améliorations
1. Add HSV histograms (e.g. 16 bins per channel).  
2. PCA dimensionality reduction before SVM (`n_components=0.95`).  
3. Class balancing (if imbalance) via class weights or simple oversampling.  
4. Data augmentation (flip, rotation) – classical transforms only.  
5. Remove outliers (extremely dark/bright images) after inspecting brightness distribution.  
6. Hyperparameter tuning (GridSearchCV) for `C`, `gamma`, `n_estimators`, `max_depth`.  
7. Stacking: meta-classifier (LogisticRegression) on probability outputs.

---
## 12. Quick Start / Démarrage rapide
```python
# 1. Collect paths
train_image_paths, y_train = ... # load file paths + labels
val_image_paths, y_val = ...
# 2. Extract features
blocks_train = []
for f in [extract_color_features, extract_texture_features, extract_hog_features, extract_sift_features]:
    feats = [f(cv2.imread(p)) for p in train_image_paths]
    blocks_train.append(np.array(feats))
X_train = np.concatenate(blocks_train, axis=1)
# 3. Same for validation
blocks_val = []
for f in [extract_color_features, extract_texture_features, extract_hog_features, extract_sift_features]:
    feats = [f(cv2.imread(p)) for p in val_image_paths]
    blocks_val.append(np.array(feats))
X_val = np.concatenate(blocks_val, axis=1)
# 4. Scale
scaler = StandardScaler(); X_train_scaled = scaler.fit_transform(X_train); X_val_scaled = scaler.transform(X_val)
# 5. Train SVM
svc = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
svc.fit(X_train_scaled, y_train)
print('Val acc:', accuracy_score(y_val, svc.predict(X_val_scaled)))
```

---
## 13. License / Licence
Code libre d'utilisation pour la compétition FSDM Fruit Vision. Respecter la licence et les conditions du dataset.

---
## 14. Log Template / Modèle de journal
```
Date | Features | Model | Params | Train Acc | Val Acc | Notes
-----|----------|-------|--------|-----------|---------|------
2025-11-23 | color+texture+HOG | SVC | C=10,gamma=scale | 0.98 | 0.74 | baseline
```

### 14.1 Journal d'expériences (à remplir)
Exemple d'entrée:
```
2025-11-24 | +SIFT stats | Voting(SVC+RF+GB) | C=12, n_estimators=400 | 0.99 | 0.76 | légère amélioration
2025-11-25 | top50 corr features | SVC | C=15 | 0.97 | 0.78 | sélection de features efficace
```

Bon courage et bonne participation à la compétition ! / Good luck in the competition!
