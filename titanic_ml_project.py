"""
================================================================================
PROJET MACHINE LEARNING TECHNIQUE - DATASET TITANIC
================================================================================
Auteur: MOUSSA OMAR MERANEH
Encadré par: Pr. Fahd Kalloubi
Module: Machine Learning Technique
Établissement: Faculté des Sciences Marrakech - Université Cadi Ayyad
Année universitaire: 2025-2026
================================================================================
"""

# ============================================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report, silhouette_score, roc_curve)
from scipy.cluster.hierarchy import dendrogram, linkage
import mlflow
import mlflow.sklearn
import warnings
import os
from pathlib import Path
warnings.filterwarnings('ignore')

# Configuration pour les graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Création du dossier outputs (compatible Windows/Linux/Mac)
OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 80)
print("PROJET MACHINE LEARNING - TITANIC DATASET")
print("=" * 80)
print("\n✓ Toutes les bibliothèques ont été importées avec succès!\n")


# ============================================================================
# 2. CHARGEMENT ET EXPLORATION DES DONNÉES
# ============================================================================

def load_data():
    """Charge le dataset Titanic depuis le fichier CSV"""
    print("\n" + "=" * 80)
    print("2. CHARGEMENT DES DONNÉES")
    print("=" * 80)
    
    # Télécharger le dataset depuis Kaggle ou utiliser un fichier local
    # Pour cet exemple, nous créons un dataset de démonstration
    # Dans votre cas, utilisez: df = pd.read_csv('train.csv')
    
    try:
        df = pd.read_csv('train.csv')
        print("✓ Dataset chargé depuis 'train.csv'")
    except FileNotFoundError:
        print("⚠ Fichier 'train.csv' non trouvé. Création d'un dataset de démonstration...")
        print("⚠ Veuillez télécharger le dataset Titanic depuis Kaggle:")
        print("   https://www.kaggle.com/c/titanic/data")
        
        # Dataset de démonstration (à remplacer par le vrai dataset)
        np.random.seed(42)
        n_samples = 891
        df = pd.DataFrame({
            'PassengerId': range(1, n_samples + 1),
            'Survived': np.random.choice([0, 1], n_samples, p=[0.62, 0.38]),
            'Pclass': np.random.choice([1, 2, 3], n_samples, p=[0.24, 0.21, 0.55]),
            'Name': [f'Passenger_{i}' for i in range(n_samples)],
            'Sex': np.random.choice(['male', 'female'], n_samples, p=[0.65, 0.35]),
            'Age': np.random.normal(30, 14, n_samples),
            'SibSp': np.random.choice([0, 1, 2, 3], n_samples, p=[0.68, 0.23, 0.06, 0.03]),
            'Parch': np.random.choice([0, 1, 2], n_samples, p=[0.76, 0.13, 0.11]),
            'Ticket': [f'TICKET_{i}' for i in range(n_samples)],
            'Fare': np.random.exponential(32, n_samples),
            'Cabin': [f'C{i}' if np.random.random() > 0.77 else np.nan for i in range(n_samples)],
            'Embarked': np.random.choice(['S', 'C', 'Q'], n_samples, p=[0.72, 0.19, 0.09])
        })
        # Introduire des valeurs manquantes
        df.loc[np.random.choice(df.index, 177, replace=False), 'Age'] = np.nan
        df.loc[np.random.choice(df.index, 2, replace=False), 'Embarked'] = np.nan
    
    print(f"\n📊 Dimensions du dataset: {df.shape[0]} lignes × {df.shape[1]} colonnes")
    print("\n📋 Aperçu des données:")
    print(df.head())
    
    print("\n📈 Informations sur les colonnes:")
    print(df.info())
    
    print("\n📊 Statistiques descriptives:")
    print(df.describe())
    
    return df


def analyze_missing_values(df):
    """Analyse les valeurs manquantes"""
    print("\n" + "=" * 80)
    print("3. ANALYSE DES VALEURS MANQUANTES")
    print("=" * 80)
    
    missing = df.isnull().sum()
    missing_percent = 100 * missing / len(df)
    missing_table = pd.DataFrame({
        'Valeurs manquantes': missing,
        'Pourcentage (%)': missing_percent
    })
    missing_table = missing_table[missing_table['Valeurs manquantes'] > 0].sort_values(
        'Valeurs manquantes', ascending=False
    )
    
    if len(missing_table) > 0:
        print("\n⚠ Colonnes avec valeurs manquantes:")
        print(missing_table)
    else:
        print("\n✓ Aucune valeur manquante détectée!")
    
    return missing_table


# ============================================================================
# 4. PRÉTRAITEMENT DES DONNÉES
# ============================================================================

def preprocess_data(df):
    """Prétraite les données: imputation, encodage, normalisation"""
    print("\n" + "=" * 80)
    print("4. PRÉTRAITEMENT DES DONNÉES")
    print("=" * 80)
    
    # Copie pour ne pas modifier l'original
    df_processed = df.copy()
    
    # 4.1 Sélection des features pertinentes
    print("\n4.1 Sélection des features...")
    features_to_keep = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    target = 'Survived'
    
    df_processed = df_processed[features_to_keep + [target]]
    print(f"✓ Features sélectionnées: {features_to_keep}")
    
    # 4.2 Traitement des valeurs manquantes
    print("\n4.2 Imputation des valeurs manquantes...")
    
    # Imputation de l'âge par la médiane
    if df_processed['Age'].isnull().sum() > 0:
        age_imputer = SimpleImputer(strategy='median')
        df_processed['Age'] = age_imputer.fit_transform(df_processed[['Age']])
        print("  ✓ Age: imputé avec la médiane")
    
    # Imputation de Fare par la médiane
    if df_processed['Fare'].isnull().sum() > 0:
        fare_imputer = SimpleImputer(strategy='median')
        df_processed['Fare'] = fare_imputer.fit_transform(df_processed[['Fare']])
        print("  ✓ Fare: imputé avec la médiane")
    
    # Imputation de Embarked par le mode
    if df_processed['Embarked'].isnull().sum() > 0:
        embarked_imputer = SimpleImputer(strategy='most_frequent')
        df_processed['Embarked'] = embarked_imputer.fit_transform(
            df_processed[['Embarked']]
        ).ravel()
        print("  ✓ Embarked: imputé avec le mode")
    
    # 4.3 Encodage des variables catégorielles
    print("\n4.3 Encodage des variables catégorielles...")
    
    # Encodage de Sex
    le_sex = LabelEncoder()
    df_processed['Sex'] = le_sex.fit_transform(df_processed['Sex'])
    print(f"  ✓ Sex encodé: {dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_)))}")
    
    # Encodage de Embarked
    le_embarked = LabelEncoder()
    df_processed['Embarked'] = le_embarked.fit_transform(df_processed['Embarked'])
    print(f"  ✓ Embarked encodé: {dict(zip(le_embarked.classes_, le_embarked.transform(le_embarked.classes_)))}")
    
    # 4.4 Séparation features/target
    print("\n4.4 Séparation features/target...")
    X = df_processed.drop('Survived', axis=1)
    y = df_processed['Survived']
    
    print(f"  ✓ X shape: {X.shape}")
    print(f"  ✓ y shape: {y.shape}")
    print(f"  ✓ Distribution de la classe cible:")
    print(f"     - Classe 0 (Non survécu): {(y == 0).sum()} ({100 * (y == 0).sum() / len(y):.1f}%)")
    print(f"     - Classe 1 (Survécu): {(y == 1).sum()} ({100 * (y == 1).sum() / len(y):.1f}%)")
    
    # 4.5 Division train/test
    print("\n4.5 Division train/test (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  ✓ Train set: {X_train.shape[0]} échantillons")
    print(f"  ✓ Test set: {X_test.shape[0]} échantillons")
    
    # 4.6 Normalisation
    print("\n4.6 Normalisation (StandardScaler)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("  ✓ Données normalisées (moyenne=0, écart-type=1)")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test, scaler, X.columns


# ============================================================================
# 5. RÉDUCTION DE DIMENSION
# ============================================================================

def apply_pca(X_train, X_test, n_components=2):
    """Applique PCA pour la réduction de dimension"""
    print("\n" + "=" * 80)
    print("5.1 RÉDUCTION DE DIMENSION - PCA")
    print("=" * 80)
    
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)
    
    print(f"\n✓ PCA appliquée avec {n_components} composantes")
    print(f"  - Variance expliquée par composante: {explained_variance}")
    print(f"  - Variance cumulée: {cumulative_variance}")
    print(f"  - Variance totale expliquée: {cumulative_variance[-1]:.2%}")
    
    # Visualisation
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.bar(range(1, n_components + 1), explained_variance, alpha=0.7)
    plt.xlabel('Composante Principale')
    plt.ylabel('Variance Expliquée')
    plt.title('Variance Expliquée par Composante (PCA)')
    plt.xticks(range(1, n_components + 1))
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, n_components + 1), cumulative_variance, 'bo-')
    plt.xlabel('Nombre de Composantes')
    plt.ylabel('Variance Cumulée')
    plt.title('Variance Cumulée (PCA)')
    plt.grid(True)
    plt.xticks(range(1, n_components + 1))
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'pca_variance.png', dpi=300, bbox_inches='tight')
    print("\n✓ Graphique sauvegardé: pca_variance.png")
    plt.close()
    
    return X_train_pca, X_test_pca, pca


def apply_tsne(X_train, y_train, n_components=2):
    """Applique t-SNE pour la visualisation"""
    print("\n" + "=" * 80)
    print("5.2 RÉDUCTION DE DIMENSION - t-SNE")
    print("=" * 80)
    
    print("\n⏳ Application de t-SNE (peut prendre quelques secondes)...")
    tsne = TSNE(n_components=n_components, random_state=42, perplexity=30, max_iter=1000)
    X_train_tsne = tsne.fit_transform(X_train)
    
    print("✓ t-SNE appliquée avec succès")
    
    # Visualisation
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_train_tsne[:, 0], X_train_tsne[:, 1], 
                         c=y_train, cmap='coolwarm', alpha=0.6, edgecolors='k', s=50)
    plt.colorbar(scatter, label='Survived (0=Non, 1=Oui)')
    plt.xlabel('Dimension t-SNE 1')
    plt.ylabel('Dimension t-SNE 2')
    plt.title('Visualisation t-SNE du Dataset Titanic')
    plt.grid(True, alpha=0.3)
    plt.savefig(OUTPUT_DIR / 'tsne_visualization.png', dpi=300, bbox_inches='tight')
    print("\n✓ Graphique sauvegardé: tsne_visualization.png")
    plt.close()
    
    return X_train_tsne, tsne


# ============================================================================
# 6. CLUSTERING (APPRENTISSAGE NON SUPERVISÉ)
# ============================================================================

def apply_kmeans(X_train, y_train, n_clusters=2):
    """Applique K-Means clustering"""
    print("\n" + "=" * 80)
    print("6.1 CLUSTERING - K-MEANS")
    print("=" * 80)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_train)
    
    # Métriques
    silhouette_avg = silhouette_score(X_train, clusters)
    inertia = kmeans.inertia_
    
    print(f"\n✓ K-Means appliqué avec {n_clusters} clusters")
    print(f"  - Silhouette Score: {silhouette_avg:.4f}")
    print(f"  - Inertie: {inertia:.2f}")
    
    # Analyse de la distribution des clusters
    print("\n📊 Distribution des clusters:")
    unique, counts = np.unique(clusters, return_counts=True)
    for cluster, count in zip(unique, counts):
        print(f"  - Cluster {cluster}: {count} échantillons ({100*count/len(clusters):.1f}%)")
    
    # Méthode du coude pour déterminer le nombre optimal de clusters
    print("\n⏳ Analyse de la méthode du coude...")
    inertias = []
    silhouette_scores = []
    K_range = range(2, 11)
    
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_train)
        inertias.append(km.inertia_)
        silhouette_scores.append(silhouette_score(X_train, km.labels_))
    
    # Visualisation
    plt.figure(figsize=(14, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(K_range, inertias, 'bo-')
    plt.xlabel('Nombre de Clusters (k)')
    plt.ylabel('Inertie')
    plt.title('Méthode du Coude - K-Means')
    plt.grid(True)
    plt.xticks(K_range)
    
    plt.subplot(1, 2, 2)
    plt.plot(K_range, silhouette_scores, 'ro-')
    plt.xlabel('Nombre de Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Score de Silhouette par Nombre de Clusters')
    plt.grid(True)
    plt.xticks(K_range)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'kmeans_elbow.png', dpi=300, bbox_inches='tight')
    print("✓ Graphique sauvegardé: kmeans_elbow.png")
    plt.close()
    
    return kmeans, clusters


def apply_hierarchical_clustering(X_train, n_clusters=2):
    """Applique le clustering hiérarchique"""
    print("\n" + "=" * 80)
    print("6.2 CLUSTERING - CLUSTERING HIÉRARCHIQUE")
    print("=" * 80)
    
    # Agglomerative Clustering
    agg_clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    clusters = agg_clustering.fit_predict(X_train)
    
    # Métriques
    silhouette_avg = silhouette_score(X_train, clusters)
    
    print(f"\n✓ Clustering hiérarchique appliqué avec {n_clusters} clusters")
    print(f"  - Méthode de liaison: ward")
    print(f"  - Silhouette Score: {silhouette_avg:.4f}")
    
    # Distribution des clusters
    print("\n📊 Distribution des clusters:")
    unique, counts = np.unique(clusters, return_counts=True)
    for cluster, count in zip(unique, counts):
        print(f"  - Cluster {cluster}: {count} échantillons ({100*count/len(clusters):.1f}%)")
    
    # Dendrogramme (sur un échantillon pour la lisibilité)
    print("\n⏳ Génération du dendrogramme...")
    sample_size = min(100, len(X_train))
    sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
    X_sample = X_train[sample_indices]
    
    plt.figure(figsize=(12, 6))
    linkage_matrix = linkage(X_sample, method='ward')
    dendrogram(linkage_matrix)
    plt.xlabel('Indices des Échantillons')
    plt.ylabel('Distance')
    plt.title(f'Dendrogramme - Clustering Hiérarchique (échantillon de {sample_size})')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'hierarchical_dendrogram.png', dpi=300, bbox_inches='tight')
    print("✓ Graphique sauvegardé: hierarchical_dendrogram.png")
    plt.close()
    
    return agg_clustering, clusters


# ============================================================================
# 7. CLASSIFICATION (APPRENTISSAGE SUPERVISÉ)
# ============================================================================

def train_logistic_regression(X_train, y_train, X_test, y_test):
    """Entraîne un modèle de régression logistique"""
    print("\n" + "=" * 80)
    print("7.1 CLASSIFICATION - RÉGRESSION LOGISTIQUE")
    print("=" * 80)
    
    with mlflow.start_run(run_name="Logistic_Regression"):
        # Entraînement
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(X_train, y_train)
        
        # Prédictions
        y_pred_train = lr.predict(X_train)
        y_pred_test = lr.predict(X_test)
        y_pred_proba = lr.predict_proba(X_test)[:, 1]
        
        # Validation croisée
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(lr, X_train, y_train, cv=cv, scoring='accuracy')
        
        # Métriques
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test),
            'recall': recall_score(y_test, y_pred_test),
            'f1_score': f1_score(y_test, y_pred_test),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        # Logging MLflow
        mlflow.log_params({'model': 'LogisticRegression', 'max_iter': 1000})
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        mlflow.sklearn.log_model(lr, "model")
        
        # Affichage
        print("\n✓ Modèle entraîné avec succès!")
        print("\n📊 Métriques de performance:")
        for metric_name, metric_value in metrics.items():
            print(f"  - {metric_name}: {metric_value:.4f}")
        
        print(f"\n📈 Validation croisée (5-fold):")
        print(f"  - Scores: {cv_scores}")
        print(f"  - Moyenne ± Écart-type: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        print("\n📋 Rapport de classification:")
        print(classification_report(y_test, y_pred_test, 
                                   target_names=['Non survécu', 'Survécu']))
    
    return lr, metrics, y_pred_proba


def train_svm(X_train, y_train, X_test, y_test):
    """Entraîne un modèle SVM"""
    print("\n" + "=" * 80)
    print("7.2 CLASSIFICATION - SUPPORT VECTOR MACHINE (SVM)")
    print("=" * 80)
    
    with mlflow.start_run(run_name="SVM"):
        # Entraînement
        svm = SVC(kernel='rbf', random_state=42, probability=True)
        svm.fit(X_train, y_train)
        
        # Prédictions
        y_pred_train = svm.predict(X_train)
        y_pred_test = svm.predict(X_test)
        y_pred_proba = svm.predict_proba(X_test)[:, 1]
        
        # Validation croisée
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(svm, X_train, y_train, cv=cv, scoring='accuracy')
        
        # Métriques
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test),
            'recall': recall_score(y_test, y_pred_test),
            'f1_score': f1_score(y_test, y_pred_test),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        # Logging MLflow
        mlflow.log_params({'model': 'SVM', 'kernel': 'rbf'})
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        mlflow.sklearn.log_model(svm, "model")
        
        # Affichage
        print("\n✓ Modèle entraîné avec succès!")
        print("\n📊 Métriques de performance:")
        for metric_name, metric_value in metrics.items():
            print(f"  - {metric_name}: {metric_value:.4f}")
        
        print(f"\n📈 Validation croisée (5-fold):")
        print(f"  - Scores: {cv_scores}")
        print(f"  - Moyenne ± Écart-type: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        print("\n📋 Rapport de classification:")
        print(classification_report(y_test, y_pred_test, 
                                   target_names=['Non survécu', 'Survécu']))
    
    return svm, metrics, y_pred_proba


def train_random_forest(X_train, y_train, X_test, y_test):
    """Entraîne un modèle Random Forest"""
    print("\n" + "=" * 80)
    print("7.3 CLASSIFICATION - RANDOM FOREST")
    print("=" * 80)
    
    with mlflow.start_run(run_name="Random_Forest"):
        # Entraînement
        rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        rf.fit(X_train, y_train)
        
        # Prédictions
        y_pred_train = rf.predict(X_train)
        y_pred_test = rf.predict(X_test)
        y_pred_proba = rf.predict_proba(X_test)[:, 1]
        
        # Validation croisée
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(rf, X_train, y_train, cv=cv, scoring='accuracy')
        
        # Métriques
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test),
            'recall': recall_score(y_test, y_pred_test),
            'f1_score': f1_score(y_test, y_pred_test),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        # Logging MLflow
        mlflow.log_params({'model': 'RandomForest', 'n_estimators': 100, 'max_depth': 10})
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        mlflow.sklearn.log_model(rf, "model")
        
        # Affichage
        print("\n✓ Modèle entraîné avec succès!")
        print("\n📊 Métriques de performance:")
        for metric_name, metric_value in metrics.items():
            print(f"  - {metric_name}: {metric_value:.4f}")
        
        print(f"\n📈 Validation croisée (5-fold):")
        print(f"  - Scores: {cv_scores}")
        print(f"  - Moyenne ± Écart-type: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        print("\n📋 Rapport de classification:")
        print(classification_report(y_test, y_pred_test, 
                                   target_names=['Non survécu', 'Survécu']))
    
    return rf, metrics, y_pred_proba


def train_gradient_boosting(X_train, y_train, X_test, y_test):
    """Entraîne un modèle Gradient Boosting"""
    print("\n" + "=" * 80)
    print("7.4 CLASSIFICATION - GRADIENT BOOSTING")
    print("=" * 80)
    
    with mlflow.start_run(run_name="Gradient_Boosting"):
        # Entraînement
        gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, 
                                       max_depth=3, random_state=42)
        gb.fit(X_train, y_train)
        
        # Prédictions
        y_pred_train = gb.predict(X_train)
        y_pred_test = gb.predict(X_test)
        y_pred_proba = gb.predict_proba(X_test)[:, 1]
        
        # Validation croisée
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(gb, X_train, y_train, cv=cv, scoring='accuracy')
        
        # Métriques
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test),
            'recall': recall_score(y_test, y_pred_test),
            'f1_score': f1_score(y_test, y_pred_test),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        # Logging MLflow
        mlflow.log_params({'model': 'GradientBoosting', 'n_estimators': 100, 
                          'learning_rate': 0.1, 'max_depth': 3})
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        mlflow.sklearn.log_model(gb, "model")
        
        # Affichage
        print("\n✓ Modèle entraîné avec succès!")
        print("\n📊 Métriques de performance:")
        for metric_name, metric_value in metrics.items():
            print(f"  - {metric_name}: {metric_value:.4f}")
        
        print(f"\n📈 Validation croisée (5-fold):")
        print(f"  - Scores: {cv_scores}")
        print(f"  - Moyenne ± Écart-type: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        print("\n📋 Rapport de classification:")
        print(classification_report(y_test, y_pred_test, 
                                   target_names=['Non survécu', 'Survécu']))
    
    return gb, metrics, y_pred_proba


# ============================================================================
# 8. COMPARAISON DES MODÈLES
# ============================================================================

def compare_models(all_metrics, all_probas, y_test):
    """Compare les performances de tous les modèles"""
    print("\n" + "=" * 80)
    print("8. COMPARAISON DES MODÈLES")
    print("=" * 80)
    
    # Tableau comparatif
    comparison_df = pd.DataFrame(all_metrics).T
    comparison_df = comparison_df[['test_accuracy', 'precision', 'recall', 
                                   'f1_score', 'roc_auc', 'cv_mean', 'cv_std']]
    
    print("\n📊 Tableau comparatif des performances:")
    print(comparison_df.round(4))
    
    # Meilleur modèle
    best_model = comparison_df['test_accuracy'].idxmax()
    print(f"\n🏆 Meilleur modèle (Accuracy): {best_model}")
    print(f"   Accuracy: {comparison_df.loc[best_model, 'test_accuracy']:.4f}")
    
    # Visualisation comparative
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Accuracy
    ax1 = axes[0, 0]
    comparison_df['test_accuracy'].plot(kind='bar', ax=ax1, color='skyblue', edgecolor='black')
    ax1.set_title('Accuracy par Modèle', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy')
    ax1.set_ylim([0, 1])
    ax1.grid(axis='y', alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Precision, Recall, F1-Score
    ax2 = axes[0, 1]
    comparison_df[['precision', 'recall', 'f1_score']].plot(kind='bar', ax=ax2, 
                                                             edgecolor='black')
    ax2.set_title('Precision, Recall, F1-Score par Modèle', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Score')
    ax2.set_ylim([0, 1])
    ax2.legend(loc='lower right')
    ax2.grid(axis='y', alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. AUC-ROC
    ax3 = axes[1, 0]
    comparison_df['roc_auc'].plot(kind='bar', ax=ax3, color='coral', edgecolor='black')
    ax3.set_title('AUC-ROC par Modèle', fontsize=14, fontweight='bold')
    ax3.set_ylabel('AUC-ROC')
    ax3.set_ylim([0, 1])
    ax3.grid(axis='y', alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Courbes ROC
    ax4 = axes[1, 1]
    for model_name, y_proba in all_probas.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = roc_auc_score(y_test, y_proba)
        ax4.plot(fpr, tpr, label=f'{model_name} (AUC={auc_score:.3f})', linewidth=2)
    
    ax4.plot([0, 1], [0, 1], 'k--', label='Chance (AUC=0.5)', linewidth=2)
    ax4.set_title('Courbes ROC - Comparaison des Modèles', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Taux de Faux Positifs')
    ax4.set_ylabel('Taux de Vrais Positifs')
    ax4.legend(loc='lower right')
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'models_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Graphique sauvegardé: models_comparison.png")
    plt.close()
    
    # Sauvegarde du tableau comparatif
    comparison_df.to_csv(OUTPUT_DIR / 'models_comparison.csv')
    print("✓ Tableau comparatif sauvegardé: models_comparison.csv")
    
    return comparison_df, best_model


# ============================================================================
# 9. VISUALISATIONS SUPPLÉMENTAIRES
# ============================================================================

def create_confusion_matrices(models, X_test, y_test):
    """Crée les matrices de confusion pour tous les modèles"""
    print("\n" + "=" * 80)
    print("9. MATRICES DE CONFUSION")
    print("=" * 80)
    
    n_models = len(models)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.ravel()
    
    for idx, (model_name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        # Normalisation
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Plot
        ax = axes[idx]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
                   cbar=True, square=True, linewidths=1, linecolor='black')
        ax.set_title(f'Matrice de Confusion - {model_name}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Vraie Classe')
        ax.set_xlabel('Classe Prédite')
        ax.set_xticklabels(['Non survécu', 'Survécu'])
        ax.set_yticklabels(['Non survécu', 'Survécu'])
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("\n✓ Graphique sauvegardé: confusion_matrices.png")
    plt.close()


def visualize_feature_importance(rf_model, gb_model, feature_names):
    """Visualise l'importance des features pour Random Forest et Gradient Boosting"""
    print("\n" + "=" * 80)
    print("10. IMPORTANCE DES FEATURES")
    print("=" * 80)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Random Forest
    rf_importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)
    rf_importances.plot(kind='barh', ax=axes[0], color='forestgreen', edgecolor='black')
    axes[0].set_title('Importance des Features - Random Forest', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Importance')
    axes[0].invert_yaxis()
    axes[0].grid(axis='x', alpha=0.3)
    
    # Gradient Boosting
    gb_importances = pd.Series(gb_model.feature_importances_, index=feature_names).sort_values(ascending=False)
    gb_importances.plot(kind='barh', ax=axes[1], color='coral', edgecolor='black')
    axes[1].set_title('Importance des Features - Gradient Boosting', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Importance')
    axes[1].invert_yaxis()
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'feature_importance.png', dpi=300, bbox_inches='tight')
    print("\n✓ Graphique sauvegardé: feature_importance.png")
    plt.close()
    
    print("\n📊 Top 3 features les plus importantes:")
    print("\nRandom Forest:")
    for i, (feat, imp) in enumerate(rf_importances.head(3).items(), 1):
        print(f"  {i}. {feat}: {imp:.4f}")
    
    print("\nGradient Boosting:")
    for i, (feat, imp) in enumerate(gb_importances.head(3).items(), 1):
        print(f"  {i}. {feat}: {imp:.4f}")


# ============================================================================
# 10. FONCTION PRINCIPALE
# ============================================================================

def main():
    """Fonction principale qui orchestre tout le pipeline"""
    
    # Configuration MLflow
    mlflow.set_experiment("Titanic_ML_Project")
    print("✓ Expérience MLflow configurée: Titanic_ML_Project")
    
    # Étape 1: Chargement des données
    df = load_data()
    
    # Étape 2: Analyse des valeurs manquantes
    missing_analysis = analyze_missing_values(df)
    
    # Étape 3: Prétraitement
    X_train_scaled, X_test_scaled, y_train, y_test, X_train_raw, X_test_raw, scaler, feature_names = preprocess_data(df)
    
    # Étape 4: Réduction de dimension
    X_train_pca, X_test_pca, pca = apply_pca(X_train_scaled, X_test_scaled, n_components=2)
    X_train_tsne, tsne = apply_tsne(X_train_scaled, y_train, n_components=2)
    
    # Étape 5: Clustering
    kmeans, kmeans_clusters = apply_kmeans(X_train_scaled, y_train, n_clusters=2)
    hierarchical, hier_clusters = apply_hierarchical_clustering(X_train_scaled, n_clusters=2)
    
    # Étape 6: Classification
    print("\n" + "=" * 80)
    print("DÉBUT DE L'ENTRAÎNEMENT DES MODÈLES DE CLASSIFICATION")
    print("=" * 80)
    
    lr_model, lr_metrics, lr_proba = train_logistic_regression(X_train_scaled, y_train, X_test_scaled, y_test)
    svm_model, svm_metrics, svm_proba = train_svm(X_train_scaled, y_train, X_test_scaled, y_test)
    rf_model, rf_metrics, rf_proba = train_random_forest(X_train_scaled, y_train, X_test_scaled, y_test)
    gb_model, gb_metrics, gb_proba = train_gradient_boosting(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Étape 7: Comparaison des modèles
    all_metrics = {
        'Logistic Regression': lr_metrics,
        'SVM': svm_metrics,
        'Random Forest': rf_metrics,
        'Gradient Boosting': gb_metrics
    }
    
    all_probas = {
        'Logistic Regression': lr_proba,
        'SVM': svm_proba,
        'Random Forest': rf_proba,
        'Gradient Boosting': gb_proba
    }
    
    comparison_df, best_model = compare_models(all_metrics, all_probas, y_test)
    
    # Étape 8: Visualisations supplémentaires
    models_dict = {
        'Logistic Regression': lr_model,
        'SVM': svm_model,
        'Random Forest': rf_model,
        'Gradient Boosting': gb_model
    }
    
    create_confusion_matrices(models_dict, X_test_scaled, y_test)
    visualize_feature_importance(rf_model, gb_model, feature_names)
    
    # Résumé final
    print("\n" + "=" * 80)
    print("RÉSUMÉ DU PROJET")
    print("=" * 80)
    
    print(f"\n✓ Dataset: Titanic - {len(df)} échantillons")
    print(f"✓ Features utilisées: {len(feature_names)}")
    print(f"✓ Algorithmes de réduction de dimension: PCA, t-SNE")
    print(f"✓ Algorithmes de clustering: K-Means, Clustering Hiérarchique")
    print(f"✓ Algorithmes de classification: 4 modèles entraînés")
    print(f"\n🏆 Meilleur modèle: {best_model}")
    print(f"   - Accuracy: {comparison_df.loc[best_model, 'test_accuracy']:.4f}")
    print(f"   - F1-Score: {comparison_df.loc[best_model, 'f1_score']:.4f}")
    print(f"   - AUC-ROC: {comparison_df.loc[best_model, 'roc_auc']:.4f}")
    
    print("\n📁 Fichiers générés:")
    print("   - pca_variance.png")
    print("   - tsne_visualization.png")
    print("   - kmeans_elbow.png")
    print("   - hierarchical_dendrogram.png")
    print("   - models_comparison.png")
    print("   - models_comparison.csv")
    print("   - confusion_matrices.png")
    print("   - feature_importance.png")
    
    print("\n📊 Expériences MLflow enregistrées dans le dossier: mlruns/")
    print("   Pour visualiser: mlflow ui")
    
    print("\n" + "=" * 80)
    print("PROJET TERMINÉ AVEC SUCCÈS! 🎉")
    print("=" * 80)


# ============================================================================
# EXÉCUTION DU PROGRAMME
# ============================================================================

if __name__ == "__main__":
    main()