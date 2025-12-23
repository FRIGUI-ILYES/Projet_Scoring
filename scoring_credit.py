# Projet de Scoring de Crédit
# Analyse du risque de défaut

# 1. Import des bibliothèques nécessaires
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE

# Configuration du style des graphiques
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# 2. Chargement des données
df = pd.read_csv('Base/base_SNI.csv')

print("=" * 80)
print("CHARGEMENT DES DONNÉES")
print("=" * 80)
print(f"Dimensions du dataset : {df.shape[0]} lignes x {df.shape[1]} colonnes")
print("\nAperçu des données :")
print(df.head())
print("\nTypes de données :")
print(df.dtypes)

# 3. Création de la variable cible flag_défaut
df['flag_défaut'] = (df['DPD 12M'] >= 90).astype(int)

print("\n" + "=" * 80)
print("CRÉATION DE LA VARIABLE CIBLE")
print("=" * 80)
print("Variable cible créée : flag_défaut = 1 si DPD 12M >= 90, sinon 0")

# 4. Distribution de la variable cible
print("\n" + "=" * 80)
print("DISTRIBUTION DE LA VARIABLE CIBLE")
print("=" * 80)

distribution = df['flag_défaut'].value_counts().sort_index()
distribution_pct = df['flag_défaut'].value_counts(normalize=True).sort_index() * 100

print("\nNombre d'observations par classe :")
for val in distribution.index:
    print(f"  flag_défaut = {val} : {distribution[val]:>6} observations ({distribution_pct[val]:>6.2f}%)")

print(f"\nTaux de défaut : {distribution_pct[1]:.2f}%")

# 5. Analyse des valeurs manquantes
print("\n" + "=" * 80)
print("ANALYSE DES VALEURS MANQUANTES")
print("=" * 80)

missing_values = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Colonnes': missing_values.index,
    'Valeurs_manquantes': missing_values.values,
    'Pourcentage': missing_pct.values
})
missing_df = missing_df[missing_df['Valeurs_manquantes'] > 0].sort_values('Valeurs_manquantes', ascending=False)

if len(missing_df) > 0:
    print("\nColonnes avec valeurs manquantes :")
    print(missing_df.to_string(index=False))
else:
    print("\nAucune valeur manquante détectée dans le dataset.")

# Génération du heatmap des valeurs manquantes
plt.figure(figsize=(14, 8))
missing_matrix = df.isnull().astype(int)

if missing_matrix.sum().sum() > 0:
    sns.heatmap(missing_matrix, cbar=True, cmap='YlOrRd', yticklabels=False)
    plt.title('Matrice des Valeurs Manquantes\n(Jaune = Présent, Rouge = Manquant)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Variables', fontsize=12, fontweight='bold')
    plt.ylabel('Observations', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('images/01_missing_values.png', dpi=300, bbox_inches='tight')
    print("\n✓ Heatmap sauvegardé : images/01_missing_values.png")
else:
    # Si pas de valeurs manquantes, créer un graphique informatif
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.text(0.5, 0.5, 'Aucune valeur manquante détectée\ndans le dataset', 
            horizontalalignment='center', verticalalignment='center',
            fontsize=16, fontweight='bold', color='green')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    plt.title('Analyse des Valeurs Manquantes', fontsize=14, fontweight='bold', pad=20)
    plt.savefig('images/01_missing_values.png', dpi=300, bbox_inches='tight')
    print("\n✓ Graphique sauvegardé : images/01_missing_values.png")

plt.close()

# Visualisation de la distribution de la variable cible
print("\n" + "=" * 80)
print("VISUALISATION DE LA VARIABLE CIBLE")
print("=" * 80)

plt.figure(figsize=(10, 6))
ax = sns.countplot(x='flag_défaut', data=df, palette='Set2', hue='flag_défaut', legend=False)

plt.title('Distribution de la Variable Cible (Défaut)', 
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('Flag Défaut', fontsize=12, fontweight='bold')
plt.ylabel('Nombre d\'observations', fontsize=12, fontweight='bold')
plt.xticks([0, 1], ['Pas de Défaut (0)', 'Défaut (1)'])

# Ajout des pourcentages au-dessus de chaque barre
total = len(df)
for p in ax.patches:
    height = p.get_height()
    percentage = (height / total) * 100
    ax.text(p.get_x() + p.get_width() / 2., height + 50,
            f'{int(height):,}\n({percentage:.2f}%)',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('images/01b_target_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Graphique sauvegardé : images/01b_target_distribution.png")
plt.close()

print("\n" + "=" * 80)
print("ÉTAPE 1 TERMINÉE")
print("=" * 80)

# ================================================================================
# ÉTAPE 2 : NETTOYAGE ET PRÉPARATION DES DONNÉES
# ================================================================================

# 1. Suppression des doublons
print("\n" + "=" * 80)
print("SUPPRESSION DES DOUBLONS")
print("=" * 80)

initial_rows = len(df)
print(f"Nombre de lignes avant suppression : {initial_rows}")

# Vérifier les doublons sur id_tiers
duplicates_id = df.duplicated(subset=['id_tiers'], keep='first').sum()
print(f"Doublons détectés sur 'id_tiers' : {duplicates_id}")

# Suppression des doublons (garde la première occurrence)
df = df.drop_duplicates(subset=['id_tiers'], keep='first')

final_rows = len(df)
removed_rows = initial_rows - final_rows
print(f"Nombre de lignes après suppression : {final_rows}")
print(f"Lignes supprimées : {removed_rows}")

# 2. Séparation des variables numériques et catégorielles
print("\n" + "=" * 80)
print("SÉPARATION DES VARIABLES")
print("=" * 80)

# Exclure les colonnes identifiantes et la variable cible
exclude_cols = ['id_tiers', 'code_client', 'flag_défaut', 'DPD 12M', 'date OBSERVATION', 'Date_naissance']

# Variables numériques
num_cols = [col for col in df.select_dtypes(include=[np.number]).columns 
            if col not in exclude_cols]

# Variables catégorielles
cat_cols = [col for col in df.select_dtypes(include=['object']).columns 
            if col not in exclude_cols]

print(f"\nNombre de variables numériques : {len(num_cols)}")
print(f"Variables numériques : {num_cols}")

print(f"\nNombre de variables catégorielles : {len(cat_cols)}")
print(f"Variables catégorielles : {cat_cols}")

# 3. Imputation des valeurs manquantes
print("\n" + "=" * 80)
print("IMPUTATION DES VALEURS MANQUANTES")
print("=" * 80)

# Comptage des valeurs manquantes avant imputation
missing_before = df[num_cols + cat_cols].isnull().sum().sum()
print(f"Valeurs manquantes totales avant imputation : {missing_before}")

# Imputation des variables numériques avec la médiane
print("\nImputation des variables numériques (médiane) :")
for col in num_cols:
    missing_count = df[col].isnull().sum()
    if missing_count > 0:
        median_value = df[col].median()
        df[col].fillna(median_value, inplace=True)
        print(f"  - {col}: {missing_count} valeurs imputées (médiane = {median_value:.2f})")

# Imputation des variables catégorielles avec le mode
print("\nImputation des variables catégorielles (mode) :")
for col in cat_cols:
    missing_count = df[col].isnull().sum()
    if missing_count > 0:
        mode_value = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
        df[col].fillna(mode_value, inplace=True)
        print(f"  - {col}: {missing_count} valeurs imputées (mode = '{mode_value}')")

# Comptage des valeurs manquantes après imputation
missing_after = df[num_cols + cat_cols].isnull().sum().sum()
print(f"\nValeurs manquantes totales après imputation : {missing_after}")

# Vérification finale des types de données
print("\n" + "=" * 80)
print("VÉRIFICATION DES TYPES APRÈS TRAITEMENT")
print("=" * 80)

print("\nTypes des variables numériques :")
for col in num_cols:
    print(f"  - {col}: {df[col].dtype}")

print("\nTypes des variables catégorielles :")
for col in cat_cols:
    print(f"  - {col}: {df[col].dtype}")

print("\n" + "=" * 80)
print("ÉTAPE 2 TERMINÉE")
print("=" * 80)
print(f"\nDataset final : {df.shape[0]} lignes x {df.shape[1]} colonnes")
print(f"Variables numériques : {len(num_cols)}")
print(f"Variables catégorielles : {len(cat_cols)}")
print(f"Valeurs manquantes restantes : {df.isnull().sum().sum()}")

# ================================================================================
# ÉTAPE 3 : STANDARDISATION ET DISCRÉTISATION
# ================================================================================

# 1. Standardisation des variables numériques
print("\n" + "=" * 80)
print("STANDARDISATION DES VARIABLES NUMÉRIQUES")
print("=" * 80)

# Créer une copie du DataFrame pour la standardisation
df_scaled = df.copy()

# Initialiser le StandardScaler
scaler = StandardScaler()

# Standardiser les variables numériques
df_scaled[num_cols] = scaler.fit_transform(df[num_cols])

print(f"\n{len(num_cols)} variables numériques standardisées (Z-score)")
print("\nStatistiques après standardisation :")
print(df_scaled[num_cols].describe().loc[['mean', 'std']].round(4))

# 2. Discrétisation des variables numériques en quintiles
print("\n" + "=" * 80)
print("DISCRÉTISATION DES VARIABLES NUMÉRIQUES")
print("=" * 80)

# Créer un DataFrame temporaire pour les variables discrétisées
df_binned = pd.DataFrame()
df_binned['flag_défaut'] = df['flag_défaut']

print("\nDiscrétisation en quintiles (5 classes) :")
for col in num_cols:
    try:
        # Discrétisation en 5 quintiles avec gestion des doublons
        df_binned[f'{col}_bin'] = pd.qcut(df[col], q=5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'], 
                                          duplicates='drop')
        unique_bins = df_binned[f'{col}_bin'].nunique()
        print(f"  ✓ {col}: {unique_bins} classes créées")
    except Exception as e:
        print(f"  ✗ {col}: Erreur - {str(e)}")

print(f"\nDataFrame discrétisé créé : {df_binned.shape[0]} lignes x {df_binned.shape[1]} colonnes")

# 3. Affichage des 5 premières lignes
print("\n" + "=" * 80)
print("APERÇU DU DATAFRAME DISCRÉTISÉ")
print("=" * 80)
print("\nPremières lignes du DataFrame avec variables discrétisées :")
print(df_binned.head())

print("\n" + "=" * 80)
print("ÉTAPE 3 TERMINÉE")
print("=" * 80)

# ================================================================================
# ÉTAPE 4 : DIVISION TRAIN/TEST ET RÉÉQUILIBRAGE AVEC SMOTE
# ================================================================================

# 1. Préparation des données pour la division
print("\n" + "=" * 80)
print("DIVISION TRAIN/TEST")
print("=" * 80)

# Sélectionner les features (variables numériques) et la cible
X = df[num_cols].copy()
y = df['flag_défaut'].copy()

# Division Train (70%) / Test (30%) avec stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

print(f"\nTaille du dataset complet : {len(X)} observations")
print(f"Taille de l'ensemble d'entraînement : {len(X_train)} observations ({len(X_train)/len(X)*100:.1f}%)")
print(f"Taille de l'ensemble de test : {len(X_test)} observations ({len(X_test)/len(X)*100:.1f}%)")

# Ajouter une colonne 'Partition' au DataFrame global
df['Partition'] = 'Test'
df.loc[X_train.index, 'Partition'] = 'Train'

print("\nDistribution de la cible dans chaque partition :")
for partition in ['Train', 'Test']:
    partition_data = df[df['Partition'] == partition]['flag_défaut']
    dist = partition_data.value_counts()
    dist_pct = partition_data.value_counts(normalize=True) * 100
    print(f"\n{partition}:")
    print(f"  - Défaut = 0 : {dist[0]} ({dist_pct[0]:.2f}%)")
    print(f"  - Défaut = 1 : {dist[1]} ({dist_pct[1]:.2f}%)")

# 2. Application de SMOTE sur l'ensemble d'entraînement
print("\n" + "=" * 80)
print("RÉÉQUILIBRAGE AVEC SMOTE")
print("=" * 80)

print("\nDistribution AVANT SMOTE (Train) :")
train_before = y_train.value_counts().sort_index()
train_before_pct = y_train.value_counts(normalize=True).sort_index() * 100
for val in train_before.index:
    print(f"  - Classe {val} : {train_before[val]} observations ({train_before_pct[val]:.2f}%)")

# Initialiser SMOTE
smote = SMOTE(random_state=42)

# Appliquer SMOTE sur les données d'entraînement
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("\nDistribution APRÈS SMOTE (Train) :")
train_after = pd.Series(y_train_resampled).value_counts().sort_index()
train_after_pct = pd.Series(y_train_resampled).value_counts(normalize=True).sort_index() * 100
for val in train_after.index:
    print(f"  - Classe {val} : {train_after[val]} observations ({train_after_pct[val]:.2f}%)")

print(f"\nNombres d'observations générées par SMOTE : {len(X_train_resampled) - len(X_train)}")

# 3. Visualisation de l'impact de SMOTE
print("\n" + "=" * 80)
print("VISUALISATION DE L'IMPACT DE SMOTE")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Graphique 1 : Avant SMOTE
ax1 = axes[0]
categories_before = ['Pas de Défaut (0)', 'Défaut (1)']
values_before = [train_before[0], train_before[1]]
colors = ['#66c2a5', '#fc8d62']

bars1 = ax1.bar(categories_before, values_before, color=colors, alpha=0.8, edgecolor='black')
ax1.set_title('Avant SMOTE', fontsize=13, fontweight='bold', pad=15)
ax1.set_ylabel('Nombre d\'observations', fontsize=11, fontweight='bold')
ax1.set_xlabel('Classe', fontsize=11, fontweight='bold')

# Ajouter les valeurs et pourcentages
for i, (bar, val) in enumerate(zip(bars1, values_before)):
    height = bar.get_height()
    pct = train_before_pct.iloc[i]
    ax1.text(bar.get_x() + bar.get_width() / 2., height + 50,
            f'{int(val):,}\n({pct:.2f}%)',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# Graphique 2 : Après SMOTE
ax2 = axes[1]
categories_after = ['Pas de Défaut (0)', 'Défaut (1)']
values_after = [train_after[0], train_after[1]]

bars2 = ax2.bar(categories_after, values_after, color=colors, alpha=0.8, edgecolor='black')
ax2.set_title('Après SMOTE', fontsize=13, fontweight='bold', pad=15)
ax2.set_ylabel('Nombre d\'observations', fontsize=11, fontweight='bold')
ax2.set_xlabel('Classe', fontsize=11, fontweight='bold')

# Ajouter les valeurs et pourcentages
for i, (bar, val) in enumerate(zip(bars2, values_after)):
    height = bar.get_height()
    pct = train_after_pct.iloc[i]
    ax2.text(bar.get_x() + bar.get_width() / 2., height + 50,
            f'{int(val):,}\n({pct:.2f}%)',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# Titre global
fig.suptitle('Comparaison de la Distribution de la Cible - Ensemble d\'Entraînement', 
             fontsize=15, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig('images/02_resampling_check.png', dpi=300, bbox_inches='tight')
print("✓ Graphique sauvegardé : images/02_resampling_check.png")
plt.close()

print("\n" + "=" * 80)
print("ÉTAPE 4 TERMINÉE")
print("=" * 80)

# ================================================================================
# ÉTAPE 5 : INFORMATION VALUE (IV) ET SÉLECTION DES VARIABLES
# ================================================================================

# 1. Fonction pour calculer l'Information Value (IV)
def calculate_iv(data, feature, target):
    """
    Calcule l'Information Value (IV) d'une variable par rapport à la cible.
    
    Paramètres:
    - data: DataFrame contenant la variable et la cible
    - feature: nom de la variable
    - target: nom de la variable cible
    
    Retour:
    - IV: Information Value (float)
    """
    # Créer une table de contingence
    grouped = data.groupby(feature)[target].agg(['count', 'sum'])
    grouped.columns = ['Total', 'Bad']
    grouped['Good'] = grouped['Total'] - grouped['Bad']
    
    # Calculer les distributions
    total_good = grouped['Good'].sum()
    total_bad = grouped['Bad'].sum()
    
    # Éviter la division par zéro
    if total_good == 0 or total_bad == 0:
        return 0.0
    
    grouped['Dist_Good'] = grouped['Good'] / total_good
    grouped['Dist_Bad'] = grouped['Bad'] / total_bad
    
    # Calculer le WoE (Weight of Evidence)
    # Ajouter une petite valeur pour éviter log(0)
    epsilon = 0.0001
    grouped['WoE'] = np.log((grouped['Dist_Good'] + epsilon) / (grouped['Dist_Bad'] + epsilon))
    
    # Calculer l'IV pour chaque modalité
    grouped['IV'] = (grouped['Dist_Good'] - grouped['Dist_Bad']) * grouped['WoE']
    
    # IV total
    iv_total = grouped['IV'].sum()
    
    return iv_total

print("\n" + "=" * 80)
print("CALCUL DE L'INFORMATION VALUE (IV)")
print("=" * 80)

# 2. Calculer l'IV pour toutes les variables
# Créer un DataFrame pour l'analyse IV avec les données d'entraînement
train_indices = df[df['Partition'] == 'Train'].index

# Préparer les données pour le calcul de l'IV
iv_data = pd.DataFrame()
iv_data['flag_défaut'] = df.loc[train_indices, 'flag_défaut']

# Ajouter les variables numériques discrétisées (depuis df_binned)
for col in df_binned.columns:
    if col != 'flag_défaut':
        iv_data[col] = df_binned.loc[train_indices, col]

# Ajouter les variables catégorielles
for col in cat_cols:
    iv_data[col] = df.loc[train_indices, col]

# Calculer l'IV pour chaque variable
iv_results = []
for col in iv_data.columns:
    if col != 'flag_défaut':
        try:
            iv_value = calculate_iv(iv_data, col, 'flag_défaut')
            iv_results.append({'Variable': col, 'IV': iv_value})
        except Exception as e:
            print(f"Erreur lors du calcul de l'IV pour {col}: {str(e)}")

# Créer un DataFrame avec les résultats
iv_df = pd.DataFrame(iv_results).sort_values('IV', ascending=False)

print("\nTableau des Information Values (IV) :")
print("=" * 60)
print(f"{'Variable':<35} {'IV':>10} {'Pouvoir Prédictif':<20}")
print("=" * 60)

for idx, row in iv_df.iterrows():
    variable = row['Variable']
    iv = row['IV']
    
    # Interprétation de l'IV
    if iv < 0.02:
        interpretation = "Non prédictif"
    elif iv < 0.1:
        interpretation = "Faible"
    elif iv < 0.3:
        interpretation = "Moyen"
    elif iv < 0.5:
        interpretation = "Fort"
    else:
        interpretation = "Très fort"
    
    print(f"{variable:<35} {iv:>10.4f} {interpretation:<20}")

# 3. Sélection des variables avec IV > 0.02
iv_threshold = 0.02
selected_vars = iv_df[iv_df['IV'] > iv_threshold]['Variable'].tolist()

print("\n" + "=" * 80)
print("SÉLECTION DES VARIABLES (IV > 0.02)")
print("=" * 80)
print(f"\nNombre de variables sélectionnées : {len(selected_vars)}/{len(iv_df)}")
print("\nVariables sélectionnées :")
for var in selected_vars:
    iv_val = iv_df[iv_df['Variable'] == var]['IV'].values[0]
    print(f"  - {var}: IV = {iv_val:.4f}")

print("\n" + "=" * 80)
print("ÉTAPE 5 TERMINÉE")
print("=" * 80)

# ================================================================================
# CHECK DE COHÉRENCE
# ================================================================================

print("\n" + "=" * 80)
print("CHECK DE COHÉRENCE DU DATASET")
print("=" * 80)

# 1. Vérification de l'existence des datasets WoE
print("\n1. VÉRIFICATION DES DATASETS WoE :")
print("-" * 60)
try:
    print(f"Taille de X_train_woe : {X_train_woe.shape}")
    print(f"Taille de X_test_woe : {X_test_woe.shape}")
except NameError:
    print("ℹ INFO : Les datasets X_train_woe et X_test_woe n'existent pas encore à ce stade du script.")
    print("   → Ils seront créés plus bas dans l'ÉTAPE 6 (TRANSFORMATION WoE).")

# 2. Vérification des types de données actuels
print("\n2. VÉRIFICATION DES TYPES DE DONNÉES :")
print("-" * 60)
print(f"\nX_train actuel : {X_train.shape}")
print(f"Types de données dans X_train :")
print(X_train.dtypes.value_counts())

# Vérifier les valeurs non-numériques
non_numeric_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
if len(non_numeric_cols) > 0:
    print(f"\n⚠ {len(non_numeric_cols)} colonnes non-numériques détectées : {non_numeric_cols}")
else:
    print("\n✓ Toutes les colonnes sont numériques (int64 ou float64)")

# 3. (Info) Corrélation/heatmap
print("\n3. (INFO) CORRÉLATION/HEATMAP :")
print("-" * 60)
print("La corrélation est calculée plus bas sur les variables WoE uniquement,")
print("avec une sauvegarde unique : images/03_correlation_matrix_fixed.png")

# 4. Top 3 variables par IV
print("\n4. TOP 3 VARIABLES AVEC LA PLUS FORTE IV :")
print("-" * 60)
print("\nValidation métier :")
top3_vars = iv_df.head(3)
for idx, row in top3_vars.iterrows():
    var_name = row['Variable']
    iv_value = row['IV']
    
    # Interprétation métier
    interpretations = {
        ' CRD ': 'Crédit Restant Dû - Indicateur clé du niveau d\'endettement',
        'Solde_moyen': 'Solde moyen du compte - Reflète la capacité financière',
        ' PNU ': 'Prêt Non Utilisé - Mesure de la marge de crédit disponible'
    }
    
    interpretation = interpretations.get(var_name, 'Variable métier pertinente')
    
    print(f"\n{idx+1}. {var_name.strip()}")
    print(f"   IV = {iv_value:.4f} (Très fort)")
    print(f"   Sens métier : {interpretation}")

# 5. Résumé et recommandations
print("\n" + "=" * 80)
print("RÉSUMÉ DU CHECK DE COHÉRENCE")
print("=" * 80)

print("\n✓ RÉALISÉ :")
print(f"  - Division Train/Test effectuée : {X_train.shape[0]} / {X_test.shape[0]} observations")
print(f"  - SMOTE appliqué : {len(X_train_resampled)} observations équilibrées")
print(f"  - IV calculé pour {len(iv_df)} variables")
print(f"  - {len(selected_vars)} variables sélectionnées (IV > 0.02)")
print("  - Corrélation/heatmap : uniquement sur variables WoE (voir Étape 6)")

print("\n⚠ ÉTAPE MANQUANTE :")
print("  - Encodage WoE (Weight of Evidence) des variables catégorielles")
print("  - Création de X_train_woe et X_test_woe avec TOUTES les variables transformées")
print("  - Matrice de corrélation complète sur les variables encodées WoE")

print("\n" + "=" * 80)
# ================================================================================
# ÉTAPE 6 : TRANSFORMATION WoE ET SÉLECTION FINALE
# ================================================================================

# Fonction pour calculer le WoE pour chaque modalité
def calculate_woe_encoding(data, feature, target):
    """
    Calcule le WoE (Weight of Evidence) pour chaque modalité d'une variable.
    
    Paramètres:
    - data: DataFrame contenant la variable et la cible
    - feature: nom de la variable
    - target: nom de la variable cible
    
    Retour:
    - woe_dict: Dictionnaire {modalité: WoE}
    """
    grouped = data.groupby(feature)[target].agg(['count', 'sum'])
    grouped.columns = ['Total', 'Bad']
    grouped['Good'] = grouped['Total'] - grouped['Bad']
    
    total_good = grouped['Good'].sum()
    total_bad = grouped['Bad'].sum()
    
    if total_good == 0 or total_bad == 0:
        return {}
    
    grouped['Dist_Good'] = grouped['Good'] / total_good
    grouped['Dist_Bad'] = grouped['Bad'] / total_bad
    
    epsilon = 0.0001
    grouped['WoE'] = np.log((grouped['Dist_Good'] + epsilon) / (grouped['Dist_Bad'] + epsilon))
    
    return grouped['WoE'].to_dict()

print("\n" + "=" * 80)
print("TRANSFORMATION WoE (WEIGHT OF EVIDENCE)")
print("=" * 80)

# 1. Créer les datasets avec toutes les variables sélectionnées
print("\n1. PRÉPARATION DES DONNÉES POUR L'ENCODAGE WoE :")
print("-" * 60)

# Créer un DataFrame avec toutes les variables (numériques discrétisées + catégorielles)
# On va utiliser les données originales pour le train/test
train_idx = df[df['Partition'] == 'Train'].index
test_idx = df[df['Partition'] == 'Test'].index

# Préparer les données d'entraînement et de test avec TOUTES les variables
all_train_data = pd.DataFrame()
all_test_data = pd.DataFrame()
all_train_data['flag_défaut'] = df.loc[train_idx, 'flag_défaut']
all_test_data['flag_défaut'] = df.loc[test_idx, 'flag_défaut']

# Ajouter les variables numériques discrétisées
for col in df_binned.columns:
    if col != 'flag_défaut':
        all_train_data[col] = df_binned.loc[train_idx, col]
        all_test_data[col] = df_binned.loc[test_idx, col]

# Ajouter les variables catégorielles
for col in cat_cols:
    all_train_data[col] = df.loc[train_idx, col]
    all_test_data[col] = df.loc[test_idx, col]

print(f"Données d'entraînement préparées : {all_train_data.shape}")
print(f"Données de test préparées : {all_test_data.shape}")

# 2. Calculer l'IV et transformer en WoE pour toutes les variables
print("\n2. CALCUL DE L'IV ET TRANSFORMATION WoE :")
print("-" * 60)

# Recalculer l'IV pour toutes les variables (déjà fait mais on affiche clairement)
iv_threshold = 0.002  # Seuil moins restrictif

# Table IV + sélection finale (alignée scoring)
iv_table = iv_df[['Variable', 'IV']].copy()
selected_features = iv_table.query('IV > 0.002 and IV <= 1.0')['Variable'].tolist()

print(f"\nSeuil de sélection : IV > {iv_threshold}")
print(f"Nombre de variables finales (IV > 0.002 et IV <= 1.0) : {len(selected_features)}/{len(iv_table)}")

if len(selected_features) == 0:
    raise ValueError("Aucune variable restante avec la règle: IV > 0.002 et IV <= 1.0")

# Afficher le tableau complet des IV
print("\n" + "=" * 80)
print("TABLEAU COMPLET DES INFORMATION VALUES")
print("=" * 80)
print(f"{'Variable':<40} {'IV':>12} {'Sélection':<15} {'Pouvoir':<15}")
print("=" * 80)

for idx, row in iv_df.iterrows():
    variable = row['Variable']
    iv = row['IV']
    
    # Sélection (alignée sur la règle finale IV > 0.002 et IV <= 1.0)
    selected = "✓ Sélectionnée" if variable in selected_features else "✗ Rejetée"
    
    # Interprétation
    if iv < 0.02:
        interpretation = "Non prédictif"
    elif iv < 0.1:
        interpretation = "Faible"
    elif iv < 0.3:
        interpretation = "Moyen"
    elif iv < 0.5:
        interpretation = "Fort"
    else:
        interpretation = "Très fort"
    
    print(f"{variable:<40} {iv:>12.4f} {selected:<15} {interpretation:<15}")

# 3. Encoder toutes les variables sélectionnées en WoE
print("\n" + "=" * 80)
print("ENCODAGE WoE DES VARIABLES SÉLECTIONNÉES")
print("=" * 80)

X_train_woe = pd.DataFrame()
X_test_woe = pd.DataFrame()

woe_mappings = {}  # Stocker les mappings WoE pour référence

print("\nTransformation en WoE :")
for var in selected_features:
    try:
        # Calculer le WoE sur l'ensemble d'entraînement
        woe_dict = calculate_woe_encoding(all_train_data, var, 'flag_défaut')
        woe_mappings[var] = woe_dict
        
        # Appliquer le mapping WoE et forcer un dtype float (évite les colonnes Categorical)
        # Les valeurs non vues dans train (NaN) sont remplacées par 0.0 (WoE neutre)
        X_train_woe[var] = (
            pd.to_numeric(all_train_data[var].map(woe_dict), errors='coerce')
            .fillna(0.0)
            .astype(float)
        )
        X_test_woe[var] = (
            pd.to_numeric(all_test_data[var].map(woe_dict), errors='coerce')
            .fillna(0.0)
            .astype(float)
        )
        
        print(f"  ✓ {var}: {len(woe_dict)} modalités encodées")
    except Exception as e:
        print(f"  ✗ {var}: Erreur - {str(e)}")

print(f"\nDataset Train WoE créé : {X_train_woe.shape}")
print(f"Dataset Test WoE créé : {X_test_woe.shape}")

# Vérifier qu'il n'y a plus de valeurs non-numériques
print("\nVérification des types de données :")
print(f"Types dans X_train_woe : {X_train_woe.dtypes.value_counts().to_dict()}")
print(f"Valeurs manquantes dans X_train_woe : {X_train_woe.isnull().sum().sum()}")
print(f"Valeurs manquantes dans X_test_woe : {X_test_woe.isnull().sum().sum()}")

# ================================================================================
# AUDIT GLOBAL AVANT MODÉLISATION
# ================================================================================

print("\n" + "=" * 80)
print("AUDIT GLOBAL AVANT MODÉLISATION")
print("=" * 80)

print(f"X_train_woe.shape : {X_train_woe.shape}")
print(f"X_test_woe.shape  : {X_test_woe.shape}")
print(f"y_train.shape     : {y_train.shape}")
print(f"y_test.shape      : {y_test.shape}")

# Vérification cible (avant modélisation)
print("\n[CHECK] Distribution de la cible (y_train / y_test) :")
train_target_dist = y_train.value_counts(normalize=True).sort_index()
test_target_dist = y_test.value_counts(normalize=True).sort_index()
print("y_train.value_counts(normalize=True):")
print(train_target_dist)
print("\ny_test.value_counts(normalize=True):")
print(test_target_dist)

train_default_rate = float(train_target_dist.get(1, 0.0))
test_default_rate = float(test_target_dist.get(1, 0.0))
if train_default_rate == 0.0:
    rel_gap = float('inf') if test_default_rate != 0.0 else 0.0
else:
    rel_gap = abs(train_default_rate - test_default_rate) / train_default_rate

print(
    f"\n[CHECK] Taux de défaut Train={train_default_rate:.4%} | Test={test_default_rate:.4%} | "
    f"Écart relatif={rel_gap:.2%}"
)
if rel_gap > 0.20:
    print("⚠ ALERTE : split possiblement non stratifié ou instable (écart relatif > 20%)")

# Cohérence colonnes Train/Test + réalignement ordre
train_cols = list(X_train_woe.columns)
test_cols = list(X_test_woe.columns)

same_set = set(train_cols) == set(test_cols)
only_in_train = sorted(set(train_cols) - set(test_cols))
only_in_test = sorted(set(test_cols) - set(train_cols))

print(f"\n[CHECK] set(X_train_woe.columns) == set(X_test_woe.columns) : {same_set}")
if not same_set:
    if len(only_in_train) > 0:
        print(f"[CHECK] Colonnes uniquement dans Train : {only_in_train}")
    if len(only_in_test) > 0:
        print(f"[CHECK] Colonnes uniquement dans Test  : {only_in_test}")

# Si des colonnes Train manquent dans Test, c'est bloquant
if len(only_in_train) > 0:
    raise ValueError(
        "Incohérence Train/Test: X_test_woe n'a pas toutes les colonnes de X_train_woe. "
        f"Manquantes dans Test: {only_in_train}"
    )

# Forcer le même ordre de colonnes (et supprimer toute colonne en plus côté Test)
X_test_woe = X_test_woe[train_cols]

if not isinstance(selected_features, list):
    raise TypeError("selected_features doit être une liste de noms de colonnes")
if len(selected_features) == 0:
    raise ValueError("selected_features est vide")
print(f"len(selected_features) : {len(selected_features)}")

Xtr = X_train_woe[selected_features]
Xte = X_test_woe[selected_features]

# NaN
nan_train = int(Xtr.isna().sum().sum())
nan_test = int(Xte.isna().sum().sum())

# Inf / -Inf
inf_train = int(np.isinf(Xtr.to_numpy()).sum())
inf_test = int(np.isinf(Xte.to_numpy()).sum())

print(f"NaN (train/test) : {nan_train} / {nan_test}")
print(f"Inf (train/test) : {inf_train} / {inf_test}")

if nan_train > 0 or nan_test > 0 or inf_train > 0 or inf_test > 0:
    raise ValueError("Présence de NaN/Inf dans X_train_woe[selected_features] ou X_test_woe[selected_features]")

# Types numériques
non_numeric = Xtr.select_dtypes(exclude=[np.number]).columns.tolist()
if len(non_numeric) > 0:
    raise TypeError(f"Colonnes non numériques détectées dans WoE: {non_numeric}")
print("✓ Toutes les colonnes sélectionnées sont numériques")

# Colonnes constantes (nunique == 1)
constant_cols = [c for c in selected_features if Xtr[c].nunique(dropna=False) <= 1]
if len(constant_cols) > 0:
    print(f"⚠ Colonnes constantes retirées (nunique==1) : {constant_cols}")
    selected_features = [c for c in selected_features if c not in constant_cols]

if len(selected_features) == 0:
    raise ValueError("selected_features est devenu vide après suppression des colonnes constantes")
print(f"len(selected_features) après filtre constantes : {len(selected_features)}")

# Vérifier que l'ordre des colonnes est strictement identique sur selected_features
same_selected_order = (
    X_train_woe[selected_features].columns.tolist()
    == X_test_woe[selected_features].columns.tolist()
)
print(f"[CHECK] Ordre colonnes selected_features identique Train/Test : {same_selected_order}")
if not same_selected_order:
    raise ValueError(
        "Incohérence d'ordre des colonnes selected_features entre Train et Test "
        "(même après réalignement)."
    )

# Audit WoE mapping: % de valeurs EXACTEMENT 0 dans Test (proxy catégories unseen -> WoE=0)
print("\n" + "-" * 80)
print("AUDIT WoE MAPPING (TEST) : % de WoE == 0")
print("-" * 80)

unseen_zero_threshold = 0.30
zero_rates = []
for var in selected_features:
    s = X_test_woe[var]
    pct_zero = float((s == 0.0).mean())
    zero_rates.append({"Variable": var, "pct_zero_test": pct_zero})

zero_df = pd.DataFrame(zero_rates).sort_values("pct_zero_test", ascending=False)
high_zero_df = zero_df[zero_df["pct_zero_test"] > unseen_zero_threshold].copy()

print(f"Seuil d'alerte : > {int(unseen_zero_threshold * 100)}% de zéros exacts")
print(f"Variables au-dessus du seuil : {len(high_zero_df)}/{len(selected_features)}")

if len(high_zero_df) > 0:
    top5 = high_zero_df.head(5)
    print("\nTop 5 variables (par % zéros exacts en Test) :")
    for _, row in top5.iterrows():
        print(f"  - {row['Variable']}: {row['pct_zero_test'] * 100:.2f}%")

    print("\nStats descriptives sur Test (min/max/mean/std) pour le Top 5 :")
    for _, row in top5.iterrows():
        var = row["Variable"]
        s = X_test_woe[var]
        stats = {
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)) if s.shape[0] > 1 else 0.0,
        }
        print(
            f"  - {var}: min={stats['min']:.4f}, max={stats['max']:.4f}, "
            f"mean={stats['mean']:.4f}, std={stats['std']:.4f}"
        )
else:
    print("✓ Aucune variable avec un % de zéros exacts très élevé en Test.")

# Sanity check distributions Train vs Test (drift simple)
print("\n" + "-" * 80)
print("SANITY CHECK DISTRIBUTIONS (TRAIN vs TEST) : DRIFT = |mean_train-mean_test|/std_train")
print("-" * 80)

drift_rows = []
for var in selected_features:
    tr = X_train_woe[var]
    te = X_test_woe[var]

    mean_train = float(tr.mean())
    std_train = float(tr.std(ddof=1)) if tr.shape[0] > 1 else 0.0
    mean_test = float(te.mean())
    std_test = float(te.std(ddof=1)) if te.shape[0] > 1 else 0.0

    if std_train == 0.0:
        drift = float('inf') if mean_train != mean_test else 0.0
    else:
        drift = abs(mean_train - mean_test) / std_train

    drift_rows.append({
        "Variable": var,
        "mean_train": mean_train,
        "std_train": std_train,
        "mean_test": mean_test,
        "std_test": std_test,
        "drift": float(drift),
    })

drift_df = pd.DataFrame(drift_rows).sort_values("drift", ascending=False)
top10_drift = drift_df.head(10)
print("Top 10 variables par drift décroissant :")
print(top10_drift.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

# SMOTE post-WoE (uniquement sur Train) si SMOTE est utilisé dans le workflow
print("\n" + "-" * 80)
print("SMOTE POST-WoE (Train uniquement)")
print("-" * 80)

smote_used = 'X_train_resampled' in locals()  # SMOTE a été appliqué plus haut sur les variables brutes
print(f"SMOTE utilisé plus haut dans le script : {smote_used}")

if smote_used:
    # y_train cohérent avec X_train_woe (basé sur train_idx/test_idx)
    y_train_woe = df.loc[train_idx, 'flag_défaut']

    X_test_woe_shape_before = X_test_woe.shape
    X_test_woe_cols_before = list(X_test_woe.columns)

    X_train_smote_input = X_train_woe[selected_features].copy()
    y_train_smote_input = y_train_woe.copy()

    smote_woe = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote_woe.fit_resample(X_train_smote_input, y_train_smote_input)

    print("\nDistribution APRÈS SMOTE (WoE Train) :")
    dist_after = pd.Series(y_train_smote).value_counts().sort_index()
    total_after = int(dist_after.sum())
    for cls, cnt in dist_after.items():
        pct = (cnt / total_after) * 100 if total_after > 0 else 0.0
        print(f"  - Classe {cls} : {cnt} ({pct:.2f}%)")

    # Vérifier NaN/Inf
    nan_smote = int(np.isnan(np.asarray(X_train_smote)).sum())
    inf_smote = int(np.isinf(np.asarray(X_train_smote)).sum())
    print(f"\nNaN dans X_train_smote : {nan_smote}")
    print(f"Inf dans X_train_smote : {inf_smote}")
    if nan_smote > 0 or inf_smote > 0:
        raise ValueError("X_train_smote contient des NaN/Inf")

    print(f"\nX_train_smote.shape : {X_train_smote.shape}")
    print(f"X_test_woe.shape (inchangé) : {X_test_woe.shape}")

    test_unchanged = (X_test_woe.shape == X_test_woe_shape_before) and (list(X_test_woe.columns) == X_test_woe_cols_before)
    print(f"X_test_woe non modifié par SMOTE : {test_unchanged}")
else:
    print("SMOTE non détecté plus haut dans le script → bloc SMOTE post-WoE ignoré.")

# 4. Matrice de corrélation complète sur les variables WoE
print("\n" + "=" * 80)
print("MATRICE DE CORRÉLATION (VARIABLES WoE)")
print("=" * 80)

# Calculer la matrice de corrélation
corr = X_train_woe[selected_features].corr()

print(f"\nMatrice de corrélation calculée : {corr.shape[0]} x {corr.shape[1]} variables")

# Identifier les paires fortement corrélées
print("\nPaires de variables fortement corrélées (|r| > 0.7) :")
high_corr_pairs = []
for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        corr_val = corr.iloc[i, j]
        if abs(corr_val) > 0.7:
            var1 = corr.columns[i]
            var2 = corr.columns[j]
            high_corr_pairs.append((var1, var2, corr_val))
            print(f"  - {var1} <-> {var2}: r = {corr_val:.3f}")

if len(high_corr_pairs) == 0:
    print("  ✓ Aucune paire fortement corrélée détectée (|r| > 0.7)")

# 5. Générer la heatmap de corrélation complète
print("\n" + "=" * 80)
print("GÉNÉRATION DE LA HEATMAP DE CORRÉLATION (COMPLÈTE)")
print("=" * 80)

# Créer un masque pour la moitié supérieure
mask = np.triu(np.ones_like(corr, dtype=bool))

# Créer la figure avec une taille adaptée au nombre de variables
fig_height = max(10, len(selected_features) * 0.5)
fig_width = max(12, len(selected_features) * 0.6)
plt.figure(figsize=(fig_width, fig_height))

# Générer la heatmap
sns.heatmap(corr, 
            mask=mask,
            annot=True, 
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8, "label": "Coefficient de Corrélation"},
            vmin=-1, 
            vmax=1,
            annot_kws={'fontsize': 8})

plt.title(
    f"Matrice de Corrélation - Variables Transformées en WoE (IV > 0.002 et IV <= 1.0)\n"
    f"Ensemble d'Entraînement - {len(selected_features)} Variables",
          fontsize=14, fontweight='bold', pad=20)
plt.xlabel('')
plt.ylabel('')
plt.xticks(rotation=45, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig('images/03_correlation_matrix_fixed.png', dpi=300, bbox_inches='tight')
print("✓ Heatmap de corrélation complète sauvegardée : images/03_correlation_matrix_fixed.png")
plt.close()

print("\n" + "=" * 80)
print("ÉTAPE 6 TERMINÉE")
print("=" * 80)
print(f"\n✓ {len(selected_features)} variables transformées en WoE")
print(f"✓ X_train_woe : {X_train_woe.shape}")
print(f"✓ X_test_woe : {X_test_woe.shape}")
print(f"✓ Matrice de corrélation complète générée")

# ================================================================================
# AUDIT LOGIQUE + LEAKAGE (IV/WoE)
# ================================================================================

print("\n" + "=" * 80)
print("AUDIT LOGIQUE IV/WoE + TEST LEAKAGE")
print("=" * 80)

# 1) Tableau IV propre + flags de sélection
iv_threshold_audit = 0.002
iv_leakage_threshold_audit = 1.0

iv_table = iv_df[['Variable', 'IV']].copy()
iv_table['selected_iv'] = iv_table['IV'] > iv_threshold_audit
iv_table['suspect_leakage'] = iv_table['IV'] > iv_leakage_threshold_audit
iv_table['selected_final'] = iv_table['selected_iv'] & (~iv_table['suspect_leakage'])
iv_table = iv_table.sort_values('IV', ascending=False).reset_index(drop=True)

# 1bis) Audit cohérence de iv_table vs sélection
required_cols = {'IV', 'suspect_leakage', 'selected_final'}
missing_cols = sorted(required_cols - set(iv_table.columns))
if len(missing_cols) > 0:
    raise ValueError(f"iv_table ne contient pas les colonnes attendues: {missing_cols}")
print("\n[CHECK] iv_table contient bien: IV, suspect_leakage, selected_final ✓")

suspect_count = int(iv_table['suspect_leakage'].sum())
suspect_vars = iv_table.loc[iv_table['suspect_leakage'], 'Variable'].tolist()
print(f"\n[CHECK] Nombre de variables suspect_leakage=True : {suspect_count}")
print(f"[CHECK] Liste suspect_leakage : {suspect_vars}")

suspect_set = set(suspect_vars)
selected_suspects = [v for v in selected_features if v in suspect_set]
print(f"\n[CHECK] selected_features contient 0 variable suspect_leakage : {len(selected_suspects) == 0}")
if len(selected_suspects) > 0:
    raise ValueError(f"selected_features contient des variables suspect_leakage=True: {selected_suspects}")

top10_kept = iv_table.loc[iv_table['selected_final'], ['Variable', 'IV']].head(10)
print("\nTop 10 IV des variables gardées (selected_final=True) :")
print(top10_kept.to_string(index=False))

# Export CSV (cohérent)
iv_export = iv_table.copy()
iv_export['rejected'] = ~iv_export['selected_final']
iv_export_path = 'iv_selection_audit.csv'
iv_export.to_csv(iv_export_path, index=False, encoding='utf-8-sig')
print(f"\n✓ Tableau IV exporté : {iv_export_path}")

print("\nIV_TABLE (Variable, IV, selected_iv, suspect_leakage, selected_final) :")
print(iv_table.to_string(index=False))

total_vars = len(iv_table)
selected_final_count = int(iv_table['selected_final'].sum())
suspect_count = int(iv_table['suspect_leakage'].sum())
suspect_vars = iv_table.loc[iv_table['suspect_leakage'], 'Variable'].tolist()

print("\nCohérence des comptes :")
print(f"  - Total variables analysées : {total_vars}")
print(f"  - selected_final (IV > {iv_threshold_audit} et IV <= {iv_leakage_threshold_audit}) : {selected_final_count}")
print(f"  - suspect_leakage (IV > {iv_leakage_threshold_audit}) : {suspect_count}")
print(f"  - Liste suspect_leakage : {suspect_vars}")

# 3) Test rapide leakage via AUC (LogReg sur WoE), évaluation sur Test sans SMOTE
print("\nTest leakage (Logistic Regression sur WoE, évaluation AUC sur Test sans SMOTE) :")

# y_train/y_test cohérents avec les partitions WoE
y_train_woe = df.loc[train_idx, 'flag_défaut']
y_test_woe = df.loc[test_idx, 'flag_défaut']

X_train_audit = X_train_woe[selected_features].copy()
X_test_audit = X_test_woe[selected_features].copy()

lr = LogisticRegression(max_iter=1000, solver='liblinear', random_state=42)
lr.fit(X_train_audit, y_train_woe)
auc_full = roc_auc_score(y_test_woe, lr.predict_proba(X_test_audit)[:, 1])

print(f"  - AUC (variables finales, IV <= 1.0) : {auc_full:.4f}")

cols_to_drop = [c for c in selected_features if c.strip() in {'CRD', 'Solde_moyen'}]
if len(cols_to_drop) == 0:
    print("  - AUC sans CRD/Solde_moyen : non calculé (déjà absentes)")
    auc_wo_drop = None
else:
    remaining_cols = [c for c in selected_features if c not in cols_to_drop]
    lr2 = LogisticRegression(max_iter=1000, solver='liblinear', random_state=42)
    lr2.fit(X_train_audit[remaining_cols], y_train_woe)
    auc_wo_drop = roc_auc_score(y_test_woe, lr2.predict_proba(X_test_audit[remaining_cols])[:, 1])
    print(f"  - AUC (sans {cols_to_drop}) : {auc_wo_drop:.4f}")

if auc_full > 0.98:
    print("\n⚠ AUC > 0.98 : performance potentiellement 'trop belle pour être vraie' → leakage à investiguer.")
    if auc_wo_drop is not None:
        if auc_wo_drop <= 0.98:
            print("Conclusion : la performance retombe après retrait de CRD/Solde_moyen → ces variables sont très suspectes.")
        else:
            print("Conclusion : AUC reste très élevée même sans CRD/Solde_moyen → leakage possible plus global (date/variables dérivées).")
else:
    print("\n✓ AUC <= 0.98 : performance plus réaliste (leakage moins probable, mais à confirmer métier/dates).")

# =============================================================================
# DEBUG COMPLET MODÈLE : LOGISTIC REGRESSION SUR WoE (SMOTE vs NO-SMOTE)
# =============================================================================

print("\n" + "=" * 80)
print("DEBUG COMPLET MODÈLE (LOGISTIC REGRESSION - WoE)")
print("=" * 80)

# 1) Sélection finale basée sur iv_table (flags)
selected_features = iv_table.query('selected_final == True')['Variable'].tolist()
if not isinstance(selected_features, list) or len(selected_features) == 0:
    raise ValueError("Assert: selected_features non vide (selected_final==True)")

X_train_model = X_train_woe[selected_features].copy()
X_test_model = X_test_woe[selected_features].copy()

# Assert colonnes
if X_train_model.columns.tolist() != X_test_model.columns.tolist():
    raise ValueError(
        "Assert: X_train_model.columns != X_test_model.columns\n"
        f"Train-only: {sorted(set(X_train_model.columns) - set(X_test_model.columns))}\n"
        f"Test-only : {sorted(set(X_test_model.columns) - set(X_train_model.columns))}"
    )

# Assert y: classes {0,1}
if set(y_train.unique()) != {0, 1}:
    raise ValueError(f"Assert: set(y_train.unique()) doit être {{0,1}} mais vaut {set(y_train.unique())}")
if set(y_test.unique()) != {0, 1}:
    raise ValueError(f"Assert: set(y_test.unique()) doit être {{0,1}} mais vaut {set(y_test.unique())}")

# Alignement strict des lignes par index (évite AUC ~0.5 par désalignement)
if set(X_train_model.index) != set(y_train.index):
    raise ValueError(
        "Assert: les index de X_train_model et y_train ne correspondent pas. "
        "(Le split a peut-être mélangé l'ordre; réaligner est nécessaire.)"
    )
if set(X_test_model.index) != set(y_test.index):
    raise ValueError(
        "Assert: les index de X_test_model et y_test ne correspondent pas. "
        "(Le split a peut-être mélangé l'ordre; réaligner est nécessaire.)"
    )
X_train_model = X_train_model.loc[y_train.index]
X_test_model = X_test_model.loc[y_test.index]

# 2) SMOTE correct (Train uniquement)
X_train_smote, y_train_smote = SMOTE(random_state=42).fit_resample(X_train_model, y_train)

if X_train_smote.shape[0] != len(y_train_smote):
    raise ValueError("Assert: X_train_smote.shape[0] == y_train_smote.shape[0] échoue")

dist_after = pd.Series(y_train_smote).value_counts(normalize=True).sort_index()
print("\nDistribution APRÈS SMOTE (Train) :")
print(dist_after)
if not (abs(float(dist_after.get(0, 0.0)) - 0.5) < 1e-6 and abs(float(dist_after.get(1, 0.0)) - 0.5) < 1e-6):
    raise ValueError("Assert: distribution après SMOTE doit être ~50/50")

nan_smote = int(np.isnan(np.asarray(X_train_smote)).sum())
inf_smote = int(np.isinf(np.asarray(X_train_smote)).sum())
print(f"\nNaN/Inf dans X_train_smote : {nan_smote} / {inf_smote}")
if nan_smote > 0 or inf_smote > 0:
    raise ValueError("Assert: X_train_smote ne doit pas contenir NaN/Inf")

print(f"\nX_train_smote.shape : {np.asarray(X_train_smote).shape}")
print(f"X_test_model.shape   : {X_test_model.shape} (Test non modifié)")

# 3) Modèle SMOTE
model_smote = LogisticRegression(max_iter=2000, solver='lbfgs', random_state=42)
model_smote.fit(X_train_smote, y_train_smote)
print(f"\nmodel_smote.classes_ : {model_smote.classes_}")

proba_smote = model_smote.predict_proba(X_test_model)
idx1_smote = list(model_smote.classes_).index(1)
proba_defaut_smote = proba_smote[:, idx1_smote]

auc_smote = roc_auc_score(y_test, proba_defaut_smote)
gini_smote = 2 * auc_smote - 1
print(f"\nAUC_smote (Test)  : {auc_smote:.4f}")
print(f"GINI_smote (Test) : {gini_smote:.4f}")

fpr, tpr, _ = roc_curve(y_test, proba_defaut_smote)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC SMOTE (AUC={auc_smote:.3f})")
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Aléatoire')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Logistic Regression (WoE)')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('images/04_roc_curve.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ ROC sauvegardée : images/04_roc_curve.png")

# 4) Modèle SANS SMOTE
model_no_smote = LogisticRegression(max_iter=2000, solver='lbfgs', random_state=42)
model_no_smote.fit(X_train_model, y_train)
print(f"\nmodel_no_smote.classes_ : {model_no_smote.classes_}")

proba_no_smote = model_no_smote.predict_proba(X_test_model)
idx1_no_smote = list(model_no_smote.classes_).index(1)
proba_defaut_no_smote = proba_no_smote[:, idx1_no_smote]
auc_no_smote = roc_auc_score(y_test, proba_defaut_no_smote)
gini_no_smote = 2 * auc_no_smote - 1

print(f"\nAUC_no_smote (Test)  : {auc_no_smote:.4f}")
print(f"GINI_no_smote (Test) : {gini_no_smote:.4f}")

print("\nComparaison AUC (Test) :")
print(f"  - AUC_no_smote : {auc_no_smote:.4f}")
print(f"  - AUC_smote    : {auc_smote:.4f}")
if auc_no_smote >= auc_smote:
    print("Conclusion : le modèle SANS SMOTE est plus cohérent/stable ici (meilleure AUC sur Test).")
else:
    print("Conclusion : le modèle AVEC SMOTE est plus cohérent/stable ici (meilleure AUC sur Test).")

# 5) AUDIT PERFORMANCE (AUC + Train vs Test + Confusion Matrix)
print("\n" + "-" * 80)
print("AUDIT PERFORMANCE")
print("-" * 80)

# Règles AUC demandées
auc_min, auc_max = 0.60, 0.95
leakage_threshold = 0.98

def _auc_check(label: str, auc_value: float) -> None:
    print(f"{label} : {auc_value:.4f}")
    if auc_value > leakage_threshold:
        print("ALERTE : suspect leakage (AUC > 0.98)")
    if auc_value < auc_min or auc_value > auc_max:
        print(f"⚠ AUC hors plage attendue [{auc_min:.2f}, {auc_max:.2f}]")

_auc_check("AUC_test_no_smote", auc_no_smote)
_auc_check("AUC_test_smote", auc_smote)

# AUC Train (sans SMOTE) pour comparaison
proba_train_no_smote = model_no_smote.predict_proba(X_train_model)
idx1_train_no_smote = list(model_no_smote.classes_).index(1)
proba_defaut_train_no_smote = proba_train_no_smote[:, idx1_train_no_smote]
auc_train_no_smote = roc_auc_score(y_train, proba_defaut_train_no_smote)
_auc_check("AUC_train_no_smote", auc_train_no_smote)
print(f"Gap AUC (Train - Test) no_smote : {auc_train_no_smote - auc_no_smote:+.4f}")

# CV simple (sur train, sans SMOTE) : moyenne ± écart-type
try:
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        LogisticRegression(max_iter=2000, solver='lbfgs', random_state=42),
        X_train_model,
        y_train,
        cv=cv,
        scoring='roc_auc',
        n_jobs=None,
    )
    print(f"AUC_CV5_no_smote : mean={float(np.mean(cv_scores)):.4f} | std={float(np.std(cv_scores)):.4f} | scores={np.round(cv_scores, 4)}")
    _auc_check("AUC_CV5_mean_no_smote", float(np.mean(cv_scores)))
except Exception as e:
    print(f"⚠ CV simple non exécutée : {type(e).__name__}: {e}")

# Matrice de confusion sur Test (seuil 0.5) + taux de défaut prédit vs réel
try:
    from sklearn.metrics import confusion_matrix
    from sklearn.metrics import precision_score, recall_score, f1_score
    from sklearn.metrics import precision_recall_curve, average_precision_score
    from sklearn.metrics import brier_score_loss
    from sklearn.calibration import calibration_curve, CalibratedClassifierCV

    threshold = 0.5
    y_pred_test = (proba_defaut_no_smote >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred_test, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print("\nMatrice de confusion (Test, seuil=0.5) [no_smote] :")
    print(pd.DataFrame(cm, index=['Réel_0', 'Réel_1'], columns=['Prédit_0', 'Prédit_1']))
    print(f"TN={tn} | FP={fp} | FN={fn} | TP={tp}")

    real_default_rate = float(np.mean(y_test))
    mean_pred_proba = float(np.mean(proba_defaut_no_smote))
    predicted_default_rate_05 = float(np.mean(y_pred_test))
    print("\nTaux de défaut (Test) :")
    print(f"  - Réel (mean(y_test))                 : {real_default_rate:.4%}")
    print(f"  - Prédit moyen (mean proba défaut)    : {mean_pred_proba:.4%}")
    print(f"  - Prédit au seuil 0.5 (mean y_pred)   : {predicted_default_rate_05:.4%}")

    # ------------------------------------------------------------------------
    # COURBE PRECISION-RECALL (TEST) + AVERAGE PRECISION
    # ------------------------------------------------------------------------
    ap = float(average_precision_score(y_test, proba_defaut_no_smote))
    baseline_ap = float(np.mean(y_test))
    print("\n" + "-" * 80)
    print("PRECISION-RECALL (TEST)")
    print("-" * 80)
    print(f"Average Precision (AP) : {ap:.4f}")
    print(f"Baseline (taux défaut) : {baseline_ap:.4%}")
    if baseline_ap > 0:
        print(f"Lift AP vs baseline    : x{(ap / baseline_ap):.2f}")

    precision_curve, recall_curve, _ = precision_recall_curve(y_test, proba_defaut_no_smote)
    plt.figure(figsize=(8, 6))
    plt.plot(recall_curve, precision_curve, label=f"PR curve (AP={ap:.3f})")
    plt.hlines(baseline_ap, 0, 1, colors='gray', linestyles='--', label=f"Baseline={baseline_ap:.3%}")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - Logistic Regression (WoE)')
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig('images/05_pr_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ PR curve sauvegardée : images/05_pr_curve.png")

    # ------------------------------------------------------------------------
    # CALIBRATION (TEST) : Reliability diagram (10 bins) + Brier score
    # ------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("CALIBRATION (TEST)")
    print("-" * 80)

    brier_base = float(np.mean(y_test) * (1.0 - np.mean(y_test)))
    brier_uncal = float(brier_score_loss(y_test, proba_defaut_no_smote))
    print(f"Brier (uncalibrated) : {brier_uncal:.6f}")
    print(f"Brier baseline (p*(1-p)) : {brier_base:.6f}")

    # ECE simple (10 bins) basé sur proba_defaut_no_smote
    def _ece_10bins(y_true: pd.Series, proba: np.ndarray, n_bins: int = 10) -> float:
        y_true_arr = np.asarray(y_true).astype(float)
        proba_arr = np.asarray(proba).astype(float)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            if i == n_bins - 1:
                mask = (proba_arr >= lo) & (proba_arr <= hi)
            else:
                mask = (proba_arr >= lo) & (proba_arr < hi)
            if not np.any(mask):
                continue
            frac = float(np.mean(mask))
            acc = float(np.mean(y_true_arr[mask]))
            conf = float(np.mean(proba_arr[mask]))
            ece += frac * abs(acc - conf)
        return float(ece)

    ece_uncal = _ece_10bins(y_test, proba_defaut_no_smote, n_bins=10)
    print(f"ECE (10 bins, uncalibrated) : {ece_uncal:.4f}")

    frac_pos_uncal, mean_pred_uncal = calibration_curve(
        y_test,
        proba_defaut_no_smote,
        n_bins=10,
        strategy='quantile',
    )

    # Heuristique "calibration mauvaise"
    calibration_bad = (brier_uncal > brier_base) or (ece_uncal > 0.02)
    if calibration_bad:
        print("⚠ Calibration jugée mauvaise -> calibration post-hoc (Train only)")
    else:
        print("✓ Calibration jugée acceptable (aucune calibration post-hoc requise)")

    # Toujours tracer la calibration; si mauvaise, ajouter sigmoid/isotonic
    plt.figure(figsize=(8, 6))
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Parfaite')
    plt.plot(mean_pred_uncal, frac_pos_uncal, marker='o', label=f"Uncalibrated (Brier={brier_uncal:.4f})")

    brier_sig = None
    brier_iso = None
    if calibration_bad:
        base_lr = LogisticRegression(max_iter=2000, solver='lbfgs', random_state=42)

        calib_sig = CalibratedClassifierCV(base_lr, method='sigmoid', cv=5)
        calib_sig.fit(X_train_model, y_train)
        proba_sig = calib_sig.predict_proba(X_test_model)[:, list(calib_sig.classes_).index(1)]
        brier_sig = float(brier_score_loss(y_test, proba_sig))
        frac_pos_sig, mean_pred_sig = calibration_curve(y_test, proba_sig, n_bins=10, strategy='quantile')
        plt.plot(mean_pred_sig, frac_pos_sig, marker='o', label=f"Sigmoid (Brier={brier_sig:.4f})")

        calib_iso = CalibratedClassifierCV(base_lr, method='isotonic', cv=5)
        calib_iso.fit(X_train_model, y_train)
        proba_iso = calib_iso.predict_proba(X_test_model)[:, list(calib_iso.classes_).index(1)]
        brier_iso = float(brier_score_loss(y_test, proba_iso))
        frac_pos_iso, mean_pred_iso = calibration_curve(y_test, proba_iso, n_bins=10, strategy='quantile')
        plt.plot(mean_pred_iso, frac_pos_iso, marker='o', label=f"Isotonic (Brier={brier_iso:.4f})")

        print(f"Brier (sigmoid)  : {brier_sig:.6f}")
        print(f"Brier (isotonic) : {brier_iso:.6f}")

    plt.xlabel('Probabilité prédite (mean bin)')
    plt.ylabel('Taux de défaut observé (fraction positives)')
    plt.title('Calibration Curve (Reliability Diagram) - Test')
    plt.legend(loc='best')
    plt.tight_layout()
    plt.savefig('images/06_calibration_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Calibration curve sauvegardée : images/06_calibration_curve.png")

    # ------------------------------------------------------------------------
    # SCORING (Train & Test) : logit / PD + scorecard scaling + déciles
    # ------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("SCORING (LOGIT -> PD -> SCORE)")
    print("-" * 80)

    # Logit/PD (manuel) à partir du modèle entraîné (no_smote)
    intercept = float(model_no_smote.intercept_[0])
    coef = np.ravel(model_no_smote.coef_).astype(float)
    if len(coef) != X_train_model.shape[1]:
        raise ValueError("Assert: len(coef) doit égaler nb features")

    logit_train = intercept + np.asarray(X_train_model) @ coef
    logit_test = intercept + np.asarray(X_test_model) @ coef

    pd_pred_train = 1.0 / (1.0 + np.exp(-logit_train))
    pd_pred_test = 1.0 / (1.0 + np.exp(-logit_test))

    # Paramètres score
    PDO = 20
    TargetScore = 600
    TargetOdds = 50  # odds = Good/Bad
    Factor = float(PDO / np.log(2))
    Offset = float(TargetScore - Factor * np.log(TargetOdds))
    score_train = Offset - Factor * logit_train
    score_test = Offset - Factor * logit_test

    # DataFrames scoring (pour audit)
    score_df_train = pd.DataFrame(
        {
            'score': score_train,
            'pd_pred': pd_pred_train,
            'logit': logit_train,
            'flag_défaut': y_train.values,
        },
        index=y_train.index,
    )
    score_df_test = pd.DataFrame(
        {
            'score': score_test,
            'pd_pred': pd_pred_test,
            'logit': logit_test,
            'flag_défaut': y_test.values,
        },
        index=y_test.index,
    )

    # Ajout id_tiers si disponible
    if 'id_tiers' in df.columns:
        score_df_train['id_tiers'] = df.loc[score_df_train.index, 'id_tiers'].astype(str)
        score_df_test['id_tiers'] = df.loc[score_df_test.index, 'id_tiers'].astype(str)

    # Contrôle monotonicité : score ↑ => PD ↓ (corr négative)
    corr_train = float(pd.Series(score_df_train['score']).corr(pd.Series(score_df_train['pd_pred'])))
    corr_test = float(pd.Series(score_df_test['score']).corr(pd.Series(score_df_test['pd_pred'])))
    print(f"Corr(score, pd_pred) Train : {corr_train:.4f}")
    print(f"Corr(score, pd_pred) Test  : {corr_test:.4f}")
    if corr_train >= 0 or corr_test >= 0:
        print("⚠ Alerte: corr(score, pd_pred) devrait être négative (score↑ => risque↓)")
    else:
        print("✓ Relation monotone OK: score↑ => PD↓")

    # Déciles (10 bins) et tableau de bandes
    def _score_bands_table(score_df: pd.DataFrame, label: str) -> pd.DataFrame:
        tmp = score_df.copy()
        tmp['decile'] = pd.qcut(tmp['score'], 10, labels=False, duplicates='drop') + 1
        agg = (
            tmp.groupby('decile')
            .agg(
                nb=('flag_défaut', 'size'),
                default_rate_obs=('flag_défaut', 'mean'),
                pd_mean=('pd_pred', 'mean'),
                score_mean=('score', 'mean'),
                score_min=('score', 'min'),
                score_max=('score', 'max'),
            )
            .reset_index()
        )
        agg['dataset'] = label
        # Trier du score le plus bas au plus haut (risque devrait diminuer)
        agg = agg.sort_values('score_mean', ascending=True).reset_index(drop=True)
        return agg

    score_bands_train = _score_bands_table(score_df_train, label='Train')
    score_bands = _score_bands_table(score_df_test, label='Test')

    print("\nScore bands (déciles) - Test (triés par score croissant):")
    print(
        score_bands[[
            'decile', 'nb', 'default_rate_obs', 'pd_mean', 'score_mean', 'score_min', 'score_max'
        ]].to_string(
            index=False,
            formatters={
                'default_rate_obs': '{:.4%}'.format,
                'pd_mean': '{:.4%}'.format,
                'score_mean': '{:.2f}'.format,
                'score_min': '{:.2f}'.format,
                'score_max': '{:.2f}'.format,
            },
        )
    )

    # Check tendance: le taux défaut observé augmente quand score baisse
    dr = score_bands['default_rate_obs'].values
    trend_ok = bool(np.all(np.diff(dr) <= 1e-12))
    if trend_ok:
        print("✓ Tendance OK: taux défaut observé décroît quand le score augmente")
    else:
        # check plus souple via corr entre score_mean et default_rate_obs
        trend_corr = float(pd.Series(score_bands['score_mean']).corr(pd.Series(score_bands['default_rate_obs'])))
        print(f"⚠ Tendance non strictement monotone. Corr(score_mean, default_rate_obs)={trend_corr:.4f} (attendu < 0)")

    # Sanity check: 10 clients score le plus bas et le plus haut (Test)
    cols_show = ['score', 'pd_pred', 'flag_défaut']
    if 'id_tiers' in score_df_test.columns:
        cols_show = ['id_tiers'] + cols_show

    lowest10 = score_df_test.sort_values('score', ascending=True).head(10)[cols_show]
    highest10 = score_df_test.sort_values('score', ascending=False).head(10)[cols_show]
    print("\n10 clients avec score le PLUS BAS (Test):")
    print(lowest10.to_string(index=False, formatters={'score': '{:.2f}'.format, 'pd_pred': '{:.4%}'.format}))
    print("\n10 clients avec score le PLUS HAUT (Test):")
    print(highest10.to_string(index=False, formatters={'score': '{:.2f}'.format, 'pd_pred': '{:.4%}'.format}))

    # ------------------------------------------------------------------------
    # OPTIMISATION DU SEUIL (TEST) : 0.01 -> 0.50 (pas 0.01)
    # ------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("OPTIMISATION DU SEUIL (TEST) : precision/recall/F1")
    print("-" * 80)

    thresholds = np.round(np.arange(0.01, 0.50 + 1e-9, 0.01), 2)
    rows = []
    for t in thresholds:
        y_pred_t = (proba_defaut_no_smote >= t).astype(int)
        prec = float(precision_score(y_test, y_pred_t, zero_division=0))
        rec = float(recall_score(y_test, y_pred_t, zero_division=0))
        f1 = float(f1_score(y_test, y_pred_t, zero_division=0))
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, y_pred_t, labels=[0, 1]).ravel()
        flagged_pct = float(np.mean(y_pred_t))
        rows.append({
            'threshold': float(t),
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'flagged_pct': flagged_pct,
            'tn': int(tn_t), 'fp': int(fp_t), 'fn': int(fn_t), 'tp': int(tp_t),
        })

    thr_table = pd.DataFrame(rows)

    # 1) Seuil qui maximise F1
    best_f1_idx = int(thr_table['f1'].idxmax())
    best_f1 = thr_table.loc[best_f1_idx]

    # 2) Seuil qui donne recall ~ 0.30 (si possible)
    target_recall = 0.30
    best_recall_idx = int((thr_table['recall'] - target_recall).abs().idxmin())
    best_recall = thr_table.loc[best_recall_idx]
    recall_gap = float(abs(best_recall['recall'] - target_recall))

    # 3) Seuil : précision max sous recall >= 0.10
    min_recall = 0.10
    feasible = thr_table[thr_table['recall'] >= min_recall].copy()
    best_prec = None
    if len(feasible) == 0:
        print(f"⚠ Aucun seuil dans [0.01,0.50] n'atteint recall >= {min_recall:.2f}")
    else:
        max_prec = feasible['precision'].max()
        feasible_max = feasible[feasible['precision'] == max_prec]
        # tie-breaker: plus grand recall, puis seuil le plus haut (moins de flaggés)
        feasible_max = feasible_max.sort_values(['recall', 'threshold'], ascending=[False, False])
        best_prec = feasible_max.iloc[0]

    def _print_threshold_report(tag: str, row: pd.Series) -> None:
        t = float(row['threshold'])
        y_pred_t = (proba_defaut_no_smote >= t).astype(int)
        cm_t = confusion_matrix(y_test, y_pred_t, labels=[0, 1])
        print(f"\n[{tag}] seuil={t:.2f}")
        print(pd.DataFrame(cm_t, index=['Réel_0', 'Réel_1'], columns=['Prédit_0', 'Prédit_1']))
        print(
            f"precision={float(row['precision']):.4f} | recall={float(row['recall']):.4f} | "
            f"F1={float(row['f1']):.4f} | % clients flaggés={float(row['flagged_pct'])*100:.2f}%"
        )

    _print_threshold_report('Max F1', best_f1)
    _print_threshold_report('Recall ~ 0.30', best_recall)
    if best_prec is not None:
        _print_threshold_report('Max precision (recall>=0.10)', best_prec)

    if recall_gap > 0.05:
        print(
            f"⚠ Recall cible 0.30 non atteinte de près : meilleur recall={float(best_recall['recall']):.4f} "
            f"(écart={recall_gap:.4f}) au seuil={float(best_recall['threshold']):.2f}"
        )

    # Tableau résumé
    summary_rows = [
        {'critere': 'Max F1', **best_f1.to_dict()},
        {'critere': 'Recall ~ 0.30', **best_recall.to_dict()},
    ]
    if best_prec is not None:
        summary_rows.append({'critere': 'Max precision (recall>=0.10)', **best_prec.to_dict()})

    summary = pd.DataFrame(summary_rows)
    summary['flagged_pct'] = summary['flagged_pct'] * 100
    summary = summary[[
        'critere', 'threshold', 'precision', 'recall', 'f1', 'flagged_pct',
        'tn', 'fp', 'fn', 'tp'
    ]]
    print("\nTableau résumé (Test) :")
    print(
        summary.to_string(
            index=False,
            formatters={
                'threshold': '{:.2f}'.format,
                'precision': '{:.4f}'.format,
                'recall': '{:.4f}'.format,
                'f1': '{:.4f}'.format,
                'flagged_pct': '{:.2f}'.format,
            },
        )
    )

    # ------------------------------------------------------------------------
    # SCORECARD GRID + LIVRABLE EXCEL
    # ------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("EXPORT LIVRABLE EXCEL")
    print("-" * 80)

    # 1) Scorecard_Grid (Variable, Bin/Modalité, WoE, Coef, Points)
    coef_map = pd.Series(np.ravel(model_no_smote.coef_), index=selected_features).astype(float)
    scorecard_rows = []
    for var in selected_features:
        woe_dict = woe_mappings.get(var, {})
        if not isinstance(woe_dict, dict) or len(woe_dict) == 0:
            # fallback : on garde une ligne neutre si mapping absent
            scorecard_rows.append(
                {
                    'Variable': var,
                    'Bin/Modalité': '<missing_mapping>',
                    'WoE': 0.0,
                    'Coef': float(coef_map.get(var, 0.0)),
                    'Points': 0.0,
                }
            )
            continue

        for modality, woe_val in woe_dict.items():
            w = float(woe_val)
            c = float(coef_map.get(var, 0.0))
            points = float(-Factor * c * w)
            scorecard_rows.append(
                {
                    'Variable': var,
                    'Bin/Modalité': str(modality),
                    'WoE': w,
                    'Coef': c,
                    'Points': points,
                }
            )

    scorecard_table = pd.DataFrame(scorecard_rows)
    scorecard_table = scorecard_table.sort_values(['Variable', 'Points'], ascending=[True, False]).reset_index(drop=True)

    # 2) Data_Complete : base nettoyée + Partition + flag_défaut + pd_pred + score
    data_complete = df.copy()
    partition = pd.Series(index=df.index, data=np.nan, dtype=object)
    partition.loc[y_train.index] = 'Train'
    partition.loc[y_test.index] = 'Test'
    data_complete['Partition'] = partition

    # Ajout score/pd_pred depuis score_df_train/test (index-align)
    data_complete['pd_pred'] = np.nan
    data_complete['score'] = np.nan
    data_complete.loc[score_df_train.index, 'pd_pred'] = score_df_train['pd_pred'].values
    data_complete.loc[score_df_train.index, 'score'] = score_df_train['score'].values
    data_complete.loc[score_df_test.index, 'pd_pred'] = score_df_test['pd_pred'].values
    data_complete.loc[score_df_test.index, 'score'] = score_df_test['score'].values

    # Assurer flag_défaut présent
    if 'flag_défaut' not in data_complete.columns:
        data_complete['flag_défaut'] = np.nan
        data_complete.loc[y_train.index, 'flag_défaut'] = y_train.values
        data_complete.loc[y_test.index, 'flag_défaut'] = y_test.values

    # Option : ne garder que lignes train/test
    data_complete = data_complete[data_complete['Partition'].isin(['Train', 'Test'])].copy()

    # 3) Train_Test_Result : WoE features (selected_features) + y + Partition
    train_test_result = pd.concat(
        [
            pd.concat(
                [
                    X_train_model.copy().assign(Partition='Train', flag_défaut=y_train.values),
                ],
                axis=1,
            ),
            pd.concat(
                [
                    X_test_model.copy().assign(Partition='Test', flag_défaut=y_test.values),
                ],
                axis=1,
            ),
        ],
        axis=0,
    ).reset_index(drop=False)
    train_test_result = train_test_result.rename(columns={'index': 'row_index'})

    # 4) Train_SMOTE : train après SMOTE (WoE) utilisé pour fit du modèle SMOTE (audit)
    # X_train_smote/y_train_smote existent depuis le bloc "SMOTE POST-WoE".
    train_smote_df = pd.DataFrame(np.asarray(X_train_smote), columns=selected_features)
    train_smote_df['flag_défaut'] = np.asarray(y_train_smote).astype(int)
    train_smote_df['Partition'] = 'Train_SMOTE'

    # 5) Model_Coefficients
    model_coefficients = pd.DataFrame(
        {
            'Variable': selected_features,
            'coef': [float(coef_map[v]) for v in selected_features],
        }
    )
    model_coefficients = model_coefficients.sort_values('coef', key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    model_coefficients['intercept'] = intercept

    # 6) Score_Bands (export Train + Test)
    score_bands_export = pd.concat([score_bands_train, score_bands], ignore_index=True)

    # 7) Export Excel multi-onglets
    output_xlsx = 'Livrable_Projet_Scoring.xlsx'
    with pd.ExcelWriter(output_xlsx, engine='openpyxl') as writer:
        data_complete.to_excel(writer, sheet_name='Data_Complete', index=False)
        train_test_result.to_excel(writer, sheet_name='Train_Test_Result', index=False)
        train_smote_df.to_excel(writer, sheet_name='Train_SMOTE', index=False)
        iv_table.to_excel(writer, sheet_name='IV_Table', index=False)
        corr.to_excel(writer, sheet_name='Correlation_WoE')
        model_coefficients.to_excel(writer, sheet_name='Model_Coefficients', index=False)
        score_bands_export.to_excel(writer, sheet_name='Score_Bands', index=False)
        scorecard_table.to_excel(writer, sheet_name='Scorecard_Grid', index=False)

    print(f"✓ Fichier Excel exporté : {output_xlsx}")
except Exception as e:
    print(f"⚠ Matrice de confusion non calculée : {type(e).__name__}: {e}")

# Coefficients (modèle sans SMOTE, plus interprétable en général)
coefs = pd.Series(np.ravel(model_no_smote.coef_), index=selected_features)
coef_table = (
    pd.DataFrame({'Variable': coefs.index, 'coef': coefs.values, 'abs_coef': np.abs(coefs.values)})
    .sort_values('abs_coef', ascending=False)
)
print(f"\nIntercept (no_smote) : {float(model_no_smote.intercept_[0]):.6f}")
print("\nCoefficients (no_smote) triés par |coef| décroissant :")
print(coef_table[['Variable', 'coef']].to_string(index=False))