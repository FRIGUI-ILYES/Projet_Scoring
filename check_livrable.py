import os
import pandas as pd
import openpyxl


def main() -> None:
    xlsx_path = r"c:\Users\ilyes\OneDrive\Desktop\scoring\Livrable_Projet_Scoring.xlsx"
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"Fichier introuvable: {xlsx_path}")

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)

    expected_sheets = [
        "Data_Complete",
        "Train_Test_Result",
        "Train_SMOTE",
        "IV_Table",
        "Correlation_WoE",
        "Model_Coefficients",
        "Score_Bands",
        "Scorecard_Grid",
    ]

    print("=== CHECK 1: Onglets attendus ===")
    print("Sheets:", wb.sheetnames)
    missing = [s for s in expected_sheets if s not in wb.sheetnames]
    extra = [s for s in wb.sheetnames if s not in expected_sheets]
    print("Missing:", missing)
    print("Extra:", extra)
    if missing:
        raise AssertionError(f"Onglets manquants: {missing}")

    print("\n=== CHECK 2: Onglets non vides (>=1 ligne de données) ===")
    empty = []
    for sheet in expected_sheets:
        ws = wb[sheet]
        max_row = ws.max_row or 0
        max_col = ws.max_column or 0

        has_data = False
        # Cherche une valeur non vide au-delà de la ligne d'en-tête
        for r in ws.iter_rows(
            min_row=2,
            max_row=min(200, max_row),
            min_col=1,
            max_col=min(50, max_col),
            values_only=True,
        ):
            if any(v is not None and (not (isinstance(v, str) and v.strip() == "")) for v in r):
                has_data = True
                break

        print(f"{sheet:18s} rows={max_row:5d} cols={max_col:3d} has_data={has_data}")
        if not has_data:
            empty.append(sheet)

    if empty:
        raise AssertionError(f"Onglets vides (pas de data): {empty}")

    print("\n=== CHECK 3: Data_Complete contient Train et Test ===")
    dc = pd.read_excel(xlsx_path, sheet_name="Data_Complete")
    if len(dc) == 0:
        raise AssertionError("Data_Complete est vide")
    if "Partition" not in dc.columns:
        raise AssertionError(f"Colonne 'Partition' absente: {dc.columns.tolist()}")

    parts = sorted(pd.Series(dc["Partition"]).dropna().astype(str).unique().tolist())
    print("Partitions uniques:", parts)
    if not ("Train" in parts and "Test" in parts):
        raise AssertionError(f"Partition n'a pas Train+Test: {parts}")

    print("\n=== CHECK 4: Scorecard_Grid exploitable (pas de NaN, points numériques) ===")
    sc = pd.read_excel(xlsx_path, sheet_name="Scorecard_Grid")
    if len(sc) == 0:
        raise AssertionError("Scorecard_Grid est vide")

    required_cols = ["Variable", "Bin/Modalité", "WoE", "Coef", "Points"]
    missing_cols = [c for c in required_cols if c not in sc.columns]
    print("Colonnes:", sc.columns.tolist())
    if missing_cols:
        raise AssertionError(f"Colonnes manquantes Scorecard_Grid: {missing_cols}")

    nan_counts = sc[required_cols].isna().sum().to_dict()
    print("NaN counts (required cols):", nan_counts)
    if any(v != 0 for v in nan_counts.values()):
        raise AssertionError(f"NaN détectés dans Scorecard_Grid: {nan_counts}")

    points = pd.to_numeric(sc["Points"], errors="coerce")
    non_numeric = int(points.isna().sum())
    print("Points non numériques (après coerce):", non_numeric)
    if non_numeric != 0:
        raise AssertionError("Certains Points ne sont pas numériques")

    print("\n=== CHECK 5: Images attendues ===")
    img_dir = r"c:\Users\ilyes\OneDrive\Desktop\scoring\images"
    expected_imgs = [
        "01_missing_values.png",
        "01b_target_distribution.png",
        "02_resampling_check.png",
        "03_correlation_matrix_fixed.png",
        "04_roc_curve.png",
    ]

    missing_img = []
    for f in expected_imgs:
        p = os.path.join(img_dir, f)
        ok = os.path.exists(p) and os.path.getsize(p) > 0
        print(f"{f:30s} exists_and_nonzero={ok}")
        if not ok:
            missing_img.append(f)

    if missing_img:
        raise AssertionError(f"Images manquantes/vides: {missing_img}")

    print("\n✅ Tous les contrôles sont OK.")


if __name__ == "__main__":
    main()
