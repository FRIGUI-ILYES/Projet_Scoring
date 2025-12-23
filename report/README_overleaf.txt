Overleaf (compilation)

1) Uploadez le dossier `report/` sur Overleaf (ou zippez-le).
2) Assurez-vous que le fichier principal est `main.tex`.
3) Les figures sont dans `figures/` et les tables dans `tables/`.
4) Les chiffres (macros) et tables sont générés depuis l'Excel par:
   python report/generate_report_assets.py

Fichiers clés:
- main.tex
- sections/*.tex
- tables/*.tex (auto-générés)
- outputs/numbers.tex (auto-généré)
- figures/*.png
