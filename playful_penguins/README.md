# LaserCut GmbH – DSF4E Challenge I (group playful_penguins)

Integration of the sales data with 80 DXF drawings, data-quality checks, customer analysis and
complexity-related features (provided, corrected and additional) for LaserCut's new billing system.

## Contents

| file / folder | content |
|---|---|
| `presentation/playful_penguins_presentation.pptx` | presentation slides (main part + appendix, speaker notes included); `.pdf` = the same slides as PDF |
| `1-Data_Prep.ipynb` | data preparation: quality checks and cleaning of the sales data, linking with the DXF files, validation of the provided helper functions, feature calculation, imputation of missing customers/quantities, export |
| `2-EDA.ipynb` | explorative data analysis: customer structure, provided complexity features (univariate, bivariate/multivariate, outliers, PCA), interpretation and limitations |
| `3-Additional_Features.ipynb` | additional complexity features: definition and technical relevance, validation on selected drawings, analysis, added value |
| `helpers.py` | **final, corrected** helper functions (bounding box, cutting length, holes, contours, additional features, plotting) |
| `helpers_original.py` | helper functions as provided – only used in `1-Data_Prep.ipynb` to show and quantify their errors |
| `plot_style.py` | shared plot settings (fixed colour and marker per customer) and small plotting helpers |
| `slide_figures.py` | simplified, large-font figures for the presentation (`reports/figures/slides/`) |
| `data/raw/` | original data, unchanged: `customers_sales.csv` and `dxf/Geo (1).DXF … Geo (80).DXF` |
| `data/interim/` | `sales_clean.csv` (cleaned sales data), `dxf_features.csv` (features per drawing), `feature_validation.csv` (original vs. corrected features) |
| `data/processed/` | `parts_dataset.csv` – one row per part (80 rows), used by all analyses; `holes_dataset.csv` – one row per hole / inner contour (752 rows) |
| `reports/figures/` | all figures (`val_*` validation, `eda_*` EDA, `add_*` additional features); `slides/` = figures used on the main slides |

## Requirements

`requirements.txt` pins the exact versions we tested (with Python 3.15). numpy 2.5.5 needs **Python ≥ 3.12**:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

With an older Python, install the packages without pins instead (matplotlib ≥ 3.10 is required for `boxplot(orientation=...)`):

```bash
pip install pandas numpy "matplotlib>=3.10" seaborn ezdxf shapely jupyter nbconvert
```

## How to run

Start Jupyter **in this folder** (all paths are relative to it) and run the notebooks in this order:

1. `1-Data_Prep.ipynb` – creates `data/interim/`, `data/processed/` and the validation figures (≈ 1 min)
2. `2-EDA.ipynb` – reads `data/processed/parts_dataset.csv`
3. `3-Additional_Features.ipynb` – reads `data/processed/parts_dataset.csv` and `holes_dataset.csv`
4. `python slide_figures.py` – figures for the presentation (optional)

or from the command line:

```bash
for nb in 1-Data_Prep 2-EDA 3-Additional_Features; do
    jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
python slide_figures.py
```

Notebooks 2 and 3 only read the processed data (and the raw drawings for plots and validation); they never change the data.

## Main data decisions (details in `1-Data_Prep.ipynb`)

* Customer name variants unified (`AutoPart AG` → `AutoParts AG`, `Metalform SA` → `MetalForm SA`, trailing blanks), 4 exact duplicate rows removed.
* Customer = company + branch (5 customers: AutoParts Berlin and Munich, MetalForm Frankfurt, PrecisionCut Stuttgart, TechFab Hamburg).
* 5 drawings without sales record (Geo 16, 18, 45, 72, 73): customer assigned by the 5 most similar parts (log-scaled, standardised geometry features), quantity = median of that customer; flagged in `is_imputed` / `impute_confidence`.
* The provided `helpers.py` was corrected (arcs in the bounding box, arc angle, construction lines in the cutting length, hole detection without polylines). The corrected functions are validated against the CAD header extents, analytic lengths and visual checks of all 80 drawings.

Units: lengths in mm, areas in mm², `total_cutting_length_m` in m, quantities in pieces.
