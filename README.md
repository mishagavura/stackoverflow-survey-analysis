# Predicting Developer Salaries from Stack Overflow 2025 Survey

**COSC 301 — Data Analytics Project**
**Author:** Misha Gavura

## Overview

Analysis of ~49K Stack Overflow developer survey responses to predict salary brackets using tech stack, experience, education, and geographic features. The pipeline covers data acquisition, cleaning, storage in SQLite, exploratory analysis, and salary prediction using machine learning.

## Dataset

**Stack Overflow 2025 Annual Developer Survey**
- Source: https://survey.stackoverflow.co/
- License: Open Database License (ODbL) v1.0
- ~49,000 respondents, 170 columns covering salary, tech stacks, experience, education, AI tool usage, and job satisfaction

### How to get the data

1. Go to https://survey.stackoverflow.co/ and download the 2025 survey results
2. Extract the ZIP file
3. Place `survey_results_public.csv` into `1_data_acquisition/raw/`

## Tools Used

| Tool | Purpose | Where Used |
|------|---------|------------|
| **Python** (pandas, scikit-learn, matplotlib, seaborn) | ETL, EDA, modeling, visualization | `2_etl/`, `4_eda/`, `5_prediction/` |
| **SQLite** | Structured storage with normalized schema, SQL queries | `3_storage/`, queried in `4_eda/` |
| **Bash / command-line** | Initial data profiling and validation | `1_data_acquisition/` |

## How to Run

```bash
pip install -r requirements.txt

# 1. Download survey data into 1_data_acquisition/raw/ (see above)

# 2. Profile raw data (bash — Tool #3)
bash 1_data_acquisition/01_profile.sh

# 3. Clean data and load into SQLite
python 2_etl/02_etl.py

# 4. Run exploratory data analysis
python 4_eda/03_eda.py

# 5. Train prediction models
python 5_prediction/04_predict.py
```

All scripts are run from the project root directory.

## Project Structure

```
project/
├── README.md
├── requirements.txt
├── .gitignore
│
├── 1_data_acquisition/          # Stage 1: Data Acquisition
│   ├── raw/                     # Raw survey CSV (not tracked in git)
│   │   ├── survey_results_public.csv
│   │   └── survey_results_schema.csv
│   ├── 01_profile.sh            # Bash data profiling script
│   ├── data_profile.txt         # Profiling output
│   └── 2025_Developer_Survey_Tool.pdf
│
├── 2_etl/                       # Stage 2: ETL / Cleaning
│   ├── 02_etl.py                # Cleaning + SQLite load script
│   ├── survey_cleaned.csv       # Cleaned dataset
│   └── data_dictionary.csv      # Field descriptions + transformations
│
├── 3_storage/                   # Stage 3: Database Storage
│   └── survey.db                # SQLite database (3 normalized tables)
│
├── 4_eda/                       # Stage 4: Exploratory Data Analysis
│   ├── 03_eda.py                # EDA plots + SQL query demos
│   └── figures/                 # All EDA visualizations
│
├── 5_prediction/                # Stage 5: Applied Task (Prediction)
│   ├── 04_predict.py            # Salary bracket classifier
│   └── figures/                 # Confusion matrices, feature importance
│
└── 6_reporting/                 # Stage 6: Final Report
    └── (report PDF goes here)
```

## Analytics Questions

1. **Which technology combinations are associated with the highest salaries**, controlling for experience?
2. **Does AI tool adoption correlate with higher developer satisfaction** or self-assessed productivity?
3. **Can we predict a developer's salary bracket** based on their stack, experience, education, and region?

## Pipeline Summary

1. **Data Acquisition** (`1_data_acquisition/`) — Download SO 2025 survey CSV (49K+ rows), profile with bash
2. **ETL** (`2_etl/`) — Drop missing salaries, filter outliers ($1K–$500K), simplify education categories, bucket countries, create salary brackets
3. **Storage** (`3_storage/`) — Normalized SQLite schema with `developers`, `dev_languages`, and `dev_frameworks` tables
4. **EDA** (`4_eda/`) — Missingness analysis, salary distributions, salary by education/experience/remote work, top languages by salary, AI adoption vs satisfaction, correlation heatmap. SQL queries demonstrate JOINs and GROUP BY
5. **Prediction** (`5_prediction/`) — Salary bracket classification (<50K, 50–100K, 100–150K, 150K+) using logistic regression (baseline) vs random forest (improved). Evaluated with accuracy, macro F1, confusion matrices, and feature importance
6. **Reporting** (`6_reporting/`) — Final report PDF with visuals, narrative, and limitations

## Limitations

- **Self-reported salary data** — no verification, subject to response bias
- **~26% missing salary values** — selection bias; higher earners may be more/less likely to report
- **Survey population bias** — skews toward English-speaking, web-focused Stack Overflow users
- **Salary brackets are arbitrary bins** — different cutoffs would yield different results
- **Cross-sectional data** — correlations, not causal claims
- **Currency conversion** — all salaries converted to USD using a single exchange rate date

## Data Dictionary

See `2_etl/data_dictionary.csv` for full field descriptions and transformation notes.

## References

- Stack Overflow Developer Survey 2025: https://survey.stackoverflow.co/
- scikit-learn documentation: https://scikit-learn.org/
- pandas documentation: https://pandas.pydata.org/
