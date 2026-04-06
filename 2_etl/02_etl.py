import pandas as pd
import sqlite3
import os

RAW_PATH = "1_data_acquisition/raw/survey_results_public.csv"
CLEAN_PATH = "2_etl/survey_cleaned.csv"
DICT_PATH = "2_etl/data_dictionary.csv"
DB_PATH = "3_storage/survey.db"

KEEP_COLS = [
    "MainBranch", "Employment", "RemoteWork", "EdLevel", "YearsCode",
    "WorkExp", "DevType", "OrgSize", "Country", "Age",
    "LanguageHaveWorkedWith", "WebframeHaveWorkedWith",
    "DatabaseHaveWorkedWith", "PlatformHaveWorkedWith",
    "AISelect", "AISent", "JobSat", "ConvertedCompYearly"
]

ED_MAP = {
    "Bachelor\u2019s degree (B.A., B.S., B.Eng., etc.)": "Bachelors",
    "Master\u2019s degree (M.A., M.S., M.Eng., MBA, etc.)": "Masters",
    "Some college/university study without earning a degree": "No degree",
    "Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)": "No degree",
    "Professional degree (JD, MD, Ph.D, Ed.D, etc.)": "Doctoral",
    "Associate degree (A.A., A.S., etc.)": "No degree",
    "Primary/elementary school": "No degree",
    "Other (please specify):": "Other",
}


def load_raw():
    print(f"Loading raw data from {RAW_PATH}...")
    df = pd.read_csv(RAW_PATH)
    print(f"  Raw shape: {df.shape}")
    return df


def clean_data(df):
    print("Cleaning data...")

    available = [c for c in KEEP_COLS if c in df.columns]
    missing = set(KEEP_COLS) - set(available)
    if missing:
        print(f"  Warning: columns not found in dataset: {missing}")
    df = df[available].copy()

    df = df.dropna(subset=["ConvertedCompYearly"])
    print(f"  After dropping missing salary: {len(df)}")

    df = df[(df["ConvertedCompYearly"] >= 1000) & (df["ConvertedCompYearly"] <= 500000)]
    print(f"  After removing salary outliers: {len(df)}")

    if "Employment" in df.columns:
        df = df[df["Employment"] == "Employed"]
        print(f"  After filtering employed: {len(df)}")

    for col in ["YearsCode", "WorkExp"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "EdLevel" in df.columns:
        df["EdLevel"] = df["EdLevel"].map(ED_MAP).fillna("Other")

    if "Country" in df.columns:
        top_countries = df["Country"].value_counts().head(20).index
        df["Country"] = df["Country"].where(df["Country"].isin(top_countries), "Other")

    df["salary_bracket"] = pd.cut(
        df["ConvertedCompYearly"],
        bins=[0, 50000, 100000, 150000, 500001],
        labels=["<50K", "50-100K", "100-150K", "150K+"],
        right=False
    )

    df = df.reset_index(drop=True)
    print(f"  Final cleaned shape: {df.shape}")
    print(f"  Salary bracket distribution:\n{df['salary_bracket'].value_counts().sort_index()}")
    return df


def save_cleaned(df):
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Saved cleaned data to {CLEAN_PATH}")


def create_db(df):
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE developers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            main_branch TEXT,
            employment TEXT,
            remote_work TEXT,
            ed_level TEXT,
            years_code REAL,
            work_exp REAL,
            dev_type TEXT,
            org_size TEXT,
            country TEXT,
            age TEXT,
            languages TEXT,
            frameworks TEXT,
            databases TEXT,
            platforms TEXT,
            ai_select TEXT,
            ai_sent TEXT,
            job_sat REAL,
            converted_comp_yearly REAL,
            salary_bracket TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE dev_languages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            developer_id INTEGER,
            language TEXT,
            FOREIGN KEY (developer_id) REFERENCES developers(id)
        )
    """)

    cur.execute("""
        CREATE TABLE dev_frameworks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            developer_id INTEGER,
            framework TEXT,
            FOREIGN KEY (developer_id) REFERENCES developers(id)
        )
    """)

    col_map = {
        "MainBranch": "main_branch", "Employment": "employment",
        "RemoteWork": "remote_work", "EdLevel": "ed_level",
        "YearsCode": "years_code", "WorkExp": "work_exp",
        "DevType": "dev_type", "OrgSize": "org_size", "Country": "country",
        "Age": "age", "LanguageHaveWorkedWith": "languages",
        "WebframeHaveWorkedWith": "frameworks",
        "DatabaseHaveWorkedWith": "databases", "PlatformHaveWorkedWith": "platforms",
        "AISelect": "ai_select", "AISent": "ai_sent", "JobSat": "job_sat",
        "ConvertedCompYearly": "converted_comp_yearly", "salary_bracket": "salary_bracket"
    }
    db_df = df.rename(columns=col_map)
    db_cols = [v for v in col_map.values() if v in db_df.columns]
    db_df = db_df[db_cols]

    db_df.to_sql("developers", conn, if_exists="append", index=False)

    print("Populating junction tables...")
    rows = conn.execute("SELECT id, languages FROM developers WHERE languages IS NOT NULL").fetchall()
    lang_data = []
    for dev_id, langs in rows:
        for lang in langs.split(";"):
            lang = lang.strip()
            if lang:
                lang_data.append((dev_id, lang))
    cur.executemany("INSERT INTO dev_languages (developer_id, language) VALUES (?, ?)", lang_data)
    print(f"  dev_languages: {len(lang_data)} rows")

    rows = conn.execute("SELECT id, frameworks FROM developers WHERE frameworks IS NOT NULL").fetchall()
    fw_data = []
    for dev_id, fws in rows:
        for fw in fws.split(";"):
            fw = fw.strip()
            if fw:
                fw_data.append((dev_id, fw))
    cur.executemany("INSERT INTO dev_frameworks (developer_id, framework) VALUES (?, ?)", fw_data)
    print(f"  dev_frameworks: {len(fw_data)} rows")

    conn.commit()
    conn.close()
    print(f"SQLite database saved to {DB_PATH}")


def write_data_dictionary():
    dictionary = pd.DataFrame([
        ["main_branch", "text", "MainBranch", "Professional coding status", "No changes"],
        ["employment", "text", "Employment", "Employment status", "Filtered to 'Employed' only"],
        ["remote_work", "text", "RemoteWork", "Work arrangement", "No changes"],
        ["ed_level", "text", "EdLevel", "Highest education level", "Mapped to 5 categories"],
        ["years_code", "float", "YearsCode", "Total years coding", "Already numeric in 2025"],
        ["work_exp", "float", "WorkExp", "Years of professional work experience", "Already numeric in 2025"],
        ["dev_type", "text", "DevType", "Developer role(s)", "No changes"],
        ["org_size", "text", "OrgSize", "Organization size", "No changes"],
        ["country", "text", "Country", "Respondent country", "Top 20 kept, rest -> 'Other'"],
        ["age", "text", "Age", "Respondent age range", "No changes"],
        ["languages", "text", "LanguageHaveWorkedWith", "Languages used (semicolon-sep)", "No changes; exploded into dev_languages table"],
        ["frameworks", "text", "WebframeHaveWorkedWith", "Web frameworks used (semicolon-sep)", "No changes; exploded into dev_frameworks table"],
        ["databases", "text", "DatabaseHaveWorkedWith", "Databases used (semicolon-sep)", "No changes"],
        ["platforms", "text", "PlatformHaveWorkedWith", "Cloud platforms used (semicolon-sep)", "No changes"],
        ["ai_select", "text", "AISelect", "Uses AI in dev process", "No changes"],
        ["ai_sent", "text", "AISent", "Sentiment toward AI tools", "No changes"],
        ["job_sat", "float", "JobSat", "Job satisfaction (0-10 scale)", "Numeric in 2025"],
        ["converted_comp_yearly", "float", "ConvertedCompYearly", "Annual salary in USD", "Filtered to $1K-$500K range"],
        ["salary_bracket", "text", "(derived)", "Binned salary", "<50K, 50-100K, 100-150K, 150K+"],
    ], columns=["column", "type", "source_column", "description", "cleaning_notes"])
    dictionary.to_csv(DICT_PATH, index=False)
    print(f"Data dictionary saved to {DICT_PATH}")


if __name__ == "__main__":
    df = load_raw()
    df = clean_data(df)
    save_cleaned(df)
    create_db(df)
    write_data_dictionary()
    print("\nETL complete.")
