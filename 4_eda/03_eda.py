import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

plt.style.use("ggplot")
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["grid.color"] = "#e0e0e0"

FIGDIR = "4_eda/figures"
DB_PATH = "3_storage/survey.db"
RAW_PATH = "1_data_acquisition/raw/survey_results_public.csv"
CLEAN_PATH = "2_etl/survey_cleaned.csv"

BLUE = "#4472C4"
GRAY = "#A5A5A5"
LIGHT_BLUE = "#5B9BD5"
DARK_BLUE = "#2F5597"
RED = "#C00000"
ORANGE = "#ED7D31"
GREEN = "#70AD47"


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"{FIGDIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {name}.png")


def missingness_chart():
    raw_full = pd.read_csv(RAW_PATH)
    missing_pct = (raw_full.isnull().sum() / len(raw_full) * 100).sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 6))
    missing_pct.plot(kind="barh", ax=ax, color=GRAY)
    ax.set_xlabel("% Missing")
    ax.set_title("Top 20 Columns by Missing Data (Raw Dataset)")
    save_fig("01_missingness")


def salary_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(df["ConvertedCompYearly"], bins=50, color=BLUE, edgecolor="white")
    axes[0].set_xlabel("Annual Salary (USD)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Salary Distribution")
    axes[1].boxplot(df["ConvertedCompYearly"].dropna(), vert=True,
                    patch_artist=True,
                    boxprops=dict(facecolor=LIGHT_BLUE, color=DARK_BLUE),
                    medianprops=dict(color=RED),
                    whiskerprops=dict(color=DARK_BLUE),
                    capprops=dict(color=DARK_BLUE))
    axes[1].set_ylabel("Annual Salary (USD)")
    axes[1].set_title("Salary Box Plot")
    save_fig("02_salary_distribution")


def salary_by_education(df):
    order = ["No degree", "Bachelors", "Masters", "Doctoral", "Other"]
    present = [e for e in order if e in df["EdLevel"].values]
    fig, ax = plt.subplots(figsize=(10, 5))
    bp = sns.boxplot(data=df, x="EdLevel", y="ConvertedCompYearly", order=present, ax=ax,
                     color=LIGHT_BLUE)
    ax.set_xlabel("Education Level")
    ax.set_ylabel("Salary (USD)")
    ax.set_title("Salary by Education Level")
    save_fig("03_salary_by_education")


def salary_by_experience(df):
    subset = df.dropna(subset=["WorkExp", "ConvertedCompYearly"])
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(subset["WorkExp"], subset["ConvertedCompYearly"], alpha=0.05, s=5, color=BLUE)
    z = np.polyfit(subset["WorkExp"], subset["ConvertedCompYearly"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, subset["WorkExp"].max(), 100)
    ax.plot(x_line, p(x_line), color=RED, linewidth=2)
    ax.set_xlabel("Years of Work Experience")
    ax.set_ylabel("Salary (USD)")
    ax.set_title("Salary vs Work Experience")
    save_fig("04_salary_vs_experience")


def salary_by_remote(df):
    if "RemoteWork" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(data=df.dropna(subset=["RemoteWork"]), x="RemoteWork",
                   y="ConvertedCompYearly", ax=ax, color=LIGHT_BLUE)
    ax.set_xlabel("Work Arrangement")
    ax.set_ylabel("Salary (USD)")
    ax.set_title("Salary by Remote Work Status")
    save_fig("05_salary_by_remote")


def top_languages_salary(df):
    rows = []
    for _, row in df.iterrows():
        if pd.isna(row.get("LanguageHaveWorkedWith")):
            continue
        for lang in row["LanguageHaveWorkedWith"].split(";"):
            rows.append({"language": lang.strip(), "salary": row["ConvertedCompYearly"]})
    lang_df = pd.DataFrame(rows)
    medians = lang_df.groupby("language")["salary"].agg(["median", "count"])
    medians = medians[medians["count"] >= 100].sort_values("median", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(medians.index, medians["median"], color=BLUE)
    ax.set_xlabel("Median Salary (USD)")
    ax.set_title("Top 15 Languages by Median Salary (min 100 respondents)")
    save_fig("06_languages_salary")


def ai_vs_salary(df):
    if "AISelect" not in df.columns:
        print("  Skipping AI vs salary (column missing)")
        return
    subset = df.dropna(subset=["AISelect", "salary_bracket"])
    ct = pd.crosstab(subset["AISelect"], subset["salary_bracket"], normalize="index") * 100
    bracket_order = ["<50K", "50-100K", "100-150K", "150K+"]
    ct = ct[bracket_order]

    ai_order = [
        "No, and I don't plan to",
        "No, but I plan to soon",
        "Yes, I use AI tools monthly or infrequently",
        "Yes, I use AI tools weekly",
        "Yes, I use AI tools daily",
    ]
    ct = ct.reindex([a for a in ai_order if a in ct.index])

    short_labels = {
        "No, and I don't plan to": "No, won't",
        "No, but I plan to soon": "No, plan to",
        "Yes, I use AI tools monthly or infrequently": "Monthly",
        "Yes, I use AI tools weekly": "Weekly",
        "Yes, I use AI tools daily": "Daily",
    }
    ct.index = [short_labels.get(i, i) for i in ct.index]

    colors = [GRAY, ORANGE, GREEN, BLUE]
    fig, ax = plt.subplots(figsize=(10, 6))
    ct.plot(kind="bar", stacked=True, ax=ax, color=colors, edgecolor="white")
    ax.set_ylabel("% of Respondents")
    ax.set_xlabel("AI Tool Usage")
    ax.set_title("Salary Bracket Distribution by AI Tool Adoption")
    ax.legend(title="Salary Bracket", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.tick_params(axis='x', rotation=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f%%", label_type="center", fontsize=8)
    save_fig("07_ai_salary")


def bracket_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    df["salary_bracket"].value_counts().sort_index().plot(kind="bar", ax=ax, color=BLUE, edgecolor="white")
    ax.set_xlabel("Salary Bracket")
    ax.set_ylabel("Count")
    ax.set_title("Salary Bracket Distribution")
    ax.tick_params(axis='x', rotation=0)
    save_fig("08_bracket_distribution")


def correlation_heatmap(df):
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric.corr(), annot=True, cmap="Blues", fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap (Numeric Features)")
    save_fig("09_correlation_heatmap")


def run_sql_queries():
    print("\n=== SQL Query Demonstrations ===\n")
    conn = sqlite3.connect(DB_PATH)

    print("-- Top 10 Languages by Average Salary (JOIN query) --")
    q1 = pd.read_sql_query("""
        SELECT dl.language,
               ROUND(AVG(d.converted_comp_yearly)) as avg_salary,
               COUNT(*) as n
        FROM developers d
        JOIN dev_languages dl ON d.id = dl.developer_id
        GROUP BY dl.language
        HAVING n >= 100
        ORDER BY avg_salary DESC
        LIMIT 10
    """, conn)
    print(q1.to_string(index=False))

    print("\n-- Salary Bracket by Education (GROUP BY) --")
    q2 = pd.read_sql_query("""
        SELECT ed_level, salary_bracket, COUNT(*) as n
        FROM developers
        GROUP BY ed_level, salary_bracket
        ORDER BY ed_level, salary_bracket
    """, conn)
    print(q2.to_string(index=False))

    print("\n-- Top 10 Countries by Average Salary --")
    q3 = pd.read_sql_query("""
        SELECT country,
               ROUND(AVG(converted_comp_yearly)) as avg_salary,
               COUNT(*) as n
        FROM developers
        GROUP BY country
        HAVING n >= 50
        ORDER BY avg_salary DESC
        LIMIT 10
    """, conn)
    print(q3.to_string(index=False))

    print("\n-- Average Salary by Remote Work Status --")
    q4 = pd.read_sql_query("""
        SELECT remote_work,
               ROUND(AVG(converted_comp_yearly)) as avg_salary,
               COUNT(*) as n
        FROM developers
        WHERE remote_work IS NOT NULL
        GROUP BY remote_work
        ORDER BY avg_salary DESC
    """, conn)
    print(q4.to_string(index=False))

    conn.close()


if __name__ == "__main__":
    print("Loading cleaned data...")
    df = pd.read_csv(CLEAN_PATH)
    print(f"Shape: {df.shape}\n")

    print("Summary statistics:")
    print(df.describe())
    print()

    print("Generating plots...")
    missingness_chart()
    salary_distribution(df)
    salary_by_education(df)
    salary_by_experience(df)
    salary_by_remote(df)
    top_languages_salary(df)
    ai_vs_salary(df)
    bracket_distribution(df)
    correlation_heatmap(df)

    run_sql_queries()

    print("\nEDA complete. All figures saved to 4_eda/figures/")
