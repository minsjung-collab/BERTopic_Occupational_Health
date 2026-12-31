# -*- coding: utf-8 -*-

"""
BERTopic Baseline Analysis
Occupational Health Journals, 2016-2025

Final corpus:
N = 3,190

Journals:
1. Occupational and Environmental Medicine (OEM)
2. Scandinavian Journal of Work, Environment & Health (SJWEH)
3. Journal of Occupational Health (JOH)
4. Occupational Medicine (OM)

Text used for BERTopic:
Title + Abstract

Author keywords and MeSH terms are retained as metadata
but are NOT used as BERTopic input.

This is the FIRST baseline model.
No topic reduction is performed at this stage.
"""

# ============================================================
# 0. IMPORTS
# ============================================================

import os
import re
import random
import warnings

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from sklearn.feature_extraction.text import CountVectorizer

from umap import UMAP
from hdbscan import HDBSCAN

from bertopic import BERTopic

warnings.filterwarnings("ignore")


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# 2. PATHS
# ============================================================

INPUT_FILE = "Occupational_Health_BERTopic_2016_2025.xlsx"  # corpus workbook (local path replaced for the repository)

OUTPUT_DIR = "BERTopic_Baseline_Results"  # local path replaced for the repository

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 3. CHECK INPUT FILE
# ============================================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        "\nInput Excel file was not found:\n"
        f"{INPUT_FILE}\n\n"
        "Please check the INPUT_FILE path."
    )

print("=" * 70)
print("BERTopic Baseline Analysis")
print("Occupational Health Literature, 2016-2025")
print("=" * 70)

print("\nInput file:")
print(INPUT_FILE)


# ============================================================
# 4. LOAD DATA
# ============================================================

print("\nLoading corpus...")

df = pd.read_excel(
    INPUT_FILE,
    sheet_name="Corpus"
)

print(f"Loaded records: {len(df):,}")


# ============================================================
# 5. BASIC DATA VALIDATION
# ============================================================

required_columns = [
    "PMID",
    "DOI",
    "Year",
    "Journal",
    "Title",
    "AbstractOnly",
    "CombinedText"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "\nThe following required columns are missing:\n"
        + ", ".join(missing_columns)
    )


# ============================================================
# 6. FIX YEAR TYPE
# ============================================================

df["Year"] = pd.to_numeric(
    df["Year"],
    errors="coerce"
)

if df["Year"].isna().any():
    raise ValueError(
        "Some records have missing publication years."
    )

df["Year"] = df["Year"].astype(int)


# ============================================================
# 7. FINAL CORPUS CHECK
# ============================================================

EXPECTED_N = 3190

if len(df) != EXPECTED_N:
    print(
        f"\nWARNING: Expected {EXPECTED_N:,} documents, "
        f"but found {len(df):,}."
    )

else:
    print(
        f"\nFinal corpus confirmed: {len(df):,} documents."
    )


# ============================================================
# 8. CREATE BERTopic TEXT
# ============================================================
#
# IMPORTANT:
# We deliberately use Title + Abstract only.
#
# MeSH and author keywords are retained as metadata,
# but are not included in the BERTopic corpus.
# ============================================================

def clean_for_embedding(text):
    if pd.isna(text):
        return ""

    text = str(text)

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


df["Title"] = df["Title"].fillna("").astype(str)
df["AbstractOnly"] = (
    df["AbstractOnly"]
    .fillna("")
    .astype(str)
)

df["BERTopicText"] = (
    df["Title"].apply(clean_for_embedding)
    + ". "
    + df["AbstractOnly"].apply(clean_for_embedding)
)

df["BERTopicText"] = (
    df["BERTopicText"]
    .str.replace(
        r"\s+",
        " ",
        regex=True
    )
    .str.strip()
)


# ============================================================
# 9. REMOVE EMPTY TEXT RECORDS
# ============================================================

before_text_filter = len(df)

df = df[
    df["BERTopicText"].str.len() > 0
].copy()

removed_empty = (
    before_text_filter
    - len(df)
)

if removed_empty > 0:
    print(
        f"\nRemoved empty documents: {removed_empty}"
    )

print(
    f"Documents entering BERTopic: {len(df):,}"
)


# ============================================================
# 10. DOCUMENT LIST
# ============================================================

documents = df[
    "BERTopicText"
].tolist()


# ============================================================
# 11. LOAD SENTENCE TRANSFORMER
# ============================================================

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("\n" + "=" * 70)
print("Loading embedding model")
print("=" * 70)

print(
    f"Embedding model: {EMBEDDING_MODEL_NAME}"
)

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME
)


# ============================================================
# 12. CREATE DOCUMENT EMBEDDINGS
# ============================================================

print("\nCreating document embeddings...")

embeddings = embedding_model.encode(
    documents,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

embeddings = np.asarray(
    embeddings,
    dtype=np.float32
)

print(
    "\nEmbedding matrix shape:"
)
print(embeddings.shape)


# ============================================================
# 13. UMAP
# ============================================================
#
# UMAP reduces the high-dimensional sentence embeddings
# before HDBSCAN clustering.
#
# random_state is fixed for reproducibility.
# ============================================================

print("\nCreating UMAP model...")

umap_model = UMAP(
    n_neighbors=15,
    n_components=5,
    min_dist=0.0,
    metric="cosine",
    random_state=SEED,
    low_memory=True
)


# ============================================================
# 14. HDBSCAN
# ============================================================
#
# Baseline parameters:
#
# min_cluster_size = 15
# min_samples = 5
#
# We intentionally do NOT force a specific number of topics.
# ============================================================

print("Creating HDBSCAN model...")

hdbscan_model = HDBSCAN(
    min_cluster_size=15,
    min_samples=5,
    metric="euclidean",
    cluster_selection_method="eom",
    prediction_data=True
)


# ============================================================
# 15. VECTOR REPRESENTATION
# ============================================================
#
# English stopwords are removed only at the c-TF-IDF
# representation stage.
#
# This does NOT alter the original document embeddings.
# ============================================================

vectorizer_model = CountVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.95
)


# ============================================================
# 16. CREATE BERTopic MODEL
# ============================================================

print("\n" + "=" * 70)
print("Creating BERTopic model")
print("=" * 70)

topic_model = BERTopic(
    embedding_model=embedding_model,

    umap_model=umap_model,

    hdbscan_model=hdbscan_model,

    vectorizer_model=vectorizer_model,

    calculate_probabilities=False,

    verbose=True
)


# ============================================================
# 17. FIT BERTopic
# ============================================================

print("\n" + "=" * 70)
print("FITTING BERTOPIC")
print("=" * 70)

topics, probabilities = topic_model.fit_transform(
    documents,
    embeddings
)


# ============================================================
# 18. ADD TOPIC ASSIGNMENTS TO DATAFRAME
# ============================================================

df["Topic"] = topics


# ============================================================
# 19. TOPIC INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("TOPIC INFORMATION")
print("=" * 70)

topic_info = topic_model.get_topic_info()

print("\nNumber of discovered topics:")
print(
    len(
        topic_info[
            topic_info["Topic"] != -1
        ]
    )
)

print("\nOutlier documents (Topic -1):")

outlier_n = int(
    (df["Topic"] == -1).sum()
)

print(outlier_n)

outlier_pct = (
    outlier_n
    / len(df)
    * 100
)

print(
    f"Outlier percentage: {outlier_pct:.2f}%"
)


# ============================================================
# 20. SAVE TOPIC INFORMATION
# ============================================================

topic_info_file = os.path.join(
    OUTPUT_DIR,
    "01_Topic_Information.csv"
)

topic_info.to_csv(
    topic_info_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 21. TOP WORDS FOR EACH TOPIC
# ============================================================

print("\n" + "=" * 70)
print("TOPIC REPRESENTATIONS")
print("=" * 70)

topic_words_rows = []

valid_topics = [
    topic
    for topic in topic_model.get_topics().keys()
    if topic != -1
]

for topic in valid_topics:

    words = topic_model.get_topic(
        topic
    )

    if words is None:
        continue

    for rank, (word, score) in enumerate(
        words[:20],
        start=1
    ):

        topic_words_rows.append({
            "Topic": topic,
            "Rank": rank,
            "Word": word,
            "Score": score
        })

topic_words_df = pd.DataFrame(
    topic_words_rows
)

topic_words_file = os.path.join(
    OUTPUT_DIR,
    "02_Topic_Top_Words.csv"
)

topic_words_df.to_csv(
    topic_words_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 22. REPRESENTATIVE DOCUMENTS
# ============================================================

print("\nExtracting representative documents...")

representative_rows = []

for topic in valid_topics:

    try:

        representative_docs = (
            topic_model
            .get_representative_docs(topic)
        )

    except Exception:

        representative_docs = []

    for rank, text in enumerate(
        representative_docs[:10],
        start=1
    ):

        representative_rows.append({
            "Topic": topic,
            "Representative_Rank": rank,
            "Document": text
        })


representative_df = pd.DataFrame(
    representative_rows
)

representative_file = os.path.join(
    OUTPUT_DIR,
    "03_Representative_Documents.csv"
)

representative_df.to_csv(
    representative_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 23. TOPIC PREVALENCE BY YEAR
# ============================================================

print("\nCalculating topic prevalence by year...")

valid_df = df[
    df["Topic"] != -1
].copy()

topic_year_counts = pd.crosstab(
    valid_df["Year"],
    valid_df["Topic"]
)

topic_year_pct = (
    topic_year_counts
    .div(
        topic_year_counts.sum(axis=1),
        axis=0
    )
    * 100
)

topic_year_pct = topic_year_pct.round(
    3
)


# ============================================================
# 24. TOPIC PREVALENCE BY JOURNAL
# ============================================================

print("Calculating topic prevalence by journal...")

topic_journal_counts = pd.crosstab(
    valid_df["Journal"],
    valid_df["Topic"]
)

topic_journal_pct = (
    topic_journal_counts
    .div(
        topic_journal_counts.sum(axis=1),
        axis=0
    )
    * 100
)

topic_journal_pct = (
    topic_journal_pct.round(3)
)


# ============================================================
# 25. HISTORICAL PERIODS
# ============================================================

def assign_period(year):

    if 2016 <= year <= 2019:
        return "2016-2019_Pre-COVID"

    elif 2020 <= year <= 2021:
        return "2020-2021_COVID"

    elif 2022 <= year <= 2025:
        return "2022-2025_Post-COVID"

    else:
        return "Other"


df["HistoricalPeriod"] = (
    df["Year"]
    .apply(assign_period)
)


# ============================================================
# 26. TOPIC PREVALENCE BY HISTORICAL PERIOD
# ============================================================

period_df = df[
    df["Topic"] != -1
].copy()

topic_period_counts = pd.crosstab(
    period_df["HistoricalPeriod"],
    period_df["Topic"]
)

topic_period_pct = (
    topic_period_counts
    .div(
        topic_period_counts.sum(axis=1),
        axis=0
    )
    * 100
)

topic_period_pct = (
    topic_period_pct.round(3)
)


# ============================================================
# 27. TOPIC × YEAR × JOURNAL
# ============================================================

print(
    "\nCalculating topic × year × journal matrix..."
)

topic_year_journal = (
    valid_df
    .groupby(
        [
            "Year",
            "Journal",
            "Topic"
        ]
    )
    .size()
    .reset_index(
        name="N"
    )
)


# ============================================================
# 28. TOPIC PREVALENCE WITHIN EACH YEAR/JOURNAL
# ============================================================

topic_year_journal[
    "Percent"
] = (
    topic_year_journal
    .groupby(
        [
            "Year",
            "Journal"
        ]
    )["N"]
    .transform(
        lambda x: x / x.sum() * 100
    )
)

topic_year_journal[
    "Percent"
] = topic_year_journal[
    "Percent"
].round(3)


# ============================================================
# 29. COVID-19 KEYWORD SCREENING
# ============================================================
#
# IMPORTANT:
# This is NOT used to construct the BERTopic corpus.
#
# It is a post-hoc descriptive analysis to identify documents
# containing explicit COVID-19 terminology.
# ============================================================

covid_pattern = re.compile(
    r"\b("
    r"covid[- ]?19|"
    r"sars[- ]?cov[- ]?2|"
    r"coronavirus disease 2019|"
    r"2019[- ]?ncov"
    r")\b",
    flags=re.IGNORECASE
)

df["COVID19_Keyword"] = (
    df["BERTopicText"]
    .str.contains(
        covid_pattern,
        regex=True,
        na=False
    )
)


# ============================================================
# 30. AI KEYWORD SCREENING
# ============================================================
#
# Again, this is post-hoc descriptive analysis.
#
# AI-related terminology is intentionally broad enough
# to capture the emergence of AI/ML-related research.
# ============================================================

ai_pattern = re.compile(
    r"\b("
    r"artificial intelligence|"
    r"machine learning|"
    r"deep learning|"
    r"neural network|"
    r"neural networks|"
    r"natural language processing|"
    r"large language model|"
    r"large language models|"
    r"generative ai|"
    r"generative artificial intelligence|"
    r"chatgpt|"
    r"algorithmic decision|"
    r"computer vision"
    r")\b",
    flags=re.IGNORECASE
)

df["AI_Keyword"] = (
    df["BERTopicText"]
    .str.contains(
        ai_pattern,
        regex=True,
        na=False
    )
)


# ============================================================
# 31. COVID-19 YEARLY DISTRIBUTION
# ============================================================

covid_year = (
    df.groupby("Year")[
        "COVID19_Keyword"
    ]
    .agg(
        N_Documents="size",
        COVID_Documents="sum"
    )
    .reset_index()
)

covid_year[
    "COVID_Percent"
] = (
    covid_year["COVID_Documents"]
    / covid_year["N_Documents"]
    * 100
)

covid_year[
    "COVID_Percent"
] = covid_year[
    "COVID_Percent"
].round(3)


# ============================================================
# 32. AI YEARLY DISTRIBUTION
# ============================================================

ai_year = (
    df.groupby("Year")[
        "AI_Keyword"
    ]
    .agg(
        N_Documents="size",
        AI_Documents="sum"
    )
    .reset_index()
)

ai_year[
    "AI_Percent"
] = (
    ai_year["AI_Documents"]
    / ai_year["N_Documents"]
    * 100
)

ai_year[
    "AI_Percent"
] = ai_year[
    "AI_Percent"
].round(3)


# ============================================================
# 33. COVID × TOPIC
# ============================================================

covid_topic = (
    df[
        df["COVID19_Keyword"]
        &
        (df["Topic"] != -1)
    ]
    .groupby("Topic")
    .size()
    .reset_index(
        name="COVID_Documents"
    )
    .sort_values(
        "COVID_Documents",
        ascending=False
    )
)


# ============================================================
# 34. AI × TOPIC
# ============================================================

ai_topic = (
    df[
        df["AI_Keyword"]
        &
        (df["Topic"] != -1)
    ]
    .groupby("Topic")
    .size()
    .reset_index(
        name="AI_Documents"
    )
    .sort_values(
        "AI_Documents",
        ascending=False
    )
)


# ============================================================
# 35. TOPIC DOCUMENT COUNTS
# ============================================================

topic_counts = (
    df["Topic"]
    .value_counts()
    .sort_index()
    .rename_axis("Topic")
    .reset_index(
        name="N"
    )
)

topic_counts[
    "Percent"
] = (
    topic_counts["N"]
    / len(df)
    * 100
)

topic_counts[
    "Percent"
] = topic_counts[
    "Percent"
].round(3)


# ============================================================
# 36. MERGE COVID / AI INFORMATION INTO TOPIC SUMMARY
# ============================================================

topic_summary = topic_info.merge(
    covid_topic,
    on="Topic",
    how="left"
)

topic_summary = topic_summary.merge(
    ai_topic,
    on="Topic",
    how="left"
)

topic_summary[
    "COVID_Documents"
] = topic_summary[
    "COVID_Documents"
].fillna(0).astype(int)

topic_summary[
    "AI_Documents"
] = topic_summary[
    "AI_Documents"
].fillna(0).astype(int)


# ============================================================
# 37. SAVE DOCUMENT-LEVEL RESULTS
# ============================================================

document_output_columns = [
    "PMID",
    "DOI",
    "Year",
    "Month",
    "Journal",
    "Title",
    "Authors",
    "PublicationTypes",
    "AbstractOnly",
    "AuthorKeywords",
    "MeSH",
    "Topic",
    "HistoricalPeriod",
    "COVID19_Keyword",
    "AI_Keyword"
]

document_output_columns = [
    col
    for col in document_output_columns
    if col in df.columns
]

document_results = df[
    document_output_columns
].copy()

document_file = os.path.join(
    OUTPUT_DIR,
    "04_Document_Topic_Assignments.csv"
)

document_results.to_csv(
    document_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 38. EXCEL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("SAVING ANALYSIS RESULTS")
print("=" * 70)

excel_output = os.path.join(
    OUTPUT_DIR,
    "BERTopic_Baseline_Results.xlsx"
)

with pd.ExcelWriter(
    excel_output,
    engine="openpyxl"
) as writer:

    topic_summary.to_excel(
        writer,
        sheet_name="Topic_Summary",
        index=False
    )

    topic_words_df.to_excel(
        writer,
        sheet_name="Topic_Top_Words",
        index=False
    )

    representative_df.to_excel(
        writer,
        sheet_name="Representative_Docs",
        index=False
    )

    document_results.to_excel(
        writer,
        sheet_name="Document_Topics",
        index=False
    )

    topic_year_counts.to_excel(
        writer,
        sheet_name="Topic_Year_N"
    )

    topic_year_pct.to_excel(
        writer,
        sheet_name="Topic_Year_Percent"
    )

    topic_journal_counts.to_excel(
        writer,
        sheet_name="Topic_Journal_N"
    )

    topic_journal_pct.to_excel(
        writer,
        sheet_name="Topic_Journal_Percent"
    )

    topic_period_counts.to_excel(
        writer,
        sheet_name="Topic_Period_N"
    )

    topic_period_pct.to_excel(
        writer,
        sheet_name="Topic_Period_Percent"
    )

    topic_year_journal.to_excel(
        writer,
        sheet_name="Topic_Year_Journal",
        index=False
    )

    covid_year.to_excel(
        writer,
        sheet_name="COVID_By_Year",
        index=False
    )

    ai_year.to_excel(
        writer,
        sheet_name="AI_By_Year",
        index=False
    )

    covid_topic.to_excel(
        writer,
        sheet_name="COVID_By_Topic",
        index=False
    )

    ai_topic.to_excel(
        writer,
        sheet_name="AI_By_Topic",
        index=False
    )


# ============================================================
# 39. SAVE BERTopic MODEL
# ============================================================
#
# The model is saved so that topics can be inspected later
# without fitting the model again.
# ============================================================

model_directory = os.path.join(
    OUTPUT_DIR,
    "BERTopic_Model"
)

print("\nSaving BERTopic model...")

try:

    topic_model.save(
        model_directory,
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=False
    )

    print(
        f"Model saved to:\n{model_directory}"
    )

except Exception as e:

    print(
        "\nWARNING: Model saving failed."
    )

    print(
        f"Reason: {e}"
    )

    print(
        "The topic results have still been saved."
    )


# ============================================================
# 40. BERTopic VISUALIZATIONS
# ============================================================
#
# Interactive HTML files are saved rather than displayed
# directly in PyCharm.
# ============================================================

print("\nCreating visualizations...")


# ------------------------------------------------------------
# 40-1. Intertopic distance map
# ------------------------------------------------------------

try:

    fig = topic_model.visualize_topics()

    fig.write_html(
        os.path.join(
            OUTPUT_DIR,
            "05_Intertopic_Distance.html"
        )
    )

    print(
        "Saved: 05_Intertopic_Distance.html"
    )

except Exception as e:

    print(
        f"Intertopic visualization failed: {e}"
    )


# ------------------------------------------------------------
# 40-2. Topic bar chart
# ------------------------------------------------------------

try:

    fig = topic_model.visualize_barchart(
        top_n_topics=min(
            30,
            len(valid_topics)
        )
    )

    fig.write_html(
        os.path.join(
            OUTPUT_DIR,
            "06_Topic_Barchart.html"
        )
    )

    print(
        "Saved: 06_Topic_Barchart.html"
    )

except Exception as e:

    print(
        f"Topic barchart failed: {e}"
    )


# ------------------------------------------------------------
# 40-3. Hierarchical clustering
# ------------------------------------------------------------

try:

    if len(valid_topics) > 2:

        fig = topic_model.visualize_hierarchy()

        fig.write_html(
            os.path.join(
                OUTPUT_DIR,
                "07_Topic_Hierarchy.html"
            )
        )

        print(
            "Saved: 07_Topic_Hierarchy.html"
        )

except Exception as e:

    print(
        f"Topic hierarchy failed: {e}"
    )


# ============================================================
# 41. PRINT MAIN RESULTS
# ============================================================

print("\n" + "=" * 70)
print("BASELINE MODEL RESULTS")
print("=" * 70)

print(
    f"\nDocuments: {len(df):,}"
)

print(
    f"Discovered topics: {len(valid_topics):,}"
)

print(
    f"Outlier documents: {outlier_n:,}"
)

print(
    f"Outlier percentage: {outlier_pct:.2f}%"
)

print(
    "\nTop 30 topics by document count:"
)

print(
    topic_info[
        topic_info["Topic"] != -1
    ][
        [
            "Topic",
            "Count",
            "Name"
        ]
    ]
    .head(30)
    .to_string(index=False)
)


# ============================================================
# 42. COVID / AI SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("POST-HOC COVID-19 / AI SCREENING")
print("=" * 70)

print("\nCOVID-19 keyword documents:")

print(
    int(
        df["COVID19_Keyword"].sum()
    )
)

print(
    f"COVID-19 percentage: "
    f"{df['COVID19_Keyword'].mean() * 100:.2f}%"
)

print("\nAI keyword documents:")

print(
    int(
        df["AI_Keyword"].sum()
    )
)

print(
    f"AI keyword percentage: "
    f"{df['AI_Keyword'].mean() * 100:.2f}%"
)


# ============================================================
# 43. FINAL FILE LIST
# ============================================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nMain Excel file:")
print(excel_output)

print("\nMain files:")

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):

    print(
        " - "
        + filename
    )


print("\n" + "=" * 70)
print("END OF BASELINE BERTopic ANALYSIS")
print("=" * 70)
