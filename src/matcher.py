from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def clean_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Clean candidate records and standardize skill text."""
    df = df.copy()
    df = df.drop_duplicates(subset=["candidate_id"])
    df["name"] = df["name"].fillna("Unknown").astype(str).str.strip()
    df["skills"] = df["skills"].fillna("").astype(str)
    df["skills"] = (
        df["skills"].str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.replace(r"\s*,\s*", ", ", regex=True)
        .str.strip(" ,")
    )
    df["experience_years"] = pd.to_numeric(
        df["experience_years"], errors="coerce"
    ).fillna(0).clip(lower=0)
    return df


def clean_jobs(df: pd.DataFrame) -> pd.DataFrame:
    """Clean job records and standardize required skills."""
    df = df.copy()
    df = df.drop_duplicates(subset=["job_id"])
    df["job_title"] = df["job_title"].fillna("Untitled role").astype(str).str.strip()
    df["required_skills"] = df["required_skills"].fillna("").astype(str)
    df["required_skills"] = (
        df["required_skills"].str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.replace(r"\s*,\s*", ", ", regex=True)
        .str.strip(" ,")
    )
    return df


def rank_candidates(candidates: pd.DataFrame, job_skills: str) -> pd.DataFrame:
    """Rank candidates by TF-IDF cosine similarity to a job's required skills."""
    documents = candidates["skills"].tolist() + [job_skills]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[\w.+#-]+\b")
    matrix = vectorizer.fit_transform(documents)

    candidate_vectors = matrix[:-1]
    job_vector = matrix[-1]
    scores = cosine_similarity(candidate_vectors, job_vector).ravel()

    results = candidates[["candidate_id", "name", "skills", "experience_years"]].copy()
    results["match_score"] = np.round(scores * 100, 2)
    results = results.sort_values("match_score", ascending=False).reset_index(drop=True)
    results.insert(0, "rank", np.arange(1, len(results) + 1))
    return results


def main():
    candidates_path = DATA_DIR / "candidates.csv"
    jobs_path = DATA_DIR / "jobs.csv"

    candidates = clean_candidates(pd.read_csv(candidates_path))
    jobs = clean_jobs(pd.read_csv(jobs_path))

    print("\nAvailable jobs:")
    for _, job in jobs.iterrows():
        print(f"{job['job_id']}: {job['job_title']}")

    selected_id = input("\nEnter a job ID (e.g. 101): ").strip()
    selected_job = jobs[jobs["job_id"].astype(str) == selected_id]

    if selected_job.empty:
        print("Job ID not found. Please choose an ID from the list.")
        return

    job = selected_job.iloc[0]
    results = rank_candidates(candidates, job["required_skills"])

    print(f"\nCandidate ranking for: {job['job_title']}")
    print(results[["rank", "name", "experience_years", "match_score"]].to_string(index=False))

    output_path = ROOT / "matching_results.csv"
    results.to_csv(output_path, index=False)
    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    main()
