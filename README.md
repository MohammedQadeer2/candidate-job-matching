# Candidate–Job Matching System

A small Python project that cleans candidate/job data and ranks candidates against a selected job using TF-IDF and cosine similarity.

## Features
- Loads candidate and job data from CSV files using pandas.
- Removes duplicate IDs and handles missing values.
- Normalizes skill text and converts experience values to numeric data.
- Uses scikit-learn's `TfidfVectorizer` to represent skill text as numerical features.
- Uses cosine similarity to calculate a relative match score and rank candidates.
- Saves the results to `matching_results.csv`.

## Dataset
The included CSV files contain **synthetic sample records created for demonstration**. They are not real candidate records.

## Requirements
- Python 3.9+
- pandas
- NumPy
- scikit-learn

## Run locally

```bash
# Create and activate a virtual environment (Windows)
py -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the project
python src/matcher.py
```

Choose one of the displayed job IDs, such as `101`.

## Method
1. **Preprocessing:** missing text values are replaced, duplicate IDs are removed, skill text is lowercased and whitespace is normalized.
2. **Feature extraction:** TF-IDF converts each candidate's skills and the job's required skills into weighted numerical vectors.
3. **Similarity:** cosine similarity measures the angle-based similarity between each candidate vector and the job vector.
4. **Ranking:** candidates are sorted by similarity score in descending order.

## Limitations
- This is a simple keyword/text similarity baseline, not a trained predictive hiring model.
- A high score indicates overlap in the skill text, not proof that a candidate is qualified.
- The sample dataset is small and synthetic.
- The current approach does not deeply understand synonyms or validate skill proficiency.

## Possible improvements
- Add a larger, representative dataset.
- Evaluate rankings against human-labelled matches.
- Add synonym handling and experience/education features.
- Compare TF-IDF with other text representations.
