# 🎬 Movie Recommendation System (NLP-based)

A title-based movie recommendation system built using NLP similarity techniques.

## 🚀 Features
- Search and select movies from a real dataset
- Title-based recommendations using character-level TF-IDF
- Handles ambiguous user input
- Netflix-inspired dark UI

## 🛠 Tech Stack
- Python
- Pandas
- Scikit-learn
- Streamlit

## 🧠 Recommendation Logic
The dataset contains only movie titles and release years.
Hence, character-level TF-IDF and cosine similarity are used
to recommend movies with similar titles.

## 📊 Dataset
- 17,770 movie titles
- Columns: Movie_ID, Name, Year

## ▶ How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
