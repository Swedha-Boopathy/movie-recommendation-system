import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

# --------------------------------------------------
# Netflix-style dark UI
# --------------------------------------------------
st.markdown("""
<style>
html, body, .stApp {
    background-color: #000000;
    color: white;
}

h1, h2, h3 {
    color: #E50914;
    font-weight: 800;
}

.subtitle {
    text-align: center;
    color: #b3b3b3;
    margin-bottom: 30px;
}

.stTextInput input {
    background-color: #141414;
    color: white;
}

.stSelectbox > div {
    background-color: #141414;
}

.stButton > button {
    background-color: #E50914;
    color: white;
    font-weight: bold;
    height: 45px;
    width: 220px;
    border-radius: 6px;
    border: none;
}

.stButton > button:hover {
    background-color: #b20710;
}

.movie-card {
    background-color: #141414;
    padding: 16px;
    margin: 12px 0;
    border-radius: 8px;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Title
# --------------------------------------------------
st.markdown("<h1 style='text-align:center;'>🎬 Movie Recommendation System</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Title-based recommendations using NLP similarity</div>", unsafe_allow_html=True)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------
df = pd.read_csv("Netflix_Dataset_Movie.csv")

# Clean titles
df['Name'] = df['Name'].str.lower()
df['Name'] = df['Name'].str.replace('[^a-z0-9 ]', '', regex=True)

# --------------------------------------------------
# NLP Vectorization
# --------------------------------------------------
tfidf = TfidfVectorizer(
    analyzer='char',
    ngram_range=(3, 5)
)

tfidf_matrix = tfidf.fit_transform(df['Name'])
cosine_sim = cosine_similarity(tfidf_matrix)

# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def search_movies(query, limit=10):
    query = query.lower()
    matches = df[df['Name'].str.contains(query, na=False)]
    return matches[['Name', 'Year']].head(limit)

def recommend_by_index(idx, top_n=10):
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = scores[1:top_n+1]
    indices = [i[0] for i in scores]
    return df[['Name', 'Year']].iloc[indices]

# --------------------------------------------------
# UI: Search
# --------------------------------------------------
search_query = st.text_input("🔍 Search for a movie title")

if search_query:
    matches = search_movies(search_query)

    if matches.empty:
        st.warning("No matching movies found.")
    else:
        movie_choice = st.selectbox(
            "Select the movie you meant",
            matches.apply(lambda x: f"{x['Name']} ({x['Year']})", axis=1)
        )

        selected_name = movie_choice.rsplit("(", 1)[0].strip()
        selected_index = df[df['Name'] == selected_name].index[0]

        if st.button("Recommend"):
            st.markdown(
                f"<h3>Because you selected <span style='color:#E50914'>{selected_name}</span></h3>",
                unsafe_allow_html=True
            )

            recommendations = recommend_by_index(selected_index)

            for _, row in recommendations.iterrows():
                st.markdown(
                    f"<div class='movie-card'>🎬 {row['Name']} ({row['Year']})</div>",
                    unsafe_allow_html=True
                )
