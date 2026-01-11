# app.py
import os
import re
import urllib.parse
import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------------------
# CONFIG
# ----------------------------------------
TMDB_API_KEY = "c1a0fd94adf3e2100677929be4361d07"   # <-- put your real TMDB key here
TOP_K_DEFAULT = 10


# ----------------------------------------
# TEXT CLEANING
# ----------------------------------------
def clean_title(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"\(.*?\)", "", text)
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ----------------------------------------
# LOAD DATA
# ----------------------------------------
@st.cache_data(show_spinner=False)
def load_data():
    movies = pd.read_csv("movies.csv")

    # Optional: links.csv -> tmdbId
    if os.path.exists("links.csv"):
        links = pd.read_csv("links.csv")
        if "tmdbId" in links.columns:
            movies = movies.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
        else:
            movies["tmdbId"] = np.nan
    else:
        movies["tmdbId"] = np.nan

    movies["title_clean"] = movies["title"].apply(clean_title)

    # Content for TF-IDF
    movies["content"] = (
        movies["title_clean"].fillna("") + " " +
        movies["genres"].fillna("") + " " +
        movies["movieId"].astype(str)
    )

    movies["movieId"] = movies["movieId"].astype(int)

    ratings = pd.read_csv("ratings.csv") if os.path.exists("ratings.csv") else None

    return movies, ratings


# ----------------------------------------
# TF-IDF (memory efficient)
# ----------------------------------------
@st.cache_resource(show_spinner=False)
def build_tfidf(movies):
    tv = TfidfVectorizer(stop_words="english")
    mat = tv.fit_transform(movies["content"].fillna("").values)
    return tv, mat


# ----------------------------------------
# TMDB HELPERS (FULLY FIXED)
# ----------------------------------------
@st.cache_data(show_spinner=False)
def tmdb_movie_by_id(tmdb_id):
    if pd.isna(tmdb_id):
        return None

    url = (
        f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"
        f"?api_key={TMDB_API_KEY}&language=en-US"
    )

    try:
        r = requests.get(url, timeout=6, verify=False)  # FIX: verify=False
        if r.status_code == 200:
            return r.json()
    except:
        return None
    return None


@st.cache_data(show_spinner=False)
def tmdb_search(title):
    try:
        q = urllib.parse.quote(title)
        url = f"https://api.themoviedb.org/3/search/movie?api_key={TMDB_API_KEY}&query={q}"
        r = requests.get(url, timeout=6, verify=False)  # FIX: verify=False
        if r.status_code == 200:
            res = r.json().get("results")
            if res:
                return res[0]
    except:
        return None
    return None


def poster_url_from_tmdb_result(res):
    if not res:
        return "https://via.placeholder.com/500x750?text=No+Image"

    poster = res.get("poster_path")
    if poster:
        # FIX: ensure slash exists
        if poster.startswith("/"):
            return f"https://image.tmdb.org/t/p/w500{poster}"
        else:
            return f"https://image.tmdb.org/t/p/w500/{poster}"

    return "https://via.placeholder.com/500x750?text=No+Image"


def homepage_from_tmdb_result(res):
    if not res:
        return None
    return res.get("homepage")


def youtube_search_link(title):
    q = urllib.parse.quote(title + " full movie")
    return f"https://www.youtube.com/results?search_query={q}"


# ----------------------------------------
# FIND MOVIE
# ----------------------------------------
def find_movie_row(movies, query):
    q = clean_title(query)
    if not q:
        return None

    # Exact match
    exact = movies[movies["title_clean"] == q]
    if not exact.empty:
        return exact.index[0]

    # Partial match
    partial = movies["title_clean"].str.contains(q, na=False)
    if partial.any():
        return movies[partial].index[0]

    return None


# ----------------------------------------
# SIMILARITY
# ----------------------------------------
def get_top_k_similar(idx, tfidf_matrix, k=10):
    vec = tfidf_matrix[idx]
    sims = cosine_similarity(vec, tfidf_matrix).flatten()

    sims[idx] = -1  # Avoid self-match

    top = np.argpartition(-sims, range(min(k, len(sims))))[:k]
    top = top[np.argsort(-sims[top])]
    return top, sims[top]


def recommend_movies_by_title(movies, tfidf_matrix, query, top_k=10):
    idx = find_movie_row(movies, query)
    if idx is None:
        return []

    top_idx, scores = get_top_k_similar(idx, tfidf_matrix, top_k)

    results = []
    for pos, score in zip(top_idx, scores):
        row = movies.iloc[pos]
        title = row["title"]

        tmdb_id = row.get("tmdbId", np.nan)
        tmdb_info = tmdb_movie_by_id(tmdb_id) if not pd.isna(tmdb_id) else None

        # Fallback to search
        if not tmdb_info:
            tmdb_info = tmdb_search(title)

        poster = poster_url_from_tmdb_result(tmdb_info)
        homepage = homepage_from_tmdb_result(tmdb_info)
        link = homepage if homepage else youtube_search_link(title)

        results.append(
            {
                "title": title,
                "poster": poster,
                "score": float(score),
                "watch_link": link,
            }
        )

    return results


# ----------------------------------------
# STREAMLIT UI
# ----------------------------------------
st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 Movie Recommendation System (Posters + Watch Links Included)")

st.write("Enter a movie name and get similar movies with posters and watch links.")

movies, ratings = load_data()
tv, tfidf_matrix = build_tfidf(movies)

query = st.text_input("Enter movie title")
k = st.slider("Number of recommendations", 5, 25, 10)
button = st.button("Get Recommendations")

if button:
    if not query:
        st.warning("Please enter a movie title.")
    else:
        idx = find_movie_row(movies, query)
        if idx is None:
            st.error("Movie not found.")
        else:
            base = movies.iloc[idx]

            tmdb_id = base.get("tmdbId", np.nan)
            tmdb_info = tmdb_movie_by_id(tmdb_id) if not pd.isna(tmdb_id) else None

            # Fallback search
            if not tmdb_info:
                tmdb_info = tmdb_search(base["title"])

            base_poster = poster_url_from_tmdb_result(tmdb_info)

            st.subheader(f"Selected Movie: {base['title']}")
            st.image(base_poster, width=250)
            st.markdown("---")

            with st.spinner("Generating recommendations..."):
                recs = recommend_movies_by_title(movies, tfidf_matrix, query, k)

            st.subheader("Recommended Movies")
            cols = st.columns(3)

            for i, r in enumerate(recs):
                with cols[i % 3]:
                    st.image(r["poster"], width=200)
                    st.markdown(f"### {r['title']}")
                    st.markdown(f"Score: **{r['score']:.4f}**")
                    st.markdown(f"[▶ Watch / Info]({r['watch_link']})")
                    st.markdown("---")
