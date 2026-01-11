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
from sklearn.neighbors import NearestNeighbors

# ----------------------------------------
# CONFIG
# ----------------------------------------
TMDB_API_KEY = "c1a0fd94adf3e2100677929be4361d07"  # <-- put your real TMDB key here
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
    if os.path.exists("links.csv"):
        links = pd.read_csv("links.csv")
        if "tmdbId" in links.columns:
            movies = movies.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
        else:
            movies["tmdbId"] = np.nan
    else:
        movies["tmdbId"] = np.nan

    movies["title_clean"] = movies["title"].apply(clean_title)
    movies["content"] = (
        movies["title_clean"].fillna("") + " " +
        movies["genres"].fillna("") + " " +
        movies["movieId"].astype(str)
    )
    movies["movieId"] = movies["movieId"].astype(int)

    # Load ratings
    ratings = pd.read_csv("ratings.csv") if os.path.exists("ratings.csv") else None

    if ratings is not None:
        # Handle column mismatch
        ratings = ratings.rename(columns={
            'user_id': 'userId',
            'item_id': 'movieId'
        })
        ratings['userId'] = ratings['userId'].astype(int)
        ratings['movieId'] = ratings['movieId'].astype(int)
        ratings['rating'] = ratings['rating'].astype(float)
        # Remove duplicates by taking mean rating
        ratings = ratings.groupby(['userId','movieId'], as_index=False).agg({'rating':'mean'})

    return movies, ratings

# ----------------------------------------
# TF-IDF (CONTENT-BASED)
# ----------------------------------------
@st.cache_resource(show_spinner=False)
def build_tfidf(movies):
    tv = TfidfVectorizer(stop_words="english")
    mat = tv.fit_transform(movies["content"].fillna("").values)
    return tv, mat

# ----------------------------------------
# USER-BASED COLLABORATIVE FILTERING
# ----------------------------------------
@st.cache_resource(show_spinner=False)
def build_user_cf(ratings, n_neighbors=10):
    if ratings is None:
        return None, None
    user_item_matrix = ratings.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    model = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=n_neighbors)
    model.fit(user_item_matrix.values)
    return model, user_item_matrix

def recommend_for_user(user_id, user_model, user_matrix, movies, top_k=10):
    if user_id not in user_matrix.index:
        return []

    distances, indices = user_model.kneighbors([user_matrix.loc[user_id].values], n_neighbors=top_k + 1)
    neighbor_ids = user_matrix.index[indices.flatten()[1:]]  # skip self
    rec_scores = {}
    for neighbor in neighbor_ids:
        neighbor_ratings = user_matrix.loc[neighbor]
        for movie, rating in neighbor_ratings.items():
            if rating > 0 and movie not in rec_scores:
                rec_scores[movie] = rating
    # Sort by rating
    rec_movies = sorted(rec_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for movie_id, score in rec_movies:
        row = movies[movies["movieId"] == movie_id]
        if row.empty:
            continue
        row = row.iloc[0]
        tmdb_id = row.get("tmdbId", np.nan)
        tmdb_info = tmdb_movie_by_id(tmdb_id) if not pd.isna(tmdb_id) else None
        if not tmdb_info:
            tmdb_info = tmdb_search(row["title"])
        poster = poster_url_from_tmdb_result(tmdb_info)
        homepage = homepage_from_tmdb_result(tmdb_info)
        link = homepage if homepage else youtube_search_link(row["title"])
        results.append({
            "title": row["title"],
            "poster": poster,
            "score": score,
            "watch_link": link
        })
    return results

# ----------------------------------------
# TMDB HELPERS
# ----------------------------------------
@st.cache_data(show_spinner=False)
def tmdb_movie_by_id(tmdb_id):
    if pd.isna(tmdb_id):
        return None
    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}?api_key={TMDB_API_KEY}&language=en-US"
    try:
        r = requests.get(url, timeout=6, verify=False)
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
        r = requests.get(url, timeout=6, verify=False)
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
# CONTENT-BASED RECOMMENDATION
# ----------------------------------------
def find_movie_row(movies, query):
    q = clean_title(query)
    if not q:
        return None
    exact = movies[movies["title_clean"] == q]
    if not exact.empty:
        return exact.index[0]
    partial = movies["title_clean"].str.contains(q, na=False)
    if partial.any():
        return movies[partial].index[0]
    return None

def get_top_k_similar(idx, tfidf_matrix, k=10):
    vec = tfidf_matrix[idx]
    sims = cosine_similarity(vec, tfidf_matrix).flatten()
    sims[idx] = -1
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
        if not tmdb_info:
            tmdb_info = tmdb_search(title)
        poster = poster_url_from_tmdb_result(tmdb_info)
        homepage = homepage_from_tmdb_result(tmdb_info)
        link = homepage if homepage else youtube_search_link(title)
        results.append({
            "title": title,
            "poster": poster,
            "score": float(score),
            "watch_link": link,
        })
    return results

# ----------------------------------------
# STREAMLIT UI
# ----------------------------------------
st.set_page_config(page_title="Hybrid Movie Recommender", layout="wide")
st.title("🎬 Hybrid Movie Recommendation System")

st.write("Choose how you want recommendations: content-based (by movie) or collaborative (by user).")

movies, ratings = load_data()
tv, tfidf_matrix = build_tfidf(movies)
user_model, user_matrix = build_user_cf(ratings)

option = st.radio("Recommendation Type", ("Movie-Based", "User-Based"))

if option == "Movie-Based":
    query = st.text_input("Enter movie title")
    k = st.slider("Number of recommendations", 5, 25, 10)
    button = st.button("Get Content-Based Recommendations")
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
                if not tmdb_info:
                    tmdb_info = tmdb_search(base["title"])
                st.subheader(f"Selected Movie: {base['title']}")
                st.image(poster_url_from_tmdb_result(tmdb_info), width=250)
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

elif option == "User-Based":
    if ratings is None or user_model is None:
        st.error("User-based collaborative filtering not available (ratings.csv missing).")
    else:
        user_ids = user_matrix.index.tolist()
        user_id = st.selectbox("Select user ID", user_ids)
        k = st.slider("Number of recommendations", 5, 25, 10)
        button = st.button("Get User-Based Recommendations")
        if button:
            with st.spinner("Generating recommendations..."):
                recs = recommend_for_user(user_id, user_model, user_matrix, movies, k)
            if not recs:
                st.warning("No recommendations found for this user.")
            else:
                st.subheader(f"Recommended Movies for User {user_id}")
                cols = st.columns(3)
                for i, r in enumerate(recs):
                    with cols[i % 3]:
                        st.image(r["poster"], width=200)
                        st.markdown(f"### {r['title']}")
                        st.markdown(f"Score: **{r['score']:.4f}**")
                        st.markdown(f"[▶ Watch / Info]({r['watch_link']})")
                        st.markdown("---")
