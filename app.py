import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

# --- UI Setup ---
st.set_page_config(page_title="Music Recommender", layout="wide")
st.title("Acoustic Music Recommender")
st.markdown("Discover tracks based on pure audio feature similarity")


@st.cache_data
def load_prepared_data():
    df = pd.read_csv('data/cleaned_spotify_data.csv')
    features = ['danceability', 'energy', 'valence', 'acousticness', 'instrumentalness', 'tempo']
    return df, features


df, features = load_prepared_data()


# --- Preprocessing & Model Setup  ---
@st.cache_resource
def build_knn_model(df, features):
    feature_data = df[features]
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(feature_data)

    # Build the K-Nearest Neighbors spatial tree
    # metric='cosine' ensures we are still using acoustic DNA similarity
    knn = NearestNeighbors(n_neighbors=31, metric='cosine')
    knn.fit(scaled_features)

    return knn, scaled_features


knn_model, scaled_features = build_knn_model(df, features)

# --- Search Bar ---
selected_display_name = st.selectbox("Search for a track you like:", df['display_name'].unique())

if st.button("Generate Matches"):

    song_index = df[df['display_name'] == selected_display_name].index[0]

    # The model returns distances (where 0 is a perfect match) and the indices of the songs
    distances, indices = knn_model.kneighbors([scaled_features[song_index]])

    # --- Display Results ---
    st.subheader(f"Top 30 Acoustic Matches for: **{selected_display_name}**")
    st.divider()

    # Skip the 0th index because it is the exact song the user searched for
    top_30_indices = indices[0][1:]
    top_30_distances = distances[0][1:]

    cols = st.columns(3)

    for rank, (idx, dist) in enumerate(zip(top_30_indices, top_30_distances)):
        row = df.iloc[idx]

        similarity_pct = (1 - dist) * 100

        with cols[rank % 3]:
            st.markdown(f"**{rank + 1}. {row['track_name']}**")
            st.caption(f"🎤 {row['artists']}")

            st.progress(int(similarity_pct), text=f"Match: {similarity_pct:.1f}%")
            st.write("")