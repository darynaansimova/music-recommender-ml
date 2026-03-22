# Acoustic Music Recommender

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange.svg)
![Web App](https://img.shields.io/badge/Deployed-Streamlit-red.svg)

**Live Demo:** [Try the Acoustic Music Recommender Here](https://music-recommender-ml-daryna-ansimova.streamlit.app)

## Project Overview
Most music recommendation algorithms rely on what other people are listening to (collaborative filtering). This often creates a "popularity bias," where niche or newer tracks get buried simply because they haven't been discovered yet.

This project takes a purely content-based approach. It analyzes the actual audio features of a track—like danceability, energy, valence, and acousticness—to recommend songs that physically sound similar, regardless of how mainstream they are.

## The Data
The foundational dataset for this project is the **[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset/data)**.

## How It Works
The recommendation engine is designed to be lightweight and efficient:
* **Standardizing the Audio:** We normalize the audio features (using `MinMaxScaler`) so that metrics with naturally larger numbers (like tempo) don't overpower smaller metrics (like danceability).
* **Finding Matches:** The app uses a **K-Nearest Neighbors (KNN)** algorithm to map out the songs and find the ones clustered closest to your search.
* **Measuring Similarity:** We use **Cosine Distance** to evaluate the overall "vibe" or shape of a song's audio profile, ensuring the recommendations actually match the feel of your chosen track.

## Exploratory Data Analysis (EDA)
Before building the app, I visualized the data to understand how these audio features interact:
* ![Correlation Heatmap](images/correlation_heatmap.png) - *Checking how different audio features relate to each other (e.g., does high energy usually mean high loudness?).*
* ![Feature Distributions](images/feature_distributions.png) - *Looking at the spread and skewness of the acoustic metrics.*

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/darynaansimova/music-recommender-ml.git
   cd music-recommender-ml
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
3. Prepare the dataset:
   ```bash
   python prepare_data.py 
4. Run the Streamlit application:
   ```bash
   streamlit run app.py
