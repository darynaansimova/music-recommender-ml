import pandas as pd
from sklearn.impute import SimpleImputer
from datasets import load_dataset

print("Fetching dataset...")
dataset = load_dataset("maharshipandya/spotify-tracks-dataset", split="train")
df = dataset.to_pandas()

# 1. Handle Missing Values
features_to_impute = ['danceability', 'energy', 'valence', 'acousticness', 'instrumentalness', 'tempo']
imputer = SimpleImputer(strategy='median')
df[features_to_impute] = imputer.fit_transform(df[features_to_impute])

# 2. Clean and Filter
df = df.sort_values('popularity', ascending=False)
df = df.drop_duplicates(subset=['artists', 'track_name'])
df_clean = df.head(50000).reset_index(drop=True)

# 3. Format for the Web App
df_clean['display_name'] = df_clean['track_name'] + " - " + df_clean['artists']

# 4. Export
df_clean.to_csv('data/cleaned_spotify_data.csv', index=False)
print("Cleaned dataset saved successfully!")