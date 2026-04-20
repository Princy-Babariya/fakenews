import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("Fake.csv")

# Take small sample for speed
texts = df['text'].head(200)

# Convert text → TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
X = vectorizer.fit_transform(texts)

# Apply K-Means
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X)

# Get cluster labels
labels = kmeans.labels_

# Show results
for i in range(10):
    print(f"Text: {texts.iloc[i][:50]}...")
    print(f"Cluster: {labels[i]}")
    print("-" * 50)