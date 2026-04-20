import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.feature_extraction.text import CountVectorizer

# Load your dataset
df = pd.read_csv("Fake.csv")

# Take only text column (small sample for speed)
texts = df['text'].head(100)

# Convert text → keywords (bag of words)
vectorizer = CountVectorizer(stop_words='english', max_features=20)
X = vectorizer.fit_transform(texts)

# Convert to DataFrame
df_encoded = pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())

# Convert counts to binary (0/1)
df_encoded = (df_encoded > 0)
df_encoded = df_encoded.astype(bool)

# Apply Apriori
frequent_itemsets = apriori(df_encoded, min_support=0.1, use_colnames=True)

print("Frequent Itemsets:")
print(frequent_itemsets)

# Generate rules
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)

print("\nAssociation Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence']])