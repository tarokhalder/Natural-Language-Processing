from sklearn.feature_extraction.text import TfidfVectorizer

corpus = [
    "I love machine learning",
    "I love deep learning"
]

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(corpus)

print(vectorizer.get_feature_names_out())
print(X.toarray())
