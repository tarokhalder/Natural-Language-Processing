from gensim.models import Word2Vec

sentences = [
    ["i", "love", "machine", "learning"],
    ["i", "love", "deep", "learning"],
    ["machine", "learning", "is", "interesting"],
    ["deep", "learning", "uses", "neural", "networks"],
    ["neural", "networks", "are", "powerful"],
    ["i", "love", "programming"],
]

model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=2,
    min_count=1,
    workers=4,
    sg=1,
    negative=5,
    epochs=100
)

vector = model.wv["learning"]

print("Vector:", vector)
print("Shape:", vector.shape)

similar_words = model.wv.most_similar("learning", topn=3)

print(similar_words)
