from word2vec import tokenize, build_vocab, generate_pairs, most_similar, Word2Vec


# Example
text = """
machine learning is fun and powerful
machine learning allows computers to learn from data
deep learning is a part of machine learning
"""


# Preprocessing
tokens = tokenize(text)
vocab, id2word = build_vocab(tokens)
pairs = generate_pairs(tokens, vocab, window_size=2)


# Model
model = Word2Vec(
    vocab_size=len(vocab),
    embedding_dim=50,
    lr=0.05,
    neg_samples=5
)


# Training
model.train(pairs, epochs=50)


# Example
word = "habit"
if word in vocab:
    print(f"Embedding for '{word}':")
    print(model.W[vocab[word]])

print(most_similar(model, "learning", vocab, id2word))

