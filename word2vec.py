import numpy as np
import random
from collections import Counter



# Data preparation
def tokenize(text):
    return text.lower().split()


def build_vocab(tokens, min_count=1):
    freq = Counter(tokens)
    vocab = {w: i for i, (w, c) in enumerate(freq.items()) if c >= min_count}
    id2word = {i: w for w, i in vocab.items()}
    return vocab, id2word


def generate_pairs(tokens, vocab, window_size=2):
    pairs = []
    for i, word in enumerate(tokens):
        if word not in vocab:
            continue
        center = vocab[word]
        for j in range(max(0, i-window_size), min(len(tokens), i+window_size+1)):
            if i != j and tokens[j] in vocab:
                context = vocab[tokens[j]]
                pairs.append((center, context))
    return pairs


def most_similar(model, word, vocab, id2word, top_n=3):
    if word not in vocab:
        return []
    
    w_vec = model.W[vocab[word]]
    similarities = []

    for i in range(len(model.W)):
        other = model.W[i]
        sim = np.dot(w_vec, other) / (np.linalg.norm(w_vec) * np.linalg.norm(other))
        similarities.append((id2word[i], sim))

    similarities.sort(key=lambda x: -x[1])
    return similarities[1:top_n+1]



class Word2Vec:
    def __init__(self, vocab_size, embedding_dim=50, lr=0.01, neg_samples=5):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.lr = lr
        self.neg_samples = neg_samples
        
        self.W = np.random.randn(vocab_size, embedding_dim) * 0.01
        self.W_out = np.random.randn(vocab_size, embedding_dim) * 0.01

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def train_pair(self, center, context):
        v_c = self.W[center]
        u_o = self.W_out[context]

        # Positive sample
        score = self.sigmoid(np.dot(u_o, v_c))
        loss = -np.log(score + 1e-10)

        grad = score - 1
        grad_u_o = grad * v_c
        grad_v_c = grad * u_o

        self.W_out[context] -= self.lr * grad_u_o

        # Negative samples
        for _ in range(self.neg_samples):
            neg = random.randint(0, self.vocab_size - 1)
            u_k = self.W_out[neg]

            score_neg = self.sigmoid(np.dot(u_k, v_c))
            loss -= np.log(1 - score_neg + 1e-10)

            grad_neg = score_neg
            grad_u_k = grad_neg * v_c
            grad_v_c += grad_neg * u_k

            self.W_out[neg] -= self.lr * grad_u_k

        self.W[center] -= self.lr * grad_v_c

        return loss

    def train(self, pairs, epochs=5):
        for epoch in range(epochs):
            total_loss = 0
            random.shuffle(pairs)
            for center, context in pairs:
                total_loss += self.train_pair(center, context)
            print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")


