"""backend/data/vocabulary.py"""

from collections import Counter
import re

PAD_TOKEN = '<pad>'
UNK_TOKEN = '<unk>'
BOS_TOKEN = '<bos>'
EOS_TOKEN = '<eos>'

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

MIN_FREQ       = 1
MAX_VOCAB      = 3000
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


def tokenize(text: str) -> list:
    return re.findall(r"[a-z']+", text.lower())


def build_vocab(texts: list) -> dict:
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    vocab = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    idx   = len(SPECIAL_TOKENS)
    for word, freq in counter.most_common(MAX_VOCAB):
        if freq < MIN_FREQ:
            break
        if word not in vocab:
            vocab[word] = idx
            idx += 1
    return vocab


def build_bigram_index(texts: list, vocab: dict) -> dict:
    bigram: dict = {}
    for text in texts:
        tokens = tokenize(text)
        for a, b in zip(tokens, tokens[1:]):
            aid = vocab.get(a, UNK_ID)
            bid = vocab.get(b, UNK_ID)
            if aid not in bigram:
                bigram[aid] = Counter()
            bigram[aid][bid] += 1
    return bigram


def build_trigram_index(texts: list, vocab: dict) -> dict:
    trigram: dict = {}
    for text in texts:
        tokens = tokenize(text)
        for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
            key = (vocab.get(a, UNK_ID), vocab.get(b, UNK_ID))
            if key not in trigram:
                trigram[key] = Counter()
            trigram[key][vocab.get(c, UNK_ID)] += 1
    return trigram


def text_to_ids(text: str, vocab: dict) -> list:
    return [vocab.get(w, UNK_ID) for w in tokenize(text)]


def oov_fallback(word: str, vocab: dict) -> int:
    word = word.lower()
    if word in vocab:
        return vocab[word]
    for length in range(len(word) - 1, 0, -1):
        if word[:length] in vocab:
            return vocab[word[:length]]
    return UNK_ID
