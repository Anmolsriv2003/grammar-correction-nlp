import os
import pickle
import numpy as np
import tensorflow as tf
from src.model import Encoder, Decoder
from nltk.translate.bleu_score import corpus_bleu

# ---------------- Hyperparameters ----------------
EMBEDDING_DIM = 256
UNITS = 512
MAX_LEN = 50

# ---------------- Load tokenizers ----------------
with open("tokenizer_src.pkl", "rb") as f:
    tokenizer_src = pickle.load(f)
with open("tokenizer_tgt.pkl", "rb") as f:
    tokenizer_tgt = pickle.load(f)

# ---------------- Load full .keras models ----------------
encoder = tf.keras.models.load_model("models/encoder.keras", custom_objects={"Encoder": Encoder})
decoder = tf.keras.models.load_model("models/decoder.keras", custom_objects={"Decoder": Decoder})
print("✅ Encoder & Decoder loaded successfully!")

# ---------------- Reverse lookup for target tokenizer ----------------
index_word = {v: k for k, v in tokenizer_tgt.word_index.items()}

# ---------------- Translation function ----------------
def translate(sentence):
    seq = tokenizer_src.texts_to_sequences([sentence])
    seq = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=MAX_LEN, padding="post")

    enc_output, state_h, state_c = encoder(seq)

    target_seq = np.array([[tokenizer_tgt.word_index["<start>"]]])
    decoded = []

    for _ in range(MAX_LEN):
        output, state_h, state_c, _ = decoder(target_seq, state_h, state_c, enc_output, training=False)
        token_id = np.argmax(output[0])
        word = index_word.get(token_id, "")

        if word in ["<end>", ""]:
            break

        decoded.append(word)
        target_seq = np.array([[token_id]])

    return decoded

# ---------------- BLEU Evaluation ----------------
SRC_FILE = "data/dev.src"
REF_FILES = ["data/dev.ref0", "data/dev.ref1", "data/dev.ref2", "data/dev.ref3"]

if all(os.path.exists(f) for f in [SRC_FILE] + REF_FILES):
    print("\n📊 Running BLEU evaluation...")

    # Load test sources
    with open(SRC_FILE, "r", encoding="utf-8") as f:
        test_sources = f.read().strip().split("\n")

    # Load multiple references
    references = []
    for i in range(len(test_sources)):
        refs_for_sent = []
        for ref_file in REF_FILES:
            with open(ref_file, "r", encoding="utf-8") as f:
                refs = f.read().strip().split("\n")
                refs_for_sent.append(refs[i].split())
        references.append(refs_for_sent)

    # Generate predictions
    predictions = [translate(s) for s in test_sources]

    # Compute BLEU score
    bleu_score = corpus_bleu(references, predictions)
    print(f"\n✅ BLEU Score: {bleu_score:.4f}")
else:
    print("⚠️ One or more test/reference files not found, skipping BLEU evaluation.")
