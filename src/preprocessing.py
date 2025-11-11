import tensorflow as tf
from sklearn.model_selection import train_test_split
import pickle
from src.data_loader import load_dataset

def prepare_data(src_file, ref_files, src_vocab_size=10000, tgt_vocab_size=10000, max_len=50, save_tokenizers=False):
    # Load and expand dataset using data_loader.py
    expanded_sources, expanded_targets = load_dataset(src_file, ref_files)

    # Add <start> and <end> tokens to target sequences
    expanded_targets = [f"<start> {t} <end>" for t in expanded_targets]

    # Tokenizer for source
    tokenizer_src = tf.keras.preprocessing.text.Tokenizer(num_words=src_vocab_size, oov_token="<unk>")
    tokenizer_src.fit_on_texts(expanded_sources)
    
    source_seq = tokenizer_src.texts_to_sequences(expanded_sources)
    source_seq = tf.keras.preprocessing.sequence.pad_sequences(source_seq, maxlen=max_len, padding="post")

    # Tokenizer for target
    tokenizer_tgt = tf.keras.preprocessing.text.Tokenizer(num_words=tgt_vocab_size, oov_token="<unk>")
    tokenizer_tgt.fit_on_texts(expanded_targets)

    # Ensure <start> and <end> are in word_index
    for token in ["<start>", "<end>"]:
        if token not in tokenizer_tgt.word_index:
            tokenizer_tgt.word_index[token] = len(tokenizer_tgt.word_index) + 1

    target_seq = tokenizer_tgt.texts_to_sequences(expanded_targets)
    target_seq = tf.keras.preprocessing.sequence.pad_sequences(target_seq, maxlen=max_len, padding="post")

    # Train-validation split
    train_in, val_in, train_out, val_out = train_test_split(
        source_seq, target_seq, test_size=0.2, random_state=42
    )

    # Optionally save tokenizers
    if save_tokenizers:
        with open("tokenizer_src.pkl", "wb") as f:
            pickle.dump(tokenizer_src, f)
        with open("tokenizer_tgt.pkl", "wb") as f:
            pickle.dump(tokenizer_tgt, f)

    return train_in, val_in, train_out, val_out, tokenizer_src, tokenizer_tgt
