import os
import tensorflow as tf
from src.preprocessing import prepare_data
from src.train import Trainer

# ---------------- File paths ----------------
SRC_FILE = "data/dev.src"
REF_FILES = ["data/dev.ref0", "data/dev.ref1", "data/dev.ref2", "data/dev.ref3"]

# ---------------- Hyperparameters ----------------
SRC_VOCAB_SIZE = 10000
TGT_VOCAB_SIZE = 10000
MAX_LEN = 50
EMBEDDING_DIM = 256
UNITS = 512
BATCH_SIZE = 16
EPOCHS = 10

# ---------------- Prepare dataset ----------------
train_in, val_in, train_out, val_out, tokenizer_src, tokenizer_tgt = prepare_data(
    SRC_FILE, REF_FILES,
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    max_len=MAX_LEN,
    save_tokenizers=True
)

train_dataset = tf.data.Dataset.from_tensor_slices((train_in, train_out)).shuffle(len(train_in)).batch(BATCH_SIZE)
val_dataset = tf.data.Dataset.from_tensor_slices((val_in, val_out)).batch(BATCH_SIZE)

# ---------------- Initialize trainer ----------------
trainer = Trainer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, EMBEDDING_DIM, UNITS, BATCH_SIZE)

# ---------------- Training loop ----------------
for epoch in range(EPOCHS):
    total_loss = 0.0
    for batch, (inp, targ) in enumerate(train_dataset):
        batch_loss = trainer.train_step(inp, targ, tokenizer_tgt)
        total_loss += batch_loss.numpy()
    avg_loss = total_loss / (batch + 1)
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

# ---------------- Save only weights ----------------
trainer.save_weights()
