import tensorflow as tf
from src.model import Encoder, Decoder

# ---------------- Load the full .keras models ----------------
encoder_full = tf.keras.models.load_model(
    "models/encoder.keras", custom_objects={"Encoder": Encoder, "Decoder": Decoder}
)
decoder_full = tf.keras.models.load_model(
    "models/decoder.keras", custom_objects={"Encoder": Encoder, "Decoder": Decoder}
)

# ---------------- Rebuild the same architecture ----------------
EMBEDDING_DIM = 256
UNITS = 512

encoder = Encoder(vocab_size=encoder_full.embedding.input_dim,
                  embedding_dim=EMBEDDING_DIM,
                  enc_units=UNITS)

decoder = Decoder(vocab_size=decoder_full.embedding.input_dim,
                  embedding_dim=EMBEDDING_DIM,
                  dec_units=UNITS)

# ---------------- Build models with dummy inputs ----------------
dummy_input = tf.zeros((1, 10), dtype=tf.int32)  # batch=1, seq_len=10
enc_output, enc_h, enc_c = encoder(dummy_input)

dummy_target = tf.zeros((1, 1), dtype=tf.int32)
_ = decoder(dummy_target, enc_h, enc_c, enc_output)

# ---------------- Transfer weights ----------------
encoder.set_weights(encoder_full.get_weights())
decoder.set_weights(decoder_full.get_weights())

# ---------------- Save weights separately ----------------
encoder.save_weights("models/encoder_weights.h5")
decoder.save_weights("models/decoder_weights.h5")
print("✅ Weights extracted and saved successfully!")
