import os
import tensorflow as tf
from src.model import Encoder, Decoder

class Trainer:
    def __init__(self, src_vocab_size, tgt_vocab_size, embedding_dim=300, units=512, batch_size=16, teacher_forcing_ratio=0.8):
        self.encoder = Encoder(src_vocab_size, embedding_dim, units)
        self.decoder = Decoder(tgt_vocab_size, embedding_dim, units)
        self.optimizer = tf.keras.optimizers.Adam()
        self.loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction='none')
        self.batch_size = batch_size
        self.teacher_forcing_ratio = teacher_forcing_ratio

    def loss_function(self, real, pred):
        mask = tf.math.logical_not(tf.math.equal(real, 0))
        loss_ = self.loss_object(real, pred)
        mask = tf.cast(mask, dtype=loss_.dtype)
        loss_ *= mask
        return tf.reduce_mean(loss_)

    @tf.function
    def train_step(self, inp, targ, tokenizer_tgt):
        loss = 0
        batch_size_actual = tf.shape(inp)[0]

        with tf.GradientTape() as tape:
            enc_output, enc_hidden, enc_cell = self.encoder(inp)

            dec_hidden, dec_cell = enc_hidden, enc_cell
            start_token = tokenizer_tgt.word_index['<start>']
            dec_input = tf.expand_dims(tf.repeat([start_token], repeats=batch_size_actual), 1)

            for t in range(1, targ.shape[1]):
                predictions, dec_hidden, dec_cell, _ = self.decoder(dec_input, dec_hidden, dec_cell, enc_output)
                loss += self.loss_function(targ[:, t], predictions)

                teacher_force = tf.random.uniform([]) < self.teacher_forcing_ratio
                predicted_id = tf.argmax(predictions, axis=1, output_type=tf.int32)
                next_input = tf.expand_dims(tf.where(teacher_force, targ[:, t], predicted_id), 1)
                dec_input = tf.cast(next_input, tf.int32)

        batch_loss = loss / tf.cast(targ.shape[1], dtype=loss.dtype)
        variables = self.encoder.trainable_variables + self.decoder.trainable_variables
        gradients = tape.gradient(loss, variables)
        self.optimizer.apply_gradients(zip(gradients, variables))
        return batch_loss

    def save_weights(self):
        os.makedirs("models", exist_ok=True)
        self.encoder.save_weights("models/encoder_weights.h5")
        self.decoder.save_weights("models/decoder_weights.h5")
        print("✅ Encoder & Decoder weights saved to /models/")
