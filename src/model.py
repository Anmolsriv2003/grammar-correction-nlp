import tensorflow as tf
from tensorflow.keras.layers import Embedding, LSTM, Dense, Bidirectional, Dropout

@tf.keras.utils.register_keras_serializable()
class Encoder(tf.keras.Model):
    def __init__(self, vocab_size, embedding_dim, enc_units, dropout=0.3, **kwargs):
        super(Encoder, self).__init__(**kwargs)
        self.enc_units = enc_units
        self.embedding = Embedding(vocab_size, embedding_dim, mask_zero=True)
        self.bi_lstm1 = Bidirectional(
            LSTM(self.enc_units, return_sequences=True, return_state=True, dropout=dropout)
        )
        self.bi_lstm2 = Bidirectional(
            LSTM(self.enc_units, return_sequences=True, return_state=True, dropout=dropout)
        )
        self.reduce_h = Dense(self.enc_units)
        self.reduce_c = Dense(self.enc_units)

    def call(self, x):
        x = self.embedding(x)
        seq1, fw_h1, fw_c1, bw_h1, bw_c1 = self.bi_lstm1(x)
        seq2, fw_h2, fw_c2, bw_h2, bw_c2 = self.bi_lstm2(seq1)
        h = tf.concat([fw_h2, bw_h2], axis=-1)
        c = tf.concat([fw_c2, bw_c2], axis=-1)
        h = self.reduce_h(h)
        c = self.reduce_c(c)
        return seq2, h, c

    def get_config(self):
        config = super().get_config()
        config.update({
            "vocab_size": self.embedding.input_dim,
            "embedding_dim": self.embedding.output_dim,
            "enc_units": self.enc_units,
        })
        return config


@tf.keras.utils.register_keras_serializable()
class BahdanauAttention(tf.keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super(BahdanauAttention, self).__init__(**kwargs)
        self.units = units
        self.W1 = Dense(units)
        self.W2 = Dense(units)
        self.V = Dense(1)

    def call(self, query, values):
        query_with_time_axis = tf.expand_dims(query, 1)
        score = self.V(tf.nn.tanh(self.W1(query_with_time_axis) + self.W2(values)))
        attention_weights = tf.nn.softmax(score, axis=1)
        context_vector = attention_weights * values
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights

    def get_config(self):
        config = super().get_config()
        config.update({
            "units": self.units,
        })
        return config


@tf.keras.utils.register_keras_serializable()
class Decoder(tf.keras.Model):
    def __init__(self, vocab_size, embedding_dim, dec_units, dropout=0.3, **kwargs):
        super(Decoder, self).__init__(**kwargs)
        self.dec_units = dec_units
        self.embedding = Embedding(vocab_size, embedding_dim, mask_zero=True)
        self.lstm1 = LSTM(self.dec_units, return_sequences=True, return_state=True, dropout=dropout)
        self.lstm2 = LSTM(self.dec_units, return_sequences=True, return_state=True, dropout=dropout)
        self.fc = Dense(vocab_size)
        self.attention = BahdanauAttention(self.dec_units)
        self.dropout = Dropout(dropout)

    def call(self, x, hidden, cell, enc_output):
        context_vector, attention_weights = self.attention(hidden, enc_output)
        x = self.embedding(x)
        x = self.dropout(x)
        x = tf.concat([tf.expand_dims(context_vector, 1), x], axis=-1)
        output1, state_h1, state_c1 = self.lstm1(x, initial_state=[hidden, cell])
        output2, state_h2, state_c2 = self.lstm2(output1)
        output = tf.reshape(output2, (-1, output2.shape[2]))
        x = self.fc(output)
        return x, state_h2, state_c2, attention_weights

    def get_config(self):
        config = super().get_config()
        config.update({
            "vocab_size": self.embedding.input_dim,
            "embedding_dim": self.embedding.output_dim,
            "dec_units": self.dec_units,
        })
        return config
