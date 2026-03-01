import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
# Sample training data (toy dataset for demonstration)
input_sentences = [
    "I has a pen",
    "She go to school",
    "He eat apple"
]

correct_sentences = [
    "I have a pen",
    "She goes to school",
    "He eats apple"
]

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts(input_sentences + correct_sentences)

input_sequences = tokenizer.texts_to_sequences(input_sentences)
output_sequences = tokenizer.texts_to_sequences(correct_sentences)

max_length = max(len(seq) for seq in input_sequences)

X = pad_sequences(input_sequences, maxlen=max_length, padding='post')
y = pad_sequences(output_sequences, maxlen=max_length, padding='post')

vocab_size = len(tokenizer.word_index) + 1

# Build RNN Model
model = Sequential()
model.add(Embedding(input_dim=vocab_size, output_dim=16, input_length=max_length))
model.add(SimpleRNN(32, return_sequences=True))
model.add(Dense(vocab_size, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')

print("Model built successfully.")

