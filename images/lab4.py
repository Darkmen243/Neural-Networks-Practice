import re
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.preprocessing import text
import numpy as np


with open('Raven.txt', 'r', encoding='utf-8') as f:
    texts = f.read()
    texts = texts.replace('\ufeff', '')  
    texts = texts.replace('\n', ' ') 

print("Preprocessed text:", texts[:200]) 

maxWordsCount = 3000
tokenizer = text.Tokenizer(num_words=maxWordsCount, 
                           filters='!–"—#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n\r«»""\'“”', 
                           lower=True)
tokenizer.fit_on_texts([texts])

dist = list(tokenizer.word_counts.items())
print("Word distribution:", dist[:10])

data = tokenizer.texts_to_sequences([texts])[0]


inp_words = 3 
n = len(data) - inp_words

X = np.array([data[i:i + inp_words] for i in range(n)])
Y = np.array(data[inp_words:])

X = keras.utils.to_categorical(X, num_classes=maxWordsCount)
Y = keras.utils.to_categorical(Y, num_classes=maxWordsCount)

model = keras.Sequential()
model.add(layers.Input((inp_words, maxWordsCount)))
model.add(layers.SimpleRNN(128, activation='tanh',return_sequences=True))
model.add(layers.LSTM(128, activation='tanh'))
model.add(layers.Dense(maxWordsCount, activation='softmax'))
model.summary()



model.compile(loss='categorical_crossentropy', metrics=['accuracy'], optimizer='adam')

history = model.fit(X, Y, batch_size=32, epochs=70)

def buildPhrase(seed_text, str_len=20, temperature=0.68):
    result = seed_text
    data = tokenizer.texts_to_sequences([seed_text])[0]

    for _ in range(str_len):
        padded_data = data[-inp_words:]  
        if len(padded_data) < inp_words:
            padded_data = [0] * (inp_words - len(padded_data)) + padded_data
        x = keras.utils.to_categorical(padded_data, num_classes=maxWordsCount)
        x = x.reshape((1, inp_words, maxWordsCount))

        preds = model.predict(x, verbose=0)[0]
        preds = np.asarray(preds).astype('float64')
        preds = np.log(preds + 1e-10) / temperature
        exp_preds = np.exp(preds)
        preds = exp_preds / np.sum(exp_preds)

        probas = np.random.multinomial(1, preds, 1)
        next_index = np.argmax(probas)

        next_word = tokenizer.index_word.get(next_index, '')
        result += " " + next_word
        data.append(next_index)

    return result

res = buildPhrase("Nevermore", str_len=15, temperature=0.65)
print("Generated text:", res)

