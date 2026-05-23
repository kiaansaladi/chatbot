import nltk
nltk.download('punkt_tab')

import json
import random
import numpy as np
import nltk
from nltk.stem import PorterStemmer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Download punctuation rules for NLTK
nltk.download('punkt', quiet=True)
stemmer = PorterStemmer()

# 1. THE DATA (Your chatbot's memory)
data = {
  "intents": [
    {
      "tag": "greeting",
      "patterns": ["Hi", "Hello", "Hey", "Anyone there?", "Good day"],
      "responses": ["Hello!", "Hi there! How can I help you today?", "Hey! Nice to meet you."]
    },
    {
      "tag": "goodbye",
      "patterns": ["Bye", "See you later", "Goodbye", "I am leaving"],
      "responses": ["See you later!", "Have a great day!", "Bye! Come back soon."]
    },
    {
      "tag": "options",
      "patterns": ["What can you do?", "How can you help?", "What are your features?"],
      "responses": ["I can talk to you and answer basic questions!", "I am a simple AI chatbot built with TensorFlow."]
    }
  ]
}

# 2. PREPROCESSING THE TEXT
words = []
labels = []
docs_x = []
docs_y = []

for intent in data['intents']:
    for pattern in intent['patterns']:
        # Break sentences into individual words
        wrds = nltk.word_tokenize(pattern)
        words.extend(wrds)
        docs_x.append(wrds)
        docs_y.append(intent['tag'])
        
    if intent['tag'] not in labels:
        labels.append(intent['tag'])

# Clean and sort the words (remove duplicates and lowercase everything)
words = [stemmer.stem(w.lower()) for w in words if w != '?']
words = sorted(list(set(words)))
labels = sorted(labels)

training = []
output = []
out_empty = [0] * len(labels)

# 3. TURNING TEXT INTO NUMBERS (Bag of Words)
for x, doc in enumerate(docs_x):
    bag = []
    wrds = [stemmer.stem(w.lower()) for w in doc]

    for w in words:
        if w in wrds:
            bag.append(1)
        else:
            bag.append(0)

    output_row = list(out_empty)
    output_row[labels.index(docs_y[x])] = 1

    training.append(bag)
    output.append(output_row)

X_train = np.array(training)
y_train = np.array(output)

# 4. BUILDING THE TENSORFLOW AI MODEL
model = Sequential([
    Dense(128, input_shape=(len(X_train[0]),), activation='relu'),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(len(y_train[0]), activation='softmax')
])

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
print("--- Training the Chatbot AI ---")
model.fit(X_train, y_train, epochs=200, batch_size=5, verbose=0)
print("--- Training Complete! ---")

# 5. FUNCTIONS FOR THE CHAT INTERFACE
def clean_up_sentence(sentence):
    s_words = nltk.word_tokenize(sentence)
    s_words = [stemmer.stem(word.lower()) for word in s_words]
    return s_words

def bag_of_words(sentence, words):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
    return np.array([bag])

def start_chat():
    print("\nThe bot is ready! Type 'quit' to exit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == "quit":
            break

        # Let the AI predict what you mean
        prediction = model.predict(bag_of_words(user_input, words), verbose=0)
        prediction_index = np.argmax(prediction)
        tag = labels[prediction_index]
        confidence = prediction[0][prediction_index]

        # If the AI is more than 70% sure, answer. Otherwise, say "I don't know"
        if confidence > 0.70:
            for tg in data["intents"]:
                if tg['tag'] == tag:
                    responses = tg['responses']
            print("Bot:", random.choice(responses))
        else:
            print("Bot: Sorry, I didn't quite understand that. Can you try again?")

# Start the chatbot loop
if __name__ == "__main__":
    start_chat()