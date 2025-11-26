# import libs
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt

# read data
data = pd.read_csv('train_cleaned.csv')

# define toxicity types
toxicity_types = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']

# prepare data
comments = data['comment_text'].fillna('').values
labels = data[toxicity_types].values

# split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    comments, labels, 
    test_size = 0.2, 
    random_state = 1
)

# calculate class weights for imbalance
class_weights = {}
for i, category in enumerate(toxicity_types):
    weights = compute_class_weight(
        'balanced',
        classes = np.unique(y_train[:, i]),
        y = y_train[:, i]
    )
    class_weights[i] = weights[1]

# prepare text for the CNN
max_words = 20000
max_length = 200

word_tokenizer = Tokenizer(num_words = max_words, oov_token = '<OOV>')
word_tokenizer.fit_on_texts(X_train)

# convert comments to sequences of numbers
train_sequences = word_tokenizer.texts_to_sequences(X_train)
test_sequences = word_tokenizer.texts_to_sequences(X_test)

# make all sequences the same length
X_train_padded = pad_sequences(train_sequences, maxlen = max_length, padding = 'post')
X_test_padded = pad_sequences(test_sequences, maxlen = max_length, padding = 'post')

# build CNN model
def build_cnn_model():
    input_layer = tf.keras.layers.Input(shape = (max_length,))
    embedding = tf.keras.layers.Embedding(max_words, 100)(input_layer)
    
    # three parallel convolutional layers with different kernel sizes
    conv_blocks = []
    for kernel_size in [3, 4, 5]:
        conv = tf.keras.layers.Conv1D(128, kernel_size, activation = 'relu', padding = 'same')(embedding)
        pool = tf.keras.layers.GlobalMaxPooling1D()(conv)
        conv_blocks.append(pool)
    
    # combine conv outputs
    concatenated = tf.keras.layers.concatenate(conv_blocks)
    
    dropout1 = tf.keras.layers.Dropout(0.5)(concatenated)
    dense1 = tf.keras.layers.Dense(64, activation = 'relu')(dropout1)
    dropout2 = tf.keras.layers.Dropout(0.3)(dense1)
    output = tf.keras.layers.Dense(len(toxicity_types), activation = 'sigmoid')(dropout2)
    
    model = tf.keras.Model(inputs = input_layer, outputs = output)
    
    # configure model for training
    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate = 0.001),
        loss = 'binary_crossentropy',
        metrics = ['accuracy']
    )
    
    return model

# create model
cnn_model = build_cnn_model()

# train model with class weights
training_history = cnn_model.fit(
    X_train_padded, y_train,
    batch_size=64,
    epochs=5,
    validation_split=0.1,
    class_weight=class_weights,
    verbose=1
)

# predictions
predicted_prob = cnn_model.predict(X_test_padded)

# convert probabilities to binary predictions with thresholds
predicted_labels = np.zeros_like(predicted_prob)

# use different thresholds for each toxicity type
threshold_set = {
    'toxic': 0.5,
    'severe_toxic': 0.3,
    'obscene': 0.5,
    'threat': 0.2,
    'insult': 0.5,
    'identity_hate': 0.25
}

for i, toxicity_type in enumerate(toxicity_types):
    threshold = threshold_set[toxicity_type]
    predicted_labels[:, i] = (predicted_prob[:, i] > threshold).astype(int)

# evaluate model
accuracy = accuracy_score(y_test, predicted_labels)
precision = precision_score(y_test, predicted_labels, average = 'macro', zero_division = 0)
recall = recall_score(y_test, predicted_labels, average = 'macro', zero_division = 0)
f1 = f1_score(y_test, predicted_labels, average = 'macro', zero_division = 0)
roc_auc = roc_auc_score(y_test, predicted_prob, average = 'macro')

# Overall Model Performance
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

# scores for each toxicity type
for i, toxicity_type in enumerate(toxicity_types):
    type_precision = precision_score(y_test[:, i], predicted_labels[:, i], zero_division = 0)
    type_recall = recall_score(y_test[:, i], predicted_labels[:, i], zero_division = 0)
    type_f1 = f1_score(y_test[:, i], predicted_labels[:, i], zero_division = 0)
    type_auc = roc_auc_score(y_test[:, i], predicted_prob[:, i])
    
print(f"{toxicity_type:15} - Prec: {type_precision:.4f}, Rec: {type_recall:.4f}, F1: {type_f1:.4f}, AUC: {type_auc:.4f}")