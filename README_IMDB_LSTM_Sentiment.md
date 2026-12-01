# IMDB Movie Review Sentiment Classification with LSTM

**Author:** Nevan Sebastian Gunawan  
**NIM:** 2802428476

## 1. Introduction

This project uses a Long Short-Term Memory (LSTM) network to classify movie reviews as positive or negative. A review is a sequence of words, and changing the word order can change its meaning. An LSTM is suitable for this task because it processes the words in order and carries information from earlier words through its hidden state and cell state.

The project is implemented with Python and TensorFlow/Keras in Google Colab.

## 2. Case Description

Movie review websites contain many user reviews. Reading them one by one to identify the sentiment can take time. The goal of this project is to train a model that predicts whether a review expresses a positive or negative opinion.

This is a binary classification task:

- **Input:** a movie review represented as a sequence of word IDs.
- **Output:** `0` for negative sentiment or `1` for positive sentiment.
- **Model:** an LSTM neural network.

For example, the phrases “the movie was good” and “the movie was not good” contain similar words but express different opinions. Processing the words in order helps the model use the surrounding context when making a prediction.

## 3. Data Description

The project uses the IMDB Movie Reviews dataset provided through `tf.keras.datasets.imdb`. The dataset contains 50,000 labeled reviews: 25,000 for training and 25,000 for testing. Both splits are balanced, with 12,500 negative and 12,500 positive reviews in each split. The reviews are already preprocessed and represented as integer word-index sequences by the Keras dataset loader.

**Data source:**

- [TensorFlow/Keras IMDB dataset documentation](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/imdb/load_data)
- [Original Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)

**Preprocessing in this project:**

- The vocabulary is limited to the 10,000 most frequent words (`num_words=10000`).
- Each review is padded or truncated to 200 tokens.
- Padding is added at the end of shorter sequences, and longer sequences are truncated at the end.
- The original 25,000-review training split is divided into 20,000 training reviews and 5,000 validation reviews, using a stratified split with `random_state=42`.
- The original 25,000-review test split is kept separate for final evaluation.

| Split | Number of reviews |
|---|---:|
| Training | 20,000 |
| Validation | 5,000 |
| Testing | 25,000 |
| **Total** | **50,000** |

## 4. Performance Analysis

The model consists of an Embedding layer, an LSTM layer with 64 units, a Dropout layer with a rate of 0.3, and a Dense output layer with sigmoid activation. The model has approximately 673,089 trainable parameters. It is trained with the Adam optimizer and binary cross-entropy loss, using a batch size of 64 and a maximum of 8 epochs.

Early stopping monitors validation loss with `patience=2` and restores the weights from the epoch with the lowest validation loss. Training stopped after epoch 3 because validation loss did not improve after the first epoch.

### Training history

| Epoch | Training accuracy | Validation accuracy | Training loss | Validation loss |
|---:|---:|---:|---:|---:|
| 1 | 76.23% | 84.88% | 0.4821 | 0.3702 |
| 2 | 88.44% | 85.60% | 0.2951 | 0.3968 |
| 3 | 91.26% | 83.70% | 0.2313 | 0.4098 |

Training accuracy increased while validation loss also increased after epoch 1. This is a sign that the model was beginning to overfit the training data. Early stopping restored the weights from epoch 1, which had the lowest validation loss.

### Test results

The model was evaluated on the 25,000 reviews in the held-out test set.

- **Test loss:** 0.3699
- **Test accuracy:** 84.49%

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 84.61% | 84.33% | 84.47% | 12,500 |
| Positive | 84.38% | 84.66% | 84.52% | 12,500 |
| **Overall accuracy** |  |  | **84.49%** | **25,000** |

The confusion matrix gave the following results:

| Actual class | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | 10,541 | 1,959 |
| Positive | 1,918 | 10,582 |

The precision, recall, and F1-scores are similar for both classes, which means the model performed fairly evenly on positive and negative reviews. It correctly classified 10,541 negative reviews and 10,582 positive reviews. However, 1,959 negative reviews were predicted as positive, while 1,918 positive reviews were predicted as negative.

Overall, the model achieved 84.49% accuracy on unseen reviews. The training history shows some overfitting, but the test results indicate that the model still learned useful patterns for sentiment classification. The results may not transfer directly to product reviews or social-media comments because the model was trained on movie reviews. The vocabulary limit and 200-token sequence length may also remove information from some reviews.

## 5. Coding

The complete implementation is provided in the Jupyter notebook:

**[`RNN_LSTM_Practice_IMDB_Sentiment_Colab_Clean.ipynb`](RNN_LSTM_Practice_IMDB_Sentiment_Colab_Clean.ipynb)**

The notebook includes data loading, preprocessing, model creation, training, evaluation, and predictions on new example reviews. It can be opened in Google Colab by uploading the notebook or opening it from a GitHub repository.

### Main implementation

```python
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE = 10_000
MAX_LEN = 200

(x_train_all, y_train_all), (x_test_raw, y_test) = (
    tf.keras.datasets.imdb.load_data(num_words=VOCAB_SIZE)
)

x_train_all = pad_sequences(
    x_train_all, maxlen=MAX_LEN, padding="post", truncating="post", value=0
)
x_test = pad_sequences(
    x_test_raw, maxlen=MAX_LEN, padding="post", truncating="post", value=0
)

x_train, x_val, y_train, y_val = train_test_split(
    x_train_all,
    y_train_all,
    test_size=0.20,
    random_state=42,
    stratify=y_train_all
)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(MAX_LEN,)),
    tf.keras.layers.Embedding(VOCAB_SIZE, 64, mask_zero=True),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

history = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=8,
    batch_size=64,
    callbacks=[early_stopping]
)

test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print("Test loss:", test_loss)
print("Test accuracy:", test_accuracy)
```

### Libraries

- TensorFlow/Keras
- NumPy
- Matplotlib
- Scikit-learn

The notebook was run with TensorFlow 2.21.0. Google Colab may use a different version or runtime hardware, so training time and results can vary slightly when rerunning it.
