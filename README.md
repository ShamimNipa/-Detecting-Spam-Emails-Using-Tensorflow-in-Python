# -Detecting-Spam-Emails-Using-Tensorflow-in-Python
Spam messages are unsolicited or unwanted emails/messages sent in bulk to users. Detecting spam emails automatically helps prevent unnecessary clutter in users' inboxes.  In this article, we will build a spam email detection model that classifies emails as Spam or Ham (Not Spam) using TensorFlow, one of the most popular deep learning libraries.
🚀 Project Overview

Spam emails are unwanted messages that often contain advertisements, phishing attempts, scams, or malicious content. This project uses an LSTM-based Neural Network to automatically classify emails as spam or legitimate.

The project covers:

Email text preprocessing
Data balancing
Stopword removal
Text tokenization
Sequence padding
LSTM model training
Model evaluation
Accuracy visualization
📂 Dataset

The dataset contains 5,171 email records with the following columns:

Column	Description
balanced_data	Email ID
label	Spam or Ham
text	Email content
label_num	Numerical label

Example:

Label: ham
Text: Meeting scheduled for tomorrow at 10 AM.

Label: spam
Text: Congratulations! You have won a free prize.
🛠 Technologies Used
Python
TensorFlow / Keras
NumPy
Pandas
Matplotlib
Seaborn
NLTK
WordCloud
Scikit-learn
📋 Project Workflow
1. Data Loading
data = pd.read_csv("Emails.csv")
2. Data Balancing

The original dataset contains more ham emails than spam emails.

To avoid model bias, ham emails are downsampled:

ham_msg_balanced = ham_msg.sample(
    n=len(spam_msg),
    random_state=42
)

balanced_data = pd.concat(
    [ham_msg_balanced, spam_msg]
)
3. Text Cleaning
Remove "Subject"
Remove punctuation
Remove stopwords
Convert text into clean tokens
4. Tokenization
tokenizer = Tokenizer()

tokenizer.fit_on_texts(train_X)

train_sequences = tokenizer.texts_to_sequences(train_X)
5. Sequence Padding
max_len = 100

train_sequences = pad_sequences(
    train_sequences,
    maxlen=max_len,
    padding='post'
)
🧠 Model Architecture

The model is built using TensorFlow's Sequential API.

Embedding Layer
        ↓
LSTM Layer (16 Units)
        ↓
Dense Layer (32 Units, ReLU)
        ↓
Output Layer (Sigmoid)

Implementation:

model = tf.keras.models.Sequential([
    tf.keras.layers.Embedding(
        input_dim=len(tokenizer.word_index)+1,
        output_dim=32,
        input_length=max_len
    ),

    tf.keras.layers.LSTM(16),

    tf.keras.layers.Dense(
        32,
        activation='relu'
    ),

    tf.keras.layers.Dense(
        1,
        activation='sigmoid'
    )
])
⚙️ Model Compilation
model.compile(
    loss=tf.keras.losses.BinaryCrossentropy(
        from_logits=True
    ),
    optimizer='adam',
    metrics=['accuracy']
)
🏋️ Training

The model is trained using:

Early Stopping
Reduce Learning Rate on Plateau
es = EarlyStopping(
    patience=3,
    monitor='val_accuracy',
    restore_best_weights=True
)

lr = ReduceLROnPlateau(
    patience=2,
    monitor='val_loss',
    factor=0.5
)

history = model.fit(
    train_sequences,
    train_Y,
    validation_data=(
        test_sequences,
        test_Y
    ),
    epochs=20,
    batch_size=32,
    callbacks=[lr, es]
)
📊 Evaluation
test_loss, test_accuracy = model.evaluate(
    test_sequences,
    test_Y
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

Metrics used:

Accuracy
Binary Crossentropy Loss
📈 Results Visualization

Training and validation accuracy are plotted to monitor model performance.

plt.plot(
    history.history['accuracy'],
    label='Training Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.legend()
plt.show()
☁️ Word Cloud Visualization

The project generates Word Clouds to visualize the most frequent words in:

Ham Emails
Spam Emails
wc = WordCloud(
    background_color="black",
    max_words=100
)
📦 Installation

Clone the repository:

git clone https://github.com/yourusername/spam-email-detection.git

cd spam-email-detection

Install dependencies:

pip install -r requirements.txt
requirements.txt
tensorflow
numpy
pandas
matplotlib
seaborn
nltk
wordcloud
scikit-learn
📁 Project Structure
Spam-Email-Detection/
│
├── Emails.csv
├── new.ipynb
├── README.md
├── requirements.txt
│
└── outputs/
    ├── wordcloud_ham.png
    ├── wordcloud_spam.png
    └── accuracy_plot.png
🔮 Future Improvements
Use Bidirectional LSTM
Apply GRU networks
Use pretrained embeddings (GloVe, Word2Vec)
Fine-tune BERT for spam detection
Deploy using Flask/FastAPI
Build a web application for real-time email classification
👨‍💻 Author

Shamim Ara Nipa

Machine Learning & Deep Learning Enthusiast

If you found this project useful, consider giving it a ⭐ on GitHub.
