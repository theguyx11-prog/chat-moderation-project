import pandas as pd
import re
import string
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(class_weight='balanced', max_iter=1000)
# Load dataset
df = pd.read_csv("train.csv")

# Combine labels into single column
df['abusive'] = (
    df['toxic'] |
    df['insult'] |
    df['obscene'] |
    df['threat'] |
    df['severe_toxic'] |
    df['identity_hate']
).astype(int)
# Balance dataset

df = df.sample(frac=1, random_state=42)

# Keep only needed columns
df = df[['comment_text','abusive']]

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    return text

df['comment_text'] = df['comment_text'].apply(clean_text)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['comment_text'], df['abusive'], test_size=0.2
)

# Vectorization
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1,2),
    stop_words='english'
)
X_train_vec = vectorizer.fit_transform(X_train)

# Train model
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train_vec, y_train)
from sklearn.metrics import accuracy_score

X_test_vec = vectorizer.transform(X_test)
preds = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, preds))

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained and saved successfully!")
test = [
    "you are useless idiot",
    "hello friend how are you",
    "fuck you stupid idiot"
]
test_clean = [clean_text(t) for t in test]

test_vec = vectorizer.transform(test_clean)
print("Test predictions:", model.predict(test_vec))