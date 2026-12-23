import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(resource, quiet=True)

NEGATIONS = {"no", "not", "nor", "never"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS
lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()

def basic_clean(text):
    text = str(text).lower().replace("’", "'")                   # lowercase
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)           # URLs
    text = re.sub(r"\[(name|religion)\]", " ", text)             # dataset placeholders
    text = re.sub(r"@\w+|/?\b[ur]/\w+", " ", text)               # mentions, subreddits
    text = re.sub(r"can't", "can not", text)
    text = re.sub(r"won't", "will not", text)
    text = re.sub(r"n't\b", " not", text)                        # don't -> do not
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    return word_tokenize(basic_clean(text))

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOP_WORDS]

def stem(tokens):
    return [stemmer.stem(t) for t in tokens]

def lemmatize(tokens):
    return [lemmatizer.lemmatize(lemmatizer.lemmatize(t, "v"), "n") for t in tokens]

def preprocess(text):
    return " ".join(lemmatize(remove_stopwords(tokenize(text))))
