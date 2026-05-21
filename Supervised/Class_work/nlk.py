import string
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = stopwords.words('english')
print("total stopwords:",len(stop_words))
print(stop_words)