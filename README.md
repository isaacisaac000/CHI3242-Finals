# CHI3242-Finals

Instructions to reproduce the results:

Basic Setup:

- Install opencc, jieba, qhchina, scikit-learn and matplotlib.

---

The Corpora:

1. Separate the corpora into three sections; each section should cover about a decade of work of Lu Xun.
2. Translate the corpora into simplified Chinese with OpenCC, and segment them with Jieba.

---

Topic Modelling: 
With the three corpora folders, topic modelling can be done by qhchina.analytics.topicmodels.LDAGibbsSampler. Each folder is trained separately.

Each document is separated by 12 dashes in the corpora. The modelling was done with 詞語 as a unit, with punctuation dropped. load_stopwords() from qhchina is used to drop stopwords.

Find 10 and 20 topics in each folder. List out the 10 most relevant words, and highlight the 2 documents most representative of the topic.

---

Text Classifier Training：

Training Data from qhchina:

1. Download datasets/classification/douban.json from https://github.com/mcjkurz/qhchina-data (branch main) into data-sets/.
2. Keep only 5-star and 4-star reviews (positive, label 1), and 2-star and 1-star reviews (negative, label 0).
3. Counts the total number of remaining reviews, and keeps the two classes balanced.

Training Data from Douban:

1. Collect reviews randomly on Douban by hand. The broader the sources of the reviews are, the better.
2. Compile reviews under the positive and negative labels into their own .txt file respectively.

Training:

1. Randomly pick 80% of each label of the training data for training and use the remaining 20% of each label for testing. Use random_state=42.
2. Segment each review with jieba.
3. Turn the reviews into TF-IDF vectors with sklearn TfidfVectorizer, fitted on the training reviews only.
4. Trains sklearn LogisticRegression on the training reviews.
5. Save the vectorizer and the model together to outputs/sentiment_model.joblib.

You'll be able to find the accuracy on the test reviews, the most positively and negatively weighted words and their TF-IDF values.

Evaluation of the test set's accuracy, confusion matrix, precision, recall and F1 should be carried out.

---

Classification of the Corpora:

1. Read all corpora files as UTF-8 and split them into segments. Each segment should be separated by 12 dashes, cutting only at the end of a sentence (。！？).
2. Within each folder, put the contents of the txt files in chronological order. While the txt files in each folder are being organised chronologically, they should remain separate txt files and be stored separately in the folders that contain them
3. Segments each passage and scores it with the model: score = P(positive) - P(negative), so -1 is very negative, and +1 is very positive.
4. Saves the output of each respective folder into a separate outputs/sentiment_arc.csv, with columns: passage_number, score, text.
5. Plots the respective scores in order (x = passage number, y = score), with a moving-average line over 10 passages and a horizontal line at 0, and saves the result of each folder as a separate outputs/sentiment_arc.png.

6. Check if the three PNGs open, and find the number of passages in each folder, as well as the 3 passages with the highest score and the 3 passages with the lowest score, in each respective folder.

7. Repeat the whole process with the entire corpora to view the sentimental arc in its entirety, instead of having them separated by periods.

---

A web display of the results: https://isaacisaac000.github.io/CHI3242-Finals/ 

