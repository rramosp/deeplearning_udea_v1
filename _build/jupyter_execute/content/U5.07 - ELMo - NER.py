#!/usr/bin/env python
# coding: utf-8

# # 5.7 ELMo

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[3]:


import sys
if 'google.colab' in sys.modules:
    print ("setting tensorflow version in colab")
    get_ipython().run_line_magic('tensorflow_version', '1.x')
import tensorflow as tf
tf.__version__


# ### ELMo: Embeddings from Language Models
# 
# Word embeddings such as word2vec or GloVe provides an exact meaning to words. Eventhough they provided a great improvement to many NLP task, such "constant" meaning was a major drawback of this word embeddings as the meaning of words changes based on context, and thus this wasn't the best option for Language Modelling.
# 
# For instance, after we train word2vec/Glove on a corpus we get as output one vector representation for, say the word **cell**. So even if we had a sentence like "He went to the prison **cell** with his **cell** phone to extract blood **cell** samples from inmates", where the word **cell** has different meanings based on the sentence context, these models just collapse them all into one vector for **cell** in their output [source](https://www.quora.com/What-are-the-main-differences-between-the-word-embeddings-of-ELMo-BERT-Word2vec-and-GloVe).
# 
# Unlike most widely used word embeddings ELMo word representations are functions of the entire input sentence, instead of the single word. They are computed on top of two-layer Bidirectional Language Models (biLMs) with character convolutions, as a linear function of the internal network states. Therefore, the same word can have different word vectors under different contexts.
# 
# [Deep contextualized word representations](https://arxiv.org/pdf/1802.05365.pdf)
# 
# [Character-level Convolutional Networks](https://papers.nips.cc/paper/5782-character-level-convolutional-networks-for-text-classification.pdf)

# In[1]:


from IPython.display import Image
#Image(filename='local/imgs/ELMo.gif', width=1200)
Image(open('local/imgs/ELMo.gif','rb').read())


# [Image taken from here](https://www.analyticsvidhya.com/blog/2019/03/learn-to-use-elmo-to-extract-features-from-text/)

# Given $T$ tokens $(x_1,x_2,\cdots,x_T)$, a forward language model computes the probability of the sequence by modeling the probability of token $x_k$ given the history $(x_1,\cdots, x_{k-1})$. This formulation has been addressed in the state of the art using many different approach, and more recently including some approximation based on Bidirectional Recurrent Networks.
# 
# ELMo is inspired in the Language Modelling problem, which has the advantage of being a **self-supervised** task.
# 
# A practical implication of this difference is that we can use word2vec and Glove vectors trained on a large corpus directly for downstream tasks. All we need is the vectors for the words. There is no need for the model itself that was used to train these vectors.
# 
# However, in the case of ELMo and BERT (we will see it in a forthcoming lecture), since they are context dependent, we need the model that was used to train the vectors even after training, since the models generate the vectors for a word based on context. [source](https://www.quora.com/What-are-the-main-differences-between-the-word-embeddings-of-ELMo-BERT-Word2vec-and-GloVe).

# #### Let's see how to define a simplified ELMo version from scratch:

# In[ ]:


def Char_CNN(vocab_size, input_size = 120, embedding_size=32):
    # parameter
    conv_layers = [[8, 3, 2],
                   [8, 3, 2],
                   [8, 3, -1],#]
                   [8, 3, -1]]
    
    fully_connected_layers = [64, 64]
    dropout_p = 0.5
    
    # Embedding layer Initialization
    embedding_layer = Embedding(vocab_size + 1,
                                embedding_size,
                                input_length=input_size,mask_zero=True))

    # Model Construction
    
    # Input
    inputs = Input(shape=(input_size,), name='input_c', dtype='int64')  # shape=(?, 1014)
    
    # Embedding
    x = embedding_layer(inputs)
    
    # Conv
    for filter_num, filter_size, pooling_size in conv_layers:
        x = Conv1D(filter_num, filter_size)(x)
        x = Activation('relu')(x)
        if pooling_size != -1:
            x = MaxPooling1D(pool_size=pooling_size)(x)  # Final shape=(None, 34, 256)
    x = Flatten()(x)  # (None, 8704)
    
    # Fully connected layers
    
    for dense_size in fully_connected_layers:
        x = Dense(dense_size, activation='relu')(x)  # dense_size == 1024
        x = Dropout(dropout_p)(x)
    
    Char_CNN_Embeddings = Model(inputs=inputs, outputs=x)
    return Char_CNN_Embeddings


# In[ ]:


#Define model on top of Char_CNN: sentiment as input

Input_elmo = Input(shape=(input_text_charact_padded[0].shape[0],input_text_charact_padded[0].shape[1],), name='input_s')

CNN_Embeddings = Char_CNN(len(tk.word_index), input_size = word_max_length, embedding_size=32)
embedding = TimeDistributed(CNN_Embeddings)(Input_elmo)

x = Bidirectional(LSTM(units=128, return_sequences=True,
                       recurrent_dropout=0.2, dropout=0.2))(embedding)
x_rnn = Bidirectional(LSTM(units=128, return_sequences=True,
                           recurrent_dropout=0.2, dropout=0.2))(x)

x_add = add([x, x_rnn])  # residual connection to the first biLSTM

#----------------ELMo ends here -------------------------------------
#-------------------------------------------------------------------- 

x_dense = TimeDistributed(Dense(16, activation="relu"))(x_add)
out_1 = TimeDistributed(Dense(1, activation="sigmoid"))(x_dense)

model2 = Model(inputs=[Input_elmo], outputs=[out_1])


# We can also use pre-trained ELMo from tensorflow hub repository.

# ## Download the model

# Let's load ELMo model. This will take some time because the model is over 350 Mb in size

# In[2]:


import tensorflow_hub as hub
import tensorflow as tf

#gpus= tf.config.experimental.list_physical_devices('GPU')
#tf.config.experimental.set_memory_growth(gpus[0], True)


# In[ ]:


elmo_model = hub.Module("https://tfhub.dev/google/elmo/2", trainable=True)
# In TEnsorFlow 2 the statement should be somethin like this
#elmo_model = hub.KerasLayer("https://tfhub.dev/google/elmo/2")


# In[6]:


embeddings = elmo_model(["i like green eggs and ham",
                   "would you eat them in a box"],
                  signature="default",
                  as_dict=True)["elmo"]
print(embeddings.shape)


# ## Name Entity Recognition (NER)
# 
# NER is a sequential labeling problem where the aim is to label every word in a sentence of pargraph, according to a list of "entity" classes. This is different from part of Speech (POS) tagging, which explains how a word is used in a sentence [For more information about POS](https://medium.com/greyatom/learning-pos-tagging-chunking-in-nlp-85f7f811a8cb). 
# 
# Tipical labels in NER are:

# In[7]:


import nltk
nltk.download('maxent_ne_chunker')
chunker=nltk.data.load(nltk.chunk._MULTICLASS_NE_CHUNKER)
sorted(chunker._tagger._classifier.labels())


# GPE stands for Geo-Political Entity, GSP stands for Geographical-Social-Political Entity. and there are other definitions of labels that include more classes [Detailed info can be found here](https://www.ldc.upenn.edu/sites/www.ldc.upenn.edu/files/english-entities-guidelines-v6.6.pdf). 
# 
# NER task is commonly viewed as a sequential prediction problem in which we aim at assigning the correct label for each token. Different ways of encoding information in a set of labels make different chunk representation. The two most popular schemes are BIO and BILOU [source](https://natural-language-understanding.fandom.com/wiki/Named_entity_recognition).
# 
# - BIO stands for Beginning, Inside and Outside (of a text segment).
# - Similar but more detailed than BIO, BILOU encode the Beginning, the Inside and Last token of multi-token chunks while differentiate them from Unit-length chunks

# In[8]:


import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
plt.style.use("ggplot")

data = pd.read_csv("local/data/ner_dataset.csv", encoding="latin1")
data = data.drop(['POS'], axis =1)
data = data.fillna(method="ffill")
data.tail(12)


# In[9]:


words = set(list(data['Word'].values))
words.add('PADword')
n_words = len(words)
n_words


# In[10]:


tags = list(set(data["Tag"].values))
n_tags = len(tags)
n_tags


# In[11]:


tags


# In[ ]:


class SentenceGetter(object):
    
    def __init__(self, data):
        self.n_sent = 1
        self.data = data
        self.empty = False
        agg_func = lambda s: [(w, t) for w, t in zip(s["Word"].values.tolist(),s["Tag"].values.tolist())]
        self.grouped = self.data.groupby("Sentence #").apply(agg_func)
        self.sentences = [s for s in self.grouped]
    
    def get_next(self):
        try:
            s = self.grouped["Sentence: {}".format(self.n_sent)]
            self.n_sent += 1
            return s
        except:
            return None


# In[13]:


getter = SentenceGetter(data)
sent = getter.get_next()
print(sent)


# In[14]:


sentences = getter.sentences
print(len(sentences))


# In[15]:


largest_sen = max(len(sen) for sen in sentences)
print('biggest sentence has {} words'.format(largest_sen))


# In[16]:


get_ipython().run_line_magic('matplotlib', 'inline')
plt.hist([len(sen) for sen in sentences], bins= 50)
plt.show()


# In[17]:


words2index = {w:i for i,w in enumerate(words)}
tags2index = {t:i for i,t in enumerate(tags)}
print(words2index['London'])
print(tags2index['B-geo'])


# ELMo embedding represents every word as 1024 feature vector. Therefore, in order to reduce the computational complexity and based on the former histogram, we can truncate the sequences to a maximum length of 50.

# In[ ]:


max_len = 50


# In[19]:


X = [[w[0]for w in s] for s in sentences]
new_X = []
for seq in X:
    new_seq = []
    for i in range(max_len):
        try:
            new_seq.append(seq[i])
        except:
            new_seq.append("PADword")
    new_X.append(new_seq)
new_X[15]


# In[20]:


from keras.preprocessing.sequence import pad_sequences
y = [[tags2index[w[1]] for w in s] for s in sentences]
y = pad_sequences(maxlen=max_len, sequences=y, padding="post", value=tags2index["O"])
y[15]


# In[ ]:


from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(new_X, y, test_size=0.1, random_state=2018)


# In[ ]:


batch_size = 32
import tensorflow as tf
import tensorflow_hub as hub
from keras import backend as K
sess = tf.Session()
K.set_session(sess)


# In[ ]:


sess.run(tf.global_variables_initializer())
sess.run(tf.tables_initializer())


# This is how we have to define the layer in order to be used in the model (In TF 2.x this should not be necessary [take a look to this guide](https://www.tensorflow.org/hub)):

# In[ ]:


def ElmoEmbedding(x):
    return elmo_model(inputs={
                            "tokens": tf.squeeze(tf.cast(x, tf.string)),
                            "sequence_len": tf.constant(batch_size*[max_len])
                      },
                      signature="tokens",
                      as_dict=True)["elmo"]


# In[ ]:


from keras.models import Model, Input
from keras.layers.merge import add
from keras.layers import LSTM, Embedding, Dense, TimeDistributed, Dropout, Bidirectional, Lambda


# ## Excercise 1: Complete the model arquitecture
# 
# After the Embedding layer include two Bidirectional LSTM layers with 512 cells each. The second layer must be on top of the first one. As output layer include a Dense layer which takes as input the sum of the two Bidirectional layers output's. Remember that in NER the output must be a sequence of same length  as the input.

# In[29]:


input_text = Input(shape=(max_len,), dtype=tf.string)
embedding = Lambda(ElmoEmbedding, output_shape=(max_len, 1024))(input_text)

x = Bidirectional(LSTM(units=512, return_sequences=True,
                       recurrent_dropout=0.2, dropout=0.2))(embedding)
x_rnn = Bidirectional(LSTM(units=512, return_sequences=True,
                           recurrent_dropout=0.2, dropout=0.2))(x)
x = add([x, x_rnn])  # residual connection to the first biLSTM
out = TimeDistributed(Dense(n_tags, activation="softmax"))(x)


# In[ ]:


model = Model(input_text, out)
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# Split data into training and validation subsets, use both during training to evaluate training and validation accuracies.

# In[ ]:


X_tr, X_val = X_tr[:1213*batch_size], X_tr[-135*batch_size:]
y_tr, y_val = y_tr[:1213*batch_size], y_tr[-135*batch_size:]
y_tr = y_tr.reshape(y_tr.shape[0], y_tr.shape[1], 1)
y_val = y_val.reshape(y_val.shape[0], y_val.shape[1], 1)


# Train the model using a batch_size = 32 and 5 epochs. Use verbose=1 to see the evolution of the training process.

# In[33]:


model.fit(np.array(X_tr), y_tr, validation_data=(np.array(X_val), y_val),
                    batch_size=batch_size, epochs=5, verbose=1)


# In[34]:


get_ipython().system('pip install seqeval')


# In[35]:


from seqeval.metrics import precision_score, recall_score, f1_score, classification_report
X_te = X_te[:149*batch_size]
test_pred = model.predict(np.array(X_te), verbose=1)


# In[ ]:


idx2tag = {i: w for w, i in tags2index.items()}

def pred2label(pred):
    out = []
    for pred_i in pred:
        out_i = []
        for p in pred_i:
            p_i = np.argmax(p)
            out_i.append(idx2tag[p_i].replace("PADword", "O"))
        out.append(out_i)
    return out

def test2label(pred):
    out = []
    for pred_i in pred:
        out_i = []
        for p in pred_i:
            out_i.append(idx2tag[p].replace("PADword", "O"))
        out.append(out_i)
    return out
    
pred_labels = pred2label(test_pred)
test_labels = test2label(y_te[:149*32])


# In[37]:


print("F1-score: {:.1%}".format(f1_score(test_labels, pred_labels)))


# In[38]:


print(classification_report(test_labels, pred_labels))


# Let's see the predictions for one sequence:

# In[45]:


i = 390
p = model.predict(np.array(X_te[i:i+batch_size]))[0]
p = np.argmax(p, axis=-1)
print("{:15} {:5}: ({})".format("Word", "Pred", "True"))
print("="*30)
for w, true, pred in zip(X_te[i], y_te[i], p):
    if w != "PADword":
        print("{:15}:{:5} ({})".format(w, tags[pred], tags[true]))


# In[ ]:





# ### Lest's compare the result with a simple Embedding layer instead of ELMo 
# 
# For the sake of comparison, create a model using a conventional Embedding layer, instead of ELMo model. We are going to use an output dimension of 1024 for the Embedding layer and 10000 words dictionary for tokanization.

# In[ ]:


class SentenceGetter(object):
    
    def __init__(self, data):
        self.n_sent = 1
        self.data = data
        self.empty = False
        #agg_func = lambda s: [(w, t) for w, t in zip(s["Word"].values.tolist(),s["Tag"].values.tolist())]}
        input_func = lambda s: " ".join(w for w in s["Word"].values.tolist())
        ouput_func = lambda s: " ".join(t for t in s["Tag"].values.tolist())
        self.in_grouped = self.data.groupby("Sentence #").apply(input_func)
        self.out_grouped = self.data.groupby("Sentence #").apply(ouput_func)
        self.input_sentences = [s for s in self.in_grouped]
        self.output_targets = [s for s in self.out_grouped]
    
    def get_next(self):
        try:
            i = self.in_grouped["Sentence: {}".format(self.n_sent)]
            o = self.out_grouped["Sentence: {}".format(self.n_sent)]
            self.n_sent += 1
            return i,o
        except:
            return None


# In[ ]:


getter = SentenceGetter(data)
sent_input, out_put = getter.get_next()


# In[52]:


sentences = getter.input_sentences
targets = getter.output_targets
print(len(sentences))
print(len(targets))


# In[53]:


from keras.preprocessing.sequence import pad_sequences
y = [[tags2index[w] for w in s.split(' ')] for s in targets]
y = pad_sequences(maxlen=max_len, sequences=y, padding="post", value=tags2index["O"])
y[15]


# In[ ]:


from keras.preprocessing.text import Tokenizer
word_tokenizer = Tokenizer(num_words=10000)
# fit the tokenizer on the documents
word_tokenizer.fit_on_texts(sentences)


# In[60]:


# summarize what was learned
print(word_tokenizer.word_counts)
print(word_tokenizer.document_count)
print(word_tokenizer.word_index)
print(word_tokenizer.word_docs)
# integer encode documents
encoded_docs = word_tokenizer.texts_to_sequences(sentences)
#print(encoded_docs)


# In[62]:


len(encoded_docs[0])


# In[63]:


NewX = pad_sequences(maxlen=max_len, sequences=encoded_docs, padding="post", value=0)
NewX[15]


# In[ ]:


from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(NewX, y, test_size=0.1, random_state=2018)


# In[ ]:


X_tr, X_val = X_tr[:1213*batch_size], X_tr[-135*batch_size:]
y_tr, y_val = y_tr[:1213*batch_size], y_tr[-135*batch_size:]
y_tr = y_tr.reshape(y_tr.shape[0], y_tr.shape[1], 1)
y_val = y_val.reshape(y_val.shape[0], y_val.shape[1], 1)


# In[ ]:


from keras.layers import Embedding


# In[ ]:


input_text = Input(shape=(max_len,))
embedding = Embedding(input_dim=10000, output_dim=1024, mask_zero=True)(input_text)
# Complete the model architecture here:
x = Bidirectional(LSTM(units=512, return_sequences=True,
                       recurrent_dropout=0.2, dropout=0.2))(embedding)
x_rnn = Bidirectional(LSTM(units=512, return_sequences=True,
                           recurrent_dropout=0.2, dropout=0.2))(x)
x = add([x, x_rnn])  # residual connection to the first biLSTM
out = TimeDistributed(Dense(n_tags, activation="softmax"))(x)


# In[ ]:


model2 = Model(input_text, out)
model2.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# In[70]:


model2.fit(np.array(X_tr), y_tr, validation_data=(np.array(X_val), y_val),
                    batch_size=batch_size, epochs=5, verbose=1)


# In[77]:


X_te = X_te[:149*batch_size,:]
test_pred = model2.predict(np.array(X_te), verbose=1)


# In[ ]:


idx2tag = {i: w for w, i in tags2index.items()}

def pred2label(pred):
    out = []
    for pred_i in pred:
        out_i = []
        for p in pred_i:
            p_i = np.argmax(p)
            out_i.append(idx2tag[p_i].replace("PADword", "O"))
        out.append(out_i)
    return out

def test2label(pred):
    out = []
    for pred_i in pred:
        out_i = []
        for p in pred_i:
            out_i.append(idx2tag[p].replace("PADword", "O"))
        out.append(out_i)
    return out
    
pred_labels = pred2label(test_pred)
test_labels = test2label(y_te[:149*32])


# In[79]:


print("F1-score: {:.1%}".format(f1_score(test_labels, pred_labels)))


# In[80]:


print(classification_report(test_labels, pred_labels))


# <font color=red>**Note the performance drop in this case!**</font>

# Let's see the predictions for the same sentenced analysed before:

# In[83]:


i = 390
p = model2.predict(np.array(X_te[i:i+batch_size]))[0]
p = np.argmax(p, axis=-1)
print("{:15} {:5}: ({})".format("Word", "Pred", "True"))
print("="*30)
for w, true, pred in zip(X_te[i], y_te[i], p):
    if w != "PADword":
        print("{:15}:{:5} ({})".format(w, tags[pred], tags[true]))


# In[ ]:




