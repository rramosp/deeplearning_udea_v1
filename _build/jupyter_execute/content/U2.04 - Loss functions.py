#!/usr/bin/env python
# coding: utf-8

# # 2.4 - Loss functions in Tensorflow

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[2]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
get_ipython().run_line_magic('matplotlib', 'inline')

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras import Model
    
tf.__version__


# ### A sample dataset
# 
# A very simple regression task, with one input and one output

# In[3]:


d = pd.read_csv("local/data/trilotropicos.csv")
y = d.densidad_escamas.values.astype(np.float32)
X = np.r_[[d.longitud.values]].T.astype(np.float32)
X.shape, y.shape


# In[4]:


plt.scatter(X, y)


# ### Linear regression with Tensorflow Sequential API
# 
# Observe how we implement a standard **Linear Regression** model with Tensorflow **Sequential** model.

# In[5]:



def get_model_sequential(loss):
    model = Sequential()
    model.add(Dense(1, input_shape=(X.shape[-1],), activation="linear"))
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss=loss)
    return model  


# In[6]:


model = get_model_sequential(loss="mse")
model.fit(X,y, epochs=400, batch_size=16, verbose=0);
model.get_weights()


# and we can always call the trained model on any input data to make new predictions

# In[7]:


model(np.r_[[[5],[6],[7]]]).numpy()


# In[8]:


model.predict(np.r_[[[5],[6],[7]]])


# the weights obtained are quite similar with the standard `scikit-learn` implementation

# In[9]:


from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X,y)
lr.coef_, lr.intercept_


# note we are using the **predefined Mean Squared Error** loss function in Tensorflow

# In[10]:


model = get_model_sequential(loss=tf.keras.losses.MSE)
model.fit(X,y, epochs=400, batch_size=16, verbose=0);
model.get_weights()


# In[11]:


model(np.r_[[[5],[6],[7]]]).numpy()


# We could have implemented ourselves. Recall we **MUST USE** Tensorflow operations.

# In[12]:


def mse_loss(y_true, y_pred):
    return tf.reduce_mean((y_true-y_pred)**2, axis=-1)


# In[13]:


model = get_model_sequential(loss=mse_loss)
model.fit(X,y, epochs=400, batch_size=16, verbose=0);
model.get_weights()


# In[14]:


model(np.r_[[[5],[6],[7]]]).numpy()


# You can even explicitly call the functions and check how they work

# In[15]:


y_true  = np.random.random(size=5)
y_preds = np.random.random(size=y_true.shape)
y_true, y_preds


# In[16]:


# numpy MSE
np.mean((y_true-y_preds)**2)


# In[17]:


# tf.keras MSE
tf.keras.losses.MSE(y_true, y_preds)


# In[18]:


# our implementation
mse_loss(y_true, y_preds)


# ### Linear regression with Tensorflow Functional API
# 
# We can use the same mechanism with the Functional API

# In[19]:


def get_model_functional_1(loss):
    inputs = Input(shape=(X.shape[-1],), name="input")
    outputs = Dense(1, activation='linear', name="output")(inputs)
    model = Model([inputs], [outputs])    
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01), loss=loss)
    return model  


# In[20]:



model = get_model_functional_1(loss="mse")
model.fit(X,y, epochs=400, batch_size=16, verbose=0);
model.get_weights()


# In[21]:


model(np.r_[[[5],[6],[7]]]).numpy()


# In[22]:


model = get_model_functional_1(loss=tf.keras.losses.MSE)
model.fit(X,y, epochs=400, batch_size=16, verbose=0);
model.get_weights()


# In[23]:


model(np.r_[[[5],[6],[7]]]).numpy()


# In[24]:


model = get_model_functional_1(loss=mse_loss)
model.fit(X,y, epochs=400, batch_size=16, verbose=0);
model.get_weights()


# In[25]:


model(np.r_[[[5],[6],[7]]]).numpy()


# However, when using the Functional API we have more flexibility. The following code is **an orthodox** way
# of defining a supervised model, but it will be useful when dealing with Autoencoders later on to use them in an unsupervised manner. 
# 
# Observe the following aspects:
# 
# - We **DEFINE** our model to have two inputs: $X$ (on layer `inputs`) and $y$ (on layer `targets`).
# - We **DEFINE** our model to have one output on layer `outputs` just like before. Observe that the new layer `targets` does not participate in producing this output.
# - We **INTEGRATE** the loss into the model by using directly **the model layers** and the `model.add_loss` method.
# - We **DO NOT** need to specify the `loss` when compiling the model.
# - The `targets` layer only participates in computing the `loss` and, thus, it is only used during **TRAINING**, not on inference.

# In[26]:


def get_model_functional_2():
    inputs  = Input(shape=(X.shape[-1],), name="inputs")
    targets = Input(shape=(1,), name="targets")
    
    outputs = Dense(1, activation='linear', name="outputs")(inputs)
    model = Model([inputs, targets], [outputs])    
    
    loss = tf.reduce_mean((outputs-targets)**2)
    model.add_loss(loss)

    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01))
    return model  


# observe how, due to this new architecture, the call to the `.fit` method now changes, although the results are the same.

# In[27]:


model = get_model_functional_2()
model.fit([X,y], epochs=400, batch_size=16, verbose=0);
model.get_weights()


# **HOWEVER** when calling the model (inference) we **MUST** provide both $X$ and $y$, even if we know that $y$ will not be used (it is only used when training). Observe how the following call always yields the same result regardless the values of $y$. 
# 
# This is **INCONVENIENT** for a supervised model, but illustrates the flexibility of the functional API.

# In[30]:


X = np.r_[[[5],[6],[7]]]
y = np.random.random(size=(3,1))
print (y)
model([X, y]).numpy()


# In[ ]:





# In[ ]:




