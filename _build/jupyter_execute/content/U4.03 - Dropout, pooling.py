#!/usr/bin/env python
# coding: utf-8

# # 4.3 - Dropout, pooling

# In[ ]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[4]:


import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
get_ipython().run_line_magic('matplotlib', 'inline')
get_ipython().run_line_magic('load_ext', 'tensorboard')

from sklearn.datasets import *
from local.lib import mlutils
tf.__version__


# ## Dropout
# 
# Dropout is a sort of **regularization** See 
# 
# - [tf.keras.layers.Dropout](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dropout)
# - [An intuitive explanation of dropout](https://towardsdatascience.com/an-intuitive-explanation-to-dropout-749c7fb5395c)
# 
# We use a synthetic dataset

# In[282]:


from sklearn.datasets import make_moons
X, y = make_moons(300, shuffle=True, noise=0.25)


# In[42]:


mlutils.plot_2Ddata(X,y)


# In[119]:


def get_model(num_classes=2, nlayers=3, lsize=64, compile=True, dropout=None):
    print("using",num_classes,"classes")
    inputs = tf.keras.Input(shape=(2), name="input_1")
    
    layers = inputs
    for _ in range(nlayers):
        layers = tf.keras.layers.Dense(lsize, activation=tf.nn.relu)(layers)
        if dropout is not None:
            layers = tf.keras.layers.Dropout(dropout)(layers)
            
    predictions = tf.keras.layers.Dense(num_classes, activation=tf.nn.softmax, name="output_1")(layers)
    model = tf.keras.Model(inputs = inputs, outputs=predictions)
    if compile:
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
    return model


# In[126]:


model = get_model()
model.summary()


# In[127]:


model.fit(X, y, epochs=20, batch_size=8, verbose=False)
model.evaluate(X,y);


# In[128]:


predict = lambda X: model.predict(X).argmax(axis=1)
mlutils.plot_2Ddata_with_boundary(predict, X,y)


# In[132]:


model = get_model(dropout=0.3)
model.summary()


# In[133]:


model.fit(X, y, epochs=20, batch_size=8, verbose=False)
model.evaluate(X,y);


# In[134]:


predict = lambda X: model.predict(X).argmax(axis=1)
mlutils.plot_2Ddata_with_boundary(predict, X,y)


# In[135]:


model = get_model(nlayers=1, lsize=2, dropout=0.5)
model.summary()


# In[136]:


model.fit(X, y, epochs=20, batch_size=8, verbose=False)
model.evaluate(X,y);


# In[138]:


model.layers


# observe the Dropout layer is used during training but has no weights

# In[159]:


inp, l1, d, outp = model.layers
d.trainable, d.weights


# but it is only used during training (default is `training=False`)

# In[160]:


model(X[:2], training=False)


# In[170]:


model(X[:2], training=True) # each execution may be different


# in inference a dropout layer is just a 1-to-1 mapping

# In[267]:


tf.random.set_seed(0)
layer = tf.keras.layers.Dropout(.5, input_shape=(2,))
data = np.arange(1,11).reshape(5, 2).astype(np.float32)
print(data)


# In[268]:


outputs = layer(data, training=False).numpy()
print(outputs)


# in training dropout randomly drops inputs and normalizes. See [tf.keras.layers.Dropout](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dropout)

# In[276]:


outputs = layer(data, training=True).numpy()
print(outputs)


# In[281]:


data[outputs!=0].sum() / layer.rate, outputs[outputs!=0].sum()


# ## Pooling

# In[285]:


get_ipython().system('wget -nc https://s3.amazonaws.com/rlx/mini_cifar.h5')
import h5py
with h5py.File('mini_cifar.h5','r') as h5f:
    x_cifar = h5f["x"][:]
    y_cifar = h5f["y"][:]
    
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_cifar, y_cifar, test_size=.25)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)


# In[295]:


def get_conv_model(num_classes=3, img_size=32, use_maxpooling=True, compile=True):
    print ("using",num_classes,"classes")
    inputs = tf.keras.Input(shape=(img_size,img_size,3), name="input_1")
    layers = tf.keras.layers.Conv2D(15,(5,5), activation="relu")(inputs)
    if use_maxpooling:
        layers = tf.keras.layers.MaxPool2D((2,2), name="pooling")(layers)
    layers = tf.keras.layers.Conv2D(60,(5,5), activation="relu")(layers)
    layers = tf.keras.layers.Flatten()(layers)
    layers = tf.keras.layers.Dense(16, activation=tf.nn.relu)(layers)
    layers = tf.keras.layers.Dropout(0.2)(layers)
    predictions = tf.keras.layers.Dense(num_classes, activation=tf.nn.softmax, name="output_1")(layers)
    model = tf.keras.Model(inputs = inputs, outputs=predictions)
    if compile:
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
    return model


# observe the size of the models with and without pooling

# In[296]:


model = get_conv_model(use_maxpooling=False)
model.summary()


# In[297]:


model = get_conv_model(use_maxpooling=True)
model.summary()


# observe the layer has no weights

# In[303]:


p = model.get_layer('pooling')
p.trainable, p.weights


# the layer can be applied anywhere there is a 2D structure

# In[311]:


x_cifar[:1].shape, p(x_cifar[:1]).shape


# observe how the max is computed over each pixel and over each channel

# In[328]:


# a random position
i,j = np.random.randint(16, size=2)*2

x_cifar[:1][0,i:i+2,j:j+2]


# In[329]:


p(x_cifar[:1])[0,i//2,j//2,:]


# In[ ]:




