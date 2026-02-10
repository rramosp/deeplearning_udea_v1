#!/usr/bin/env python
# coding: utf-8

# # 4.5 - Transfer learning

# In[1]:


get_ipython().system('wget --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2020.deeplearning/master/init.py')
from init import init; init(force_download=False)


# In[2]:


import tensorflow as tf
from time import time
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from local.lib import mlutils
import pickle, bz2
get_ipython().run_line_magic('matplotlib', 'inline')
get_ipython().run_line_magic('load_ext', 'tensorboard')


# ## Observe AlexNet filters for the first two convolutional layers
# 
# Pretrained Network: [https://www.cs.toronto.edu/~guerzhoy/tf_alexnet/](https://www.cs.toronto.edu/~guerzhoy/tf_alexnet/)
# 
# Paper: [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf)
# 
# Source images: [Large Scale Visual Recognition Challenge 2012](http://www.image-net.org/challenges/LSVRC/2012/) [ImageNet](http://www.image-net.org)
# 
# Local file with weights from first two layers only
# 
# 

# In[5]:


get_ipython().system('ls -lash local/data/alexnet_conv1_conv2.pklz')


# In[6]:


alex_c12 = pickle.load(bz2.BZ2File("local/data/alexnet_conv1_conv2.pklz", "r"), encoding="bytes")
for k,(w,b) in alex_c12.items():
    print(k, b.shape, w.shape)


# we use for the moment only the first layer

# In[7]:


alex_w1 = alex_c12[b"conv1"][0]
print(alex_w1.shape)
mlutils.display_imgs(alex_w1)


# ### We will use them as starting point for training our network

# In[8]:


get_ipython().system('wget -nc https://s3.amazonaws.com/rlx/mini_cifar.h5')


# In[9]:


import h5py
with h5py.File('mini_cifar.h5','r') as h5f:
    x_cifar = h5f["x"][:]
    y_cifar = h5f["y"][:]


# In[10]:


mlutils.show_labeled_image_mosaic(x_cifar, y_cifar)


# In[11]:


from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_cifar, y_cifar, test_size=.25)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)
print("\ndistribution of train classes")
print(pd.Series(y_train).value_counts())
print("\ndistribution of test classes")
print(pd.Series(y_test).value_counts())


# In[12]:


def get_model(num_classes, img_size=32, compile=True):
    print("using",num_classes,"classes")
    inputs = tf.keras.Input(shape=(img_size,img_size,3), name="input_1")
    layers = tf.keras.layers.Conv2D(96,(11,11), activation="relu")(inputs)
    layers = tf.keras.layers.MaxPool2D((2,2))(layers)
    layers = tf.keras.layers.Conv2D(60,(11,11), activation="relu")(layers)
    layers = tf.keras.layers.Flatten()(layers)
    layers = tf.keras.layers.Dropout(0.4)(layers)
    layers = tf.keras.layers.Dense(16, activation=tf.nn.relu)(layers)
    layers = tf.keras.layers.Dropout(0.4)(layers)
    predictions = tf.keras.layers.Dense(num_classes, activation=tf.nn.softmax, name="output_1")(layers)
    model = tf.keras.Model(inputs = inputs, outputs=predictions)
    if compile:
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
    return model


# In[13]:


def train(model, batch_size, epochs, model_name=""):
    tensorboard = tf.keras.callbacks.TensorBoard(log_dir="logs/"+model_name+"_"+"{}".format(time()))
    model.reset_states()
    model.fit(x_train, y_train, epochs=epochs, callbacks=[tensorboard],
              batch_size=batch_size,
              validation_data=(x_test, y_test))
    metrics = model.evaluate(x_test, y_test)
    return {k:v for k,v in zip (model.metrics_names, metrics)}


# In[14]:


num_classes = len(np.unique(y_cifar))
model = get_model(num_classes)
model.summary()


# ## Train from scratch
# 
# in some runs might take a while to start reducing loss

# In[15]:


train(model, batch_size=16, epochs=15, model_name="alexnet_fintuned")


# In[16]:


test_preds = model.predict(x_test).argmax(axis=1)
mlutils.plot_confusion_matrix(y_test, test_preds, classes=np.r_[0,1,2], normalize=True)


# ## Transfer learning!!!
# 
# - Keep first level filters to compare later
# 

# In[17]:


model = get_model(num_classes)
w = model.get_weights()
for i in w:
    print(i.shape)


# In[18]:


w[0] = alex_w1
model.set_weights(w)
mlutils.display_imgs(model.get_weights()[0])


# In[19]:


train(model, batch_size=16, epochs=15, model_name="alexnet_fintuned")


# In[20]:


test_preds = model.predict(x_test).argmax(axis=1)
mlutils.plot_confusion_matrix(y_test, test_preds, classes=np.r_[0,1,2], normalize=True)


# first level filters changed but not much

# In[21]:


w0 = model.get_weights()[0]
np.mean(np.abs(w0-alex_w1))


# In[22]:


mlutils.display_imgs(w[0])


# In[23]:


model.save("alexnet_finetuned_minicifar.model")


# observe that you can also save separately the architecture

# In[24]:


with open('alexnet_finetuned_minicifar.architecture.json', 'w') as f:
    f.write(model.to_json())


# In[25]:


get_ipython().system('ls -lash alexnet_finetuned_minicifar*')


# In[26]:


get_ipython().system('head alexnet_finetuned_minicifar.architecture.json')


# ## Could also freeze weights to avoid being changed by training

# In[27]:


def get_modelT(num_classes, img_size=32, compile=True):
    print("using",num_classes,"classes")
    inputs = tf.keras.Input(shape=(img_size,img_size,3), name="input_1")
    layers = tf.keras.layers.Conv2D(96,(11,11), activation="relu", trainable=False)(inputs)
    layers = tf.keras.layers.MaxPool2D((2,2))(layers)
    layers = tf.keras.layers.Conv2D(60,(11,11), activation="relu")(layers)
    layers = tf.keras.layers.Flatten()(layers)
    layers = tf.keras.layers.Dropout(0.4)(layers)
    layers = tf.keras.layers.Dense(16, activation=tf.nn.relu)(layers)
    layers = tf.keras.layers.Dropout(0.4)(layers)
    predictions = tf.keras.layers.Dense(num_classes, activation=tf.nn.softmax, name="output_1")(layers)
    model = tf.keras.Model(inputs = inputs, outputs=predictions)
    if compile:
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
    return model


# In[28]:


model = get_modelT(num_classes)
w = model.get_weights()
w[0] = alex_w1
model.set_weights(w)


# In[29]:


train(model, batch_size=16, epochs=15, model_name="alexnet_fintuned")


# In[30]:


test_preds = model.predict(x_test).argmax(axis=1)
mlutils.plot_confusion_matrix(y_test, test_preds, classes=np.r_[0,1,2], normalize=True)


# check filters did not change

# In[31]:


w0 = model.get_weights()[0]
np.mean(np.abs(w0-alex_w1))


# In[ ]:




