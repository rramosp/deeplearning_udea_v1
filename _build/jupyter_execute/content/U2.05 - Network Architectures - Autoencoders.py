#!/usr/bin/env python
# coding: utf-8

# # 2.5 - Autoencoders

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[2]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

get_ipython().run_line_magic('matplotlib', 'inline')


# ## 1. Introduction
# 
# An autoencoder is an unsupervised lerarning method in which we seek to obtain a **LATENT REPRESENTATION** of our data, usually with reduced dimensionality.
# 
# 

# We will be using 
# 
# - **Tensorflow**. Since TF can use GPUs or TPUs if available, it is usually better to force all data types to be `np.float32` or `int`.
# 
# - The **MNIST** digits classification dataset. Observe how **we normalize** the MNIST images.

# In[12]:


mnist = pd.read_csv("local/data/mnist1.5k.csv.gz", compression="gzip", header=None).values
X=(mnist[:,1:785]/255.).astype(np.float32)
y=(mnist[:,0]).astype(int)
print("dimension de las imagenes y las clases", X.shape, y.shape)


# In[13]:


perm = np.random.permutation(list(range(X.shape[0])))[0:50]
random_imgs   = X[perm]
random_labels = y[perm] 
fig = plt.figure(figsize=(10,6))
for i in range(random_imgs.shape[0]):
    ax=fig.add_subplot(5,10,i+1)
    plt.imshow(random_imgs[i].reshape(28,28), interpolation="nearest", cmap = plt.cm.Greys_r)
    ax.set_title(int(random_labels[i]))
    ax.set_xticklabels([])
    ax.set_yticklabels([])


# and we do the regular train/test split

# In[121]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2)


# ## 2. Assembling and training an autoencoder
# 
# Observe how an autoencoder is just a concatenation of two regular `Dense` layers. **Why are we using a sigmoid as decoder output activation?**

# In[124]:


from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input
import tensorflow as tf


# In[125]:


def get_model(input_dim, code_size):

    inputs = Input(shape=input_dim, name="input")
    encoder = Dense(code_size, activation='relu', dtype=np.float32, name="encoder")(inputs)
    outputs = Dense(input_dim, activation='sigmoid', dtype=np.float32, name="decoder")(encoder)

    model = Model([inputs], [outputs])
    model.compile(optimizer='adam', loss='mse')
    return model


# In[119]:


model = get_model(input_dim=X.shape[1], code_size=50)
model.summary()


# and we simply train the autoencoder. Observe how we use the same data as input and output

# In[120]:


model.fit(X_train, X_train, epochs=100, batch_size=16)


# The training seems to have gone well (the loss was reduced)
# 
# **Question**: How can we measure how **_good_** was the result?
# 
# You can try with larger layers, with more layers, etc.
# 
# ### Making predictions
# 
# We can feed the model any input and get the output. Observe we **get eager tensors**, which are like a symbolic wrapper to numpy matrices. We will see more about this later in this course. 

# In[60]:


o = model(X_train)
o


# in eager tensors we can access the underlying `numpy` matrix.

# In[61]:


o.numpy()


# which is equivalent to using the `predict` method

# In[151]:


model.predict(X_train)


# In[105]:


X_sample = np.random.permutation(X_test)[:10]
X_pred   = model.predict(X_sample)


# In[106]:


plt.figure(figsize=(20,5))
for i in range(len(X_sample)):
    plt.subplot(2,len(X_sample),i+1)
    plt.imshow(X_sample[i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.axis("off")
    plt.subplot(2,len(X_sample),len(X_sample)+i+1)
    plt.imshow(X_pred[i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.axis("off")


# ### Accessing model layers
# 
# We can also get the output of any layer, including the final layer

# In[128]:


layer_input   = model.get_layer("input")
layer_encoder = model.get_layer("encoder")
layer_decoder = model.get_layer("decoder")

m = Model([layer_input.input], [layer_decoder.output])
m(X_train)


# of the encoder, shapes must match

# In[129]:


me = Model([layer_input.input], [layer_encoder.output])
me(X_train)


# ### Accessing model weights
# 
# recall that these are the weights adjusted during training

# In[145]:


w = model.get_weights()
for i, wi in enumerate(w):
    print (f"weights {i}: {str(wi.shape):10s} sum {np.sum(wi):+6.2f}")


# the same weights can also we accessed via the layers

# In[159]:


for i, li in enumerate(model.layers):
    print ("layer", i, ", ".join([(str(wi.shape)+" sum %+6.2f"%(np.sum(wi.numpy()))) for wi in li.weights]))


# In this case, we can also get a visual representation of the weights in the same image space as MNIST. 
# 
# Can you tell if the autoencoder "_learnt_" something?
# 
# **TRY**: inspect the weights, **BEFORE** and **AFTER** training.

# In[171]:


def show_img_grid(w):
    plt.figure(figsize=(6,6))
    for k,wi in enumerate(w):
        plt.subplot(10,10,k+1)
        plt.imshow(wi.reshape(28,28), cmap=plt.cm.Greys_r)
        plt.axis("off")


# In[172]:


show_img_grid(model.get_layer("encoder").weights[0].numpy().T)


# In[173]:


show_img_grid(model.get_layer("decoder").weights[0].numpy())


# In[ ]:





# In[ ]:





# ### Custom feeding data and extracting intermediate activations
# 
# TF offers different ways to feed in and out of specific layers. The `tensorflow.keras.backend` offers somewhat more flexiblity.
# 
# Observe how we can feed data to our autoencoder and get the activations on the **encoder**.

# In[175]:


layer_input   = model.get_layer("input")
layer_encoder = model.get_layer("encoder")

me = Model([layer_input.input], [layer_encoder.output])
me(X_train)


# In[176]:


from tensorflow.keras import backend as K
ke = K.function(layer_encoder.input, layer_encoder.output)
ke(X_train)


# In[ ]:





# ## 2. inspecting data in latent space (the encoder)
# 
# for one randomly chosen image

# In[187]:


img = np.random.permutation(X_test)[:1]
e = me(img).numpy()
e


# In[186]:


plt.imshow(img.reshape(28,28), cmap=plt.cm.Greys_r);


# In[191]:


plt.plot(e[0])
plt.xlabel("hidden neuron number")
plt.ylabel("activation (ReLU)")


# ### encoder activations
# 
# or more comprehensively for a set of images. Observe we sort the images grouping all images of each class together. 
# 
# - Can you see some activation patterns for different classes?
# - Is there a most active neuron per class

# In[198]:


idxs = np.random.permutation(len(X_test))[:200]
idxs = idxs[np.argsort(y_test[idxs])]
y_sample = y_test[idxs]
X_sample = X_test[idxs]

X_sample_encoded = me([X_sample]).numpy()
print("encoded data size", X_sample_encoded.shape)
plt.figure(figsize=(20,4))
plt.imshow(X_sample_encoded.T, cmap=plt.cm.Greys_r, origin="bottom")
plt.colorbar()
plt.ylabel("component")
plt.xlabel("sample class number")
plt.xticks(range(len(y_sample))[::5], y_sample[::5]);
print ("mean activation at encoder %.3f"%np.mean(X_sample_encoded))


# let's get the average activation of the neurons in the latent space for each class.
# 
# **Remember however that we trained the network WITHOUT the class information (unsupervised)**

# In[209]:


e = me(X_test).numpy()

plt.figure(figsize=(20,4))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.plot(e[y_test==i].mean(axis=1))
    plt.title(f"class {i}")
plt.tight_layout()


# ### observe distribution of activations at the encoder

# In[210]:


plt.hist(e.flatten(), bins=30);


# **From this we can inspect the neuron activations in our dataset.**
# 
# for instance, we can get the average activation of the encoder neurons across all inputs

# In[74]:


me(X_train).numpy().mean(axis=0)


# ## 3. Custom loss, unsupervised `.fit(X)` call $\rightarrow$ MSE
# 
# given:
# 
# - $\mathbf{x}^{(i)} \in \mathbb{R}^{784}$
# - $e(\mathbf{x}^{(i)}) \in \mathbb{R}^{50}$, the encoder
# - $d(e(\mathbf{x}^{(i)})) \in \mathbb{R}^{784}$, the decoder
# 
# we define the loss function as (MSE):
# 
# $$\text{loss}(\mathbf{x}^{(i)}) = \frac{1}{m}\sum_m \big(\mathbf{x}^{(i)} - d(e(\mathbf{x}^{(i)}))\big)^2$$
# 
# and implement it by hand, instead of using the prebuilt implementation

# In[211]:


from tensorflow.keras import backend as K
from tensorflow.keras.losses import mse
import tensorflow as tf

def get_model_U(input_dim, code_size):
    inputs = Input(shape=input_dim, name="input")
    encoder = Dense(code_size, activation='relu', name="encoder")(inputs)
    outputs = Dense(input_dim, activation='sigmoid', name="output")(encoder)

    loss = tf.reduce_mean( (inputs-outputs)**2)
    model = Model([inputs], [outputs])    
    model.add_loss(loss)
    
    model.compile(optimizer='adam')
    return model


# In[212]:


model = get_model_U(input_dim=X.shape[1], code_size=40)
model.summary()


# observe `.fit` call is now unsupervised (hence, the warning above)

# In[213]:


model.fit(X_train, epochs=100, batch_size=32)


# In[214]:


X_sample = np.random.permutation(X_test)[:10]
X_pred   = model.predict(X_sample)

plt.figure(figsize=(20,5))
for i in range(len(X_sample)):
    plt.subplot(2,len(X_sample),i+1)
    plt.imshow(X_sample[i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.axis("off")
    plt.subplot(2,len(X_sample),len(X_sample)+i+1)
    plt.imshow(X_pred[i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.axis("off")


# In[ ]:





# In[ ]:





# ## 4. Autoencoder for image denoising
# 
# observe reconstruction when fed with noisy data
# 

# In[215]:


def add_noise(x, noise_level=.2):
    return x + np.random.normal(size=x.shape)*noise_level


# In[216]:


X_sample = np.random.permutation(X_test)[:10]
X_pred   = model.predict(X_sample)
X_sample_noisy = add_noise(X_sample)
X_pred_noisy   = model.predict(X_sample_noisy)


# In[217]:


plt.figure(figsize=(20,5))
for i in range(len(X_sample_noisy)):
    plt.subplot(2,len(X_sample_noisy),i+1)
    plt.imshow(X_sample_noisy[i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.axis("off")
    plt.subplot(2,len(X_sample_noisy),len(X_sample_noisy)+i+1)
    plt.imshow(X_pred_noisy[i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.axis("off")


# ### in a more real scenario we only have noisy data to train the model
# 

# In[218]:


n_model = get_model(input_dim=X.shape[1], code_size=40)
X_train_noisy = add_noise(X_train)

n_model.fit(X_train_noisy, X_train_noisy, epochs=100, batch_size=32)


# In[219]:


X_sample_noisy = add_noise(X_sample)
X_pred_noisy   = n_model.predict(X_sample_noisy)

plt.figure(figsize=(20,5))
for i in range(len(X_sample_noisy)):
    plt.subplot(2,len(X_sample_noisy),i+1)
    plt.imshow(X_sample_noisy[i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.axis("off")
    plt.subplot(2,len(X_sample_noisy),len(X_sample_noisy)+i+1)
    plt.imshow(X_pred_noisy[i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.axis("off")


# In[ ]:





# In[ ]:




