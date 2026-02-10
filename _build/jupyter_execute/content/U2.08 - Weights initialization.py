#!/usr/bin/env python
# coding: utf-8

# # 2.8 - Weights initialization

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# 
# ## follow the explanation here
# 
# [https://adventuresinmachinelearning.com/weight-initialization-tutorial-tensorflow/](https://adventuresinmachinelearning.com/weight-initialization-tutorial-tensorflow/)
# 

# In[2]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image
get_ipython().run_line_magic('matplotlib', 'inline')
import tensorflow as tf
tf.__version__


# In[3]:


mnist = pd.read_csv("local/data/mnist1.5k.csv.gz", compression="gzip", header=None).values
X=mnist[:,1:785]/255.
y=mnist[:,0]
print("dimension de las imagenes y las clases", X.shape, y.shape)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2)
X_train = X_train
X_test  = X_test
y_train_oh = np.eye(10)[y_train]
y_test_oh  = np.eye(10)[y_test]
print(X_train.shape, y_train_oh.shape)


# ## load data and train a simple model

# In[7]:


from tensorflow.keras import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, concatenate, Input
from tensorflow.keras.backend import clear_session
from tensorflow import keras
import tensorflow as tf
import tensorflow.keras.backend as K
tf.keras.backend.set_floatx('float32')


# In[8]:


def get_model(input_dim=784, output_dim=10, layer_sizes=[10]*6, activation="relu", sigma=1):
    
    model = Sequential()
    init1k = keras.initializers.RandomNormal(mean=.0, stddev=sigma, seed=None)
    init1b = keras.initializers.RandomNormal(mean=.0, stddev=sigma, seed=None)

    model.add(Dense(layer_sizes[0], activation=activation, input_dim=input_dim, name="Layer_%02d_Input"%(0),
                    kernel_initializer=init1k,
                    bias_initializer=init1b,
                    dtype=tf.float64
                ))

   
    for i, hsize in enumerate(layer_sizes[1:]):
        model.add(Dense(hsize, activation=activation, name="Layer_%02d_Hidden"%(i+1), dtype=tf.float64))
   
    model.add(Dense(output_dim, activation="softmax", name="Layer_%02d_Output"%(len(layer_sizes)), dtype=tf.float64))
        
    model.compile(optimizer='adam', loss=tf.keras.losses.categorical_crossentropy, metrics=['accuracy'])
    model.reset_states()
    return model

def get_gradients_functions(model):
    T_input     = model.input                                        
    T_outputs   = [layer.output for layer in model.layers]         
    T_weights   = model.trainable_weights
    T_outputs   = [layer.output for layer in model.layers]

    F_outputs   = [K.function([T_input], [out]) for out in T_outputs]    

    def get_gradients_functions(model):
        r = []
        for i in range(len(model.trainable_variables)):
            def f(X,y,i=eval("i")):
                v = model.trainable_variables[i]
                with tf.GradientTape(persistent=True) as t:
                    loss = model.loss( model(X), y)
                return t.gradient(loss,v).numpy()
            r.append(f)
        return r

    F_gradients = get_gradients_functions(model)

    return T_input, T_outputs, T_weights, F_outputs, F_gradients


# In[9]:


model = get_model(layer_sizes=[20,15,15], activation="sigmoid", sigma=20)
model.summary()


# In[10]:


T_input, T_outputs, T_weights, F_outputs, F_gradients = get_gradients_functions(model)


# In[11]:


T_outputs


# In[12]:


model.get_config()


# In[13]:


T_input, T_outputs, T_weights, F_outputs, F_gradients = get_gradients_functions(model)


# In[ ]:





# In[ ]:





# In[ ]:





# In[14]:


scale_X=.2
shift_X =.5
get_ipython().system('rm -rf log')
tb_callback = keras.callbacks.TensorBoard(log_dir='./log/winit', histogram_freq=1,  write_grads=True, write_graph=True, write_images=True)
model.fit((X_train-shift_X)*scale_X, y_train_oh, epochs=30, batch_size=32,
          validation_data=((X_test-shift_X)*scale_X, y_test_oh), 
         )#callbacks=[tb_callback])



# ## Effects of different initializations
# 
# understand carefully the following function
# 
# check the notebook on **Inspecting model internals** to understand `get_tensors_and_functions` and the objects it returns

# In[15]:


def train_experiment(model, sigma, X_train, X_test):
    model = get_model(layer_sizes=[20,15,15], activation="sigmoid", sigma=sigma)
    T_input, T_outputs, T_weights, F_outputs, F_gradients = get_gradients_functions(model)

    w0_before = model.get_weights()[0].reshape(-1)
    o0_before = F_outputs[0]([X_train])[0].reshape(-1)
    g0_before = F_gradients[0](X_train, y_train_oh).reshape(-1)
    
    model.fit(X_train, y_train_oh, epochs=30, batch_size=32, 
              validation_data=(X_test, y_test_oh), verbose=0)

    w0_after = model.get_weights()[0].reshape(-1)
    o0_after = F_outputs[0]([X_train])[0].reshape(-1)
    g0_after = F_gradients[0](X_train, y_train_oh).reshape(-1)

    acc, val_acc = model.history.history["accuracy"], model.history.history["val_accuracy"]

    plt.figure(figsize=(20,3))
    plt.subplot(141)
    plt.plot(acc, label="train_acc")
    plt.plot(val_acc, label="test_acc")
    plt.legend();
    plt.grid()
    plt.title("sigma=%.2f"%(sigma))
    plt.xlabel("epoch")
    plt.subplot(142)
    plt.hist(w0_after, bins=30, density=True, label="after", alpha=.5);
    plt.hist(w0_before, bins=30, density=True, label="before", alpha=.5);
    plt.legend();
    plt.title("layer 0 weights")

    plt.subplot(143)
    plt.hist(o0_after, bins=30, density=True, label="after", alpha=.5);
    plt.hist(o0_before, bins=30, density=True, label="before", alpha=.5);
    plt.legend();
    plt.title("layer 0 outputs")
    
    plt.subplot(144)

    def get_percentile(k, perc=90):
        p = np.percentile(np.abs(k), [perc])[0]
        return k[(k>-p)&(k<p)]

    plt.hist(get_percentile(g0_after), bins=30, density=True, label="after", alpha=.5);    
    plt.hist(get_percentile(g0_before), bins=30, density=True, label="before", alpha=.5);
    plt.legend();
    plt.title("layer 0 gradients")


# ### initializing with a standard normal ($\mu=0$ and $\sigma=1$)
# 
# histograms show weights, outputs and gradients before and after training
# 
# in good configurations:
# - weights move during training
# - gradients are spread around zero before training
# - outputs before training are spread

# In[16]:


model = get_model(layer_sizes=[20,15,15], activation="sigmoid", sigma=0.1)


# In[17]:


model.outputs[0]


# In[18]:


model.loss


# In[19]:


train_experiment(model, sigma=1, X_train=X_train, X_test=X_test)


# ### initializing with a small $\sigma$
# 

# In[20]:


train_experiment(model, sigma=.1, X_train=X_train, X_test=X_test)


# ### initializing with a large $\sigma$
# 
# observe how gradients are very concentrated arounz zero at the beginning of training

# In[21]:


train_experiment(model, sigma=10, X_train=X_train, X_test=X_test)


# ### initializing with a small $\sigma$ but with large values for input data
# 
# Recall that $XW+b$ is what enters the $sigmoid$ function. If large, it will be away from the linear regine around zero. It can be large because of $W$ (large initialization $\sigma$), or because of $X$.
# 

# In[22]:


train_experiment(model, sigma=.1, X_train=X_train*100-50, X_test=X_test*100-50)


# In[ ]:





# In[ ]:




