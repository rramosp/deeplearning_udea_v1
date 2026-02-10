#!/usr/bin/env python
# coding: utf-8

# # 2.7 - Vanishing gradients

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[2]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image
get_ipython().run_line_magic('matplotlib', 'inline')
import tensorflow as tf
tf.__version__


# forward/back propagation calculations [https://medium.com/@14prakash/back-propagation-is-very-simple-who-made-it-complicated-97b794c97e5c](https://medium.com/@14prakash/back-propagation-is-very-simple-who-made-it-complicated-97b794c97e5c)
# 
# Vanishing gradient example: [https://github.com/harinisuresh/VanishingGradient/blob/master/Vanishing%20Gradient%20Example.ipynb](https://github.com/harinisuresh/VanishingGradient/blob/master/Vanishing%20Gradient%20Example.ipynb)
# 
# [https://adventuresinmachinelearning.com/vanishing-gradient-problem-tensorflow/](https://adventuresinmachinelearning.com/vanishing-gradient-problem-tensorflow/)

# In[4]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow import keras

get_ipython().run_line_magic('matplotlib', 'inline')


# ## Visualizing and understanding vanishing gradients
# 
# Make sure you understand well the backpropagation algorithm. You may perform by hand the calculations as illustrated [here](https://medium.com/@14prakash/back-propagation-is-very-simple-who-made-it-complicated-97b794c97e5c) to consolidate your understanding.
# 
# We will be using three activation functions. Observe under which what values each function's gradient becomes negligible (very near zero)
# 
# 

# ### sigmoid
# 
# $$\text{sigm(z)} = \frac{1}{1-e^{-z}}$$
# 
# $$\frac{\partial \;\text{sigm}}{\partial \; z} = \text{sigm}(z)(1-\text{sigm}(z))$$
# 

# In[5]:


z = np.linspace(-10,10,100)

sigm = lambda z: 1/(1+np.exp(-z))

dsigm = lambda z: sigm(z)*(1-sigm(z))

plt.plot(z, sigm(z), lw=5, label="sigm")
plt.plot(z, dsigm(z), lw=5, label="grad sigm")
plt.grid()
plt.axvline(0, color="black");
plt.axhline(0, color="black");
plt.legend()


# ### tanh
# 
# $$\text{tanh(z)} = \frac{e^z - e^{-z}}{e^z-e^{-z}}$$
# 
# $$\frac{\partial \;\text{tanh}}{\partial \; z} = 1-\text{tanh}(z)^2$$
# 

# In[6]:


z = np.linspace(-10,10,100)

tanh = lambda z: (np.exp(z)-np.exp(-z))/(np.exp(z)+np.exp(-z))

dtanh = lambda z: 1 - tanh(z)**2

plt.plot(z, tanh(z), lw=5, label="tanh")
plt.plot(z, dtanh(z), lw=5, label="grad tanh")
plt.grid()
plt.axvline(0, color="black");
plt.axhline(0, color="black");
plt.legend()


# ### ReLU (Rectified Linear Unit)
# 
# $$\text{relu}(z) = \text{z if }z<0\;;\;0\text{ otherwise}$$
# 
# $$\frac{\partial \;\text{relu}}{\partial \; z} = \text{1 if }z<0\;;\;0\text{ otherwise}$$
# 

# In[7]:


z = np.linspace(-2,2,100)

relu = np.vectorize(lambda z: z if z>0 else 0.)

drelu = np.vectorize(lambda z: 1 if z>0 else 0.)

plt.plot(z, relu(z), lw=5, label="relu")
plt.plot(z, drelu(z), lw=5, label="grad relu")
plt.grid()
plt.axvline(0, color="black");
plt.axhline(0, color="black");
plt.legend()


# ### Leaky ReLU (Rectified Linear Unit)
# 
# $$\text{relu}(z) = \text{z if }z<0\;;\;kz\text{ otherwise with }k<<1$$
# 
# $$\frac{\partial \;\text{relu}}{\partial \; z} = \text{1 if }z<0\;;\;k\text{ otherwise}$$
# 

# In[8]:


z = np.linspace(-2,2,100)

relu = np.vectorize(lambda z: z if z>0 else .1*z)

drelu = np.vectorize(lambda z: 1 if z>0 else .1)

plt.plot(z, relu(z), lw=5, label="relu")
plt.plot(z, drelu(z), lw=5, label="grad relu")
plt.grid(); 
plt.axvline(0, color="black");
plt.axhline(0, color="black");
plt.legend()


# In[ ]:





# ### load sample MNIST data as customary

# In[9]:


mnist = pd.read_csv("local/data/mnist1.5k.csv.gz", compression="gzip", header=None).values
X=mnist[:,1:785]/255.
y=mnist[:,0]
print("dimension de las imagenes y las clases", X.shape, y.shape)


# In[10]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2)
X_train = X_train
X_test  = X_test
y_train_oh = np.eye(10)[y_train]
y_test_oh  = np.eye(10)[y_test]
print(X_train.shape, y_train_oh.shape)


# In[11]:


from tensorflow.keras import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, concatenate, Input
from tensorflow.keras.backend import clear_session
from tensorflow import keras


# ### A basic multi layered dense model
# 
# observe that the function allows us to parametrize the number of hidden layers and their activation function
# 

# In[19]:


get_ipython().system('rm -rf log ')

def get_model(input_dim=784, output_dim=10, num_hidden_layers=6, hidden_size=10, activation="relu"):

    model = Sequential()
    model.add(Dense(hidden_size, activation=activation, input_dim=input_dim, name="Layer_%02d_Input"%(0)))
    
    for i in range(num_hidden_layers):
        model.add(Dense(hidden_size, activation=activation, name="Layer_%02d_Hidden"%(i+1)))
   
    model.add(Dense(output_dim, activation="softmax", name="Layer_%02d_Output"%(num_hidden_layers+1)))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model


# ### SIGMOID activation

# In[20]:


model = get_model(num_hidden_layers=10, activation="sigmoid")
get_ipython().system('rm -rf log/sigmoid')
tb_callback = keras.callbacks.TensorBoard(log_dir='./log/sigmoid', histogram_freq=1,  write_graph=True, write_images=True)
model.fit(X_train, y_train_oh, epochs=30, batch_size=32, validation_data=(X_test, y_test_oh), callbacks=[tb_callback])


# ### RELU activation

# In[14]:


model = get_model(num_hidden_layers=10, activation="relu")
get_ipython().system('rm -rf log/relu')
tb_callback = keras.callbacks.TensorBoard(log_dir='./log/relu', histogram_freq=1,  write_graph=True, write_images=True)
model.fit(X_train, y_train_oh, epochs=30, batch_size=32, validation_data=(X_test, y_test_oh), callbacks=[tb_callback])


# ### Leaky RELU activation

# In[15]:


import tensorflow as tf
model = get_model(num_hidden_layers=10, activation=tf.nn.leaky_relu)
get_ipython().system('rm -rf log/leaky_relu')
tb_callback = keras.callbacks.TensorBoard(log_dir='./log/leaky_relu', histogram_freq=1, write_graph=True, write_images=True)
model.fit(X_train, y_train_oh, epochs=30, batch_size=32, validation_data=(X_test, y_test_oh), callbacks=[tb_callback])


# ### SIGMOID activation but longer run (epochs)

# In[16]:


model = get_model(num_hidden_layers=10, activation="sigmoid")
get_ipython().system('rm -rf log/sigmoid_longrun')
tb_callback = keras.callbacks.TensorBoard(log_dir='./log/sigmoid_longrun', histogram_freq=1, write_graph=True, write_images=True)
model.fit(X_train, y_train_oh, epochs=300, batch_size=32, validation_data=(X_test, y_test_oh), callbacks=[tb_callback])


# In[ ]:





# ## Experiment observations, on Tensorboard
# 
# - What is the distribution of the weights observed as we move from the output layer to the input layer for each experiment? 
# 
# - Look in [Tensorboard](http://localhost:6006) at distributions or histograms charts named `Layer_00_Input/kernel_0`, `Layer_01_Hidden/kernel_0`, etc. for different layers. You should see:
#     - Gradients are usually higher at the output layer and tend to decrease as you move backwards in the network.
#     - With sigmoid activations gradients are always low and rapidly decay from the output layer all the way to the input layer.
#     - Relu might still have some vanishing gradient when weights are <0.
#     - Leaky Relu would probably have constant gradients across layers.
#     
# 
# - Recall that, in the backpropagation algorithm, the gradient of the loss function $L$ with respect to the weights at a certain layer $W_l$ is proportional to the derivatives and the weights of previous layers:
# 
# $$\frac{\partial L}{\partial W_l} \propto f'(z^{(l)})\cdot W_l \cdot f'(z^{(l+1)})\cdot W_{l+1} \cdot f'(z^{(l+2)})\cdot W_{l+2}...$$
# 
# where $f'$ is the derivative of the activation function and $z^{(l)}$ is the output at layer $l$.
# 
# - Do you think the sigmoid longrun would reach levels comparable to Relu or Leaky Relu? At what computational cost?
# 

# In[17]:


get_ipython().run_line_magic('load_ext', 'tensorboard')
get_ipython().run_line_magic('tensorboard', '--logdir log')


# In[ ]:




