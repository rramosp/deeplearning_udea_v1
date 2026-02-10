#!/usr/bin/env python
# coding: utf-8

# # 3.3 - Using `tf.function`

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[2]:


import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
get_ipython().run_line_magic('load_ext', 'tensorboard')

from sklearn.datasets import *
from local.lib import mlutils
tf.__version__


# ## `tf.function` automatically converts pythonic code to a computational graph, using Tensors

# In[3]:


def f(x):
    return x**2 + x*3
f(2)


# In[4]:


@tf.function
def f(x):
    return x**2 + x*3
f(2)


# and also works with a symbolic tensor

# In[5]:


x = tf.Variable(3.)
f(x)


# a `tf.function` is **traced** (converted to computation graph) the first time it is executed, then it is cached **IF IT IS REUSED WITH THE SAME TF VARIABLES**

# In[51]:


@tf.function
def f47(t):
    print('Tracing!')
    tf.print('Executing')  
    return t**2 + t*47


# In[52]:


f47(2)


# In[53]:


f47(2)


# observe that if the type changes, the function is **traced** again since a different computational graph must be created

# In[54]:


x = tf.Variable(2, dtype=tf.float32)
f47(x)


# In[55]:


x.assign(3.4)
f47(x)


# tracing happens for **EACH VARIABLE**

# In[56]:


y = tf.Variable(2, dtype=tf.float32)
f47(y)


# In[57]:


f47(y)


# In[58]:


f47(x)


# In[ ]:





# In[59]:


x = tf.Variable(3, dtype=tf.int32)
f47(x)


# In[60]:


x.assign(9)
f47(x)


# In[61]:


print (f47.pretty_printed_concrete_signatures())


# In[ ]:





# In[ ]:





# observe the actual generated code by `tf.autograph`

# In[62]:


print(tf.autograph.to_code(f47.python_function))


# ## performance of `tf.function`

# In[64]:


def f1(x):
    return np.mean(x**2 + x*3)

def f11(x):
    return x**2 + x*3

@tf.function
def f2(x):
    return np.mean(x**2+x*3)

def f3(x):
    return tf.reduce_mean(x**2+x**3)

@tf.function
def f4(x):
    return tf.reduce_mean(x**2+x**3)

@tf.function
def f5(x):
    return f3(x)


# In[65]:


X = np.random.random(size=(1000,20)).astype(np.float32)
tX = tf.Variable(X, dtype=tf.float32)


# In[66]:


# f2(X) --> error, why?
f1(X), f3(X), f4(X), f5(X)


# In[13]:


f1(tX), f3(tX), f4(tX), f5(tX)


# In[14]:


# but
f11(tX)


# In[15]:


def f1(x):
    return np.mean(x**2 + x*3)

get_ipython().run_line_magic('timeit', 'f1(X)')


# In[16]:


get_ipython().run_line_magic('timeit', 'f1(tX)')


# In[17]:


def f3(x):
    return tf.reduce_mean(x**2+x**3)

get_ipython().run_line_magic('timeit', 'f3(tX)')


# In[18]:


@tf.function
def f4(x):
    return tf.reduce_mean(x**2+x**3)

get_ipython().run_line_magic('timeit', 'f4(tX)')


# In[19]:


get_ipython().run_line_magic('timeit', 'f4.python_function(tX)')


# In[20]:


@tf.function
def f5(x):
    return f3(x)

get_ipython().run_line_magic('timeit', 'f5(tX)')


# ## Underlying `concrete` functions are actual TF graphs with no polymorphism, tied to specific input types
# 
# `tf.function` maps python polymorphism to a set of different underlying concrete functions

# In[21]:


@tf.function
def f(x):
    return x+x


# In[22]:


f(10), f(10.), f("a")


# observe different hash codes for each concrete function

# In[23]:


fs = f.get_concrete_function(tf.TensorSpec(shape=None, dtype=tf.string))
fs, fs(tf.constant("aa"))


# In[24]:


fi = f.get_concrete_function(tf.TensorSpec(shape=None, dtype=tf.int32))
fi, fi(tf.constant(1))


# In[25]:


ff = f.get_concrete_function(tf.TensorSpec(shape=None, dtype=tf.float32))
ff, ff(tf.constant(1.))


# ## `tf.function` with `keras` layers

# In[26]:


import numpy as np
np.random.seed(0)
data = np.random.randn(3, 2)
data


# In[27]:


inputer = tf.keras.layers.InputLayer(input_shape=(2))
denser1 = tf.keras.layers.Dense(4, activation='relu')
denser2 = tf.keras.layers.Dense(1, activation='sigmoid')


# observe that, in eager mode, layers graphs are created as their code is being executed

# In[28]:


def model_1(data):
    x = inputer(data)
    x = denser1(x)
    print('After the first layer:', x)
    out = denser2(x)
    print('After the second layer:', out)
    return out

print('Model output:\n', model_1(data))
print("--")
print('Model output:\n', model_1(data+1))


# however, with `tf.function`, **FIRST** the function is **traced** resulting in a computational graph, which is what is **THEN** used in subsequent calls

# In[29]:


@tf.function
def model_2(data):
    x = inputer(data)
    x = denser1(x)
    print('After the first layer:', x)
    out = denser2(x)
    print('After the second layer:', out)
    return out


print('Model\'s output:', model_2(data))
print('--')
print('Model\'s output:', model_2(data+1))


# `tf.function` usually requires less compute time, since in eager mode, everytime the function is called the graph is created

# In[30]:


def model_1(data):
    x = inputer(data)
    x = denser1(x)
    out = denser2(x)
    return out

@tf.function
def model_2(data):
    x = inputer(data)
    x = denser1(x)
    out = denser2(x)
    return out


# In[31]:


get_ipython().run_line_magic('timeit', 'model_1(data)')


# In[32]:


get_ipython().run_line_magic('timeit', 'model_2(data)')


# ### including graphs in upstream functions. 
# 
# observe how we compute the gradient of a computational graph:
# 
# - with `model_1` the graph is generated eagerly each time the function is called
# - with `model_2` the graph is only generated in the first call

# In[33]:


def g1(data):
    with tf.GradientTape() as t:
        y = model_1(data)

    return t.gradient(y, denser1.variables)

def g2(data):
    with tf.GradientTape() as t:
        y = model_2(data)

    return t.gradient(y, denser1.variables)

g2(data), g1(data)


# In[34]:


get_ipython().run_line_magic('timeit', 'g1(data)')


# In[35]:


get_ipython().run_line_magic('timeit', 'g2(data)')


# however, even in `g2` the gradient graph is still computed eagerly.
# 
# if we wrap either function, now everything is a cached computational graph.

# In[36]:


fg1 = tf.function(g1)
get_ipython().run_line_magic('timeit', 'fg1(data)')


# In[37]:


fg2 = tf.function(g2)
get_ipython().run_line_magic('timeit', 'fg2(data)')


# In[ ]:





# In[ ]:




