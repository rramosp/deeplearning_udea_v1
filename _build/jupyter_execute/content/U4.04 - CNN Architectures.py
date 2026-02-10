#!/usr/bin/env python
# coding: utf-8

# # 4.4 - CNN Architectures

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[45]:


import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
get_ipython().run_line_magic('matplotlib', 'inline')
get_ipython().run_line_magic('load_ext', 'tensorboard')

from sklearn.datasets import *
from local.lib import mlutils
tf.__version__


# see 
# 
# - [ImageNet](http://www.image-net.org/)
# 
# - [ImageNet - Large Scale Visual Recognition Challenge (ILSVRC)](http://www.image-net.org/challenges/LSVRC/)
# 
# ----
# 
# 
# - [A Survey of the Recent Architectures of Deep Convolutional Neural Networks](https://arxiv.org/pdf/1901.06032.pdf)
# 
# - [Benchmark Analysis of Representative Deep Neural Network Architectures](https://www.researchgate.net/publication/328509150_Benchmark_Analysis_of_Representative_Deep_Neural_Network_Architectures)
# 
# 
# ----
# 
# - [Illustrated: 10 CNN Architectures](https://towardsdatascience.com/illustrated-10-cnn-architectures-95d78ace614d)
# 
# - [Difference between AlexNet, VGGNet, ResNet, and Inception](https://towardsdatascience.com/the-w3h-of-alexnet-vggnet-resnet-and-inception-7baaaecccc96)
# 
# - [An Intuitive Guide to Deep Network Architectures](https://towardsdatascience.com/an-intuitive-guide-to-deep-network-architectures-65fdc477db41)

# In[78]:


vgg16 = tf.keras.applications.VGG16()


# In[79]:


vgg16.summary()


# Get some random image and transform it. We need the correct shape and pixel values

# In[161]:


img_url = 'https://www.autocar.co.uk/sites/autocar.co.uk/files/styles/gallery_slide/public/images/car-reviews/first-drives/legacy/rrswbphev006.jpg?itok=9I7wPblq'


# In[162]:


from skimage.io import imread
from skimage.transform import resize


# In[163]:


def get_img(img_url):
    img_fname = img_url.split("/")[-1]
    get_ipython().system('wget -nc $img_url')
    img = imread(img_fname)
    simg = resize(img, output_shape=(224,224,3))
    simg = ((simg-np.min(simg))/(np.max(simg)-np.min(simg))*255).astype(int)
    simg = simg.reshape([1,*simg.shape])
    return simg

simg = get_img(img_url)
print(simg.shape, np.min(simg), np.max(simg))
plt.imshow(simg[0])


# make and decode prediction

# In[164]:


output = vgg16.predict(simg)
output.shape


# In[165]:


plt.plot(output[0])


# In[166]:


np.argsort(output[0])[::-1][:5]


# In[167]:


from tensorflow.keras.applications.imagenet_utils import decode_predictions


# In[168]:


decode_predictions(output)


# we can also use it as a feature extractor

# In[169]:


inputs = vgg16.layers[0]
layer = vgg16.get_layer('fc1')

layer_output_fn = tf.keras.Model(inputs.input, layer.output)


# In[170]:


layer_output_fn(simg)


# and do other stuff (train other models, compare, etc.)

# In[178]:


simg2 = get_img('https://specials-images.forbesimg.com/imageserve/5d61562368cb0a0008c04988/960x0.jpg?fit=scale')
simg3 = get_img('https://static01.nyt.com/images/2020/08/13/fashion/12VIRUS-CARS-eli/12VIRUS-CARS-eli-mobileMasterAt3x-v2.jpg')
simg4 = get_img('https://media-cdn.tripadvisor.com/media/photo-s/12/99/82/95/bellaire-house.jpg')
plt.figure(figsize=(15,6))
plt.subplot(141); plt.imshow(simg[0]); plt.axis("off")
plt.subplot(142); plt.imshow(simg2[0]); plt.axis("off")
plt.subplot(143); plt.imshow(simg3[0]); plt.axis("off")
plt.subplot(144); plt.imshow(simg4[0]); plt.axis("off")


# In[179]:


feats = layer_output_fn(np.vstack((simg,simg2,simg3,simg4))).numpy()
feats.shape


# In[180]:


import itertools
r = np.zeros((len(feats), len(feats)))
for i,j in itertools.product(range(len(feats)), range(len(feats))):
    r[i,j] = np.mean(np.abs(feats[i]-feats[j]))
r


# and, of course, the imagenet classification

# In[181]:


preds = vgg16.predict(np.vstack((simg,simg2,simg3,simg4)))
decode_predictions(preds)


# 
# 
# ## Tensorflow Hub
# 
# [https://www.tensorflow.org/hub](https://www.tensorflow.org/hub)

# In[ ]:




