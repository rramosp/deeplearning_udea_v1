#!/usr/bin/env python
# coding: utf-8

# # 4.6 - Object detection

# In[1]:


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
from IPython.display import Image
from skimage import io
tf.__version__


# ## Object detection
# 
# - see the original papers on [Yolov3](https://pjreddie.com/media/files/papers/YOLOv3.pdf),  [RetinaNet](https://arxiv.org/pdf/1708.02002.pdf)
# 
# 
# 
# ### Approaches:
# 
# - **Classical**: Sliding window, costly
# - **Two Stage Detectors**: First obtain proposed regions, then classify.
# - **One Stage Detectors**: Use region priors on fixed image grid

# ## Observe how an image is annotated for detection
# 
# This is an example from the [Open Images V6 Dataset](https://storage.googleapis.com/openimages/web/index.html), a dataset created and curated at Google. Explore and inspect images and annotations to understand the dataset.
# 
# Particularly:
# 
# - get a view on the volumetry and class descriptions in [https://storage.googleapis.com/openimages/web/factsfigures.html](https://storage.googleapis.com/openimages/web/factsfigures.html)
# - understand the image annotation formats in [https://storage.googleapis.com/openimages/web/download.html](https://storage.googleapis.com/openimages/web/download.html)
# 
# **We download the class descriptions**

# In[5]:


get_ipython().system('wget -nc https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv')
c = pd.read_csv("class-descriptions-boxable.csv", names=["code", "description"], index_col="code")
c.head()


# **An example image**

# In[7]:


img = io.imread("local/imgs/0003bb040a62c86f.jpg")
plt.figure(figsize=(12,10))
plt.imshow(img)


# **with its annotations**

# In[8]:


boxes = pd.read_csv("local/data/openimages_boxes_0003bb040a62c86f.csv")
boxes


# **the annotations of this image**
# 

# In[9]:


pd.Series([c.loc[i].description for i in boxes.LabelName]).value_counts()


# In[10]:


from matplotlib.patches import Rectangle
i = np.random.randint(len(boxes))
plt.figure(figsize=(12,10)); 
ax = plt.subplot(111)
plt.imshow(img)
h,w = img.shape[:2]
for i in range(len(boxes)):
    k = boxes.iloc[i]
    label = c.loc[k.LabelName].values[0]
    ax.add_patch(Rectangle((k.XMin*w,k.YMin*h),(k.XMax-k.XMin)*w,(k.YMax-k.YMin)*h, linewidth=2,edgecolor='r',facecolor='none'))
    plt.text(k.XMin*w, k.YMin*h-10, label, fontsize=12, color="red")


# ## Patch classification, with InceptionV3 from Keras
# 
# some sample patches

# In[11]:


patches = [img[190:300, 150:270], 
           img[200:300, 600:700], 
           img[400:500, 400:500],
           img[200:300, 300:400],
           img[220:290, 325:360],
           img[10:180, 330:670]]

plt.figure(figsize=(20,3))
for i,pimg in enumerate(patches):
    plt.subplot(1,len(patches),i+1); plt.imshow(pimg)


# In[12]:


from tensorflow.keras.applications import inception_v3
if not "model" in locals():
    model = inception_v3.InceptionV3(weights='imagenet', include_top=True)


# In[15]:


def plot_img_with_histogram(img):
    plt.figure(figsize=(13,4))
    plt.subplot(121)
    plt.imshow(img, vmin=np.min(img), vmax=np.max(img))
    plt.subplot(122)
    plt.hist(img.flatten(), bins=30);

pimg = patches[2]

plot_img_with_histogram(pimg)


# In[16]:


from skimage.transform import resize
rimg = resize(pimg, output_shape=(299,299,3))
plot_img_with_histogram(rimg)


# In[17]:


pred = model.predict(rimg.reshape(-1,*rimg.shape))
pred.shape


# In[18]:


k = pd.DataFrame(inception_v3.decode_predictions(pred, top=100)[0], columns=["code", "label", "preds"])
k = k.sort_values(by="preds", ascending=False)


# In[19]:


plt.figure(figsize=(15,3))
n = 40
plt.bar(range(n), k[:n].preds.values)
plt.xticks(range(n), k[:n].label.values, rotation="vertical");
plt.title("classes with highest prediction probability")
plt.grid();


# observe how we decode prediction classes. We would nee to **align** them with our detectiond dataset.

# In[20]:


print ('Predicted:')
k = inception_v3.decode_predictions(pred, top=10)[0]
for i in k:
    print("%10s %20s %.6f"%i)


# ## Patch classification, with ResNet model published on [TensorFlow Hub](https://www.tensorflow.org/hub)

# In[22]:


import tensorflow_hub as hub


# In[23]:


classnames = pd.read_csv('https://storage.googleapis.com/download.tensorflow.org/data/ImageNetLabels.txt', names=["label"])
if not 'm' in locals():
    m = tf.keras.Sequential([
        hub.KerasLayer("https://tfhub.dev/google/imagenet/inception_resnet_v2/classification/4")
    ])
    m.build([None, 299, 299, 3])  


# In[24]:


m.summary()


# In[27]:


preds = m(rimg.reshape(-1,*rimg.shape).astype(np.float32)).numpy()[0]
preds = np.exp(preds)/np.sum(np.exp(preds))
np.sum(preds)


# In[28]:


names = classnames.copy()
names["preds"] = preds
names = names.sort_values(by="preds", ascending=False)
names.head()


# In[29]:


plt.figure(figsize=(15,3))
n = 40
plt.bar(range(n), names[:n].preds.values)
plt.xticks(range(n), names[:n].label.values, rotation="vertical");
plt.title("classes with highest prediction probability")
plt.grid();


# ## One stage detectors
# 
# This blog: [YOLO v3 theory explained](https://medium.com/analytics-vidhya/yolo-v3-theory-explained-33100f6d193) contains a detailed explanation on how YOLOv3 builds a prediction for detections.
# 
# ### Region priors
# 
# A set of box shapes representative of what appears in the training dataset. Obtained typically with KMeans, one must decide how many. For instance

# In[30]:


Image("local/imgs/anchor_boxes.png", width=300)


# **Image fixed partition**
# 
# - each fixed size image cell is responsible for predicting objects whose center falls within that cell.
# - for instance the red dot below signals the tree center and thus the cell responsible for its prediction.

# In[31]:


fig = plt.figure(figsize=(8,8))
ax = plt.subplot(111)
plt.imshow(img)
n = 9
for i in range(n):
    plt.axvline(img.shape[1]//n*i, color="black")
    plt.axhline(img.shape[0]//n*i, color="black")
    
k = boxes.iloc[0]
label = c.loc[k.LabelName].values[0]
ax.add_patch(Rectangle((k.XMin*w,k.YMin*h),(k.XMax-k.XMin)*w,(k.YMax-k.YMin)*h, 
                       linewidth=4,edgecolor='r',facecolor='none'))
plt.text(k.XMin*w, k.YMin*h-10, label, fontsize=12, color="red")
plt.scatter(k.XMin*w+(k.XMax-k.XMin)*w*.5,k.YMin*h+(k.YMax-k.YMin)*h*.5, color="red", s=100)


# ### Predictions
# 
# for **each cell** and **each anchor box** the model will make a prediction that will contain:
# 
# - $t_x$, $t_y$: the offset of the object center to the cell's top left corner.
# - $t_w$: $t_y$: the widths of the object bounding box as referred to the anchor box size.
# - $t_0$: a proxy for the probability of an object's center being present at that cell:  $Pr(object)*IOU(b, object)=\sigma(t_0)$
# - $\mathbf{p}_c$: a vector of class probabilities
# 
# observe that:
# 
# - $p_w$, $p_h$ are the dimensions of the anchor box.
# - the sigmoid function $sigma$ is used to bound offset coordinates.
# - the exponential function $e$ is used to bound sizes $>0$ and provide larger gradients when
# - we are interested in **both** probability **and** IOU of the bounding box.
# 
# Therefore for each cell and anchor box we have $5+C$ predictions, $C$ being the number of classes in our dataset.
# 
# Image taken from [YOLO9000: Better, Faster, Stronger](https://arxiv.org/pdf/1612.08242.pdf)

# In[32]:


Image("local/imgs/yolo_predictions.png")


# 
# Typically, CNNs will 
# 
# - downsample image dimensions to $13x13$, or the number of cells defined, and will do a $(1,1)$ convolution in 2D with $n_a(5+C)$ channels, $n_a$ being the number of anchor boxes.
# 
# - make the same process in previous CNN layers (for instance when the activation map is $52x52$) or larger. So there is a set of prediction boxes
# 
# This will be ok to predict large object, but small ones get lost in CNN downsampling. To overcome this, different architectures use different techniques:
# 
# - YOLO3 make predictions in earlier CNN layers besides the last one.
# - RetinaNet downsamples the image and then unsamples cativation maps, to integrate (sort of skipped connections) high level semantic information of late layers with spatial information from earlier layers.
# 
# See [this blog](https://medium.com/@jonathan_hui/what-do-we-learn-from-single-shot-object-detectors-ssd-yolo-fpn-focal-loss-3888677c5f4d) for further intuitions on this
# 

# ### Loss function
# 
# Observe that we are doing **BOTH** regression (for boxes) **AND** classification (for object classes). A specific loss function must then be devised to take this into account.
# 
# See [this blog post](https://stats.stackexchange.com/questions/287486/yolo-loss-function-explanation) and [this blog post](https://stats.stackexchange.com/questions/373266/yolo-v3-loss-function) for detailed explanations.
# 
# ### Non maximum suppression
# 
# Finally, as there might be many box predictions at different cells and resolutions, a decision must be taken for overlapping predictions. This is **Non maximum suppression**, and you can check [this blog](https://towardsdatascience.com/non-maximum-suppression-nms-93ce178e177c) for a detailed explanation.

# In[ ]:




