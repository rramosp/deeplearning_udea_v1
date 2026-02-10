#!/usr/bin/env python
# coding: utf-8

# # LAB 4.2 - Transfer learning

# In[1]:


#!wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py
import init; init.init(force_download=False); 


# In[30]:


from local.lib.rlxmoocapi import submit, session
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L04.02", varname="student");


# In[ ]:





# <big><font color="red">BE PATIENT IN THIS LAB, MODELS ARE LARGE AND MAY TAKE A WHILE TO DOWNLOAD, TRAIN, MAKE INFERENCE, and ALSO FOR GRADERS TO EVALUATE YOUR SUBMISSION.</font></big>
# 
# You may want to set the runtime to GPU if in Google Colab

# In[2]:


import tensorflow as tf
get_ipython().system('pip install --upgrade tensorflow_hub')

import tensorflow_hub as hub
import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
import h5py
import pandas as pd

get_ipython().run_line_magic('matplotlib', 'inline')


# In[ ]:





# ## TASK 1: `tensorflow hub` classification model
# 
# Complete the following function so that it uses the [Inception V1 model on `tensorflow hub`](https://tfhub.dev/google/imagenet/inception_v1/classification/4) to obtain the three top ImageNet labels for a given image, along with their probabilities. Observe that:
# 
# - the input `img` is an `np.array` of dims `[w,h,3]`
# - the model returns `logits` which must be transformed into probabilities with a softmax function: $p_i = \frac{e^{L_i}}{\sum_j e^{L_j}}$, where $p_i$ is the probability of class $i$ and $L_i$ is the `logit` assigned to that class
# - you must **resize** the input `img` to dimensions `[1,224,224,3]`. Use [`skimage.transform.resize`](https://scikit-image.org/docs/dev/api/skimage.transform.html#skimage.transform.resize) with `anti_aliasing=True`.
# - you must ensure the **pixel values** of `img` are in the `[0,1]` range. Normalize the image pixel values by substracting the minimum value and dividing by the difference between the maximum and the minimum.
# - the logits returned by the model correspond to the labels in [this file](https://storage.googleapis.com/download.tensorflow.org/data/ImageNetLabels.txt) as described in the tensorflob hub model page. This list is passed to your function in the `labels_list` argument.
# - you **must return** a dictionary with three elements, containing the class labels as keys and the probabilities as values.
# 
# For instance, for the following image you should return this dictionary:
# 
#       {'king snake': 0.8190326,
#        'ringneck snake': 0.026169779,
#        'sea snake': 0.030096276}
# 
# 
#     

# In[2]:


## KEEP OUTPUT
snake_img = imread('local/imgs/snake.jpg')
plt.imshow(snake_img)


# In[ ]:


with open("local/data/ImageNetLabels.txt", "r") as f:
    labels_list = [i.rstrip() for i in f.readlines()]

def get_top3_inceptionv1_labels(img, labels_list):

    from skimage.transform import resize

    m =  ...     # load the tensorflow hub model
    rimg = ...   # resize and reshape the image to [1,224,224,3] 
    rimg = ...   # normalize the image to a [0,1] range
    logits = ... # feed the image into the model to obtain the logits 
    probs  = ... # convert logits to probabilities
    r = ...      # get the top 3 labels according to the probabilitys into a dict
    return r


# check your code with the image above

# In[4]:


get_top3_inceptionv1_labels(snake_img, labels_list)


# check your code with any image available on the internet

# In[7]:


## KEEPOUTPUT
url_chimp = 'https://scx2.b-cdn.net/gfx/news/2019/canwereallyk.jpg'
get_ipython().system('wget -q -O img.jpg $url_chimp')
img = imread('img.jpg')
plt.imshow(img); plt.axis("off")
get_top3_inceptionv1_labels(img, labels_list)


# In[12]:


## TEACHER 
with open("local/data/ImageNetLabels.txt", "r") as f:
    labels_list = [i.rstrip() for i in f.readlines()]

def get_top3_inceptionv1_labels(img, labels_list):
    
    from skimage.transform import resize

    m = tf.keras.Sequential([
      hub.KerasLayer("https://tfhub.dev/google/imagenet/inception_v1/classification/4"),
    ])
    m.build([None, 224, 224, 3])  # Batch input shape.
    rimg = resize(img, (224,224), anti_aliasing=True)
    rimg = (rimg-np.min(rimg))/(np.max(rimg)-np.min(rimg))
    pred = m(rimg.reshape([-1, *rimg.shape]))[0].numpy()
    pred = np.exp(pred)/np.sum(np.exp(pred))
    return {labels_list[i]:pred[i] for i in np.argsort(-pred)[:3]}


# In[32]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[ ]:





# In[45]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):

    import numpy as np
    import tensorflow_hub as hub
    import tensorflow as tf
    from skimage.io import imread
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_get_top3_inceptionv1_labels = namespace['get_top3_inceptionv1_labels']
    
    with open("local/data/ImageNetLabels.txt", "r") as f:
        labels_list = [i.rstrip() for i in f.readlines()]
        
    def t_get_top3_inceptionv1_labels(img, labels_list):

        import requests
        from skimage.transform import resize

        m = tf.keras.Sequential([
          hub.KerasLayer("https://tfhub.dev/google/imagenet/inception_v1/classification/4"),
        ])
        m.build([None, 224, 224, 3])  # Batch input shape.
        rimg = resize(img, (224,224), anti_aliasing=True)
        rimg = (rimg-np.min(rimg))/(np.max(rimg)-np.min(rimg))
        pred = m(rimg.reshape([-1, *rimg.shape]))[0]
        pred = np.exp(pred)/np.sum(np.exp(pred))
        return {labels_list[i]:pred[i] for i in np.argsort(-pred)[:3]}
    
    
    msg = "testing your code with sample imgs<br/>"
    
    error = False
    import os
    imgs_dir = "local/imgs/tests"
    for fname in os.listdir(imgs_dir):
        img = imread(f'{imgs_dir}/{fname}')
        s_labels = s_get_top3_inceptionv1_labels(img, labels_list)
        t_labels = t_get_top3_inceptionv1_labels(img, labels_list)
        a,b = s_labels, t_labels
        if not isinstance(a, dict) or            set(a.keys()) != set(b.keys()) or            not np.allclose([b[i] for i in a.keys()], [a[i] for i in a.keys()], atol=1e-3):
            
            msg += f"incorrect response for image file <tt>{imgs_dir}/{fname}</tt><br/>"
            msg += f'expected <pre>{t_labels}</pre>'
            msg += f'but obtained <pre>{s_labels}</pre>'
            
            return 0, msg
                
    return 5, msg+'<b>correct</b>'
    
source_functions_names_01 = ['get_top3_inceptionv1_labels']
source_variables_names_01 = []


# In[46]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[47]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.02", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# **Registra tu solución en linea**

# In[48]:


student.submit_task(namespace=globals(), task_id='T1');


# In[ ]:





# ## TASK 2: `tensorflow hub` feature extraction model
# 
# complete the following function such that when given a set of images returns the feature vectors extracted for each image with the [InceptionV1](https://tfhub.dev/google/imagenet/inception_v1/feature_vector/4) `tensorflow hub` model.
# 
# Observe that:
# 
# - `tensorflow hub` publishes a different model service for classification or for feature extraction
# - `imgs` can be any array of shape `[n_images, w, h, n_channels]`
# - the output must be of shape `[n_images, 1024]`
# - you must return a `numpy` array

# In[9]:


get_ipython().system('wget -nc -q https://s3.amazonaws.com/rlx/mini_cifar.h5')
with h5py.File('mini_cifar.h5','r') as h5f:
    x_cifar = h5f["x"][:][:1000]
    y_cifar = h5f["y"][:][:1000]
x_cifar.shape, y_cifar.shape


# In[12]:


def feature_vector_inceptionv1(imgs):
    # YOUR CODE HERE
    features = ...  
    return features


# observe we can extract the features of our mini cifar dataset

# In[11]:


xf_cifar = feature_vector_inceptionv1(x_cifar)
xf_cifar.shape


# check your code, this sum must be close to:
# 
#       array([186.98825, 436.80975, 237.31288, 353.58902, 492.95978, 307.38007,
#             234.02158, 260.64508, 186.74268, 265.00177], dtype=float32)

# In[13]:


xf_cifar.sum(axis=1)[:10]


# observe we can do many things now with the features such as
# 
# - compute similarity between images in this feature space
# - use any classical machine learning method
# - etc.

# In[20]:


## KEEPOUTPUT
i,j = np.random.randint(len(xf_cifar), size=2)
imgA, imgB = x_cifar[i], x_cifar[j]
plt.figure(figsize=(4,2))
plt.subplot(121); plt.imshow(imgA); plt.axis("off")
plt.subplot(122); plt.imshow(imgB); plt.axis("off");
print ("similarity in feature space", np.linalg.norm(xf_cifar[i]-xf_cifar[j]))


# In[21]:


## KEEPOUTPUT
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

estimator = SVC(gamma=.001)
cross_val_score(estimator, xf_cifar, y_cifar)


# In[ ]:





# In[32]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[70]:


## TEACHER
def feature_vector_inceptionv1(imgs):
    m = tf.keras.Sequential([
        hub.KerasLayer("https://tfhub.dev/google/imagenet/inception_v1/feature_vector/4")
    ])
    return m(imgs).numpy()


# In[67]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):

    import numpy as np
    import tensorflow_hub as hub
    import tensorflow as tf
    import h5py
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_feature_vector_inceptionv1 = namespace['feature_vector_inceptionv1']
    

    def t_feature_vector_inceptionv1(imgs):
        m = tf.keras.Sequential([
            hub.KerasLayer("https://tfhub.dev/google/imagenet/inception_v1/feature_vector/4")
        ])
        return m(imgs).numpy()
    
    with h5py.File('mini_cifar.h5','r') as h5f:
        x_cifar = h5f["x"][:][:10]    
        
    msg = "testing your code with cifar imgs<br/>"
    
    t_xcifar = t_feature_vector_inceptionv1(x_cifar)
    s_xcifar = s_feature_vector_inceptionv1(x_cifar)
    
    ssum, tsum = s_xcifar.sum(axis=1), t_xcifar.sum(axis=1)
    if not isinstance(s_xcifar, np.ndarray) or        not np.allclose(ssum, tsum, atol=1e-3):
        msg += f"incorrect response for the 10 first mini cifar imgs<br/>"
        msg += f'expected feature vector sum for the 10 first images was <pre>{tsum}</pre>'
        msg += f'but obtained <pre>{ssum}</pre>'

        return 0, msg
                
    return 5, msg+'<b>correct</b>'
    
source_functions_names_02 = ['feature_vector_inceptionv1']
source_variables_names_02 = []


# In[61]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[68]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.02", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Registra tu solución en linea**

# In[71]:


student.submit_task(namespace=globals(), task_id='T2');


# In[ ]:





# In[ ]:





# ## TASK 3: Model for fine tuning
# 
# Complete the following function so that it builds a model with three layers:
# 
# - one `hub.KerasLayer` with [https://tfhub.dev/tensorflow/efficientnet/b7/feature-vector/1](https://tfhub.dev/tensorflow/efficientnet/b7/feature-vector/1) feature vector extraction and `trainable` according to the function parameter.
# - one `Dense` layer with `dense_size` neurons and `relu` activation
# - one `Dense` layer as output with 3 neurons (one for each class) and `softmax` activation

# In[ ]:





# In[18]:


def create_model(trainable=False, dense_size=100):
    num_classes = 3
    m = tf.keras.Sequential([
        ... # YOUR CODE HERE
    ])
    return m


# with `dense_size=100` and `input_shape=[None, 32, 32, 3]` your model should have a total of `64,354,083` parameters, with only  `256,403` trainable params if `trainable=False`, and `64,043,363` if `trainable=True`

# In[23]:


## KEEPOUTPUT
m = create_model(trainable=True)
m.build(input_shape=[None, 32, 32, 3])
m.summary()


# you can now train your model. If you set `trainable=True` you should get >80% accuracy in validation with 10-30 epochs

# In[30]:


from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_cifar, y_cifar, test_size=.2)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)


# In[31]:


m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
m.fit(x_train, y_train, epochs=10,batch_size=16, validation_data=(x_test, y_test))


# In[2]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[4]:


## TEACHER
def create_model(trainable=False, dense_size=100):
    num_classes = 3
    m = tf.keras.Sequential([
        hub.KerasLayer("https://tfhub.dev/tensorflow/efficientnet/b7/feature-vector/1",
                      trainable=trainable),  
        tf.keras.layers.Dense(dense_size, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return m


# In[3]:


## TEACHER DEFINEGRADER
def grader_03(functions, variables, caller_userid):

    import numpy as np
    import tensorflow_hub as hub
    import tensorflow as tf
    import h5py
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_create_model = namespace['create_model']
    ## TEACHER
    def t_create_model(trainable=False, dense_size=100):
        num_classes = 3
        m = tf.keras.Sequential([
            hub.KerasLayer("https://tfhub.dev/tensorflow/efficientnet/b7/feature-vector/1",
                          trainable=trainable),  
            tf.keras.layers.Dense(dense_size, activation='relu'),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ])
        return m    
        
    msg = "testing your code with different dense sizes<br/>"

    dense_size = np.random.randint(low=10, high=150)
    trainable = np.random.randint(2)==1
    s_model = s_create_model(trainable=trainable, dense_size=dense_size)
    s_model.build(input_shape=[None, 32, 32, 3])

    t_model = t_create_model(trainable=trainable, dense_size=dense_size)
    t_model.build(input_shape=[None, 32, 32, 3])
    
    if not isinstance(s_model, tf.keras.models.Sequential):
        msg += "you must return a <tt>tf.keras.models.Sequential</tt> model<br/>"
        msg += f"but got <tt>{type(s_model)}</tt>"
        return 0, msg
    
    sn1, sn2 = np.sum([np.product(i.shape) for i in s_model.get_weights()]),                np.sum([np.product(i.shape) for i in s_model.trainable_weights])

    tn1, tn2 = np.sum([np.product(i.shape) for i in t_model.get_weights()]),                np.sum([np.product(i.shape) for i in t_model.trainable_weights])
    
    
    if sn1!=tn1 or sn2!=tn2:
        msg += f"incorrect model structure for <tt>trainable={trainable}</tt> and <tt>dense_size={dense_size}</tt><br/>"
        msg += f'expected model with {tn1} total weights and {tn2} trainable weights<br/>'
        msg += f'but obtained a model with {sn1} total weights and {sn2} trainable weights<br/>'

        return 0, msg
                
    return 5, msg+'<b>correct</b>'
    
source_functions_names_03 = ['create_model']
source_variables_names_03 = []


# In[10]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_03", source_functions_names_03, source_variables_names_03, locals())


# In[4]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.02", 'T3',
                  inspect.getsource(grader_03), 'grader_03',
                  source_functions_names_03, source_variables_names_03)


# **Registra tu solución en linea**

# In[71]:


student.submit_task(namespace=globals(), task_id='T3');


# In[1]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[ ]:




