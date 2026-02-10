#!/usr/bin/env python
# coding: utf-8

# # LAB 4.4 - Semantic segmentation

# In[28]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[251]:


from local.lib.rlxmoocapi import submit, session
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L04.04", varname="student");


# In[35]:


import pandas as pd
import matplotlib.pyplot as plt
from skimage import io
import numpy as np
import tensorflow as tf
get_ipython().run_line_magic('matplotlib', 'inline')
from IPython.display import Image
tf.__version__


# ## TASK 1: Naive CNN for segmentation
# 
# Genera un modelo de segmentación semántica con la siguiente arquitectura:
# 
# Generate a semantic segmentation model with the following architecture:
# 
# - The first two convolutional blocks from `UNet` (`c1/p1`, `c2/p2`, with the same `Dropout` and `MaxPooling2D`)
# - A dense layer with 1000 neurons, `relu` activation, and a `Dropout` with `0.3`
# - A pre-output dense layer with `IMG_HEIGHT*IMG_HEIGHT` neurons and `sigmoid` activation.
# - A `Reshape` layer as final output to side `IMG_HEIGHT, IMG_HEIGHT, 1`
# 
# 
# Using the initial `Lambda` layer, and with the `Adam` over `rmse` you should get exactly the following model configuration:
# 
#         Model: "model"
#         _________________________________________________________________
#         Layer (type)                 Output Shape              Param #   
#         =================================================================
#         input_1 (InputLayer)         [(None, 128, 128, 3)]     0         
#         _________________________________________________________________
#         lambda (Lambda)              (None, 128, 128, 3)       0         
#         _________________________________________________________________
#         c1_conv1 (Conv2D)            (None, 128, 128, 16)      448       
#         _________________________________________________________________
#         c1_dropout (Dropout)         (None, 128, 128, 16)      0         
#         _________________________________________________________________
#         c1_conv2 (Conv2D)            (None, 128, 128, 16)      2320      
#         _________________________________________________________________
#         c1_maxpool (MaxPooling2D)    (None, 64, 64, 16)        0         
#         _________________________________________________________________
#         c2_conv1 (Conv2D)            (None, 64, 64, 32)        4640      
#         _________________________________________________________________
#         c2_dropout (Dropout)         (None, 64, 64, 32)        0         
#         _________________________________________________________________
#         c2_conv2 (Conv2D)            (None, 64, 64, 32)        9248      
#         _________________________________________________________________
#         c2_maxpool (MaxPooling2D)    (None, 32, 32, 32)        0         
#         _________________________________________________________________
#         flatten (Flatten)            (None, 32768)             0         
#         _________________________________________________________________
#         dense1000 (Dense)            (None, 1000)              32769000  
#         _________________________________________________________________
#         dense1000_dropout (Dropout)  (None, 1000)              0         
#         _________________________________________________________________
#         dense_128x128 (Dense)      (None, 16384)             16400384  
#         _________________________________________________________________
#         reshape_128x128x1 (Reshape)  (None, 128, 128, 1)       0         
#         =================================================================
#         Total params: 49,186,040
#         Trainable params: 49,186,040
#         Non-trainable params: 0
#         _________________________________________________________________
# 
# 
# If you train your model with the Data Science Bowl segmentation images and labels at the corresponding UNet notebook in this course, you should get an output similar to the following one on these specific images on the **VALIDATION** set.

# In[4]:


## KEEPOUTPUT
Image("local/imgs/unet-modelA.png", width=800)


# In[ ]:


def get_model_A(IMG_HEIGHT=128, IMG_WIDTH=128, IMG_CHANNELS=3):
    from tensorflow.keras.layers import Dense, Input, Dropout, Lambda
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Reshape
    from tensorflow.keras import Model    
    
    # Build U-Net model
    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    s = Lambda(lambda x: x / 255) (inputs)

    # YOUR CODE HERE
    outputs = ... # YOUR CODE HERE
    
    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer='adam', loss='mse')
    
    return model


# inspect your model structure

# In[208]:


m = get_model_A()
m.summary()


# In[275]:


## TEACHER

def get_model_A(IMG_HEIGHT=128, IMG_WIDTH=128, IMG_CHANNELS=3):
    from tensorflow.keras.layers import Dense, Input, Dropout, Lambda
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Reshape
    from tensorflow.keras import Model    
    
    # Build U-Net model
    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    s = Lambda(lambda x: x / 255) (inputs)

    c1 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same', name="c1_conv1") (s)
    c1 = Dropout(0.1, name="c1_dropout") (c1)
    c1 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same', name="c1_conv2") (c1)
    p1 = MaxPooling2D((2, 2), name="c1_maxpool") (c1)

    c2 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same', name="c2_conv1") (p1)
    c2 = Dropout(0.1, name="c2_dropout") (c2)
#    c2 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same', name="c2_conv2") (c2)
    p2 = MaxPooling2D((2, 2), name="c2_maxpool") (c2)

    c7 = Flatten(name="flatten")(p2)

    c8 = tf.keras.layers.Dense(1000, activation=tf.nn.relu, name="dense1000")(c7)
    c8 = tf.keras.layers.Dropout(0.3, name="dense1000_dropout")(c8)

    c9 = tf.keras.layers.Dense(IMG_HEIGHT*IMG_WIDTH, activation="sigmoid", 
                               name=f"dense_{IMG_HEIGHT}x{IMG_WIDTH}")(c8)

    outputs = tf.keras.layers.Reshape((IMG_HEIGHT, IMG_WIDTH, 1),
                                      name=f"reshape_{IMG_HEIGHT}x{IMG_WIDTH}x1") (c9)

    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer='adam', loss='mse')
    
    return model


# In[207]:


## TEACHER
def get_model_config(model):
    fields = ['class_name', 'config', 'filters', 'rate', 'kerbnel_size','units', 'strides', 
              'activation', 'padding', 'pool_size']
    ew = [dict_getkeys(i, fields) for i in model.get_config()['layers']]
    return ew

def dict_getkeys(d, keys):
    r = {}
    for k,v in d.items():
        if not k in keys:
            continue
        if isinstance(v, dict):
            v = dict_getkeys(v, keys)
            if len(v)>0:
                r[k] = v
        else:
            r[k] = v
    return r    

def is_dict_subset(container, contained):
    """
    checks all key-values in contained exist in container
    if value is dict, goes recursive
    """
    for k,v in contained.items():
        if not k in container.keys() or type(v)!=type(container[k]):
            print("XX 1")
            return False
        if isinstance(v, dict):
            if not dict_contains_equal(container[k], v):
                return False
        elif v!=container[k]:
            return False
    return True

get_model_config(get_model_A())


# In[244]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[277]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):

    import numpy as np
    import tensorflow as tf

    def get_model_config(model):
        fields = ['class_name', 'config', 'filters', 'rate', 'kerbnel_size','units', 'strides', 
                  'activation', 'padding', 'pool_size']
        ew = [dict_getkeys(i, fields) for i in model.get_config()['layers']]
        return ew

    def dict_getkeys(d, keys):
        r = {}
        for k,v in d.items():
            if not k in keys:
                continue
            if isinstance(v, dict):
                v = dict_getkeys(v, keys)
                if len(v)>0:
                    r[k] = v
            else:
                r[k] = v
        return r    

    def is_dict_subset(container, contained):
        """
        checks all key-values in contained exist in container
        if value is dict, goes recursive
        """
        for k,v in contained.items():
            if not k in container.keys() or type(v)!=type(container[k]):
                return False
            if isinstance(v, dict):
                if not is_dict_subset(container[k], v):
                    return False
            elif v!=container[k]:
                return False
        return True

    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_get_model_A = namespace['get_model_A']

    student_model = s_get_model_A()
    
    if not isinstance(student_model, tf.keras.Model):
        msg  = "incorrect class, you must return a <tt>tf.keras.Model</tt>"
        msg += f"but got <tt>{type(m)}</tt>"
        return 0, msg

    mw = get_model_config(student_model)
    ew = [
          {'class_name': 'InputLayer'},
          {'class_name': 'Lambda'},
          {'class_name': 'Conv2D', 'config': {'filters': 16,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
          {'class_name': 'Dropout', 'config': {'rate': 0.1}},
          {'class_name': 'Conv2D', 'config': {'filters': 16,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
          {'class_name': 'MaxPooling2D','config': {'pool_size': (2, 2), 'padding': 'valid', 'strides': (2, 2)}},
          {'class_name': 'Conv2D','config': {'filters': 32,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
          {'class_name': 'Dropout', 'config': {'rate': 0.1}},
          {'class_name': 'Conv2D','config': {'filters': 32,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
          {'class_name': 'MaxPooling2D','config': {'pool_size': (2, 2), 'padding': 'valid', 'strides': (2, 2)}},
          {'class_name': 'Flatten'},
          {'class_name': 'Dense', 'config': {'units': 1000, 'activation': 'relu'}},
          {'class_name': 'Dropout', 'config': {'rate': 0.3}},
          {'class_name': 'Dense', 'config': {'units': 16384, 'activation': 'sigmoid'}},
          {'class_name': 'Reshape'}
         ]
             
    if len(mw)!=len(ew) or not np.alltrue([is_dict_subset(i,j) for i,j in zip(mw,ew)]):
        msg = "<b>incorrect model structure</b><br/>"
        msg += f"<hr/>expected model is <pre>" + "\n".join([str(i) for i in ew])+ "</pre>"
        msg += f"<hr/>but got <pre>"+ "\n".join([str(i) for i in mw])+"</pre>"
        return 0, msg
    
    return 5, "correct"

source_functions_names_01 = ['get_model_A']
source_variables_names_01 = []


# In[278]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[279]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.04", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# **Registra tu solución en linea**

# In[260]:


student.submit_task(namespace=globals(), task_id='T1');


# ## TASK 2: Naive CNN for segmentation with skipped connections
# 
# Add two layers at the end of the previous model so that the output is constructed by:
#     
# - concatenating the input image channels to the output of the `Reshape` layer
# - performing a `1x1` convolution on the previous concatenation
# 
# You should have a model such as 
# 
#         Model: "model_1"
#         __________________________________________________________________________________________________
#         Layer (type)                    Output Shape         Param #     Connected to                     
#         ==================================================================================================
#         input_2 (InputLayer)            [(None, 128, 128, 3) 0                                            
#         __________________________________________________________________________________________________
#         lambda_1 (Lambda)               (None, 128, 128, 3)  0           input_2[0][0]                    
#         __________________________________________________________________________________________________
#         c1_conv1 (Conv2D)               (None, 128, 128, 16) 448         lambda_1[0][0]                   
#         __________________________________________________________________________________________________
#         c1_dropout (Dropout)            (None, 128, 128, 16) 0           c1_conv1[0][0]                   
#         __________________________________________________________________________________________________
#         c1_conv2 (Conv2D)               (None, 128, 128, 16) 2320        c1_dropout[0][0]                 
#         __________________________________________________________________________________________________
#         c1_maxpool (MaxPooling2D)       (None, 64, 64, 16)   0           c1_conv2[0][0]                   
#         __________________________________________________________________________________________________
#         c2_conv1 (Conv2D)               (None, 64, 64, 32)   4640        c1_maxpool[0][0]                 
#         __________________________________________________________________________________________________
#         c2_dropout (Dropout)            (None, 64, 64, 32)   0           c2_conv1[0][0]                   
#         __________________________________________________________________________________________________
#         c2_conv2 (Conv2D)               (None, 64, 64, 32)   9248        c2_dropout[0][0]                 
#         __________________________________________________________________________________________________
#         c2_maxpool (MaxPooling2D)       (None, 32, 32, 32)   0           c2_conv2[0][0]                   
#         __________________________________________________________________________________________________
#         flatten (Flatten)               (None, 32768)        0           c2_maxpool[0][0]                 
#         __________________________________________________________________________________________________
#         dense1000 (Dense)               (None, 1000)         32769000    flatten[0][0]                    
#         __________________________________________________________________________________________________
#         dense1000_dropout (Dropout)     (None, 1000)         0           dense1000[0][0]                  
#         __________________________________________________________________________________________________
#         dense_128x128x3 (Dense)         (None, 16384)        16400384    dense1000_dropout[0][0]          
#         __________________________________________________________________________________________________
#         reshape_128x128x3 (Reshape)     (None, 128, 128, 1)  0           dense_128x128x3[0][0]            
#         __________________________________________________________________________________________________
#         concatenate (Concatenate)       (None, 128, 128, 4)  0           reshape_128x128x3[0][0]          
#                                                                          input_2[0][0]                    
#         __________________________________________________________________________________________________
#         conv_1x1 (Conv2D)               (None, 128, 128, 1)  5           concatenate[0][0]                
#         ==================================================================================================
#         Total params: 49,186,045
#         Trainable params: 49,186,045
#         Non-trainable params: 0
#         __________________________________________________________________________________________________
#         
#      
# If you train your model with the Data Science Bowl segmentation images and labels at the corresponding UNet notebook in this course, you should get an output similar to the following one on these specific images on the **VALIDATION** set.
# 
# Observe how the model cannot abstract shapes and basically does a color filter. The semantic information upsampled is weaker than the skipped connections.
# 
# 
# You might get a different output, depending on which kind of source images your model focuses on (black, white or pink background)

# In[210]:


## KEEPOUTPUT
Image("local/imgs/unet-modelB.png", width=800)


# In[ ]:


def get_model_B(IMG_HEIGHT=128, IMG_WIDTH=128, IMG_CHANNELS=3):
    
    from tensorflow.keras.layers import Dense, Input, Dropout, Lambda, concatenate
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Reshape
    from tensorflow.keras import Model    
    
    # Build U-Net model
    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    s = Lambda(lambda x: x / 255) (inputs)

    # YOUR CODE HERE
    outputs = ... # YOUR CODE HERE
    
    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer='adam', loss='mse')
    
    return model


# inspect the structure of your model

# In[211]:


m = get_model_B()
m.summary()


# In[232]:


## TEACHER

def get_model_B(IMG_HEIGHT=128, IMG_WIDTH=128, IMG_CHANNELS=3):
    
    from tensorflow.keras.layers import Dense, Input, Dropout, Lambda, concatenate
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Reshape
    from tensorflow.keras import Model    
    
    # Build U-Net model
    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    s = Lambda(lambda x: x / 255) (inputs)

    c1 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same', name="c1_conv1") (s)
    c1 = Dropout(0.1, name="c1_dropout") (c1)
    c1 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same', name="c1_conv2") (c1)
    p1 = MaxPooling2D((2, 2), name="c1_maxpool") (c1)

    c2 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same', name="c2_conv1") (p1)
    c2 = Dropout(0.1, name="c2_dropout") (c2)
    c2 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same', name="c2_conv2") (c2)
    p2 = MaxPooling2D((2, 2), name="c2_maxpool") (c2)

    c7 = Flatten(name="flatten")(p2)

    c8 = tf.keras.layers.Dense(1000, activation=tf.nn.relu, name="dense1000")(c7)
    c8 = tf.keras.layers.Dropout(0.3, name="dense1000_dropout")(c8)

    c9 = tf.keras.layers.Dense(IMG_HEIGHT*IMG_WIDTH*1, activation="sigmoid", 
                               name=f"dense_{IMG_HEIGHT}x{IMG_WIDTH}x{IMG_CHANNELS}")(c8)

    outputs = tf.keras.layers.Reshape((IMG_HEIGHT, IMG_WIDTH, 1),
                                      name=f"reshape_{IMG_HEIGHT}x{IMG_WIDTH}x{IMG_CHANNELS}") (c9)
    outputs = concatenate([outputs, inputs], name="concatenate")
    outputs = Conv2D(1, (1, 1), activation='sigmoid', name="conv_1x1") (outputs)

    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer='adam', loss='mse')
    
    return model

get_model_config(get_model_B())


# In[228]:


## TEACHER
#from local.lib.rlxmoocapi import submit, session
#teacher = session.Session(init.endpoint).login()


# In[280]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):

    import numpy as np
    import tensorflow as tf

    def get_model_config(model):
        fields = ['class_name', 'config', 'filters', 'rate', 'kerbnel_size','units', 'strides', 
                  'activation', 'padding', 'pool_size']
        ew = [dict_getkeys(i, fields) for i in model.get_config()['layers']]
        return ew

    def dict_getkeys(d, keys):
        r = {}
        for k,v in d.items():
            if not k in keys:
                continue
            if isinstance(v, dict):
                v = dict_getkeys(v, keys)
                if len(v)>0:
                    r[k] = v
            else:
                r[k] = v
        return r    

    def is_dict_subset(container, contained):
        """
        checks all key-values in contained exist in container
        if value is dict, goes recursive
        """
        for k,v in contained.items():
            if not k in container.keys() or type(v)!=type(container[k]):
                return False
            if isinstance(v, dict):
                if not is_dict_subset(container[k], v):
                    return False
            elif v!=container[k]:
                return False
        return True

    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_get_model_B = namespace['get_model_B']

    student_model = s_get_model_B()
    
    if not isinstance(student_model, tf.keras.Model):
        msg  = "incorrect class, you must return a <tt>tf.keras.Model</tt>"
        msg += f"but got <tt>{type(m)}</tt>"
        return 0, msg

    mw = get_model_config(student_model)
    ew = [
         {'class_name': 'InputLayer'},
         {'class_name': 'Lambda'},
         {'class_name': 'Conv2D','config': {'filters': 16,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
         {'class_name': 'Dropout', 'config': {'rate': 0.1}},
         {'class_name': 'Conv2D','config': {'filters': 16,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
         {'class_name': 'MaxPooling2D','config': {'pool_size': (2, 2), 'padding': 'valid', 'strides': (2, 2)}},
         {'class_name': 'Conv2D','config': {'filters': 32,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
         {'class_name': 'Dropout', 'config': {'rate': 0.1}},
         {'class_name': 'Conv2D','config': {'filters': 32,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
         {'class_name': 'MaxPooling2D','config': {'pool_size': (2, 2), 'padding': 'valid', 'strides': (2, 2)}},
         {'class_name': 'Flatten'},
         {'class_name': 'Dense', 'config': {'units': 1000, 'activation': 'relu'}},
         {'class_name': 'Dropout', 'config': {'rate': 0.3}},
         {'class_name': 'Dense', 'config': {'units': 16384, 'activation': 'sigmoid'}},
         {'class_name': 'Reshape'},
         {'class_name': 'Concatenate'},
         {'class_name': 'Conv2D','config': {'filters': 1,'strides': (1, 1),'padding': 'valid','activation': 'sigmoid'}}
         ]
             
    if len(mw)!=len(ew) or not np.alltrue([is_dict_subset(i,j) for i,j in zip(mw,ew)]):
        msg = "<b>incorrect model structure</b><br/>"
        msg += f"<hr/>expected model is <pre>" + "\n".join([str(i) for i in ew])+ "</pre>"
        msg += f"<hr/>but got <pre>"+ "\n".join([str(i) for i in mw])+"</pre>"
        return 0, msg
    
    return 5, "correct"

source_functions_names_02 = ['get_model_B']
source_variables_names_02 = []


# In[281]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[282]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.04", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Registra tu solución en linea**

# In[264]:


student.submit_task(namespace=globals(), task_id='T2');


# ## TASK 3: UNET no skipped connections
# 
# Create a UNET model just like in the corresponding notebook in this course, but **WITHOUT** the skipped connections.
# 
# Your model structure should be as follows

# 
#         model = get_model_UNET_no_skipped()
#         model.summary()
#         Model: "model_6"
#         _________________________________________________________________
#         Layer (type)                 Output Shape              Param #   
#         =================================================================
#         input_7 (InputLayer)         [(None, 128, 128, 3)]     0         
#         _________________________________________________________________
#         lambda_6 (Lambda)            (None, 128, 128, 3)       0         
#         _________________________________________________________________
#         conv2d (Conv2D)              (None, 128, 128, 16)      448       
#         _________________________________________________________________
#         dropout (Dropout)            (None, 128, 128, 16)      0         
#         _________________________________________________________________
#         conv2d_1 (Conv2D)            (None, 128, 128, 16)      2320      
#         _________________________________________________________________
#         max_pooling2d (MaxPooling2D) (None, 64, 64, 16)        0         
#         _________________________________________________________________
#         conv2d_2 (Conv2D)            (None, 64, 64, 32)        4640      
#         _________________________________________________________________
#         dropout_1 (Dropout)          (None, 64, 64, 32)        0         
#         _________________________________________________________________
#         conv2d_3 (Conv2D)            (None, 64, 64, 32)        9248      
#         _________________________________________________________________
#         max_pooling2d_1 (MaxPooling2 (None, 32, 32, 32)        0         
#         _________________________________________________________________
#         conv2d_4 (Conv2D)            (None, 32, 32, 64)        18496     
#         _________________________________________________________________
#         dropout_2 (Dropout)          (None, 32, 32, 64)        0         
#         _________________________________________________________________
#         conv2d_5 (Conv2D)            (None, 32, 32, 64)        36928     
#         _________________________________________________________________
#         max_pooling2d_2 (MaxPooling2 (None, 16, 16, 64)        0         
#         _________________________________________________________________
#         conv2d_6 (Conv2D)            (None, 16, 16, 128)       73856     
#         _________________________________________________________________
#         dropout_3 (Dropout)          (None, 16, 16, 128)       0         
#         _________________________________________________________________
#         conv2d_7 (Conv2D)            (None, 16, 16, 128)       147584    
#         _________________________________________________________________
#         max_pooling2d_3 (MaxPooling2 (None, 8, 8, 128)         0         
#         _________________________________________________________________
#         conv2d_8 (Conv2D)            (None, 8, 8, 256)         295168    
#         _________________________________________________________________
#         dropout_4 (Dropout)          (None, 8, 8, 256)         0         
#         _________________________________________________________________
#         conv2d_9 (Conv2D)            (None, 8, 8, 256)         590080    
#         _________________________________________________________________
#         conv2d_transpose (Conv2DTran (None, 16, 16, 128)       131200    
#         _________________________________________________________________
#         conv2d_10 (Conv2D)           (None, 16, 16, 128)       147584    
#         _________________________________________________________________
#         dropout_5 (Dropout)          (None, 16, 16, 128)       0         
#         _________________________________________________________________
#         conv2d_11 (Conv2D)           (None, 16, 16, 128)       147584    
#         _________________________________________________________________
#         conv2d_transpose_1 (Conv2DTr (None, 32, 32, 64)        32832     
#         _________________________________________________________________
#         conv2d_12 (Conv2D)           (None, 32, 32, 64)        36928     
#         _________________________________________________________________
#         dropout_6 (Dropout)          (None, 32, 32, 64)        0         
#         _________________________________________________________________
#         conv2d_13 (Conv2D)           (None, 32, 32, 64)        36928     
#         _________________________________________________________________
#         conv2d_transpose_2 (Conv2DTr (None, 64, 64, 32)        8224      
#         _________________________________________________________________
#         conv2d_14 (Conv2D)           (None, 64, 64, 32)        9248      
#         _________________________________________________________________
#         dropout_7 (Dropout)          (None, 64, 64, 32)        0         
#         _________________________________________________________________
#         conv2d_15 (Conv2D)           (None, 64, 64, 32)        9248      
#         _________________________________________________________________
#         conv2d_transpose_3 (Conv2DTr (None, 128, 128, 16)      2064      
#         _________________________________________________________________
#         conv2d_16 (Conv2D)           (None, 128, 128, 16)      2320      
#         _________________________________________________________________
#         dropout_8 (Dropout)          (None, 128, 128, 16)      0         
#         _________________________________________________________________
#         conv2d_17 (Conv2D)           (None, 128, 128, 16)      2320      
#         _________________________________________________________________
#         conv2d_18 (Conv2D)           (None, 128, 128, 1)       17        
#         =================================================================
#         Total params: 1,745,265
#         Trainable params: 1,745,265
#         Non-trainable params: 0
#         _________________________________________________________________
#         
#         
# If you train your model with the Data Science Bowl segmentation images and labels at the corresponding UNet notebook in this course, you should get an output similar to the following one on these specific images on the **VALIDATION** set.
# 
# Observe that the segmentations are generally OK, but luck the detail on the UNet model **WITH** skipped connections.

# In[18]:


## KEEPOUTPUT
Image("local/imgs/unet-noskipped.png", width=800)


# In[ ]:


def get_model_UNET_no_skipped(IMG_HEIGHT=128, IMG_WIDTH=128, IMG_CHANNELS=3):
    
    from tensorflow.keras.layers import Dense, Input, Dropout, Lambda, concatenate
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Reshape, Conv2DTranspose
    from tensorflow.keras import Model    

    # Build U-Net model
    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    s = Lambda(lambda x: x / 255) (inputs)

    # YOUR CODE HERE
    
    outputs = ... # YOUR CODE HERE

    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer='adam', loss='binary_crossentropy')
    
    return model


# inspect the structure of your model

# In[286]:


m = get_model_UNET_no_skipped()
m.summary()


# In[ ]:





# In[240]:


## TEACHER

def get_model_UNET_no_skipped(IMG_HEIGHT=128, IMG_WIDTH=128, IMG_CHANNELS=3):
    
    from tensorflow.keras.layers import Dense, Input, Dropout, Lambda, concatenate
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Reshape, Conv2DTranspose
    from tensorflow.keras import Model    

    # Build U-Net model
    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    s = Lambda(lambda x: x / 255) (inputs)

    c1 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (s)
    c1 = Dropout(0.1) (c1)
    c1 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c1)
    p1 = MaxPooling2D((2, 2)) (c1)

    c2 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (p1)
    c2 = Dropout(0.1) (c2)
    c2 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c2)
    p2 = MaxPooling2D((2, 2)) (c2)

    c3 = Conv2D(64, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (p2)
    c3 = Dropout(0.2) (c3)
    c3 = Conv2D(64, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c3)
    p3 = MaxPooling2D((2, 2)) (c3)

    c4 = Conv2D(128, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (p3)
    c4 = Dropout(0.2) (c4)
    c4 = Conv2D(128, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c4)
    p4 = MaxPooling2D(pool_size=(2, 2)) (c4)

    c5 = Conv2D(256, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (p4)
    c5 = Dropout(0.3) (c5)
    c5 = Conv2D(256, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c5)

    u6 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same') (c5)
    c6 = Conv2D(128, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (u6)
    c6 = Dropout(0.2) (c6)
    c6 = Conv2D(128, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c6)

    u7 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same') (c6)
    c7 = Conv2D(64, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (u7)
    c7 = Dropout(0.2) (c7)
    c7 = Conv2D(64, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c7)

    u8 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same') (c7)
    c8 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (u8)
    c8 = Dropout(0.1) (c8)
    c8 = Conv2D(32, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c8)

    u9 = Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same') (c8)
    c9 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (u9)
    c9 = Dropout(0.1) (c9)
    c9 = Conv2D(16, (3, 3), activation='elu', kernel_initializer='he_normal', padding='same') (c9)

    outputs = Conv2D(1, (1, 1), activation='sigmoid') (c9)

    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer='adam', loss='binary_crossentropy')
    
    return model

get_model_config(get_model_UNET_no_skipped())


# In[228]:


## TEACHER
#from local.lib.rlxmoocapi import submit, session
#teacher = session.Session(init.endpoint).login()


# In[283]:


## TEACHER DEFINEGRADER
def grader_03(functions, variables, caller_userid):

    import numpy as np
    import tensorflow as tf

    def get_model_config(model):
        fields = ['class_name', 'config', 'filters', 'rate', 'kerbnel_size','units', 'strides', 
                  'activation', 'padding', 'pool_size']
        ew = [dict_getkeys(i, fields) for i in model.get_config()['layers']]
        return ew

    def dict_getkeys(d, keys):
        r = {}
        for k,v in d.items():
            if not k in keys:
                continue
            if isinstance(v, dict):
                v = dict_getkeys(v, keys)
                if len(v)>0:
                    r[k] = v
            else:
                r[k] = v
        return r    

    def is_dict_subset(container, contained):
        """
        checks all key-values in contained exist in container
        if value is dict, goes recursive
        """
        for k,v in contained.items():
            if not k in container.keys() or type(v)!=type(container[k]):
                return False
            if isinstance(v, dict):
                if not is_dict_subset(container[k], v):
                    return False
            elif v!=container[k]:
                return False
        return True

    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_get_model_UNET_no_skipped = namespace['get_model_UNET_no_skipped']

    student_model = s_get_model_UNET_no_skipped()
    
    if not isinstance(student_model, tf.keras.Model):
        msg  = "incorrect class, you must return a <tt>tf.keras.Model</tt>"
        msg += f"but got <tt>{type(m)}</tt>"
        return 0, msg

    mw = get_model_config(student_model)
    ew = [
 {'class_name': 'InputLayer'},
 {'class_name': 'Lambda'},
 {'class_name': 'Conv2D','config': {'filters': 16,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.1}},
 {'class_name': 'Conv2D','config': {'filters': 16,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'MaxPooling2D','config': {'pool_size': (2, 2), 'padding': 'valid', 'strides': (2, 2)}},
 {'class_name': 'Conv2D','config': {'filters': 32,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.1}},
 {'class_name': 'Conv2D','config': {'filters': 32,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'MaxPooling2D','config': {'pool_size': (2, 2), 'padding': 'valid', 'strides': (2, 2)}},
 {'class_name': 'Conv2D','config': {'filters': 64,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.2}},
 {'class_name': 'Conv2D','config': {'filters': 64,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'MaxPooling2D','config': {'pool_size': (2, 2), 'padding': 'valid', 'strides': (2, 2)}},
 {'class_name': 'Conv2D','config': {'filters': 128,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.2}},
 {'class_name': 'Conv2D','config': {'filters': 128,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'MaxPooling2D','config': {'pool_size': (2, 2), 'padding': 'valid', 'strides': (2, 2)}},
 {'class_name': 'Conv2D','config': {'filters': 256,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.3}},
 {'class_name': 'Conv2D','config': {'filters': 256,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Conv2DTranspose','config': {'filters': 128,'strides': (2, 2),'padding': 'same','activation': 'linear'}},
 {'class_name': 'Conv2D','config': {'filters': 128,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.2}},
 {'class_name': 'Conv2D','config': {'filters': 128,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Conv2DTranspose','config': {'filters': 64,'strides': (2, 2),'padding': 'same','activation': 'linear'}},
 {'class_name': 'Conv2D','config': {'filters': 64,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.2}},
 {'class_name': 'Conv2D','config': {'filters': 64,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Conv2DTranspose','config': {'filters': 32,'strides': (2, 2),'padding': 'same','activation': 'linear'}},
 {'class_name': 'Conv2D','config': {'filters': 32,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.1}},
 {'class_name': 'Conv2D','config': {'filters': 32,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Conv2DTranspose','config': {'filters': 16,'strides': (2, 2),'padding': 'same','activation': 'linear'}},
 {'class_name': 'Conv2D','config': {'filters': 16,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Dropout', 'config': {'rate': 0.1}},
 {'class_name': 'Conv2D','config': {'filters': 16,'strides': (1, 1),'padding': 'same','activation': 'elu'}},
 {'class_name': 'Conv2D','config': {'filters': 1,'strides': (1, 1),'padding': 'valid','activation': 'sigmoid'}}      
         ]
             
    if len(mw)!=len(ew) or not np.alltrue([is_dict_subset(i,j) for i,j in zip(mw,ew)]):
        msg = "<b>incorrect model structure</b><br/>"
        msg += f"<hr/>expected model is <pre>" + "\n".join([str(i) for i in ew])+ "</pre>"
        msg += f"<hr/>but got <pre>"+ "\n".join([str(i) for i in mw])+"</pre>"
        return 0, msg
    
    return 5, "correct"

source_functions_names_03 = ['get_model_UNET_no_skipped']
source_variables_names_03 = []


# In[284]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_03", source_functions_names_03, source_variables_names_03, locals())


# In[285]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.04", 'T3',
                  inspect.getsource(grader_03), 'grader_03',
                  source_functions_names_03, source_variables_names_03)


# **Registra tu solución en linea**

# In[269]:


student.submit_task(namespace=globals(), task_id='T3');


# In[287]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[ ]:




