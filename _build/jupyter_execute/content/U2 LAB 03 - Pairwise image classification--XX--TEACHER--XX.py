#!/usr/bin/env python
# coding: utf-8

# # LAB 2.3 - Pairwise classification

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); init.get_weblink() 


# In[2]:


from local.lib.rlxmoocapi import submit, session
import inspect
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L02.03", varname="student");


# ## LAB SUMMARY
# 
# In this lab we will use define a **slightly different** machine learning task. Given two MNIST images **as input** we want a network with a binary output: `1` if both images belong to the same MNIST class, and `0` otherwise.
# 

# In[2]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
get_ipython().run_line_magic('matplotlib', 'inline')


# In[3]:


mnist = pd.read_csv("local/data/mnist1.5k.csv.gz", compression="gzip", header=None).values
X=(mnist[:,1:785]/255.).astype(np.float32)
y=(mnist[:,0]).astype(int)
print("dimension de las imagenes y las clases", X.shape, y.shape)


# In[4]:


Xtr, Xts, ytr, yts = train_test_split(X,y, test_size=0.3)
Xtr.shape, ytr.shape, Xts.shape, yts.shape


# **FIRST**, observe how we build a labelled dataset for this task, so that each training example has:
# 
# - two images selected randomly from the original dataset
# - label `0` if they belong to the same class, or `1` otherwise
# 
# This way, the resulting data structures
# 
# - `pXtr` and `pXts` contain the paired images, for train and for test
# - `pytr` and `pyts` contain the labels of the corresponding paired images, for train and for test
# - `eytr` and `eyts` contain the `0`/`1` new labels, one for each pair.

# In[5]:


def pairup(X, y, n_pairs_per_class, same_class):
    
    idxs = None
    labels = np.unique(y)
    for i in labels:
        idxs_p1 = np.argwhere(y==i)[:,0] if same_class else np.argwhere(y!=i)[:,0]
        idxs_p2 = np.argwhere(y==i)[:,0]
        c = np.vstack([
                    np.random.choice(idxs_p1, size=n_pairs_per_class, replace=True),
                    np.random.choice(idxs_p2, size=n_pairs_per_class, replace=True)
            ]).T
        
        idxs = c if idxs is None else np.vstack((idxs,c))
        
    X_pairs = [X[idxs[:,0]],X[idxs[:,1]]]
    y_pairs = [y[idxs[:,0]],y[idxs[:,1]]]
    y_labels = y[idxs[:,0]]==y[idxs[:,1]]        
        
    return idxs, X_pairs, y_pairs, y_labels

def build_image_pairs(X,y,n_pairs_per_class):
    idxs0, pX0, py0, ey0 = pairup(X, y, n_pairs_per_class, same_class=False)
    idxs1, pX1, py1, ey1 = pairup(X, y, n_pairs_per_class, same_class=True)
    
    pX = [np.vstack((i,j)) for i,j in zip(pX0, pX1)]
    py = [np.hstack((i,j)) for i,j in zip(py0, py1)]
    ey = np.hstack((ey0, ey1))
    idxs = np.vstack((idxs0, idxs1))
    
    return idxs, pX, py, ey.astype(int)
    


# In[6]:


itr, pXtr, pytr, eytr = build_image_pairs(Xtr, ytr, n_pairs_per_class=100)
its, pXts, pyts, eyts = build_image_pairs(Xts, yts, n_pairs_per_class=100)


# understand and inspect the structures created and observe how the function above creates a **balanced** dataset
# 

# In[7]:


## KEEPOUTPUT
[i.shape for i in pXtr], [i.shape for i in pytr], itr.shape, eytr.shape


# In[8]:


## KEEPOUTPUT
[i.shape for i in pXts], [i.shape for i in pyts], its.shape, eyts.shape


# In[9]:


## KEEPOUTPUT
print ("class distribution %.2f::%.2f"%(np.mean(eytr), 1-np.mean(eytr)))


# In[10]:


## KEEPOUTPUT
for _ in range(5):
    i = np.random.randint(len(pXtr[0]))
    plt.figure(figsize=(4,2))
    plt.subplot(121)
    plt.imshow(pXtr[0][i].reshape(28,28), cmap=plt.cm.Greys_r); 
    plt.ylabel("CLASS %d"%(eytr[i]));
    plt.title("pair_0 :     %d"%(pytr[0][i])); plt.xticks([],[]); plt.yticks([],[])
    plt.subplot(122)
    plt.imshow(pXtr[1][i].reshape(28,28), plt.cm.Greys_r); 
    plt.title("pair_1 :     %d"%pytr[1][i]); plt.xticks([],[]); plt.yticks([],[])


# ## TASK 1: Multi-input model
# 
# Create a model with the architecture depicted in the following figure. 

# In[12]:


## KEEPOUTPUT
from IPython.display import Image
Image(filename='local/imgs/twoinputs.png', width=600)


# Observe that 
# 
# - it will have **TWO** input layers with `input_dim=784` neurons each.
# - there is ony **ONE** output neuron.
# - the model summary should be as follows and **MUST NAME THE LAYERS ACCORDINGLY** (but not the `tf.concat` which is just an operation, not a layer):
# 
# <pre>
# 
#     __________________________________________________________________________________________________
#     Layer (type)                    Output Shape         Param #     Connected to                     
#     ==================================================================================================
#     input_img0 (InputLayer)         [(None, 784)]        0                                            
#     __________________________________________________________________________________________________
#     input_img1 (InputLayer)         [(None, 784)]        0                                            
#     __________________________________________________________________________________________________
#     layer1_img0 (Dense)             (None, 100)          78500       input_img0[0][0]                 
#     __________________________________________________________________________________________________
#     layer1_img1 (Dense)             (None, 100)          78500       input_img1[0][0]                 
#     __________________________________________________________________________________________________
#     tf_op_layer_concat_39 (TensorFl [(None, 200)]        0           layer1_img0[0][0]                
#                                                                      layer1_img1[0][0]                
#     __________________________________________________________________________________________________
#     layer2_common (Dense)           (None, 100)          20100       tf_op_layer_concat_39[0][0]      
#     __________________________________________________________________________________________________
#     output (Dense)                  (None, 1)            101         layer2_common[0][0]              
#     ==================================================================================================
#     Total params: 177,201
#     Trainable params: 177,201
#     Non-trainable params: 0
#     __________________________________________________________________________________________________
# </pre>

# In[13]:


def get_model(input_dim):
    
    inputs1  = tf.keras.layers.Input(shape=input_dim, name="input_img0")
    inputs2  = tf.keras.layers.Input(shape=input_dim, name="input_img1")
    
    ...
    
    outputs = ...

    model = tf.keras.Model(inputs=[inputs1, inputs2], outputs=outputs)    
    
    model.compile(optimizer='adam', loss='mse')
    return model


# In[11]:


## TEACHER
def get_model(input_dim):
    
    inputs1  = tf.keras.layers.Input(shape=input_dim, name="input_img0")
    layer1   = tf.keras.layers.Dense(100, activation="relu", name="layer1_img0")(inputs1)

    inputs2  = tf.keras.layers.Input(shape=input_dim, name="input_img1")
    layer2   = tf.keras.layers.Dense(100, activation="relu", name="layer1_img1")(inputs2)

    layer = tf.concat([layer1, layer2], axis=1)

    layer   = tf.keras.layers.Dense(100, activation="relu", name="layer2_common")(layer)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(layer)

    model = tf.keras.Model(inputs=[inputs1, inputs2], outputs=outputs)    
    
    model.compile(optimizer='adam', loss='mse')
    return model


# In[12]:


model = get_model(X.shape[1])
model.summary()


# In[319]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[314]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):
    import tensorflow as tf

    def t_get_model(input_dim):

        inputs1  = tf.keras.layers.Input(shape=input_dim, name="input_img0")
        layer1   = tf.keras.layers.Dense(100, activation="relu", name="layer1_img0")(inputs1)

        inputs2  = tf.keras.layers.Input(shape=input_dim, name="input_img1")
        layer2   = tf.keras.layers.Dense(100, activation="relu", name="layer1_img1")(inputs2)

        layer = tf.concat([layer1, layer2], axis=1)

        layer   = tf.keras.layers.Dense(100, activation="relu", name="layer2_common")(layer)
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(layer)

        model = tf.keras.Model(inputs=[inputs1, inputs2], outputs=outputs)    

        model.compile(optimizer='adam', loss='mse')
        return model
    
    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_get_model = namespace['get_model']

    t_model = t_get_model(input_dim=784)
    s_model = s_get_model(input_dim=784)
    
    msg = ""
    for t in t_model.layers:
        if "concat" in t.name:
            continue
        s = s_model.get_layer(name=t.name)

        if t.input_shape!=s.input_shape:
            msg = f"<b>incorrect</b><br/>layer <tt>{t.name}</tt> must have input shape = <tt>{t.input_shape}</tt> but got <tt>{s.input_shape}</tt><br/>\n"
            return 0, msg

        if t.output_shape!=s.output_shape:
            msg += f"<b>incorrect</b><br/>layer <tt>{t.name}</tt> must have output shape = <tt>{t.output_shape}</tt> but got <tt>{s.output_shape}</tt><br/>\n"
            return 0, msg

    return 5, msg+'<b>correct</b>'
    
source_functions_names_01 = ['get_model']
source_variables_names_01 = []


# In[ ]:





# In[317]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[320]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L02.03", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# **Registra tu solución en linea**

# In[16]:


student.submit_task(namespace=globals(), task_id='T1');


# **test your model**
# 
# now we can test your model

# In[14]:


model = get_model(X.shape[1])
model.fit(pXtr, eytr, batch_size=16, epochs=20)


# In[ ]:





# In[15]:


preds_ts = (model.predict(pXts)[:,0]>.5).astype(int)
preds_tr = (model.predict(pXtr)[:,0]>.5).astype(int)


# In[16]:


print ("accuracy in train data %.2f"%(np.mean(preds_tr==eytr)))
print ("accuracy in test data  %.2f"%(np.mean(preds_ts==eyts)))


# inspect TEST predictions. Do you see any class getting more confused with others?

# In[17]:


for _ in range(20):
    i = np.random.randint(len(pXts[0]))
    plt.figure(figsize=(4,2))
    plt.subplot(121)
    plt.imshow(pXts[0][i].reshape(28,28), cmap=plt.cm.Greys_r)
    plt.ylabel("PREDICTION %d\nTARGET %d"%(preds_ts[i], eyts[i]))
    plt.subplot(122)
    plt.imshow(pXts[1][i].reshape(28,28), cmap=plt.cm.Greys_r)


# In[ ]:





# ## TASK 2: Measure per-class accuracy
# 
# For each class we want to measure what is the prediction accuracy for the binary task when it participates in a pair. Observe how we gather the labels of each pair together with the binary prediction and the true value.

# In[202]:


## KEEPOUTPUT
ts = pd.DataFrame(np.vstack((pyts[0],pyts[1], eyts, preds_ts)).T, columns=["pair_0", "pair_1", "true", "pred"])
ts.head()


# of course, the `true` value coincides with `pair_0` being equal or different from `pair_1`.

# In[204]:


## KEEPOUTPUT
np.mean((ts.pair_0==ts.pair_1)==ts.true)


# To compute, per-class accuracy in this task, for instance for class 2:
# 
# - select the rows where `pair_0` or `pair_1` is 2
# - measure the percentage of time in the selected rows where `true==pred`
# 
# for instance, for the following DataFrame
# 
#             pair_0  pair_1  true  pred
#         0        0       0     1     1
#         1        0       0     1     1
#         2        0       0     1     1
#         3        2       2     1     1
#         4        1       1     1     1
#         5        0       2     0     0
#         6        2       2     1     0
#         7        2       2     1     1
#         8        2       2     1     1
#         9        1       1     1     1
#         10       1       1     1     1
#         11       1       1     1     1
#         12       2       2     1     1
#         13       0       2     0     1
#         14       2       2     1     1
#         15       0       0     1     1
#         16       2       2     1     1
#         17       1       1     1     0
#         18       1       1     1     1
#         19       1       1     1     1
#         
# you must return this accuracies:
# 
#         {0: 0.8333333333333334, 1: 0.8571428571428571, 2: 0.7777777777777778}
# 
# 
# the accuracies must be returned as a dictionary such as above. They keys are the original class labels, and the values the accuracy just described.
# 
# The accuracies must be correct up to 3 decimal values.

# In[248]:


def perclass_bin_accuracy(ts):
        
    r = {}
    for i in np.unique(ts.pair_0.tolist() + ts.pair_1.tolist()):
        ...
        r[i] = ... # your code here

    return r


# In[254]:


## TEACHER

def perclass_bin_accuracy(ts):
        
    r = {}
    for i in np.unique(ts.pair_0.tolist() + ts.pair_1.tolist()):
        t = ts.query("pair_0==%d|pair_1==%d"%(i,i))
        r[i] = ((t.pair_0==t.pair_1)==t.pred).mean()

    return r


# test your code with the example above

# In[255]:


t = pd.DataFrame(
        np.array([[0, 0, 1, 1],[0, 0, 1, 1],[0, 0, 1, 1],[2, 2, 1, 1],[1, 1, 1, 1],
                  [0, 2, 0, 0],[2, 2, 1, 0],[2, 2, 1, 1],[2, 2, 1, 1],[1, 1, 1, 1],[1, 1, 1, 1],[1, 1, 1, 1],
                  [2, 2, 1, 1],[0, 2, 0, 1],[2, 2, 1, 1],[0, 0, 1, 1],[2, 2, 1, 1],[1, 1, 1, 0],[1, 1, 1, 1],
                  [1, 1, 1, 1]]), 
    columns=["pair_0", "pair_1", "true", "pred"])
perclass_bin_accuracy(t)


# test your code with other random examples

# In[278]:


n, n_classes = 20, 3
p0 = np.random.randint(n_classes, size=n)
p1 = np.random.randint(n_classes, size=n)
dtrue = (p0==p1).astype(int)
preds = np.random.randint(2, size=n)
td = pd.DataFrame([p0,p1,dtrue,preds], index=["pair_0", "pair_1", "true", "pred"]).T

td


# In[279]:


perclass_bin_accuracy(td)


# In[280]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[ ]:





# In[296]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):
    import tensorflow as tf

    def t_perclass_bin_accuracy(ts):

        r = {}
        for i in np.unique(ts.pair_0.tolist() + ts.pair_1.tolist()):
            t = ts.query("pair_0==%d|pair_1==%d"%(i,i))
            r[i] = ((t.pair_0==t.pair_1)==t.pred).mean()

        return r
    
    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_perclass_bin_accuracy = namespace['perclass_bin_accuracy']

    msg = "testing your code with 100 random data points<br/>"
    
    for _  in range(10):
        n = np.random.randint(20)+5
        n_classes = np.random.randint(3)+3
        p0 = np.random.randint(n_classes, size=n)
        p1 = np.random.randint(n_classes, size=n)
        dtrue = (p0==p1).astype(int)
        preds = np.random.randint(2, size=n)
        td = pd.DataFrame([p0,p1,dtrue,preds], index=["pair_0", "pair_1", "true", "pred"]).T    
        
        t_acc = t_perclass_bin_accuracy(td)
        s_acc = s_perclass_bin_accuracy(td)
        t_keys = np.sort(list(t_acc.keys()))
        s_keys = np.sort(list(s_acc.keys()))
        t_vals = [t_acc[i] for i in t_keys]
        s_vals = [s_acc[i] for i in t_keys]
        
        if not np.allclose(t_keys, s_keys) or not np.allclose(t_vals, s_vals, atol=1e-2):
            msg += "<b>incorrect result</b>. calling your function with<br/>"
            msg += "<br/>ts:<pre>"+str(td)+"</pre>"
            msg += "<hr/>"
            msg += "the expected result was"
            msg += "<br/><pre>"+str(t_acc)+"</pre>"
            msg += "<hr/>"
            msg += "but obtained"
            msg += "<br/><pre>"+str(s_acc)+"</pre>"
            msg += "<hr/>"
            return 0, msg

    return 5, msg+'<b>correct</b>'
    
source_functions_names_02 = ['perclass_bin_accuracy']
source_variables_names_02 = []


# In[303]:


## TEACHER

def perclass_bin_accuracy(ts):
        
    r = {}
    for i in np.unique(ts.pair_0.tolist() + ts.pair_1.tolist()):
        t = ts.query("pair_0==%d|pair_1==%d"%(i,i))
        r[i] = ((t.pair_0==t.pair_1)==t.pred).mean()+.1

    return r


# In[304]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[300]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L02.03", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Registra tu solución en linea**

# In[305]:


student.submit_task(namespace=globals(), task_id='T2');


# In[ ]:





# In[1]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[ ]:




