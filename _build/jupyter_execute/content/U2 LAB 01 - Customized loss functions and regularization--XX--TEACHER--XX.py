#!/usr/bin/env python
# coding: utf-8

# # LAB 2.1 - Customized loss function

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); init.get_weblink() 


# In[2]:


from local.lib.rlxmoocapi import submit, session
import inspect
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L02.01", varname="student");


# In[ ]:





# ## Loading the Fashion MNIST database...

# In[7]:


import os
import gzip
import numpy as np
import matplotlib.pyplot as plt
import warnings; warnings.simplefilter('ignore')
import tensorflow as tf
tf.__version__


# In[4]:


from tensorflow.keras import datasets
(x_train, y_train), (x_test, y_test) = datasets.fashion_mnist.load_data()
X_train = x_train.reshape(x_train.shape[0],x_train.shape[1]*x_train.shape[2])
X_test = x_test.reshape(x_test.shape[0],x_test.shape[1]*x_test.shape[2])


# In[5]:


import tensorflow as tf
from tensorflow.keras import utils
from sklearn.preprocessing import StandardScaler

input_dim = X_train.shape[1]

scaler = StandardScaler()
X_trainN = scaler.fit_transform(X_train)
X_testN = scaler.transform(X_test)

# convert list of labels to binary class matrix
y_trainOHE = utils.to_categorical(y_train)
nb_classes = y_trainOHE.shape[1]


# ## TASK 1. Basic model
# 
# Define a new model using the keras sequential API. The model must have four hidden layers with the following neurons `[128,64,32,16]`. For all the hidden layers use the `relu` activation function. Use `nb_classes` and `softmax` activation for the output layer.
# 
# You must return an instance of a `Sequential` model. **DO NOT** invoke `compile` or `fit`.
# 
# Your model structure should be as follows
# 
# <pre>
# Model: "sequential_64"
# _________________________________________________________________
# Layer (type)                 Output Shape              Param #   
# =================================================================
# dense_308 (Dense)            (None, 128)               100480    
# _________________________________________________________________
# dense_309 (Dense)            (None, 64)                8256      
# _________________________________________________________________
# dense_310 (Dense)            (None, 32)                2080      
# _________________________________________________________________
# dense_311 (Dense)            (None, 16)                528       
# _________________________________________________________________
# dense_312 (Dense)            (None, 10)                170       
# =================================================================
# Total params: 111,514
# Trainable params: 111,514
# Non-trainable params: 0
# _________________________________________________________________
# 
# </pre>

# In[ ]:





# In[ ]:


def get_basic_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense

    model = ...
    
    return model


# In[93]:


model = get_basic_model(input_dim=784, nb_classes=10)
model.summary()


# In[3]:


## TEACHER
def get_basic_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense

    model = Sequential()
    model.add(Dense(128, input_dim=input_dim, activation='relu'))
    model.add(Dense(64,activation='relu'))
    model.add(Dense(32,activation='relu'))
    model.add(Dense(16,activation='relu'))
    model.add(Dense(nb_classes, activation='softmax'))
    
    return model


# In[4]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[5]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):
    import tensorflow as tf

    def t_get_basic_model(input_dim, nb_classes):
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense

        model = Sequential()
        model.add(Dense(128, input_dim=input_dim, activation='relu'))
        model.add(Dense(64,activation='relu'))
        model.add(Dense(32,activation='relu'))
        model.add(Dense(16,activation='relu'))
        model.add(Dense(nb_classes, activation='softmax'))

        return model
    
    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_get_basic_model = namespace['get_basic_model']

    msg = "testing your code with 100 random data points<br/>"
    for _ in range(10):
        input_dim = np.random.randint(5)+5
        nb_classes = np.random.randint(3)+2
        t_model = t_get_basic_model(input_dim, nb_classes)
        s_model = s_get_basic_model(input_dim, nb_classes)

        msg = ""

        # check first model weights
        tw = [i.shape for i in t_model.get_weights()]
        sw = [i.shape for i in s_model.get_weights()]
        if tw!=sw:
            msg += f"""
            <b>incorrect model structure</b> 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            Expecting this weights <pre>{tw}</pre> <br/>
            but got <pre>{sw}</pre><br/>\n
            """
            return 0, msg

        # then check output with the same set of weights
        s_model.set_weights(t_model.get_weights())
        X = np.random.random(size=(2,input_dim)).astype(np.float32)
        tout = t_model(X).numpy()
        sout = s_model(X).numpy()
        if not np.allclose(tout, sout, atol=1e-3):
            msg += f"""
            <b>incorrect model output</b> check model structure and activations, 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            With the following model weights <pre>{tw}</pre><br/>
            And the following input <pre>{X}</pre><br/>
            The expected output was <pre>{tout}</pre><br/>
            But your model output was <pre>{sout}</pre>
            """
            return 0, msg
            
        
        
    return 5, msg+'<b>correct</b>'
    
source_functions_names_01 = ['get_basic_model']
source_variables_names_01 = []


# In[6]:


## TEACHER
def get_basic_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense

    model = Sequential()
    model.add(Dense(128, input_dim=input_dim, activation='relu'))
    model.add(Dense(64,activation='relu'))
    model.add(Dense(32,activation='relu'))
    model.add(Dense(16,activation='relu'))
    model.add(Dense(nb_classes, activation='softmax'))
    
    return model


# In[7]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[8]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L02.01", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# **Registra tu solución en linea**

# In[9]:


student.submit_task(namespace=globals(), task_id='T1');


# Run the following cells to train and test the model.

# In[86]:


model = get_basic_model(input_dim=784, nb_classes=10)


# In[92]:


from tensorflow.keras import regularizers, optimizers

# or instantiate an optimizer before passing it to model.compile
sgd = optimizers.SGD(lr=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd)
model.fit(X_trainN[:500,:], y_trainOHE[:500,:], epochs=1000, batch_size=16, validation_split=0, verbose=0)

preds = model.predict(X_testN, verbose=0)
preds = np.argmax(preds,axis=1)
Accuracy = np.mean(preds == y_test)
print('Accuracy = %.2f%s'%(Accuracy*100, '%'))


# **UNGRADED TASK**: Create a graph with the histogram of the network weigths in the first hidden layer. It should look like the the following.

# In[94]:


## KEEPOUTPUT
from IPython.display import Image
Image("local/imgs/L21W1.png")


# In[ ]:


## TEACHER
plt.hist(model.get_weights()[0].flat, bins=100);


# In[ ]:


plt.hist(..., bins=100);


# ## TASK 2: $L_2$ regularization
# 
# Create a model like on TASK 1, but include $L_2$ regularization to every hidden layer (in `kernel_regularizer`) with a regularization parameter equal to 0.0001. 
# 
# Use [tf.keras.regularizer.L2](https://www.tensorflow.org/api_docs/python/tf/keras/regularizers/L2)

# In[ ]:


def get_L2_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    from tensorflow.keras import regularizers
    model = ...
    return model


# In[13]:


## TEACHER
def get_L2_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    from tensorflow.keras import regularizers
    model = Sequential()
    model.add(Dense(128, input_dim=input_dim, activation='relu',kernel_regularizer=regularizers.L2(0.0001)))
    model.add(Dense(64,activation='relu',kernel_regularizer=regularizers.L2(0.0001)))
    model.add(Dense(32,activation='relu',kernel_regularizer=regularizers.L2(0.0001)))
    model.add(Dense(16,activation='relu',kernel_regularizer=regularizers.L2(0.0001)))
    model.add(Dense(nb_classes, activation='softmax'))
    return model


# In[ ]:


model = get_L2_model(784, 10)
model.summary()


# inspect layer regularizers

# In[132]:


for layer in model.layers:
    print (layer.name, '-->', layer.kernel_regularizer)


# In[126]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[17]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):
    import tensorflow as tf
    from tensorflow.keras import regularizers

    # teacher solution
    def t_get_L2_model(input_dim, nb_classes):
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense
        model = Sequential()
        model.add(Dense(128, input_dim=input_dim, activation='relu',kernel_regularizer=regularizers.L2(1e-4)))
        model.add(Dense(64,activation='relu',kernel_regularizer=regularizers.L2(1e-4)))
        model.add(Dense(32,activation='relu',kernel_regularizer=regularizers.L2(1e-4)))
        model.add(Dense(16,activation='relu',kernel_regularizer=regularizers.L2(1e-4)))
        model.add(Dense(nb_classes, activation='softmax'))
        return model
    
    import numpy as np
    
    # retrieve student definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)
    s_get_L2_model = namespace['get_L2_model']

    
    msg = "testing your code with 100 random data points<br/>"
    for _ in range(10):
        input_dim = np.random.randint(5)+5
        nb_classes = np.random.randint(3)+2
        
        # get student and teacher models
        t_model = t_get_L2_model(input_dim, nb_classes)
        s_model = s_get_L2_model(input_dim, nb_classes)

        msg = ""

        # compare first model weights
        tw = [i.shape for i in t_model.get_weights()]
        sw = [i.shape for i in s_model.get_weights()]
        if tw!=sw:
            msg += f"""
            <b>incorrect model structure</b> 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            Expecting this weights <pre>{tw}</pre> <br/>
            but got <pre>{sw}</pre><br/>\n
            """
            return 0, msg
        
        
        # check all layers except last one have L2 regularizer
        t_regs = [isinstance(i.kernel_regularizer, regularizers.L2) for i in t_model.layers]
        s_regs = [isinstance(i.kernel_regularizer, regularizers.L2) for i in s_model.layers]
        
        if t_regs!=s_regs:
            t_regs_names = "<br/>".join([str(i.kernel_regularizer).replace("<", "").replace(">", "") for i in t_model.layers])
            s_regs_names = "<br/>".join([str(i.kernel_regularizer).replace("<", "").replace(">", "") for i in s_model.layers])
            msg += f"""
            <b>incorrect regularizers</b> 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            Expecting regularizers <pre>{t_regs_names}</pre> <br/>
            but got <pre>{s_regs_names}</pre><br/>\n
            """
            return 0, msg
        
        # check all regularizers hava correct param value
        t_params = [np.round(i.kernel_regularizer.get_config()['l2'],6) for i in t_model.layers if i.kernel_regularizer is not None]
        s_params = [np.round(i.kernel_regularizer.get_config()['l2'],6) for i in s_model.layers if i.kernel_regularizer is not None]
        if not np.allclose(t_params, s_params, atol=1e-6):
            t_regs_names = "<br/>".join([str(i.kernel_regularizer).replace("<", "").replace(">", "") for i in t_model.layers])
            s_regs_names = "<br/>".join([str(i.kernel_regularizer).replace("<", "").replace(">", "") for i in s_model.layers])
            msg += f"""
            <b>incorrect regularizers' parameters</b> 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            Expecting regularizers with parameters <pre>{t_params}</pre> <br/>
            but got <pre>{s_params}</pre><br/>\n
            """
            return 0, msg
        
        
        # then check output with the same set of weights
        s_model.set_weights(t_model.get_weights())
        X = np.random.random(size=(2,input_dim)).astype(np.float32)
        tout = t_model(X).numpy()
        sout = s_model(X).numpy()
        if not np.allclose(tout, sout, atol=1e-3):
            msg += f"""
            <b>incorrect model output</b> check model structure and activations, 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            With the following model weights <pre>{tw}</pre><br/>
            And the following input <pre>{X}</pre><br/>
            The expected output was <pre>{tout}</pre><br/>
            But your model output was <pre>{sout}</pre>
            """
            return 0, msg
            
        
        
    return 5, msg+'<b>correct</b>'
    
source_functions_names_02 = ['get_L2_model']
source_variables_names_02 = []


# In[11]:


## TEACHER
def get_L2_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    model = Sequential()
    model.add(Dense(128, input_dim=input_dim, activation='relu',kernel_regularizer=regularizers.L2(0.0001)))
    model.add(Dense(64,activation='relu',kernel_regularizer=regularizers.L2(0.0001)))
    model.add(Dense(32,activation='relu',kernel_regularizer=regularizers.L2(0.0001)))
    model.add(Dense(16,activation='relu',kernel_regularizer=regularizers.L2(0.0001)))
    model.add(Dense(nb_classes, activation='softmax'))
    return model


# In[ ]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[18]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L02.01", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Registra tu solución en linea**

# In[69]:


student.submit_task(namespace=globals(), task_id='T2');


# Run the following cell to train and test the model

# In[71]:


from tensorflow.keras import optimizers
model = get_L2_model(784, 10)

# or instantiate an optimizer before passing it to model.compile
sgd = optimizers.SGD(lr=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd)
model.fit(X_trainN[:500,:], y_trainOHE[:500,:], epochs=1000, batch_size=16, validation_split=0, verbose=0)

preds = model.predict(X_testN, verbose=0)
preds = np.argmax(preds,axis=1)
Accuracy = np.mean(preds == y_test)
print('Accuracy = %.2f%s'%(Accuracy*100, '%'))


# **UNGRADED TASK**: Create a graph with the histogram of the network weigths in the first hidden layer. It should look like the the following.
# 
# Compare it with the histogram obtained in the previous exercise. Is there any effect due to the regularization?

# In[73]:


## KEEPOUTPUT
from IPython.display import Image
Image("local/imgs/L21W2.png")


# In[ ]:


## TEACHER
_=plt.hist(model.get_weights()[0].flat, bins=100)


# In[72]:


plt.hist(..., bins=100)


# ## TASK 3: $L_1$+$L_2$ regularization
# 
# Create a model like on TASK 1, but use $L_1$+$L_2$ regularization to every hidden layer (in `kernel_regularizer`) with both regularization parameters equal to 0.0001. 
# 
# Use [tf.keras.regularizer.L1L2](https://www.tensorflow.org/api_docs/python/tf/keras/regularizers/L1L2)

# In[ ]:


def get_L1L2_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    from tensorflow.keras import regularizers
    model = ...
    return model


# In[135]:


## TEACHER
def get_L1L2_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    from tensorflow.keras import regularizers
    model = Sequential()
    model.add(Dense(128, input_dim=input_dim, activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
    model.add(Dense(64,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
    model.add(Dense(32,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
    model.add(Dense(16,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
    model.add(Dense(nb_classes, activation='softmax'))
    return model


# In[136]:


model = get_L1L2_model(784, 10)
model.summary()


# inspect layer regularizers

# In[137]:


for layer in model.layers:
    print (layer.name, '-->', layer.kernel_regularizer)


# In[138]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[19]:


## TEACHER DEFINEGRADER
def grader_03(functions, variables, caller_userid):
    import tensorflow as tf
    from tensorflow.keras import regularizers

    # teacher solution
    def t_get_L1L2_model(input_dim, nb_classes):
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense
        from tensorflow.keras import regularizers
        model = Sequential()
        model.add(Dense(128, input_dim=input_dim, activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
        model.add(Dense(64,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
        model.add(Dense(32,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
        model.add(Dense(16,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
        model.add(Dense(nb_classes, activation='softmax'))
        return model
    
    import numpy as np
    
    # retrieve student definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)
    s_get_L1L2_model = namespace['get_L1L2_model']

    
    msg = "testing your code with 100 random data points<br/>"
    for _ in range(10):
        input_dim = np.random.randint(5)+5
        nb_classes = np.random.randint(3)+2
        
        # get student and teacher models
        t_model = t_get_L1L2_model(input_dim, nb_classes)
        s_model = s_get_L1L2_model(input_dim, nb_classes)

        msg = ""

        # compare first model weights
        tw = [i.shape for i in t_model.get_weights()]
        sw = [i.shape for i in s_model.get_weights()]
        if tw!=sw:
            msg += f"""
            <b>incorrect model structure</b> 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            Expecting this weights <pre>{tw}</pre> <br/>
            but got <pre>{sw}</pre><br/>\n
            """
            return 0, msg
        
        
        # check all layers except last one have L2 regularizer
        t_regs = [isinstance(i.kernel_regularizer, regularizers.L1L2) for i in t_model.layers]
        s_regs = [isinstance(i.kernel_regularizer, regularizers.L1L2) for i in s_model.layers]
        
        if t_regs!=s_regs:
            t_regs_names = "<br/>".join([str(i.kernel_regularizer).replace("<", "").replace(">", "") for i in t_model.layers])
            s_regs_names = "<br/>".join([str(i.kernel_regularizer).replace("<", "").replace(">", "") for i in s_model.layers])
            msg += f"""
            <b>incorrect regularizers</b> 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            Expecting regularizers <pre>{t_regs_names}</pre> <br/>
            but got <pre>{s_regs_names}</pre><br/>\n
            """
            return 0, msg
        
        # check all regularizers hava correct params values
        t_params = [{'l2': np.round(i.kernel_regularizer.get_config()['l2'],6),
                     'l1': np.round(i.kernel_regularizer.get_config()['l1'],6)} \
                    for i in t_model.layers if i.kernel_regularizer is not None]
        
        s_params = [{'l2': np.round(i.kernel_regularizer.get_config()['l2'],6),
                     'l1': np.round(i.kernel_regularizer.get_config()['l1'],6)} \
                    for i in s_model.layers if i.kernel_regularizer is not None]
        
        if t_params!=s_params:
            t_regs_names = "<br/>".join([str(i.kernel_regularizer).replace("<", "").replace(">", "") for i in t_model.layers])
            s_regs_names = "<br/>".join([str(i.kernel_regularizer).replace("<", "").replace(">", "") for i in s_model.layers])
            msg += f"""
            <b>incorrect regularizers' parameters</b> 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            Expecting regularizers with parameters <pre>{t_params}</pre> <br/>
            but got <pre>{s_params}</pre><br/>\n
            """
            return 0, msg
        
        
        # then check output with the same set of weights
        s_model.set_weights(t_model.get_weights())
        X = np.random.random(size=(2,input_dim)).astype(np.float32)
        tout = t_model(X).numpy()
        sout = s_model(X).numpy()
        if not np.allclose(tout, sout, atol=1e-3):
            msg += f"""
            <b>incorrect model output</b> check model structure and activations, 
            for <tt>input_dim</tt>={input_dim} and <tt>nb_classes</tt>={nb_classes}<hr/>
            With the following model weights <pre>{tw}</pre><br/>
            And the following input <pre>{X}</pre><br/>
            The expected output was <pre>{tout}</pre><br/>
            But your model output was <pre>{sout}</pre>
            """
            return 0, msg
            
        
        
    return 5, msg+'<b>correct</b>'
    
source_functions_names_03 = ['get_L1L2_model']
source_variables_names_03 = []


# In[158]:


## TEACHER
def get_L1L2_model(input_dim, nb_classes):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    from tensorflow.keras import regularizers
    model = Sequential()
    model.add(Dense(128, input_dim=input_dim, activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
    model.add(Dense(64,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
    model.add(Dense(32,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
    model.add(Dense(16,activation='relu',kernel_regularizer=regularizers.L1L2(l1=1e-4, l2=1e-4)))
    model.add(Dense(nb_classes, activation='softmax'))
    return model


# In[159]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_03", source_functions_names_03, source_variables_names_03, locals())


# In[20]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L02.01", 'T3',
                  inspect.getsource(grader_03), 'grader_03',
                  source_functions_names_03, source_variables_names_03)


# **Registra tu solución en linea**

# In[163]:


student.submit_task(namespace=globals(), task_id='T3');


# Run the following cell to train and test the model

# In[164]:


from tensorflow.keras import optimizers
model = get_L1L2_model(784, 10)

# or instantiate an optimizer before passing it to model.compile
sgd = optimizers.SGD(lr=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss='categorical_crossentropy', optimizer=sgd)
model.fit(X_trainN[:500,:], y_trainOHE[:500,:], epochs=1000, batch_size=16, validation_split=0, verbose=0)

preds = model.predict(X_testN, verbose=0)
preds = np.argmax(preds,axis=1)
Accuracy = np.mean(preds == y_test)
print('Accuracy = %.2f%s'%(Accuracy*100, '%'))


# **UNGRADED TASK**: Create a graph with the histogram of the network weigths in the first hidden layer. It should look like the the following.
# 
# Compare it with the histograms obtained in the previous exercises. What is the effect of applying $L_1$ regularization?

# In[166]:


## KEEPOUTPUT
from IPython.display import Image
Image("local/imgs/L21W3.png")


# In[165]:


## TEACHER
_=plt.hist(model.get_weights()[0].flat, bins=100)


# In[ ]:


plt.hist(..., bins=100)


# Create a graph with the histogram of the network weigths in the first hidden layer. Compare it with the histograms obtained in the previous exercises. What is the effect of applying $L_1$ regularization?

# ### TASK 4: Customized loss function

# Complete the function below to implement the following loss function:
# 
# $$\mathcal{L}({\bf{\hat{y}}},{\bf{y}}) = -\frac{1}{N}\sum_{i=1}^N \sum_{j=1}^C {\bf{1}}_{y_i \in C_j} w_{j}\log p_{model}[y_i \in C_j]$$
# 
# which corresponds to a weighted version of the categorical cross entropy loss function.
# 
# Note the following observations:
# 
# - the function below **returns a function** tied to a specific set of weights. This way we can create different loss functions tied to different weights.
# - you can assume `y_pred` to be the output of a **softmax** layer. This is, that for each `y` there is a predicted probability for each class $\in [0,1]$ and summing all up to 1.
# - before using the `tf.mat.log` function, pass `y_pred` through [`tf.clip_by_value`](https://www.tensorflow.org/api_docs/python/tf/clip_by_value) to ensure any value is between `K.epsilon()` and `1-K.epsilon()`. This is to avoid extreme values close to `0` or close to `1` which might cause numerical issues.
# - both `y_pred` and `y_true` will be tensors of shape `(m,c)` with `m` being the number of data points and `c` the number of classes.
# - your answer must be accurate up to three decimal number.
# - use [`tf.reduce_mean`](https://www.tensorflow.org/api_docs/python/tf/math/reduce_mean) for the first summation, and [`tf.reduce_sum`](`https://www.tensorflow.org/api_docs/python/tf/math/reduce_sum`) for the second summation with the corresponding `axis` argument.
# 
# **HINT**: experiment and understand `tf.reduce_mean` and `tf.reduce_sum` before implementing the function

# In[187]:


from tensorflow.keras import backend as K
K.epsilon()


# In[427]:


z = np.random.randint(100, size=(3,5))
print (z)
print (tf.reduce_mean(z))
print (tf.reduce_sum(z, axis=0))


# In[ ]:





# In[ ]:


def weighted_categorical_crossentropy(weights):
    from tensorflow.keras import backend as K
            
    def loss_function(y_true, y_pred):
        # clip y_pred to prevent NaN's and Inf's
        y_pred = ...
        # compute loss
        loss = ...
        return loss
    
    return loss_function


# In[421]:


## TEACHER

def weighted_categorical_crossentropy(weights):
    from tensorflow.keras import backend as K
            
    def loss_function(y_true, y_pred):
        # clip to prevent NaN's and Inf's
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1 - K.epsilon())
        # calc
        loss = y_true * tf.math.log(y_pred) * weights
        loss = -tf.reduce_mean(tf.reduce_sum(loss,-1))
        return loss
    
    return loss_function


# manually test your code with the following cases

# In[422]:


y_pred = np.array([[0.14285714, 0.        , 0.68367347, 0.17346939],
                   [0.01020408, 0.60714286, 0.10204082, 0.28061224],
                   [0.1733871 , 0.29435484, 0.24193548, 0.29032258],
                   [0.25403226, 0.24596774, 0.19758065, 0.30241935],
                   [0.52073733, 0.10138249, 0.11981567, 0.25806452],
                   [0.47843137, 0.05882353, 0.24313725, 0.21960784]]).astype(np.float32)

y_true = np.array([[0, 1, 0, 0],
                   [0, 1, 0, 0],
                   [0, 0, 0, 1],
                   [0, 0, 0, 1],
                   [1, 0, 0, 0],
                   [1, 0, 0, 0]]).astype(np.float32)


loss = weighted_categorical_crossentropy([1,1,1,1])
print ("loss", loss(y_true, y_pred).numpy()) # this should return 3.4066
loss = weighted_categorical_crossentropy([2,3,4,5])
print ("loss", loss(y_true, y_pred).numpy()) # this should return 10.7990


# test with random data

# In[423]:


m,c = np.random.randint(5)+5,np.random.randint(3)+2
y_true = np.eye(c)[np.random.randint(c, size=m)].astype(int)
y_pred = np.abs(y_true + np.round(np.random.random(size=(m,c)),2)*2 - .5)
y_pred[0,np.argmax(y_true[0])]=0 # force some zero to check clipping
y_pred /= np.sum(y_pred,axis=1).reshape(-1,1).astype(np.float32)

w = np.round(np.random.random(size=c)*10+1,2)

print("y_true:\n", y_true)
print("y_pred:\n", y_pred)
print ("w:", w)

loss = weighted_categorical_crossentropy(w)

print ("\nloss: ", loss(y_true, y_pred).numpy())


# In[434]:


## TEACHER

# numpy version of the solution

def clip(x, epsilon=K.epsilon()):
    x = x.copy()
    x[x<epsilon] = epsilon
    x[x>(1-epsilon)] = 1-epsilon
    return x

-(w*y_true*np.log(clip(y_pred))).sum(axis=1).mean()


# In[435]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[21]:


## TEACHER DEFINEGRADER
def grader_04(functions, variables, caller_userid):
    import tensorflow as tf
    
    def t_weighted_categorical_crossentropy(weights):
        from tensorflow.keras import backend as K

        def loss_function(y_true, y_pred):
            # clip to prevent NaN's and Inf's
            y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1 - K.epsilon())
            # calc
            loss = y_true * tf.math.log(y_pred) * weights
            loss = -tf.reduce_mean(tf.reduce_sum(loss,-1))
            return loss

        return loss_function
    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_weighted_categorical_crossentropy = namespace['weighted_categorical_crossentropy']

    msg = "testing your code with 100 random data points<br/>"
    for _ in range(10):
        m,c = np.random.randint(5)+5,np.random.randint(4)+3
        y_true = np.eye(c)[np.random.randint(c, size=m)].astype(int)
        y_pred = np.abs(y_true + np.round(np.random.random(size=(m,c)),2)*2 - .5)
        y_pred[0,np.argmax(y_true[0])]=0 # force some zero to check clipping
        y_pred /= np.sum(y_pred,axis=1).reshape(-1,1).astype(np.float32)

        w = np.round(np.random.random(size=c)*10+1,2)
        msg = ""

        # check first model weights
        tw = t_weighted_categorical_crossentropy(w)(y_true, y_pred)
        sw = s_weighted_categorical_crossentropy(w)(y_true, y_pred)
        
        if not np.allclose(tw, sw, atol=1e-3):
            msg += f"""
            <b>incorrect response</b> for:<br/>
            <tt><b>y_true</b></tt> <pre>{y_true}</pre>
            <tt><b>y_pred</b></tt> <pre>{y_pred}</pre>
            <tt><b>weights</b></tt> <pre>{w}</pre>
            <hr/>
            The expected loss was <tt>{tw}</tt> <br/>
            but got <tt>{sw}</tt><br/>\n
            """
            return 0, msg
        
    return 5, msg+'<b>correct</b>'
    
source_functions_names_04 = ['weighted_categorical_crossentropy']
source_variables_names_04 = []


# In[458]:


## TEACHER

def weighted_categorical_crossentropy(weights):
    from tensorflow.keras import backend as K
            
    def loss_function(y_true, y_pred):
        # clip to prevent NaN's and Inf's
        y_pred = tf.clip_by_value(y_pred, K.epsilon(), 1 - K.epsilon())
        # calc
        loss = y_true * tf.math.log(y_pred) * weights
        loss = -tf.reduce_mean(tf.reduce_sum(loss,-1))
        return loss
    
    return loss_function


# In[442]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_04", source_functions_names_04, source_variables_names_04, locals())


# In[23]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L02.01", 'T4',
                  inspect.getsource(grader_04), 'grader_04',
                  source_functions_names_04, source_variables_names_04)


# **Registra tu solución en linea**

# In[446]:


student.submit_task(namespace=globals(), task_id='T4');


# In[ ]:





# **UNGRADED TASK**
# 
# **Test your loss function in model**. Use the weighted categorical cross entropy function to train the MLP model on the Fashion MNIST dataset with 2 hidden layers of 64 and 32 neurons respectively. Use the two sets of weights below. Evaluate the model with the test dataset and plot the confusion matrix. 
# 
# Your should get confusion matrices such as the ones below. Left is with `weights0`, center with `weights1` and right with `weights2`. Observe what classes improve their accuracy based on the weights.

# In[486]:


Image("local/imgs/L2.1_W.png")


# In[483]:


weights0 = np.array([1,1,1,1,1,1,1,1,1,1])
weights1 = np.array([1,1,1,1,1,1,4,1,1,1])
weights2 = np.array([1.5,1,1,1,1,1,4,1,1,1])


# In[448]:


def confusion_matrix(y_true, y_pred):
    from sklearn.metrics import confusion_matrix
    objects = ('Ankle Boot', 'Bag', 'Sneaker', 'Shirt', 'Sandal', 'Coat', 'Dress', 'Pullover', 'Trouser', 'T-shirt/top')
    cm = confusion_matrix(y_true, y_pred)
    cm = cm/np.sum(cm,axis=1)
    cmap = plt.cm.Blues
    tick_marks = np.arange(nb_classes)
    fig, ax = plt.subplots(figsize=(10,10))
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = ax.text(j, i, np.around(cm[i, j],decimals=2),
                           ha="center", va="center", color="w")
    plt.title('Normalized confusion matrix')
    fig.colorbar(im)
    plt.xticks(tick_marks, objects, rotation=45)
    plt.yticks(tick_marks, objects);


# In[ ]:





# In[ ]:





# In[480]:


## TEACHER
def getfit_model(w):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    model = Sequential()
    model.add(Dense(64, input_dim=input_dim, activation='relu'))
    model.add(Dense(32,activation='relu'))
    model.add(Dense(nb_classes, activation='softmax'))

    # or instantiate an optimizer before passing it to model.compile
    sgd = optimizers.SGD(lr=0.01, decay=1e-6, momentum=0.9, nesterov=True)
    loss = weighted_categorical_crossentropy(w)
    model.compile(loss=loss, optimizer=sgd)
    model.fit(X_trainN, y_trainOHE, epochs=10, batch_size=16, validation_split=0.1, verbose=2)
    return model


# In[484]:


## TEACHER
model = getfit_model(weights0)
preds = model.predict(X_testN, verbose=0)
preds = np.argmax(preds,axis=1)
Accuracy = np.mean(preds == y_test)
print('Accuracy = %.2f%s'%(Accuracy*100, '%'))
confusion_matrix(y_test, preds)


# In[489]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[ ]:




