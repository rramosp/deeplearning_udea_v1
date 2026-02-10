#!/usr/bin/env python
# coding: utf-8

# # LAB 2.4 - Model instrumentation

# In[170]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); init.get_weblink() 


# In[219]:


from local.lib.rlxmoocapi import submit, session
import inspect
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L02.04", varname="student");


# In[ ]:





# In[3]:


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow import keras
from IPython.display import Image
import pandas as pd

get_ipython().run_line_magic('matplotlib', 'inline')


# In[ ]:





# ### LAB SUMMARY
# 
# 
# In this lab you will be implementing Tensorflow Callbacks that will be invoked at different stages when a model gets trained.
# 
# Read carefully the following tutorial: [https://www.tensorflow.org/guide/keras/custom_callback](https://www.tensorflow.org/guide/keras/custom_callback)
# 
# 
# ### load sample MNIST data as customary

# In[4]:


mnist = pd.read_csv("local/data/mnist1.5k.csv.gz", compression="gzip", header=None).values
X=mnist[:,1:785]/255.
y=mnist[:,0]
print("dimension de las imagenes y las clases", X.shape, y.shape)


# In[253]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2)
X_train = X_train.astype(np.float32)
X_test  = X_test.astype(np.float32)
y_train_oh = np.eye(10)[y_train]
y_test_oh  = np.eye(10)[y_test]
print(X_train.shape, y_train_oh.shape)


# In[231]:


from tensorflow.keras import Sequential, Model
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import Callback


# ### A basic multi layered dense model
# 
# observe that the function allows us to parametrize the number of hidden layers and their activation function
# 

# In[7]:


def get_model(input_dim=784, output_dim=10, num_hidden_layers=6, hidden_size=10, activation="relu"):

    model = Sequential()
    model.add(Dense(hidden_size, activation=activation, input_dim=input_dim, name="Layer_%02d_Input"%(0)))
    
    for i in range(num_hidden_layers):
        model.add(Dense(hidden_size, activation=activation, name="Layer_%02d_Hidden"%(i+1)))
   
    model.add(Dense(output_dim, activation="softmax", name="Layer_%02d_Output"%(num_hidden_layers+1)))
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return model


# ## TASK 1: Weights monitoring callback
# 
# Create a callback that:
# 
# - when each epoch ends, retrieves the weights of the layer with name `self.layer_name`.
# - gets is kernels weights.
# - computes the mean and standard deviation of those weights.
# - appends them to `self.mean_per_epoch` and `self.std_per_epoch`
# 
# When used with a model, at the end of any training it will contain a list of weights means and another list of weights stds, both with one element per each epoch. With this we can monitor how the weights in a specific layer progress over the training process. Tensorboard offers a similar functionality, but the goal with this task is to get acquainted with the callback mechanism.

# In[ ]:


def LayerWeightsCallback(layer_name):
    class LayerWeightsCallback_class(Callback):

        def __init__(self, layer_name):
            super().__init__()
            self.mean_per_epoch = []
            self.std_per_epoch = []
            self.layer_name = layer_name

        def on_epoch_end(self, epoch, logs=None):
            w = ... # get the weights from layer_name in self.model
            ... # append to self.mean_per_epoch the weights mean 
            ... # append to self.std_per_epoch the weights std 
    
    return LayerWeightsCallback_class(layer_name)


# In[232]:


## TEACHER

def LayerWeightsCallback(layer_name):
    class LayerWeightsCallback_class(Callback):

        def __init__(self, layer_name):
            super().__init__()
            self.mean_per_epoch = []
            self.std_per_epoch = []
            self.layer_name = layer_name

        def on_epoch_end(self, epoch, logs=None):
            w = self.model.get_layer(self.layer_name).get_weights()[0]
            self.mean_per_epoch.append(np.mean(w))
            self.std_per_epoch.append(np.std(w))
    
    return LayerWeightsCallback_class(layer_name)


# manually test your code with the following cell. Your callback should report the weights mean and std doubling at every epoch, just with the same values as they are being computed within the for loop. The loop simulates training epochs.

# In[346]:


model = get_model(input_dim=2, output_dim=3, num_hidden_layers=1, hidden_size=2, activation="sigmoid")
layer_names = [i.name for i in model.layers if not "Input" in i.name]
layer = model.get_layer(np.random.choice(layer_names))

cb = LayerWeightsCallback(layer.name)
cb.model = model

m, s, wh = [], [], []
for epoch in range(3):
    w = layer.get_weights()[0]
    wh.append(w)
    print ("epoch", epoch, "weights mean/std", np.mean(w),np.std(w))
    cb.on_epoch_end(epoch)    
    layer.set_weights([i*2 for i in layer.get_weights()])    
    
print ("\nweight mean at each epoch", cb.mean_per_epoch)
print ("weight std  at each epoch", cb.std_per_epoch)


# Now you can use your class to keep track of weights while training. We choose to keep track of weights with your callback for all the layers. 
# 
# Observe how we plot the weights progress with the data gathered by your callback. What interpretation can you give to the plots?

# In[432]:


model = get_model(num_hidden_layers=3, activation="sigmoid")
cbs = [LayerWeightsCallback(i.name) for i in model.layers]
model.fit(X_train, y_train_oh, epochs=100, batch_size=8, 
          validation_data=(X_test, y_test_oh), callbacks=cbs)


# In[433]:


## KEEPOUTPUT
def plot_epochs(cbset, title=""):
    cm = plt.cm.Blues
    plt.figure(figsize=(12,3))
    plt.subplot(121)
    for i,cb in enumerate(cbset):
        plt.plot(cb.mean_per_epoch, label=cb.layer_name, color=cm(int(255*(i+1)/(len(cbset)))))
        plt.xlabel("epochs"); plt.grid(); plt.title(title+" mean")
    plt.subplot(122)
    for i,cb in enumerate(cbset):
        plt.plot(cb.std_per_epoch, label=cb.layer_name, color=cm(int(255*(i+1)/(len(cbset)))))
        plt.xlabel("epochs"); plt.grid(); plt.title(title+" std")
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    
plot_epochs(cbs, "WEIGHTS")


# In[179]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[239]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):
    from tensorflow.keras import Sequential, Model
    from tensorflow.keras.layers import Dense, Input
    import tensorflow as tf
    from tensorflow.keras.callbacks import Callback
    import numpy as np
    
    def get_model_summary(model):
        stringlist = []
        model.summary(print_fn=lambda x: stringlist.append(x))
        short_model_summary = "\n".join(stringlist)
        return short_model_summary
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_LayerWeightsCallback = namespace['LayerWeightsCallback']

    def get_model(input_dim=784, output_dim=10, num_hidden_layers=6, hidden_size=10, activation="relu"):

        model = Sequential()
        model.add(Dense(hidden_size, activation=activation, input_dim=input_dim, name="Layer_%02d_Input"%(0)))

        for i in range(num_hidden_layers):
            model.add(Dense(hidden_size, activation=activation, name="Layer_%02d_Hidden"%(i+1)))

        model.add(Dense(output_dim, activation="softmax", name="Layer_%02d_Output"%(num_hidden_layers+1)))
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

        return model    
    
    msg = ""
    
    
    for _ in range(10):
        model = get_model(input_dim=2, output_dim=3, num_hidden_layers=1, hidden_size=2, activation="sigmoid")
        model_summary = get_model_summary(model) 
        layer_names = [i.name for i in model.layers if not "Input" in i.name]
        layer = model.get_layer(np.random.choice(layer_names))
        
        cb = s_LayerWeightsCallback(layer.name)
        cb.model = model
        m, s, wh = [], [], []
        n_epochs = np.random.randint(3)+2
        for epoch in range(n_epochs):
            w = layer.get_weights()[0]
            wh.append(w)
            m.append(np.mean(w))
            s.append(np.std(w))
            cb.on_epoch_end(epoch)
            layer.set_weights([i*(np.random.random()*5+0.5) for i in layer.get_weights()])          
            
        if not np.allclose(m, cb.mean_per_epoch, atol=1e-3) or           not np.allclose(s, cb.std_per_epoch, atol=1e-3):
            msg += f"""
            <b>incorrect result</b> for model<pre>{model_summary}</pre>
            on layer <tt>{layer.name}</tt> and kernel weights in each epoch:<br/>
            """
            for i,w in enumerate(wh):
                msg += f"<b>epoch {i}</b><pre>{w}</pre>"
                
            msg += f"""
                <hr/>
                Expected mean per epoch: <tt>{m}</tt><br/>
                Expected std per epoch: <tt>{s}</tt>
                <hr/>
                But obtained mean per epoch: <tt>{cb.mean_per_epoch}</tt><br/>
                And obtained std per epoch: <tt>{cb.std_per_epoch}</tt>
            """
            return 0, msg
            
    return 5, msg+'<b>correct</b>'
    
source_functions_names_01 = ['LayerWeightsCallback']
source_variables_names_01 = []


# In[245]:


## TEACHER

def LayerWeightsCallback(layer_name):
    class LayerWeightsCallback_class(Callback):

        def __init__(self, layer_name):
            super().__init__()
            self.mean_per_epoch = []
            self.std_per_epoch = []
            self.layer_name = layer_name

        def on_epoch_end(self, epoch, logs=None):
            w = self.model.get_layer(self.layer_name).get_weights()[0]
            self.mean_per_epoch.append(np.mean(w))
            self.std_per_epoch.append(np.std(w))
    
    return LayerWeightsCallback_class(layer_name)


# In[246]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[243]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L02.04", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# **Registra tu solución en linea**

# In[247]:


student.submit_task(namespace=globals(), task_id='T1');


# ## TASK 2: Activations monitoring callback
# 

# observe how, given a model and a certain input, we can get the activations at different layers in a very straight forward manner. If we do this before training (`.fit`) it is also ok, the model will simply use the initial random weights.

# In[434]:


model = get_model(num_hidden_layers=3, activation="sigmoid")
model.summary()


# In[435]:


activations_layer_0 = model.layers[0](X_train)
activations_layer_1 = model.layers[1](activations_layer_0)
activations_layer_0.shape, activations_layer_1.shape


# Create a callback that:
# 
# - when each epoch ends, feeds `self.X` into the model and retrieves the activations at the output of layer with name `self.layer_name`.
# - computes the mean and standard deviation of those activations.
# - appends them to `self.mean_per_epoch` and `self.std_per_epoch`
# 
# When used with a model, at the end of any training it will contain a list of activations means and another list of activation stds, both with one element per each epoch. With this we can monitor how the activation in a specific layer progress over the training process. Tensorboard offers a similar functionality, but the goal with this task is to get acquainted with the callback mechanism.

# In[ ]:


def TrainValActivationsCallback(layer_name, X):
    class TrainValActivationsCallback_class(Callback):

        def __init__(self, layer_name, X):
            super().__init__()
            self.mean_per_epoch = []
            self.std_per_epoch = []
            self.layer_name = layer_name
            self.X = X

        def on_epoch_end(self, epoch, logs=None):
            a = ... # feed self.X into self.model and get the activations at layer_name
            ... # append to self.mean_per_epoch the activations mean 
            ... # append to self.std_per_epoch the activations std 
    
    return TrainValActivationsCallback_class(layer_name, X)


# In[310]:


## TEACHER

def TrainValActivationsCallback(layer_name, X):
    class TrainValActivationsCallback_class(Callback):

        def __init__(self, layer_name, X):
            super().__init__()
            self.mean_per_epoch = []
            self.std_per_epoch = []
            self.layer_name = layer_name
            self.X = X

        def on_epoch_end(self, epoch, logs=None):
            def apply_layer():
                x = self.X
                for i in self.model.layers:
                    x = i(x)
                    if i.name == self.layer_name:
                        break
                return x
            
            a = apply_layer()
            self.mean_per_epoch.append(np.mean(a))
            self.std_per_epoch.append(np.std(a))
    
    return TrainValActivationsCallback_class(layer_name, X)


# test your code with the following cell. Observe that
# 
# - we create a small input dataset and model
# - invoke your callback implementation
# - your callback must contain two lists: `mean_per_epoch` and `std_per_epoch` with one single value each
# - you can check that single value with our computation. We do this computation in two different ways (1) by using explicitly the model layers; and (2) by using matrix multiplication with layers weights (`linear activation`== `no activation`)

# In[341]:


X_in = np.random.random(size=(5,2)).astype(np.float32)
print ("input data\n", X_in)
model = get_model(input_dim=2, output_dim=3, num_hidden_layers=2, hidden_size=2, activation="linear")
layer_name = 'Layer_02_Hidden'
layer = model.get_layer(layer_name)

cb = TrainValActivationsCallback(layer.name, X_in)
cb.model = model
cb.on_epoch_end(epoch)    
    
print ("\nactivations at", layer_name)
print ("\nactivation mean/std with your callback", cb.mean_per_epoch, cb.std_per_epoch)

l0,l1,l2,l3 = model.layers
a = l2(l1(l0(X_in))).numpy() 
print ("using model layer functions            ", a.mean(), a.std())

a = X_in.dot(l0.get_weights()[0]).dot(l1.get_weights()[0]).dot(l2.get_weights()[0])
print ("manual matrix mult linear activation   ", a.mean(), a.std())


# In[ ]:





# Now you can use your class to keep track of activations while training. We choose to keep track of activations with your callback for all the layers. 
# 
# Observe how we plot the activations progress with the data gathered by your callback. What interpretation can you give to the plots?
# 
# In this case, we are creating a callback for each layer for train and for test data. If activations are similar in both train and test it may mean that the train/test splits are being treated similarly by the model.

# In[428]:


model = get_model(num_hidden_layers=3, activation="sigmoid")
cbs_train = [TrainValActivationsCallback(i.name, X_train) for i in model.layers]
cbs_test  = [TrainValActivationsCallback(i.name, X_test) for i in model.layers]
model.fit(X_train, y_train_oh, epochs=100, batch_size=32, 
          validation_data=(X_test, y_test_oh), callbacks=cbs_train+cbs_test)


# In[429]:


## KEEPOUTPUT
plot_epochs(cbs_train, "ACTIVATIONS TRAIN")


# In[431]:


## KEEPOUTPUT
plot_epochs(cbs_test, "ACTIVATIONS TEST")


# In[417]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[418]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):
    from tensorflow.keras import Sequential, Model
    from tensorflow.keras.layers import Dense, Input
    import tensorflow as tf
    from tensorflow.keras.callbacks import Callback
    import numpy as np
    
    def get_model_summary(model):
        stringlist = []
        model.summary(print_fn=lambda x: stringlist.append(x))
        short_model_summary = "\n".join(stringlist)
        return short_model_summary
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_TrainValActivationsCallback = namespace['TrainValActivationsCallback']

    def get_model(input_dim=784, output_dim=10, num_hidden_layers=6, hidden_size=10, activation="relu"):

        model = Sequential()
        model.add(Dense(hidden_size, activation=activation, input_dim=input_dim, name="Layer_%02d_Input"%(0)))

        for i in range(num_hidden_layers):
            model.add(Dense(hidden_size, activation=activation, name="Layer_%02d_Hidden"%(i+1)))

        model.add(Dense(output_dim, activation=activation, name="Layer_%02d_Output"%(num_hidden_layers+1)))

        return model    
    

    def t_TrainValActivationsCallback(layer_name, X):
        class TrainValActivationsCallback_class(Callback):

            def __init__(self, layer_name, X):
                super().__init__()
                self.mean_per_epoch = []
                self.std_per_epoch = []
                self.layer_name = layer_name
                self.X = X

            def on_epoch_end(self, epoch, logs=None):
                def apply_layer():
                    x = self.X
                    for i in self.model.layers:
                        x = i(x)
                        if i.name == self.layer_name:
                            break
                    return x

                a = apply_layer()
                self.mean_per_epoch.append(np.mean(a))
                self.std_per_epoch.append(np.std(a))

        return TrainValActivationsCallback_class(layer_name, X)    
    
    msg = ""
    
    
    for _ in range(10):
        X_in = np.random.random(size=(5,2)).astype(np.float32)
        model = get_model(input_dim=2, output_dim=3, num_hidden_layers=1, hidden_size=2, activation="sigmoid")
        model_summary = get_model_summary(model) 
        layer_names = [i.name for i in model.layers if not "Input" in i.name]
        layer = model.get_layer(np.random.choice(layer_names))
        
        s_cb = s_TrainValActivationsCallback(layer.name, X_in)
        s_cb.model = model
        t_cb = t_TrainValActivationsCallback(layer.name, X_in)
        t_cb.model = model
        
        m, s, wh = [], [], []
        n_epochs = np.random.randint(3)+2
        for epoch in range(n_epochs):
            wh.append("<br/>".join(
                [i.name +":<br/> "+ "<br/>&nbsp;&nbsp;&nbsp; ".join([str(j) for j in i.get_weights()]) for i in model.layers]))
            t_cb.on_epoch_end(epoch)
            s_cb.on_epoch_end(epoch)
            for l in model.layers:
                l.set_weights([i*(np.random.random()*5+0.5) for i in l.get_weights()])          
            
        if not np.allclose(t_cb.mean_per_epoch, s_cb.mean_per_epoch, atol=1e-3) or           not np.allclose(t_cb.std_per_epoch, s_cb.std_per_epoch, atol=1e-3):
            msg += f"""
            <b>incorrect result</b> for model<pre>{model_summary}</pre>
            with <tt>sigmoid</tt> activation and with input <pre>{X_in}</pre>
            <br/><br/>Seeking activations at layer <tt>{layer.name}</tt> and weights in each epoch:<br/>
            """
            for i,w in enumerate(wh):
                msg += f"<b>epoch {i}</b><pre>{w}</pre><br/>"
                
            msg += f"""
                <hr/>
                Expected mean per epoch: <tt>{t_cb.mean_per_epoch}</tt><br/>
                Expected std per epoch: <tt>{t_cb.mean_per_epoch}</tt>
                <hr/>
                But obtained mean per epoch: <tt>{s_cb.mean_per_epoch}</tt><br/>
                And obtained std per epoch: <tt>{s_cb.std_per_epoch}</tt>
            """
            return 0, msg
            
    return 5, msg+'<b>correct</b>'
    
source_functions_names_02 = ['TrainValActivationsCallback']
source_variables_names_02 = []


# In[419]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[439]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L02.04", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Registra tu solución en linea**

# In[440]:


student.submit_task(namespace=globals(), task_id='T2');


# In[442]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[ ]:




