#!/usr/bin/env python
# coding: utf-8

# # LAB 3.1 - TF model subclassing

# In[1]:


#!wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py
import init; init.init(force_download=False); 


# In[228]:


from local.lib.rlxmoocapi import submit, session
import inspect
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L03.01", varname="student");


# In[3]:


import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import tensorflow as tf
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
get_ipython().run_line_magic('load_ext', 'tensorboard')

from sklearn.datasets import *
from local.lib import mlutils
tf.__version__


# 
# 
# **A multilayer perceptron**
# 
# assuming $n$ layers, the output at layer $i$
# 
# $$\mathbf{a}_i = \text{activation}(\mathbf{a}_{i-1} \cdot \mathbf{W}_i + \mathbf{b}_i)$$
# 
# at the first layer
# 
# $$\mathbf{a}_0 = \text{activation}(\mathbf{X} \cdot \mathbf{W}_0 + \mathbf{b}_0)$$
# 
# and the layer prediction is the output of the last layer:
# 
# $$\hat{\mathbf{y}} = \mathbf{a}_{n-1}$$ 
# 
# with $\text{activation}$ being an activation function, such as $\text{sigmoid}(z) = \frac{1}{1+e^{-z}}$, $\text{tanh}$, $\text{ReLU}$, etc.
# 
# 
# **Cost (with regularization)**
# 
# 
# $$J(\mathbf{b}_1, b_2, \mathbf{W}_1, \mathbf{W}_2) = \frac{1}{m}\sum_{i=0}^{m-1} (\hat{y}-y)^2 + \lambda \sum_{i=0}^{n-1} \bigg[ \| \mathbf{b}_i\|^2 + \|\mathbf{W}_i\|^2 \bigg]$$
# 
# 
# $\lambda$ regulates the participation of the regularization terms. Given a vector or matrix $\mathbf{T}$, its squared norm is denoted by $||\mathbf{T}||^2 \in \mathbb{R}$ and it's computed by squaring all its elements and summing them all up. 
# 

# ## TASK 1: Model `build` 
# 
# Observe the class template below which is used to build a multilayer perceptron with a specific number of layers. In the constructor.
# 
# - `neurons` must be a list of integers specifying the number of neurons of each hidden layer and the output layer.
# - `activations` must be a list of strings specifying  the activations of the neurons of each layer.
# 
# Both `neurons` and `activations` must have the same number of elements. Observe how in the class constructor (`__init__`) we check for this and transform the list of activation strings to actual TF funcions.
# 
# **YOU MUST** complete the `build` method in the class below so that `self.W` and `self.b` contain a list of tensors with randomly initialized weights for each layer. Create the weights by calling the `self.add_weights` function for each layer, both for the weights (add them to list `self.W`) and the biases (add them to list `b`). Call `self.add_weights` with parameters `initializer='random_normal', trainable=True, dtype=tf.float32`.
# 
# Note that the shape of the first layer weights are not known until the `build` method is called which is when the `input_shape` for the input data is known. For instance, the following invokations
# 
# 
#     >> mlp = MLP_class(neurons=[10,5,1], activations=["tanh","tanh", "sigmoid"])
#     >> mlp.build([None, 2])
#     >> print ("W shapes", [i.shape for i in mlp.W])
#     
# should produce the following output
#     
#     W shapes [TensorShape([2, 10]), TensorShape([10, 5]), TensorShape([5, 1])]
#     b shapes [TensorShape([10]), TensorShape([5]), TensorShape([1])]

# In[8]:


def MLP(neurons, activations, reg=0.):

    from tensorflow.keras import Model
    from tensorflow.keras.activations import relu, sigmoid, tanh, linear
    import numpy as np
    import tensorflow as tf    

    class MLP_class(Model):
        def __init__(self, neurons, activations, reg=0.):
            super().__init__()
            self.activation_map = {"linear": linear, "relu": relu, "tanh":tanh, "sigmoid": sigmoid}
            
            assert len(neurons)==len(activations),                         "must have the same number of neurons and activations"
                
            assert np.alltrue([i in self.activation_map.keys() for i in activations]),                                 "activation string not recognized"
            
            self.neurons = neurons
            self.reg = reg
            self.activations = [self.activation_map[i] for i in activations]

            super().__init__()

        def build(self, input_shape):
            self.W = []
            self.b = []

            ... # YOUR CODE HERE

            
    return MLP_class(neurons, activations, reg)


# test manually your code

# In[5]:


mlp = MLP(neurons=[10,5,1], activations=["tanh","tanh", "sigmoid"])
mlp.build([None, 2])
print ("W shapes", [i.shape for i in mlp.W])
print ("b shapes", [i.shape for i in mlp.b])


# In[198]:


## TEACHER
def MLP(neurons, activations, reg=0.):
    
    from tensorflow.keras import Model
    from tensorflow.keras.activations import relu, sigmoid, tanh, linear
    import tensorflow as tf    
    import numpy as np
    
    class MLP_class(Model):

        def __init__(self, neurons, activations, reg=0.):
            super().__init__()
            self.activation_map = {"linear": linear, "relu": relu, "tanh":tanh, "sigmoid": sigmoid}
            
            assert len(neurons)==len(activations),                         "must have the same number of neurons and activations"
                
            assert np.alltrue([i in self.activation_map.keys() for i in activations]),                                 "activation string not recognized"
            
            self.neurons = neurons
            self.reg = reg

            self.activations = [self.activation_map[i] for i in activations]

            super().__init__()

        def build(self, input_shape):

            self.W = []
            self.b = []

            last_n = input_shape[-1]
            for n in self.neurons:

                w = self.add_weight(shape=(last_n, n), initializer='random_normal', 
                                    trainable=True, dtype=tf.float32)
                b = self.add_weight(shape=(n, ), 
                                    initializer='random_normal', trainable=True, dtype=tf.float32)        

                self.W.append(w)
                self.b.append(b)
                last_n = n

        @tf.function
        def call(self, X):
            s = X
            for w,b,a in zip(self.W, self.b, self.activations):
                s = a(tf.matmul(s, w)+b)
            return s

        @tf.function
        def loss(self, y_true, y_pred):
            return tf.reduce_mean( (y_true-y_pred)**2 )                    + self.reg*tf.reduce_sum([tf.reduce_mean(i**2) for i in self.W+self.b])
        
    return MLP_class(neurons, activations, reg)


# In[6]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[14]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):
    import tensorflow as tf    
    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_MLP = namespace['MLP']

    msg = "testing your code with 100 random calls<br/>"
    
    for _ in range(10):
        
        neurons = list(np.random.randint(10, size=np.random.randint(4)+2)+2)
        activations = list(np.r_[["tanh", "relu", "linear", "sigmoid"]][np.random.randint(4, size=len(neurons))])
        input_shape = np.random.randint(5)+2
        
        mlp = s_MLP(neurons=neurons, activations=activations)
        mlp.build([None, input_shape])
        
        n = [input_shape] + neurons        
        W_expected = [[n[i], n[i+1]] for i in range(len(n)-1)]
        W_found    = [i.numpy().shape for i in mlp.W]
        
        b_expected = [(i,) for i in neurons]
        b_found    = [i.numpy().shape for i in mlp.b]
        
        if not np.alltrue(['numpy' in dir(i) for i in mlp.W]):
            msg += f"""
                calling with <tt>neurons = {neurons}</tt> and <tt>input_shape = {input_shape}</tt>
                <p/><b>ERROR</b>: <tt>self.W</tt> and <tt>self.b</tt> must be Tensors
            """
            return 0, msg
            
        if len(W_expected)!=len(W_found) or not np.allclose(W_expected, W_found):
            msg += f"""
            calling with <tt>neurons = {neurons}</tt> and <tt>input_shape = {input_shape}</tt>
            <p/><b>ERROR</b>: <tt>self.W</tt> has an incorrect shape. Expected was 
            <pre>{W_expected}</pre>
            but got
            <pre>{W_found}</pre>
            """
            return 0, msg
            
        if len(b_expected)!=len(b_found) or not np.allclose(b_expected, b_found):
            msg += f"""
            calling with <tt>neurons = {neurons}</tt> and <tt>input_shape = {input_shape}</tt>
            <p/><b>ERROR</b>: <tt>self.W</tt> has an incorrect shape. Expected was 
            <pre>{b_expected}</pre>
            but got
            <pre>{b_found}</pre>
            """
            return 0, msg
                    
    return 5, msg+'<b>correct</b>'
    
source_functions_names_01 = ['MLP']
source_variables_names_01 = []


# In[15]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[16]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L03.01", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# **Registra tu solución en linea**

# In[17]:


student.submit_task(namespace=globals(), task_id='T1');


# ## Task 2: Model `call` 
# 
# Complete the `call` method below so that it computes the output of the configured MLP with the input `X` as
# 
# $$\hat{\mathbf{y}} = \mathbf{a}_{n-1}$$ 
# 
# as described above. Use `self.W`, `self.b` and `self.activations` as constructed previously on the `build` and `__init__` methods.

# In[44]:


def MLP2(neurons, activations, reg=0.):
    
    from tensorflow.keras import Model
    from tensorflow.keras.activations import relu, sigmoid, tanh, linear   

    class MLP_class(Model):
        def __init__(self, neurons, activations, reg=0.):
            super().__init__()
            self.activation_map = {"linear": linear, "relu": relu, "tanh":tanh, "sigmoid": sigmoid}
            
            assert len(neurons)==len(activations),                         "must have the same number of neurons and activations"
                
            assert np.alltrue([i in self.activation_map.keys() for i in activations]),                                 "activation string not recognized"
            
            self.neurons = neurons
            self.reg = reg
            self.activations = [self.activation_map[i] for i in activations]

            super().__init__()

        def build(self, input_shape):
            self.W = []
            self.b = []

            ... # YOUR CODE HERE (copy from previous task )
            
        @tf.function
        def call(self, X):
            a = ... # YOUR CODE HERE
            return s
        
    return MLP_class(neurons, activations, reg)


# test manually your code, the following two cells must return the same value everytime you execute them. Observe your MLP will initialize to different random weights each time.

# In[142]:


X = np.random.random(size=(4,2))
neurons = [3,2]
mlp = MLP2(neurons=[3,2], activations=["linear", "sigmoid"])
mlp(X)


# In[143]:


sigm = lambda x: 1/(1+np.exp(-x))
W = [i.numpy() for i in mlp.W]
b = [i.numpy() for i in mlp.b]
sigm((X.dot(W[0])+b[0]).dot(W[1])+b[1])


# In[114]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[144]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
    import tensorflow as tf    
    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_MLP = namespace['MLP2']

    msg = "testing your code with 100 random calls<br/>"
    
    for _ in range(10):
        
        neurons = list(np.random.randint(10, size=np.random.randint(4)+2)+2)
        activations = ["linear"]*(len(neurons)-1) + ["sigmoid"]
        input_shape = np.random.randint(3)+2

        mlp = s_MLP(neurons=neurons, activations=activations)
        X = np.random.random(size=[10, input_shape])*10-5
        s_output = mlp(X).numpy()

        o = X
        sigm = lambda x: 1/(1+np.exp(-x))
        for a,W,b in zip(activations, mlp.W, mlp.b):
            o = o.dot(W.numpy())+b.numpy()
        t_output = sigm(o)
                    
        if len(t_output)!=len(s_output) or not np.allclose(t_output, s_output, atol=1e-3):
            W = [i.numpy() for i in mlp.W]
            b = [i.numpy() for i in mlp.b]
            msg += f"""
            calling with <tt>neurons = {neurons}</tt>, <tt>input_shape = {input_shape}</tt>
            anb <tt>activations = {activations}</tt>
            <p/><b>ERROR</b>: with inputs <pre>{X}</pre>
            weights <pre>{W}</pre> and biases <pre>{b}</pre>
            <p/>
            expected output <pre>{t_output}</pre>
            but got <pre>{s_output}</pre>
            """
            return 0, msg
                                
    return 5, msg+'<b>correct</b>'

source_functions_names_02 = ['MLP2']
source_variables_names_02 = []


# In[145]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[147]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L03.01", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Registra tu solución en linea**

# In[148]:


student.submit_task(namespace=globals(), task_id='T2');


# In[ ]:





# ## Task 3: Loss function
# 
# Complete the `loss` method below so that it computes the loss of the `MLP` given predictions `y_pred` (as the output of the network) and desired output `y_true`.
# 
# $$J(\mathbf{b}_1, b_2, \mathbf{W}_1, \mathbf{W}_2) = \frac{1}{m}\sum_{i=0}^{m-1} (\hat{y}-y)^2 + \lambda \sum_{i=0}^{n-1} \bigg[ \| \mathbf{b}_i\|^2_{mean} + \|\mathbf{W}_i\|^2_{mean} \bigg]$$
# 
# 
# observe the regularization term $\lambda$ which is stored as `self.reg` in your class.
# 
# For any weight or bias $\mathbf{k}$, the expression $\| \mathbf{k}\|^2_{mean}$ is the mean of all its elements squared.

# In[44]:


def MLP3(neurons, activations, reg=0.):
    
    from tensorflow.keras import Model
    from tensorflow.keras.activations import relu, sigmoid, tanh, linear   

    class MLP_class(Model):
        def __init__(self, neurons, activations, reg=0.):
            super().__init__()
            self.activation_map = {"linear": linear, "relu": relu, "tanh":tanh, "sigmoid": sigmoid}
            
            assert len(neurons)==len(activations),                         "must have the same number of neurons and activations"
                
            assert np.alltrue([i in self.activation_map.keys() for i in activations]),                                 "activation string not recognized"
            
            self.neurons = neurons
            self.reg = reg
            self.activations = [self.activation_map[i] for i in activations]

            super().__init__()

        def build(self, input_shape):
            self.W = []
            self.b = []

            ... # YOUR CODE HERE (copy from previous task)
            
        @tf.function
        def call(self, X):
            a = ... # YOUR CODE HERE (copy from previous task)
            return s

        
        @tf.function
        def loss(self, y_true, y_pred):
            r = ... # YOUR CODE HERE
            return ...
        
    return MLP_class(neurons, activations, reg)


# test manually your code, the following two cells must return the same value everytime you execute them. Observe your MLP will initialize to different random weights each time.

# In[215]:


X = np.random.random(size=(4,2)).astype(np.float32)
y_true = np.random.randint(2, size=(len(X),1)).astype(np.float32)
neurons = [3,2]
mlp = MLP3(neurons=[3,1], activations=["linear", "sigmoid"], reg=0.2)
mlp.loss(mlp(X), y_true).numpy()


# In[216]:


sigm = lambda x: 1/(1+np.exp(-x))
W = [i.numpy() for i in mlp.W]
b = [i.numpy() for i in mlp.b]
y_pred = sigm((X.dot(W[0])+b[0]).dot(W[1])+b[1])
((y_pred-y_true)**2).mean() + mlp.reg * np.sum([(i**2).numpy().mean() for i in mlp.W+mlp.b])


# In[114]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[223]:


## TEACHER DEFINEGRADER
def grader_03(functions, variables, caller_userid):
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
    import tensorflow as tf    
    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_MLP = namespace['MLP3']

    msg = "testing your code with 100 random calls<br/>"
    
    for _ in range(10):
        
        neurons = list(np.random.randint(5, size=np.random.randint(2)+2)+2)
        activations = ["linear"]*(len(neurons)-1) + ["sigmoid"]
        input_shape = np.random.randint(3)+2

        mlp = s_MLP(neurons=neurons, activations=activations)
        X = np.random.random(size=[10, input_shape])*10-5
        y_true = np.random.randint(2, size=(len(X),1)).astype(np.float32)
        s_loss = mlp.loss(mlp(X), y_true).numpy()

        o = X
        sigm = lambda x: 1/(1+np.exp(-x))
        for a,W,b in zip(activations, mlp.W, mlp.b):
            o = o.dot(W.numpy())+b.numpy()
        y_pred = sigm(o)
        t_loss = ((y_pred-y_true)**2).mean() + mlp.reg * np.sum([(i**2).numpy().mean() for i in mlp.W+mlp.b])   
        
        if not np.allclose(s_loss, t_loss, atol=1e-4):
            W = [i.numpy() for i in mlp.W]
            b = [i.numpy() for i in mlp.b]
            msg += f"""
            calling with <tt>neurons = {neurons}</tt>, <tt>input_shape = {input_shape}</tt>
            anb <tt>activations = {activations}</tt>
            <p/><b>ERROR</b>: with inputs <pre>{X}</pre>
            weights <pre>{W}</pre> and biases <pre>{b}</pre>
            <p/>
            expected loss is <tt>{t_loss}</tt><br/>
            but got <tt>{s_loss}</tt>
            """
            return 0, msg
                                
    return 5, msg+'<b>correct</b>'

source_functions_names_03 = ['MLP3']
source_variables_names_03 = []


# In[224]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_03", source_functions_names_03, source_variables_names_03, locals())


# In[225]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[226]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L03.01", 'T3',
                  inspect.getsource(grader_03), 'grader_03',
                  source_functions_names_03, source_variables_names_03)


# **Registra tu solución en linea**

# In[229]:


student.submit_task(namespace=globals(), task_id='T3');


# ## Done!!
# 
# now you can try your class with synthetic data

# In[230]:


X, y = make_moons(200, noise=.35)
X, y = X.astype(np.float32), y.astype(np.float32).reshape(-1,1)
plt.scatter(X[:,0][y[:,0]==0], X[:,1][y[:,0]==0], color="red", label="class 0")
plt.scatter(X[:,0][y[:,0]==1], X[:,1][y[:,0]==1], color="blue", label="class 1")


# create MLP and train!!

# In[241]:


mlp = MLP(neurons=[10,1], activations=["tanh","sigmoid"], reg=0.)
mlp.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.1), loss=mlp.loss,
           metrics=[tf.keras.metrics.mae, tf.keras.metrics.binary_accuracy])


# In[242]:


get_ipython().system('rm -rf logs')
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir="logs/no_regularization")
mlp.fit(X,y, epochs=400, batch_size=16, verbose=0, 
        callbacks=[tensorboard_callback])


# observe the accuracy and classification frontier

# In[234]:


predict = lambda X: (mlp.predict(X)[:,0]>0.5).astype(int)
mlutils.plot_2Ddata_with_boundary(predict, X, y.reshape(-1));
plt.title("accuracy %.2f"%np.mean(predict(X)==y.reshape(-1)));


# regularization must work!!!

# In[243]:


tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir="logs/with_regularization")
mlp = MLP(neurons=[10,1], activations=["tanh","sigmoid"], reg=0.005)

mlp.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.1), loss=mlp.loss,
           metrics=[tf.keras.metrics.mae, tf.keras.metrics.binary_accuracy])

mlp.fit(X,y, epochs=400, batch_size=10, verbose=0, callbacks=[tensorboard_callback])
mlutils.plot_2Ddata_with_boundary(predict, X, y.reshape(-1))
plt.title("accuracy %.2f"%np.mean(predict(X)==y.reshape(-1)));


# and inspect tensorboard

# In[244]:


get_ipython().run_line_magic('load_ext', 'tensorboard')
get_ipython().run_line_magic('tensorboard', '--logdir logs')


# In[245]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[ ]:




