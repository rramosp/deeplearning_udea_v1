#!/usr/bin/env python
# coding: utf-8

# # LAB 4.2 - Transfer learning

# In[240]:


#!wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py
import init; init.init(force_download=False); 


# In[305]:


from local.lib.rlxmoocapi import submit, session
import inspect
student = session.Session(init.endpoint).login( course_id=init.course_id, lab_id="L03.02" )


# In[1]:


import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, BatchNormalization

tf.__version__


# In[ ]:





# ## TASK 1:  `tensorflow-hub` for classification
# 

# - https://www.tensorflow.org/tutorials/images/transfer_learning_with_hub
# - https://www.tensorflow.org/tutorials/images/transfer_learning    

# ## TASK 2:  `tensorflow-hub` for feature extraction
# 
# Extract features of images

# ## TASK 3: Image similarity
# 
# use tensorflow hub features to compute image similarity

# ## TASK 4: `tensorflow-hub` custom classification 
# 
# 

# In[ ]:





# ## TASK 1: Obtain layer output
# 

# **COMPLETE** the following function so that, when given a TF `model` and input  `X` returns the output of the model at layer `layer_name` when feeding `X` to the model.
# 
# 
# You **MUST RETURN** a `numpy` array, **NOT** a tensor.
# 
# **HINT**: Use the [`tf.keras.Model`](https://www.tensorflow.org/api_docs/python/tf/keras/Model) class like in the functional API with `outputs` from the desired layer.
# 
# **CHALLENGE**: Solve it with a single line of code (not counting the `import`)

# In[209]:


def output_at_layer(X, model, layer_name):
    from tensorflow.keras.models import Model
    r = ... # YOUR CODE HERE
    return r


# check your answer manually. With the following model and weights below you should get this answer:
# 
# 
#         >> output_at_layer(X, model, "layer_A")
#         array([[0.91274303, 0.69886017, 0.8832942 ],
#                [0.9311633 , 0.7634138 , 0.8924969 ],
#                [0.85661894, 0.5696809 , 0.8091405 ],
#                [0.8952345 , 0.6803274 , 0.8326857 ]], dtype=float32)
# 
#         >> output_at_layer(X, model, "layer_B")
#         array([[0.87063193, 0.8240411 ],
#                [0.8774254 , 0.83376545],
#                [0.84875023, 0.7963983 ],
#                [0.86286545, 0.81590414]], dtype=float32)
# 
#         >> output_at_layer(X, model, "layer_C")
#         array([[0.8959839 , 0.65980244],
#                [0.9032545 , 0.66435313],
#                [0.8733646 , 0.646801  ],
#                [0.8883195 , 0.6559416 ]], dtype=float32)

# In[320]:


def get_model(n1,n2,n3):
    model = Sequential()
    model.add(Dense(n1, name="layer_A", activation="tanh", input_dim=2))
    model.add(Dense(n2, name="layer_B", activation="sigmoid"))
    model.add(Dense(n3, name="layer_C", activation="linear"))
    return model


w = [np.array([[0.3336241 , 0.26024526, 0.37238857],
               [0.6344426 , 0.67660165, 0.31070882]], dtype=np.float32),
     np.array([0.97280777, 0.3447949 , 0.91722184], dtype=np.float32),
     
     np.array([[0.12999585, 0.31851983],
               [0.7763866 , 0.8777575 ],
               [0.99977154, 0.65771514]], dtype=np.float32),
     np.array([0.36222705, 0.05885772], dtype=np.float32),

     np.array([[0.75918376, 0.02541249],
               [0.21730722, 0.45021895]], dtype=np.float32),
     np.array([0.05594416, 0.26667854], dtype=np.float32)]


X = np.array([[0.9269997 , 0.41239464],
              [0.8461177 , 0.64935404],
              [0.27092433, 0.34251866],
              [0.22509325, 0.6301328 ]], dtype=np.float32)


model=get_model(3,2,2)
model.set_weights(w)


# In[321]:


output_at_layer(X, model, "layer_A")


# In[322]:


# which corresponds to a tanh activation from the input data
np.tanh(X.dot(w[0])+w[1])


# In[323]:


output_at_layer(X, model, "layer_B")


# In[324]:


# which corresponds to a sigmoid activation from the output of layer A
sigm = lambda x: 1/(1+np.exp(-x))
sigm(output_at_layer(X, model, "layer_A").dot(w[2])+w[3])


# In[325]:


output_at_layer(X, model, "layer_C")


# In[326]:


# which corresponds to a linear activation from the output of layer B
output_at_layer(X, model, "layer_B").dot(w[-2])+w[-1]


# In[361]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[400]:


## TEACHER
def output_at_layer(X, model, layer_name):
    from tensorflow.keras.models import Model
    return Model(inputs=model.input, outputs=model.get_layer(layer_name).output)(X).numpy()


# In[393]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):
    import tensorflow as tf    
    from tensorflow.keras.models import Model, Sequential
    from tensorflow.keras.layers import Dense
    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_output_at_layer = namespace['output_at_layer']

    def get_model_str(model):
        s = []
        model.summary(print_fn=lambda x: s.append(x))
        s = "\n".join(s)
        return s

    def t_output_at_layer(X, model, layer_name):
        from tensorflow.keras.models import Model
        return Model(inputs=model.input, outputs=model.get_layer(layer_name).output)(X).numpy()    
    
    def get_model(n1,n2,n3):
        model = Sequential()
        model.add(Dense(n1, name="layer_AA", activation="tanh", input_dim=2))
        model.add(Dense(n2, name="layer_BB", activation="sigmoid"))
        model.add(Dense(n3, name="layer_CC", activation="linear"))
        return model        
    
    msg = "testing your code with 100 random calls<br/>"
    
    error = False
    for _ in range(10):
        
        n1,n2,n3 = np.random.randint(5, size=3)+2
        X = np.random.random(size=(7,2))-0.5
        
        model = get_model(n1,n2,n3)
        model.set_weights([np.random.random(size=i.shape)-.5 for i in model.get_weights()])
        for layer_name in ['layer_AA', 'layer_BB', 'layer_CC']:
            t_output = t_output_at_layer(X, model, layer_name)
            s_output = s_output_at_layer(X, model, layer_name)

            if not isinstance(s_output, np.ndarray):
                msg += f"expected numpy array at layer <tt>{layer_name}</tt> but got {s_output}"
                error=True; break

            if not np.allclose(t_output, s_output, atol=1e-3):
                msg += f"at layer <tt>{layer_name}</tt> expected output <pre>{t_output}</pre>"
                msg += f"but got <pre>{s_output}</pre>"
                error=True; break
                
        if error:
            msg += f"<p/>with model <pre>"+get_model_str(model)+"</pre>"
            msg += "and weights"
            for w in model.get_weights():
                msg += f"<pre>{w}</pre>"
                
            break
            
    if error:
        return 0, "<b>incorrect answer</b><p/>"+msg
    else:
        return 5, msg+'<b>correct</b>'
    
source_functions_names_01 = ['output_at_layer']
source_variables_names_01 = []


# In[394]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[395]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L03.02", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# **Registra tu solución en linea**

# In[401]:


student.submit_task(namespace=globals(), task_id='T1');


# In[ ]:





# ## TASK 2: Implement batch normalization
# 
# Observe how we create a **ONE LAYER** model with **TANH** activation and batch normalization

# In[327]:


def get_model(input_dim, n):
    model = Sequential()
    model.add(Dense(n, name="layer_A", activation="tanh", input_dim=input_dim))
    model.add(BatchNormalization())
    return model    


# we manually initialize it with random weights and apply it to some random input

# In[341]:


## KEEPOUTPUT
input_dim = np.random.randint(3)+2
n = np.random.randint(5)+5
X = np.random.random((6,input_dim)).astype(np.float32)
print ("input_dim", input_dim, ", n", n)


# In[342]:


## KEEPOUTPUT
model = get_model(input_dim=input_dim, n=n)
model.set_weights([np.random.random(i.shape) for i in model.get_weights()])
model.apply(X).numpy()


# and we can extract the weights of the dense layer and the batch normalization layer

# In[343]:


## KEEPOUTPUT
W, b, gamma, beta, moving_mean, moving_var = model.get_weights()
W.shape, b.shape, beta.shape, moving_mean.shape, moving_var.shape


# **COMPLETE** the following function **WITHOUT USING TENSORFLOW** such that you get the same output as the model above, given the input and the weights.
# 
# In specific, the Dense layer output must be
# 
# $$A = \text{tanh}(XW+b)$$
# 
# And the batch normalization layer after that output is
# 
# $$\frac{A-m_\mu}{\sqrt{m_\sigma+\varepsilon}}\gamma + \beta$$
# 
# You **MUST RETURN** a `numpy` array, **NOT** a tensor.
# 
# **CHALLENGE**: Solve it with one single line of Python code.

# In[344]:


def apply_model(X, W, b, gamma, beta, moving_mean, moving_var, epsilon=1e-3):
    r = ... # YOUR CODE HERE
    return r


# check manually your code, the output should be the same as above.

# In[345]:


apply_model(X, W, b, gamma, beta, moving_mean, moving_var)


# In[361]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[442]:


## TEACHER
def apply_model(X, W, b, gamma, beta, moving_mean, moving_var, epsilon=1e-3):
    return (np.tanh(X.dot(W)+b)-moving_mean)/(np.sqrt(moving_var+epsilon))*gamma+beta


# In[443]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):

    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        if "tensorflow" in f:
            return 0, "<b>INCORRECT</b> cannot use <tt>tensorflow</tt>"
        exec(f, namespace)

    import tensorflow as tf            
    from tensorflow.keras.models import Model, Sequential
    from tensorflow.keras.layers import Dense, BatchNormalization
    
    s_apply_model = namespace['apply_model']

    def get_model_str(model):
        s = []
        model.summary(print_fn=lambda x: s.append(x))
        s = "\n".join(s)
        return s
    
    def get_model(input_dim, n):
        model = Sequential()
        model.add(Dense(n, name="layer_A", activation="tanh", input_dim=input_dim))
        model.add(BatchNormalization(name="batch_norm"))
        return model      
        
        
    msg = "testing your code with 100 random calls<br/>"
    
    error = False
    for _ in range(10):
        input_dim = np.random.randint(3)+2
        n = np.random.randint(5)+5
        X = np.random.random((6,input_dim)).astype(np.float32)        
        model = get_model(input_dim=input_dim, n=n)
        model.set_weights([np.random.random(i.shape) for i in model.get_weights()])
        W, b, gamma, beta, moving_mean, moving_var = model.get_weights()

        t_output = model.apply(X).numpy()        
        s_output = s_apply_model(X, W, b, gamma, beta, moving_mean, moving_var)

        if not isinstance(s_output, np.ndarray):
            msg += f"expected numpy array but got {s_output}"
            error=True; break

        if not np.allclose(t_output, s_output, atol=1e-3):
            msg += f"expected output <pre>{t_output}</pre>"
            msg += f"but got <pre>{s_output}</pre>"
            error=True; break
                
    if error:
        msg += f"<p/>with model <pre>"+get_model_str(model)+"</pre>"
        msg += "and weights"
        for w in model.get_weights():
            msg += f"<pre>{w}</pre>"

        return 0, "<b>incorrect answer</b><p/>"+msg
    else:
        return 5, msg+'<b>correct</b>'
    
source_functions_names_02 = ['apply_model']
source_variables_names_02 = []


# In[444]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[445]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L03.02", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Registra tu solución en linea**

# In[420]:


student.submit_task(namespace=globals(), task_id='T2');


# In[ ]:





# In[ ]:





# ## TASK 3: Compute the Hessian
# 
# Complete the function below so that computes the Hessian of a function with respect to a set of variables. Remember that the Hessian is the matrix with all combinations of double partial derivatives. See [https://en.wikipedia.org/wiki/Hessian_matrix](https://en.wikipedia.org/wiki/Hessian_matrix)
# 
# 
# The arguments for your code below:
# 
# - `expression_fn`: is a Python function that, when executed, will return a Tensor depending on the variables in `svars`.
# - `svars`: a list of $n$ `tf.Variable`s against which  the derivatives are to be taken.
# 
# The result:
# 
# - a `numpy` array of dimension $n\times n$, containing in each position the value of the corresponding double derivative evaluated with the value attached to each variable in `svars`.
# 
# See the example call below to understand what you have to produce.
# 
# **NOTE**: Observe that `expression_fn` is a function that you **must call** inside some `GradientTape` to obtain the expresion. This needs to be done this way because `GradientTape` needs to _watch_ how expressions are built to be able to access the computational graph and compute the gradient. This is a technique which is very often used in Tensorflow.
# 
# 
# 
# **WARN**: You cannot use `tf.hessian` or `GradientTape.jacobian` or `sympy`. Do not use the name `hessian` to name any variable within your code.
# 
# **HINT 1**: use a `GradientTape` inside another `GradientTape`.
# 
# **HINT 2**: use `unconnected_gradients=tf.UnconnectedGradients.ZERO` as argument to `GradientTape.gradient` to have the variables not participating in an expresion result in gradient zero. For instance with $f=xy$, we have $\frac{\partial f}{\partial y\partial y}=0$, since $\frac{\partial f}{\partial y}=1$. Or if we have $f=x$ we have $\frac{\partial f}{\partial y\partial x}=0$, since $\frac{\partial f}{\partial y}=0$. If you do not include this argument, Tensorflow will return these values as `None` and you would have to fix them later.

# In[158]:


def get_double_derivatives(expression_fn,svars):
    import tensorflow as tf
    
    result = ... 
    
    return result
    


# check your code. The following expression
# 
# $$f = 2xy^2 + 3x\cos{y}$$
# 
# has as first derivatives:
# 
# - $\frac{\partial f }{\partial x} = 2y^2 +3\cos{y}$
# - $\frac{\partial f }{\partial y} = 4xy - 3x\sin{y}$
# 
# and as second derivatives:
# 
# - $\frac{\partial f }{\partial x \partial x} = 0$
# - $\frac{\partial f }{\partial x \partial y} = 4y - 3\sin{y}$
# - $\frac{\partial f }{\partial y \partial x} = 4y - 3\sin{y}$
# - $\frac{\partial f }{\partial y \partial y} = 4x - 3x\cos{y}$
# 
# which, when evaluated at $x=2$ and $y=-3$ yields
# 
#     [[  0     ,  -11.58],
#      [ -11.58 ,   13.94]]

# In[232]:


x = tf.Variable(2, dtype=tf.float32)
y = tf.Variable(-3, dtype=tf.float32)
expr = lambda: 2*x*y**2 + 3*x*tf.cos(y)

get_double_derivatives(expr, [x,y])


# In[ ]:





# In[303]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[299]:


## TEACHER
def get_double_derivatives(expression_fn,svars):
    import tensorflow as tf
    with tf.GradientTape(persistent=True) as t1:
    
        with tf.GradientTape() as t2:
            e = expression_fn()

        grads = t2.gradient(e, svars, unconnected_gradients=tf.UnconnectedGradients.ZERO)
    
    hess = [t1.gradient(i, svars,unconnected_gradients=tf.UnconnectedGradients.ZERO)             for i in grads]
        
    return np.r_[hess]
    


# In[300]:


## TEACHER DEFINEGRADER
def grader_03(functions, variables, caller_userid):

    import numpy as np
    
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        if "hessian" in f:
            return 0, "<b>INCORRECT</b> cannot use <tt>tf.hessian</tt>"
        if "jacobian" in f:
            return 0, "<b>INCORRECT</b> cannot use <tt>GradientTape.jacobian</tt>"
        if "sympy" in f:
            return 0, "<b>INCORRECT</b> cannot use <tt>sympy</tt>"
        exec(f, namespace)

    import tensorflow as tf            
    
    s_get_double_derivatives = namespace['get_double_derivatives']    
    
    def t_get_double_derivatives(expression_fn,svars):

        with tf.GradientTape(persistent=True) as t1:

            with tf.GradientTape() as t2:
                e = expression_fn()
                
            grads = t2.gradient(e, svars, unconnected_gradients=tf.UnconnectedGradients.ZERO)

        hess = [t1.gradient(i, svars,unconnected_gradients=tf.UnconnectedGradients.ZERO)                 for i in grads]

        return np.r_[hess]    
    
        
    msg = "testing your code with 100 random calls<br/>"
    
    error = False
    for _ in range(10):
        
        expr_str = f'{np.random.randint(10)+1}*x**{np.random.randint(3)+2}*y**{np.random.randint(3)+2}+' +                       np.random.choice(['tf.cos(x)*y','tf.tanh(y)*tf.sin(x)', 'y*tf.sigmoid(x)']) + "+x*tf.cos(z)*z**2"

        x = tf.Variable(np.random.random()*1-2, dtype=tf.float32)
        y = tf.Variable(np.random.random()*1-2, dtype=tf.float32)
        z = tf.Variable(np.random.random()*1-2, dtype=tf.float32)
        globs = globals()
        globs['x'] = x
        globs['y'] = y
        globs['z'] = z
        expr = lambda: eval(expr_str)
        t_output = t_get_double_derivatives(expr, [x,y,z]) 
        s_output = s_get_double_derivatives(expr, [x,y,z]) 

        if not isinstance(s_output, np.ndarray):
            msg += f"expected numpy array but got {s_output}"
            error=True; break

        if not np.allclose(t_output, s_output, atol=1e-3):
            msg += f"expected output <pre>{t_output}</pre>"
            msg += f"but got <pre>{s_output}</pre>"
            error=True; break
                
    if error:
        msg += f"<p/>with expression <tt>{expr_str}</tt>"
        msg += "<br/>and vars <tt>[x,y,z] = "+str([i.numpy() for i in [x,y,z]]) + '</tt>'
        return 0, "<b>incorrect answer</b><p/>"+msg
    else:
        return 5, msg+'<b>correct</b>'
    
source_functions_names_03 = ['get_double_derivatives']
source_variables_names_03 = []


# In[301]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_03", source_functions_names_03, source_variables_names_03, locals())


# In[304]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L03.02", 'T3',
                  inspect.getsource(grader_03), 'grader_03',
                  source_functions_names_03, source_variables_names_03)


# **Registra tu solución en linea**

# In[307]:


student.submit_task(namespace=globals(), task_id='T3');


# In[ ]:





# In[309]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[ ]:




