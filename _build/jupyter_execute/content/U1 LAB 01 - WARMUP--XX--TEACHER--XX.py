#!/usr/bin/env python
# coding: utf-8

# # LAB 01.01 - WARM UP

# In[1]:


#!wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py
import init; init.init(force_download=False); init.get_weblink()


# In[2]:


## TEACHER IGNORE
# ignore this, for development purposes only
#init.endpoint="http://localhost:5000/rlxmooc"
#init.course_id = '20201.test'
#init.init(force_download=False); init.get_weblink()
# import sourcedefender


# In[ ]:


from local.lib.rlxmoocapi import submit, session
import inspect
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L01.01", varname="student");


# In[8]:


student = session.Session(init.endpoint).login(course_id='2021.deeplearning', lab_id='L01.01', google_token=google_token)


# ## Task 1: An operation with matrices
# 
# Given the following matrices and vectors:
# 
# - $X \in \mathbb{R}^{m\times n}$
# - $y \in \mathbb{R}^m$
# - $W \in \mathbb{R}^{n\times 1}$
# - $b \in \mathbb{R}$
# 
# Complete the following function so that it computes the following value:
# 
# $$\text{mean}\big(\text{relu}(X \times W + b) - y)^2\big)$$
# 
# observe that:
# 
# - $X\times W \in \mathbb{R}^m$ and $b \in \mathbb{R}$, so $b$ gets added (_broadcasted_) to all elements of $X \times W$
# - $\text{mean}$ is the mean of the elements of an vector with $m$ elements.
# - The result is a number $\in \mathbb{R}$
# - $\text{relu}(z)=\text{max}(0,z)$ is a function $\mathbb{R}\rightarrow\mathbb{R}$ that when applied to a vector is also **broadcasted** (applied individually to each element of the vector)
# 
# **CHALLENGE**: Solve it with a single line of Python code (not counting the `relu` function definition).

# In[5]:


import numpy as np

def operation(X,y,W,b):
    relu = lambda x: x*(x>0)
    return ... # YOUR CODE HERE


# In[16]:


## TEACHER 
import numpy as np

def operation(X,y,W,b):
    relu = lambda x: x*(x>0)
    return np.mean((relu(X.dot(W)+b)-y)**2) + 1


# test your code with the following case, which should result in `0.15848`

# In[10]:


X = np.array([[-0.09348275, -0.17182042, -0.29143506],
              [ 0.34581753,  0.37816707,  0.39850916],
              [ 0.23478876, -0.07832256,  0.10793716],
              [-0.1746856 , -0.10240038, -0.27959607]])

y = np.array([[-0.47312685],
              [ 0.42086142],
              [ 0.44194868],
              [ 0.46536898]])
W = np.array([[0.12650597],
              [0.49952987],
              [0.34470552]])

b = -0.02


# In[11]:


operation(X,y,W,b)


# test your code with random input values. This is actually what the **automatic grader** does

# In[12]:


m,n = np.random.randint(5, size=2)+2
X = np.random.random(size=(m,n))-0.5
W = np.random.random(size=(n,1))-0.5
b = np.random.random()-0.5
y = np.random.random(size=n)-0.5
print ("X=\n", X)
print ("y=\n", y)
print ("W=\n", W)
print ("b=\n", b)
print ("an_operation=", operation(X,y,W,b))


# In[32]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L01.01", varname="teacher");


# In[13]:


teacher = session.Session(init.endpoint).login(course_id='2021.deeplearning', lab_id='L01.01', google_token=google_token)


# In[17]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):
    
    import numpy as np
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        print ("xxx", f)
        exec(f, namespace)
        
    s_operation = namespace['operation']

    def t_operation(X,y,W,b):
        relu = lambda x: x*(x>0)
        return np.mean((relu(X.dot(W)+b)-y)**2)    
    
    error = False
    msg = "testing your code with 100 random data points<br/>"    
    
    for _ in range(10):
        m,n = np.random.randint(5, size=2)+2
        X = np.random.random(size=(m,n))-0.5
        W = np.random.random(size=(n,1))-0.5
        b = np.random.random()-0.5
        y = np.random.random(size=n)-0.5
        
        t_result = t_operation(X,y,W,b)
        s_result = s_operation(X,y,W,b)
        if not np.allclose(t_result, s_result, 1e-4):
            msg += "<b>incorrect result</b>. calling your function with<br/>"
            msg += "<br/>X:<pre>"+str(X)+"</pre>"
            msg += "<br/>y:<pre>"+str(y)+"</pre>"
            msg += "<br/>W:<pre>"+str(W)+"</pre>"
            msg += "<br/>b:<pre>"+str(b)+"</pre>"
            msg += "<hr/>"
            msg += "the expected result was: <tt>"+str(t_result)+"</tt><br/>"
            msg += "the obtained: <tt>"+str(s_result)+"</tt><br/>"
            
            return 0, msg
        
    return 5, '<b>correct</b>'

source_functions_names_01 = ['operation']
source_variables_names_01 = []


# In[18]:


## TEACHER
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[19]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(teacher.course_id, "L01.01", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# In[ ]:





# **Submit your solution**

# In[20]:


student.submit_task(namespace=globals(), task_id='T1');


# ## Task 2: Function `argmax`
# 
# Complete the following function such that when, given as argument a function `f(x)` with $x\in\mathbb{R}$, returns the value of $x$ which maximizes `f(x)`. If there is more than one value that maximizes the function, just return any one of those. 
# 
# Your return value must be exact up to 1 decimal position, and must be a number of type `float` (not a `numpy` array or any other type of object)
# 
# **HINT**: Use [`scipy.optimize.minimize`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) with the `BFGS` method, with a `lambda` function.
# 
# **CHALLENGE**: Solve it with one single line of code (not counting the `import`)

# In[173]:


def argmax(f):
    from scipy.optimize import minimize
    return ...


# In[15]:


## TEACHER
def argmax(f):
    from scipy.optimize import minimize
    return minimize(lambda x: -f(x), np.random.random()).x[0]


# Test your code, the following two functions must have their max on `x=1` and `x=-2` approx.

# In[16]:


def A(x):
    return -(x-1)**2

B = lambda x: -(x+2)**4


# In[17]:


import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')

x = np.linspace(-6,4, 100)
plt.figure(figsize=(10,2))
plt.subplot(121); plt.plot(x, A(x)); plt.title("A(X)")
plt.subplot(122); plt.plot(x, B(x)); plt.title("B(X)")


# In[18]:


argmax(A), argmax(B)


# In[ ]:





# In[19]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):
    import numpy as np
        
    # retrieve definitions
    namespace = locals()
    for f in functions.values():
        exec(f, namespace)

    s_argmax = namespace['argmax']
    
    def t_argmax(f):
        from scipy.optimize import minimize
        return minimize(lambda x: -f(x), np.random.random()).x[0]    
    
    msg = "testing your code with 100 random data functions<br/>"    
    
    for i in range(100):
        
        Fdef = 'lambda x: -(x-%i)**2'%(np.random.randint(100))
        F = eval(Fdef)

        s_max = s_argmax(F)
        t_max = t_argmax(F)
        
        if not isinstance(s_max, float):
            msg += "<b>incorrect return type</b>. calling your function with <tt>f=%s</tt><br/>"%Fdef
            msg += "<hr/>"
            msg += "the expected result was: <tt>"+str(t_max)+"</tt><br/>"
            msg += "the obtained: <tt>"+str(s_max)+"</tt><br/>"
            return 0, msg
            
        if np.round(s_max,1)!=np.round(t_max,1):
            msg += "<b>incorrect value</b>. calling your function with <tt>f=%s</tt><br/>"%Fdef
            msg += "<hr/>"
            msg += "the expected result was: <tt>"+str(t_max)+"</tt><br/>"
            msg += "the obtained: <tt>"+str(s_max)+"</tt><br/>"
            return 0, msg
                
    return 5, msg+'<b>correct</b>'
    
source_functions_names_02 = ['argmax']
source_variables_names_02 = []


# In[20]:


## TEACHER
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[21]:


## TEACHER SETGRADER
teacher.set_grader(init.course_id, "L01.01", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Submit your solution**

# In[22]:


student.submit_task(namespace=globals(), task_id='T2');


# In[ ]:





# In[ ]:





# In[22]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[224]:


## TEACHER
# --- COMMIT YOUR CODE --- MUST HAVE git CONFIGURED WITH YOUR USERNAME AND PASSWORD ---
get_ipython().system('git commit -a -m "student notebook update";')
get_ipython().system('git push;')


# In[ ]:




