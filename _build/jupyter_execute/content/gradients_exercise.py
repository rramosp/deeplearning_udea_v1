#!/usr/bin/env python
# coding: utf-8

# In[2]:


import sympy as sy
import numpy as np


w0, w1 = sy.symbols("w_0 w_1")
Xn = np.r_[[[2, 6], [3, 1], [4, 5]]]
yn = np.r_[[[8,2,3]]].T
wn = np.r_[[[-2, 1]]].T


# In[3]:


k1 = ((Xn[0,0]*w0 + Xn[0,1]*w1 - yn[0,0])**2).expand()
k1


# In[4]:


k2 = ((Xn[1,0]*w0 + Xn[1,1]*w1 - yn[1,0])**2).expand()
k2


# In[5]:


k3 = ((Xn[2,0]*w0 + Xn[2,1]*w1 - yn[2,0])**2).expand()
k3


# In[6]:


k = k1+k2+k3
k


# In[7]:


k.subs({w0:wn[0,0], w1: wn[1,0]})


# In[8]:


k.diff(w0)


# In[9]:


k.diff(w1)


# In[13]:


k.diff(w0).subs({w0:wn[0,0], w1: wn[1,0]})/3


# In[11]:


k.diff(w1).subs({w0:wn[0,0], w1: wn[1,0]})/3


# In[ ]:




