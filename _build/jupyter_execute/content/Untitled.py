#!/usr/bin/env python
# coding: utf-8

# In[1]:


#!wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py
import init; init.init(force_download=False); init.get_weblink() 


# In[4]:


print(init.course_id)


# In[3]:


from local.lib.rlxmoocapi import submit, session
import inspect
student = session.Session(init.endpoint).login( course_id=init.course_id, 
                                                lab_id="L02.02" )


# In[3]:


student.course_id, student.session_id


# In[ ]:




