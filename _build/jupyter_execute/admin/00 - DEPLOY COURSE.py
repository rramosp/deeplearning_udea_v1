#!/usr/bin/env python
# coding: utf-8

# 
# # 1. teacher 
# 
# the plaform admin must 
# 
# - give you an endpoint where the application is deployed
# - agree with you on a course_id and enable it on the platorm

# In[1]:


import sys
sys.path.append("../content/")
import init
init.init(force_download=False)
from local.lib.rlxmoocapi import submit, session, utils
#init.endpoint="http://localhost:5000/rlxmooc"
#init.endpoint = 'https://m5knaekxo6.execute-api.us-west-2.amazonaws.com/dev-v0001/rlxmooc'


# In[2]:


init.course_id


# ## 1.A login as teacher 
# 

# In[3]:


teacher = session.Session(init.endpoint).login("ai_teacher")


# In[4]:


get_ipython().system('ls ../content/*TEACHER*.ipynb')


# In[5]:


utils.run_all_setgraders(teacher, init.course_id, "../content/*TEACHER*.ipynb")


# 
# ## 1.B setup course and graders in server

# In[3]:


course_id = utils.deploy_course(teacher, "course_spec.json", 
                          set_grader_notebooks_fileglob="LAB 01.02*ipynb")


# ## 1.C create course session 

# In[8]:


session_id = "guest"
utils.deploy_session(teacher, init.course_id, session_id, "2020-09-01")


# ## 1.D invite students to join the course

# In[13]:


students = ["rulix.rp@gmail.com"]


# In[14]:


for i in students:
    r = teacher.invite(init.course_id, "UDEA", [i])
    print (i, r.json())


# ## 1.E Enrol an existing student

# In[12]:


teacher.delete_user_session('test_student', course_id, session_id, delete_grades_and_submissions=False)


# In[13]:


if not teacher.user_session_exists('test_student', course_id, session_id):
    print ("creating student course session")
    teacher.create_user_session('test_student', course_id, session_id)


# ## 1.F check course and sessions

# In[30]:


c = teacher.get_course("20201.ai4eng")


# In[31]:


cs  = teacher.get_course_session("20201.ai4eng", "UDEA")


# In[25]:


cs


# ## 1.D recompute grades for a student
# 
# required very ocassionally

# In[3]:


session_id = "UDEA"
course_id = "20201.ai4eng"
teacher.recompute_user_session_grades(course_id, session_id, "raulramospollan@yahoo.com")


# In[ ]:





# ## 1.E setup student notebooks and repo

# In[1]:


get_ipython().system('ls LAB*ipynb NOTES*ipynb')


# In[1]:


p = '../student/github/'
n = get_ipython().getoutput('ls LAB*01.01*ipynb NOTES*ipynb')
n = [ [i,p+i] for i in n]


# In[2]:


from local.lib.rlxmoocapi import utils
for s,t in n:
    utils.create_student_lab(s, t, enable_wgets=True)


# ## 1.F check stuff for a student

# In[1]:


import init
from local.lib.rlxmoocapi import submit, session, utils
init.endpoint="http://localhost:5000/rlxmooc"


# In[3]:


student = session.Session(init.endpoint).login("test_student", course_id="20201.test", session_id='UDEA')


# In[4]:


student.get_user_sessions()


# In[5]:


student.course_session


# In[ ]:




