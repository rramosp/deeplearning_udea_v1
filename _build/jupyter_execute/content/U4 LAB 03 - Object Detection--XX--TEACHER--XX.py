#!/usr/bin/env python
# coding: utf-8

# # LAB 4.3 - Object detection

# In[1]:


#!wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py
import init; init.init(force_download=False); 


# In[564]:


from local.lib.rlxmoocapi import submit, session
session.LoginSequence(endpoint=init.endpoint, course_id=init.course_id, lab_id="L04.03", varname="student");


# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
from skimage import io
import numpy as np
get_ipython().run_line_magic('matplotlib', 'inline')
from IPython.display import Image


# In[ ]:





# ## TASK 1: Create anchor boxes
# 
# observe how we download and extract the first 20K bounding-box annotations from the Open Images V6 dataset, out of the total 14M available. We are interested in the width and height of each box, which we must obtain by substracting the box coordinates, according to the description [here](https://storage.googleapis.com/openimages/web/download.html). Recall that the coordinates are $\in [0,1]$ as they are relative to the image size

# In[2]:


get_ipython().system('wget -nc https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv')


# In[39]:


get_ipython().system('wc oidv6-train-annotations-bbox.csv')
get_ipython().system('head -5 oidv6-train-annotations-bbox.csv')


# In[ ]:





# The `X` numpy array now contains the width and height of bounding boxes

# In[106]:


get_ipython().system('head -20001 oidv6-train-annotations-bbox.csv > oidv6-train-annotations-bbox-20k.csv')
d = pd.read_csv('oidv6-train-annotations-bbox-20k.csv')
w = (d.XMax-d.XMin).values
h = (d.YMax-d.YMin).values
X = np.r_[[w,h]].T
X[:6]


# we can paint a sample of them

# In[47]:


## KEEPOUTPUT
from matplotlib.patches import Rectangle
plt.figure(figsize=(5,5)); 
ax = plt.subplot(111)

for w,h in np.random.permutation(X)[:25]:
    ax.add_patch(Rectangle((0.5-w/2,0.5-h/2),w,h, linewidth=2,edgecolor='r',facecolor='none'))


# Complete the following function such that it creates `n` anchor boxes from the bounding boxes in `X` using [sklearn.cluster.KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) with `n_clusters` set to the number of anchor boxes desired. After fitting KMeans, return  cluster centers. Use the `random_state` passed as argument in KMeans.

# In[116]:


def get_anchor_boxes(X, n, random_state=0):
    from sklearn.cluster import KMeans
    # YOUR CODE HERE
    km = ... 
    return ...


# you can visualize your anchor boxes. You should get something similar to this 

# In[114]:


Image("local/imgs/anchor_boxes.png", width=300)


# In[115]:


from matplotlib.patches import Rectangle
anchors = get_anchor_boxes(X, n=10, random_state=0)
plt.figure(figsize=(5,5)); 
ax = plt.subplot(111)

for w,h in anchors:
    ax.add_patch(Rectangle((0.5-w/2,0.5-h/2),w,h, linewidth=2,edgecolor='r',facecolor='none'))


# In[449]:


## TEACHER
def get_anchor_boxes(X, n, random_state=0):
  from sklearn.cluster import KMeans
  return KMeans(n_clusters=n, random_state=random_state).fit(X).cluster_centers_


# In[441]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[453]:


## TEACHER DEFINEGRADER
def grader_01(functions, variables, caller_userid):

  # retrieve definitions
  namespace = locals()
  for f in functions.values():
      exec(f, namespace)

  s_get_anchor_boxes = namespace['get_anchor_boxes']

  import numpy as np
  import os

  if not os.path.isfile('oidv6-train-annotations-bbox.csv') or      not os.path.isfile('oidv6-train-annotations-bbox-20k.csv'):
    return 0, """
      you must download the <tt>oidv6-train-annotations-bbox.csv</tt>
      and extract the first 20K lines by executing the corresponding
      cells in this notebook.
    """

  d = pd.read_csv('oidv6-train-annotations-bbox-20k.csv')
  w = (d.XMax-d.XMin).values
  h = (d.YMax-d.YMin).values
  X = np.r_[[w,h]].T

  def t_get_anchor_boxes(X, n, random_state):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=n, random_state=random_state).fit(X).cluster_centers_

  for _ in range(5):
    n = np.random.randint(10)+10
    random_state = np.random.randint(1000)
    t_kc = t_get_anchor_boxes(X, n, random_state=random_state)
    s_kc = s_get_anchor_boxes(X, n, random_state=random_state)
    t_kc = t_kc[np.argsort(np.product(t_kc, axis=1))]
    s_kc = s_kc[np.argsort(np.product(s_kc, axis=1))]

    msg = ""
    if t_kc.shape!=s_kc.shape or np.abs(np.mean(t_kc-s_kc))>0.05:
        msg += '<b>ERROR</b><br/>anchor boxes too different from the ones expected<br/>'
        msg += f'using <tt>n={n}</tt> anchor boxes<br/>'
        msg += f'expected <pre>{t_kc}</pre>'
        msg += f'but obtained <pre>{s_kc}</pre>'

        return 0, msg
  return 5, "correct"

source_functions_names_01 = ['get_anchor_boxes']
source_variables_names_01 = []


# In[454]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_01", source_functions_names_01, source_variables_names_01, locals())


# In[455]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.03", 'T1',
                  inspect.getsource(grader_01), 'grader_01',
                  source_functions_names_01, source_variables_names_01)


# **Registra tu solución en linea**

# In[456]:


student.submit_task(namespace=globals(), task_id='T1');


# ## TASK 2: Get closest anchor
# 
# assume we have these anchor boxes, sorted by size

# In[477]:


kc = np.array([0.03612632, 0.05025544, 0.0982887 , 0.1392435 , 0.11913009,
       0.28577818, 0.32945173, 0.23846835, 0.18874274, 0.48914381,
       0.25347843, 0.77500826, 0.45506799, 0.51589807, 0.83168319,
       0.39802428, 0.5539543 , 0.86824085, 0.93553054, 0.89561131]).reshape(10,2)
kc = kc[np.argsort(np.product(kc, axis=1))]
anchors = pd.DataFrame(kc, columns=['w', 'h'])
anchors


# Complete the following function so that, given a bounding box `XMin, XMax, YMin, YMax` and a dataframe with anchors such as `kc` above
# returns the index of the most similar anchor to the bouding box.
# 
# Recall that all values $\in [0,1]$
# 
# Given two boxes (bounding box and anchor) with widths and heights $w_0, h_0$ and $w_1, h_1$, we define their similarity measure as:
# 
# $$|w_0-w_1| + |h_0-h_1|$$
# 
# Your return value must be an integer between 0 and 9

# In[ ]:


def get_closest_anchor_box(XMin, XMax, YMin, YMax, anchors):
  anchor_index = ...
  return anchor_index


# you can visualize random annotations and their corresponding anchor boxes according to your function below. Your should see things like this one

# In[231]:


Image("local/imgs/annotations-anchors.png", width=600)


# In[318]:


plt.figure(figsize=(12,4)); 
for i in range(3):
    b = d.iloc[np.random.randint(len(d))]
    bx, by = b.XMin + (b.XMax-b.XMin)/2, b.YMin + (b.YMax-b.YMin)/2
    bw, bh = b.XMax - b.XMin, b.YMax - b.YMin
    pw, ph = anchors.values[get_closest_anchor_box(b.XMin, b.XMax, b.YMin, b.YMax, anchors)]

    ax = plt.subplot(1,3,i+1)
    ax.add_patch(Rectangle((bx-bw/2,by-bh/2),bw,bh, linewidth=2,edgecolor='r',facecolor='none', label="annotation"))
    ax.add_patch(Rectangle((bx-pw/2,by-ph/2),pw,ph, linewidth=2,edgecolor='b',facecolor='none', label="anchor box"))
    plt.scatter(bx, by, color="black", label="object center")
    plt.grid(); plt.legend()
    plt.xlim(0,1); plt.ylim(0,1);


# In[507]:


## TEACHER
def get_closest_anchor_box(XMin, XMax, YMin, YMax, anchors):
  w, h = XMax - XMin, YMax - YMin
  return np.argmin(np.sum(np.abs(anchors.values - np.r_[w,h]), axis=1))


# In[481]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[499]:


## TEACHER DEFINEGRADER
def grader_02(functions, variables, caller_userid):
  import numpy as np

  # retrieve definitions
  namespace = locals()
  for f in functions.values():
      exec(f, namespace)

  s_get_closest_anchor_box = namespace['get_closest_anchor_box']

  import os

  def t_get_closest_anchor_box(XMin, XMax, YMin, YMax, anchors):
    w, h = XMax - XMin, YMax - YMin
    return np.argmin(np.sum(np.abs(anchors.values - np.r_[w,h]), axis=1))

  kc = np.array([0.03612632, 0.05025544, 0.0982887 , 0.1392435 , 0.11913009,
        0.28577818, 0.32945173, 0.23846835, 0.18874274, 0.48914381,
        0.25347843, 0.77500826, 0.45506799, 0.51589807, 0.83168319,
        0.39802428, 0.5539543 , 0.86824085, 0.93553054, 0.89561131]).reshape(10,2)
  kc = kc[np.argsort(np.product(kc, axis=1))]
  kc = kc * (np.random.random()*0.5+0.4)
  kc = pd.DataFrame(kc, columns=['w', 'h'])

  msg = "testing with 100 random calls"

  for _ in range(20):
    XMin, YMin = np.random.random(size=2)*0.7+0.05
    XMax = XMin + np.random.random()*(0.95-XMin)
    YMax = YMin + np.random.random()*(0.95-YMin)

    t_k = t_get_closest_anchor_box(XMin, XMax, YMin, YMax, kc)
    s_k = s_get_closest_anchor_box(XMin, XMax, YMin, YMax, kc)

    msg = ""
    if t_k!=s_k:
        msg += '<b>ERROR</b><br/>'
        msg += f'using <tt>XMin={XMin}, XMax={XMax}, YMin={YMin}, YMax={YMax}</tt><br/>'
        msg += f'and anchor boxes <pre>{kc}</pre>'
        msg += f'expected <tt>{t_k}</tt><br/>'
        msg += f'but obtained <tt>{s_k}</tt>'

        return 0, msg
  return 5, "correct"

source_functions_names_02 = ['get_closest_anchor_box']
source_variables_names_02 = []


# In[505]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_02", source_functions_names_02, source_variables_names_02, locals())


# In[502]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.03", 'T2',
                  inspect.getsource(grader_02), 'grader_02',
                  source_functions_names_02, source_variables_names_02)


# **Registra tu solución en linea**

# In[506]:


student.submit_task(namespace=globals(), task_id='T2');


# ## TASK 3: Compute desired model bounding box predictions
# 
# Understand the schema of YOLO coordinates below
# 
# - $b_w$, $b_h$ are the width and height of the annotation we want the model to predict
# - $b_x$, $b_y$ are $x$ and $y$ coordinate of the annotation we want the model to predict
# - $p_w$, $p_h$ are the width and height of its closest anchor box
# - $c_x$, $c_y$ are the $x$ and $y$ coordinates of the **TOP LEFT** corner of the image cell responsible for detecting the annotation

# In[235]:


Image("local/imgs/yolo_predictions.png", width=400)


# Complete the following function such that, when given $b_x$, $b_y$, $b_w$, $b_h$, $p_w$, $p_h$, $n_w$, $n_h$ returns:
# 
# - $n_x \in \{0,1,..,n_x-1\}$, $n_y \in  \{0,1,..,n_y-1\}$: the cell number in which the annotation center ($b_x$, $b_y$) falls in. 
# - $t_x$, $t_y$, $t_w$, $t_h$: the desired model predictions according to the figure above
# 
# $n_w$ and $n_h$ specify the grid size in terms of number of cells wide and number of cells high.
# 
# 
# 

# In[ ]:


def get_model_target_predictions(bx, by, bw, bh, pw, ph, nw, nh):
    # assume all x,y,w,h are in the [0,1] range, and nw, nh > 2
    
    nx = ...
    ny = ...
    tx = ...
    ty = ...
    tw = ...
    th = ...

    return nx, ny, tx, ty, tw, th


# check your code. For the following values, you should get
# 
# - $n_x$, $n_y$ = `1, 4`
# - $t_x$, $t_y$ = `-2.63, -3.89`
# - $t_w$, $t_h$ = `-0.92, 0.14`
# 
# Make sure the values make sense (why are they positive or negative)

# In[434]:


nw, nh = 7, 5
bx, by = 0.21, 0.82
bw, bh = 0.02, 0.15
pw, ph = 0.05, 0.13

get_model_target_predictions(bx, by, bw, bh, pw, ph, nw, nh)


# try with other cases generated randomly

# In[563]:


nw, nh = np.random.randint(6, size=2)+5
bx, by = np.round(np.random.random(size=2)*.4+.3,3)
bw, bh = np.round(np.random.random(size=2)*.25,3)
pw, ph = np.round(np.r_[bw, bh] * (1+np.random.random(size=2)*0.3-0.15),3)

print ("inputs", nw, nh, bx, by, bw, bh, pw, ph)
get_model_target_predictions(bx, by, bw, bh, pw, ph, nw, nh)


# In[552]:


## TEACHER
def get_model_target_predictions(bx, by, bw, bh, pw, ph, nw, nh):
    # assume all x,y,w,h are in the [0,1] range
    sigm_inv = lambda x: -np.log(1/x-1)

    xlims = np.linspace(0,1,nw+1)
    ylims = np.linspace(0,1,nh+1)

    nx = np.argwhere(bx<xlims[1:])[0][0]
    ny = np.argwhere(by<ylims[1:])[0][0]
    cx = xlims[nx]
    cy = ylims[ny]

    tx = sigm_inv(bx-cx)
    ty = sigm_inv(by-cy)
    tw = np.log(bw/pw)
    th  = np.log(bh/ph)
    return nx, ny, tx, ty, tw, th


# In[558]:


## TEACHER
from local.lib.rlxmoocapi import submit, session
teacher = session.Session(init.endpoint).login()


# In[566]:


## TEACHER DEFINEGRADER
def grader_03(functions, variables, caller_userid):
  import numpy as np

  # retrieve definitions
  namespace = locals()
  for f in functions.values():
      exec(f, namespace)

  s_get_model_target_predictions = namespace['get_model_target_predictions']

  import os

  def t_get_model_target_predictions(bx, by, bw, bh, pw, ph, nw, nh):
      # assume all x,y,w,h are in the [0,1] range
      sigm_inv = lambda x: -np.log(1/x-1)

      xlims = np.linspace(0,1,nw+1)
      ylims = np.linspace(0,1,nh+1)

      nx = np.argwhere(bx<xlims[1:])[0][0]
      ny = np.argwhere(by<ylims[1:])[0][0]
      cx = xlims[nx]
      cy = ylims[ny]

      tx = sigm_inv(bx-cx)
      ty = sigm_inv(by-cy)
      tw = np.log(bw/pw)
      th  = np.log(bh/ph)
      return nx, ny, tx, ty, tw, th

  msg = "testing with 100 random calls"

  for _ in range(20):
    nw, nh = np.random.randint(6, size=2)+5
    bx, by = np.round(np.random.random(size=2)*.4+.3,3)
    bw, bh = np.round(np.random.random(size=2)*.25,3)
    pw, ph = np.round(np.r_[bw, bh] * (1+np.random.random(size=2)*0.3-0.15),3)

    t_k = t_get_model_target_predictions(bx, by, bw, bh, pw, ph, nw, nh)
    s_k = s_get_model_target_predictions(bx, by, bw, bh, pw, ph, nw, nh)

    msg = ""
    if not np.allclose (t_k, s_k, atol=1e-3):
        msg += '<b>ERROR</b><br/>'
        msg += f'using <tt>nw={nw}, nh={nh}, bx={bx}, by={by}, bw={bw}, bh={bh}, pw={pw}, ph={ph}</tt><br/>'
        msg += f'expected <tt>{t_k}</tt><br/>'
        msg += f'but obtained <tt>{s_k}</tt>'

        return 0, msg
  return 5, "correct"

source_functions_names_03 = ['get_model_target_predictions']
source_variables_names_03 = []


# In[567]:


## TEACHER
import inspect
teacher.run_grader_locally("grader_03", source_functions_names_03, source_variables_names_03, locals())


# In[568]:


## TEACHER SETGRADER
import inspect
teacher.set_grader(init.course_id, "L04.03", 'T3',
                  inspect.getsource(grader_03), 'grader_03',
                  source_functions_names_03, source_variables_names_03)


# **Registra tu solución en linea**

# In[569]:


student.submit_task(namespace=globals(), task_id='T3');


# In[5]:


## TEACHER
# --- CREATE or OVERWRITE STUDENTS NOTEBOOK --- 
import init
from local.lib.rlxmoocapi import utils
student_notebook_fname = utils.convert_this_notebook_to_student()


# In[ ]:




