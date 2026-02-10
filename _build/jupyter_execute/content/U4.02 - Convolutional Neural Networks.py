#!/usr/bin/env python
# coding: utf-8

# # 4.2 - CNNs
# 
# ## Convolutional Neural Networks

# In[1]:


get_ipython().system('wget -nc --no-cache -O init.py -q https://raw.githubusercontent.com/rramosp/2021.deeplearning/main/content/init.py')
import init; init.init(force_download=False); 


# In[2]:





# In[ ]:





# ## Image analytics tasks

# In[3]:


from IPython.display import Image
Image(filename='local/imgs/imgs_tasks.jpeg', width=800)


# ### Explore [COCO Dataset](http://cocodataset.org/)
# 
# **also**
# 
# - Image APIs [Google Cloud Vision](https://cloud.google.com/vision/docs/drag-and-drop)
# - Image Captioning (con CNN + SeqModels!!!) [CloudCV Captioning](http://dbs.cloudcv.org/captioning)
# - Online model training: [Teachable Machine](https://teachablemachine.withgoogle.com/)
# 

# 
# 
# ## Convolutional Neural Networks
# 
# see [https://cloud.google.com/blog/big-data/2017/01/learn-tensorflow-and-deep-learning-without-a-phd](https://cloud.google.com/blog/big-data/2017/01/learn-tensorflow-and-deep-learning-without-a-phd)
# 
# see [filter activation demo](http://ml4a.github.io/demos/convolution_all/) [confusion matrix](http://ml4a.github.io/demos/confusion_cifar/)
# 
# see [The 9 Deep Learning Papers You Should Know](https://adeshpande3.github.io/The-9-Deep-Learning-Papers-You-Need-To-Know-About.html)
# 
# see [A Comprehensive Introduction to Different Types of Convolutions in Deep Learning](https://towardsdatascience.com/a-comprehensive-introduction-to-different-types-of-convolutions-in-deep-learning-669281e58215)
# 
# 

# ## First level filters and activations maps
# 
# the filters in the middle  are applied to the image on the left. Observe, for instance, in what parts of the image the seventh filter of the first row is activated (the one before the last one in the first row).

# In[4]:


Image(filename='local/imgs/cnn_swan.png', width=800)


# ## Hierarchy of filters and activation maps

# In[5]:


Image(filename='local/imgs/cnn_features.png', width=600)


# In[6]:


Image(filename='local/imgs/conv1.jpg', width=800)


# In[7]:


Image(filename='local/imgs/conv2.jpg', width=800)


# otros ejemplos de filtros de primer nivel

# In[8]:


Image(filename='local/imgs/cnn_features2.png', width=600)


# We have a small image dataset based on [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), where each image size is **32x32x3**.

# In[9]:


get_ipython().system('wget -nc https://s3.amazonaws.com/rlx/mini_cifar.h5')


# In[10]:


import h5py
with h5py.File('mini_cifar.h5','r') as h5f:
    x_cifar = h5f["x"][:]
    y_cifar = h5f["y"][:]


# In[11]:


mlutils.show_labeled_image_mosaic(x_cifar, y_cifar)


# In[12]:


x_cifar.shape


# In[13]:


i = np.random.randint(len(x_cifar))
plt.imshow(x_cifar[i].mean(axis=2), cmap=plt.cm.Greys_r)


# In[15]:


from sklearn.model_selection import train_test_split


# In[16]:


x_train, x_test, y_train, y_test = train_test_split(x_cifar, y_cifar, test_size=.25)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)
print("\ndistribution of train classes")
print(pd.Series(y_train).value_counts())
print("\ndistribution of test classes")
print(pd.Series(y_test).value_counts())


# build a Keras model

# In[17]:


def get_conv_model_A(num_classes, img_size=32, compile=True):
    print("using",num_classes,"classes")
    inputs = tf.keras.Input(shape=(img_size,img_size,3), name="input_1")
    layers = tf.keras.layers.Conv2D(15,(3,3), activation="relu", padding="SAME")(inputs)
    layers = tf.keras.layers.Flatten()(layers)
    layers = tf.keras.layers.Dense(16, activation=tf.nn.relu)(layers)
    layers = tf.keras.layers.Dropout(0.2)(layers)
    predictions = tf.keras.layers.Dense(num_classes, activation=tf.nn.softmax, name="output_1")(layers)
    model = tf.keras.Model(inputs = inputs, outputs=predictions)
    if compile:
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
    return model


# In[18]:


num_classes = len(np.unique(y_cifar))
model = get_conv_model_A(num_classes)


# observe the weights initialized and their weights

# In[19]:


weights = model.get_weights()
for i in weights:
    print(i.shape)


# we keep the filters on the first layer to later compare them with the same filters after training.

# In[20]:


initial_w0 = model.get_weights()[0].copy()


# In[21]:


y_test.shape, y_train.shape, x_test.shape, x_train.shape


# In[27]:


num_classes = len(np.unique(y_cifar))

def train(model, batch_size, epochs, model_name=""):
    from time import time
    tensorboard = tf.keras.callbacks.TensorBoard(log_dir="logs/"+model_name+"_"+"{}".format(time()))
    model.reset_states()
    model.fit(x_train, y_train, epochs=epochs, callbacks=[tensorboard],
              batch_size=batch_size,
              validation_data=(x_test, y_test))
    metrics = model.evaluate(x_test, y_test)
    return {k:v for k,v in zip (model.metrics_names, metrics)}


# observe the shapes of model weights obtained above and try to see how they are related to the **output shape** and the **number of parameters**

# In[28]:


model = get_conv_model_A(num_classes)
model.summary()


# In[29]:


train(model, batch_size=32, epochs=10, model_name="model_A")


# In[30]:


test_preds = model.predict(x_test).argmax(axis=1)
mlutils.plot_confusion_matrix(y_test, test_preds, classes=np.r_[0,1,2], normalize=True)


# observe the outp in tensorboard
# 
#     tensorboard --logdir logs

# In[31]:


try:
    get_ipython().run_line_magic('tensorboard', '--logdir logs')

except:
    print ("not in colab")


# first layer filters before training
# 

# In[32]:


mlutils.display_imgs(initial_w0)


# and after training

# In[33]:


w0 = model.get_weights()[0]
print(w0.shape)
mlutils.display_imgs(w0)


# In[34]:


idxs = np.random.permutation(len(x_test))[:5]
preds = model.predict(x_test[idxs])
mlutils.show_preds(x_test[idxs],y_test[idxs], preds)


# ### Let's try a more complex network
# 

# In[35]:


def get_conv_model_B(num_classes, img_size=32, compile=True):
    print ("using",num_classes,"classes")
    inputs = tf.keras.Input(shape=(img_size,img_size,3), name="input_1")
    layers = tf.keras.layers.Conv2D(15,(5,5), activation="relu")(inputs)
    layers = tf.keras.layers.MaxPool2D((2,2))(layers)
    layers = tf.keras.layers.Conv2D(60,(5,5), activation="relu")(layers)
    layers = tf.keras.layers.Flatten()(layers)
    layers = tf.keras.layers.Dense(16, activation=tf.nn.relu)(layers)
    layers = tf.keras.layers.Dropout(0.2)(layers)
    predictions = tf.keras.layers.Dense(num_classes, activation=tf.nn.softmax, name="output_1")(layers)
    model = tf.keras.Model(inputs = inputs, outputs=predictions)
    if compile:
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
    return model


# In[36]:


model = get_conv_model_B(num_classes)
model.summary()
train(model, batch_size=32, epochs=10, model_name="model_B")


# In[37]:


w0 = model.get_weights()[0]
print(w0.shape)
mlutils.display_imgs(w0)


# ### or with larger filters

# In[38]:


def get_conv_model_C(num_classes, img_size=32, compile=True):
    print("using",num_classes,"classes")
    inputs = tf.keras.Input(shape=(img_size,img_size,3), name="input_1")
    layers = tf.keras.layers.Conv2D(96,(11,11), activation="relu")(inputs)
    layers = tf.keras.layers.MaxPool2D((2,2))(layers)
    layers = tf.keras.layers.Conv2D(60,(11,11), activation="relu")(layers)
    layers = tf.keras.layers.Flatten()(layers)
    layers = tf.keras.layers.Dense(16, activation=tf.nn.relu)(layers)
    layers = tf.keras.layers.Dropout(0.2)(layers)
    predictions = tf.keras.layers.Dense(num_classes, activation=tf.nn.softmax, name="output_1")(layers)
    model = tf.keras.Model(inputs = inputs, outputs=predictions)
    if compile:
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
    return model


# In[39]:


model = get_conv_model_C(num_classes)
model.summary()
train(model, batch_size=32, epochs=10, model_name="model_C")


# In[40]:


w0 = model.get_weights()[0]
print(w0.shape)
mlutils.display_imgs(w0)


# In[41]:


i = np.random.randint(len(x_test))
plt.imshow(x_test[i])
plt.axis("off");


# In[42]:


acts = model.layers[1](x_test[i:i+1]).numpy()[0]


# In[43]:


plt.figure(figsize=(10,10))
for i in range(acts.shape[-1]):
    plt.subplot(10,10,i+1)
    plt.imshow(acts[:,:,i], cmap=plt.cm.Greys_r )
    plt.axis("off")


# In[ ]:





# In[44]:


idxs = np.random.permutation(len(x_test))[:5]
preds = model.predict(x_test[idxs])
mlutils.show_preds(x_test[idxs],y_test[idxs], preds)


# see 
# 
# - https://blog.keras.io/how-convolutional-neural-networks-see-the-world.html
# - https://deepdreamgenerator.com/  
# 
# **Class activation maps**
# https://jacobgil.github.io/deeplearning/class-activation-maps

# In[ ]:




