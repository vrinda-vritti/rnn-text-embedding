#!/usr/bin/env python
# coding: utf-8

# In[2]:


from tensorflow.keras.preprocessing.text import one_hot


# In[5]:


sent=['the glass of milk',
      'the glass of juice',
      'the cup of tea',
      'I am a good boy',
      'I am a good developer',
      'understand the meaning of the words',
      'your videos are good']


# In[6]:


sent


# In[7]:


#define the vocab size

voc_size = 1000


# In[9]:


#one hot representation

one_hot_repr=[one_hot(words,voc_size) for words in sent]
one_hot_repr


# In[10]:


#word embedding representation

from tensorflow.keras.layers import Embedding
from tensorflow.keras.utils import pad_sequences
from tensorflow.keras.models import Sequential
import numpy as np


# In[11]:


sent_length = 8
embedded_docs = pad_sequences(one_hot_repr,padding='pre', maxlen=sent_length)


# In[12]:


#feature representation
dim = 10


# In[13]:


model = Sequential()
model.add(Embedding(voc_size,dim,input_length=sent_length))
model.compile('adam','mse')


# In[14]:


model.summary()


# In[15]:


model.predict(embedded_docs)


# In[16]:


embedded_docs[0]


# In[17]:


model.predict(embedded_docs[0])


# In[ ]:




