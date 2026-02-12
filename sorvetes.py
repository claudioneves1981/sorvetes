#!/usr/bin/env python
# coding: utf-8

# In[1]:


from azure.identity import DefaultAzureCredential, InteractiveBrowserCredential
from azure.ai.ml import MLClient

try:
    credential = DefaultAzureCredential()
    credential.get_token("https://management.azure.com/.default")
except Exception as ex:
    credential = InteractiveBrowserCredential()


# 

# In[2]:


ml_client = MLClient.from_config(credential = credential)


# In[3]:


get_ipython().run_cell_magic('writefile', 'src/sorvetes-training.py', '\nimport pandas as pd\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import roc_auc_score\nfrom sklearn.metrics import roc_curve\n\nprint("Loading data...")\nsorvetes = pd.read_csv(\'sorvetes.csv\')\n\nX,y = sorvetes[["Temperatura"]].values, sorvetes["Vendas"].values\n\nX_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.20, random_state=0)\n\nreg = 0.01\n\nprint("Training a logistic regression model with regularization rate of", reg)\nmodel = LogisticRegression(C=1/reg, solver="liblinear").fit(X_train, y_train)\n\ny_hat = model.predict(X_test)\n\nacc = np.average(y_hat == y_test)\nprint("Accuracy", acc)\n\ny_scores = model.predict_proba(X_test)\nauc = roc_auc_score(y_test,y_scores[:,1])\nprint("AUC", + str(auc))\n')


# In[5]:


from azure.ai.ml import command 

job = command(
    code = "./src",
    command = "python sorvetes-training.py",
    environment="AzureML-sklearn-0.24-ubuntu18.04-py37-cpu@latest",
    compute="cpu-cluster",
    display_name="sorvetes-pythonv2-train",
    experiment_name="sorvetes-training"

)
returned_job = ml_client.create_or_update(job)
aml_url=returned_job.studio_url
print("Monitor your job at", aml_url)

