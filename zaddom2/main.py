import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

df = pd.read_csv('StudentsPerformance.csv')

# print(df)
df.info()
print(df.isnull().sum())

math_scores = df['math score']
reading_scores = df['reading score']
writing_scores = df['writing score']

subjects = ['math score', 'reading score', 'writing score']

# ogolne
for subject in subjects:
    plt.figure()
    sns.histplot(df, x=subject, kde=True)
    plt.title(f"{subject}")
    plt.savefig(f"hist_{subject[:4]}")

for subject in subjects:
    print(stats.shapiro(df[subject]))
    plt.figure()
    stats.probplot(df[subject], plot=plt)
    plt.savefig(f"qq_{subject[:4]}")

for subject in subjects:
    plt.figure()
    sns.boxplot(data=df, x=subject)
    plt.title(f"{subject}")
    plt.savefig(f"box_{subject[:4]}")
    
print(df.describe())

# porownanie
for subject in subjects:
    plt.figure()
    sns.boxplot(data=df, x=subject, y="gender")
    plt.title(f"{subject} gender comparison")
    plt.savefig(f"comp_box_{subject[:4]}")

for subject in subjects:
    print(f"{subject}")
    print(f"median\n{df.groupby(['gender'])[subject].median()}\n")
    print(f"mean\n{df.groupby(['gender'])[subject].mean()}\n")
    print(f"max\n{df.groupby(['gender'])[subject].max()}\n")
    print(f"min\n{df.groupby(['gender'])[subject].min()}\n")
    print(f"quantile25\n{df.groupby(['gender'])[subject].quantile(0.25)}\n")
    print(f"quantile75\n{df.groupby(['gender'])[subject].quantile(0.75)}\n")



    
# korelacja
corr_heatmap = df[['math score', 'reading score', 'writing score']].corr()

plt.figure()
sns.heatmap(corr_heatmap, cmap="coolwarm", annot=True)
plt.title(f"Correlation heatmap")
plt.savefig(f"heatmap")