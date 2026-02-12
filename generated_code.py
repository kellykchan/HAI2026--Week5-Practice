import pandas as pd
import numpy as np

df = pd.read_csv('temp_data.csv')

print(df[df['Release Year'] == 1996]['Genre'].value_counts())