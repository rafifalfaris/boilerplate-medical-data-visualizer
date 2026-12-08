import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 1. Import the data from medical_examination.csv and assign it to the df variable
df = pd.read_csv('medical_examination.csv')

# 2. Add an overweight column to the data
# BMI = weight (kg) / (height (m))^2; overweight if BMI > 25 (1 = overweight, 0 = not)
bmi = df['weight'] / ((df['height'] / 100) ** 2)
df['overweight'] = (bmi > 25).astype(int)

# 3. Normalize data by making 0 always good and 1 always bad
# If cholesterol or gluc is 1, set to 0; if more than 1, set to 1
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)


# 4. Draw the Categorical Plot in the draw_cat_plot function
def draw_cat_plot():
  # 5. Create a DataFrame for the cat plot using pd.melt
  df_cat = pd.melt(
      df,
      id_vars=['cardio'],
      value_vars=[
          'cholesterol',
          'gluc',
          'smoke',
          'alco',
          'active',
          'overweight',
      ],
  )

  # 6. Group and reformat the data in df_cat to split it by cardio and show counts
  df_cat = (
      df_cat.groupby(['cardio', 'variable', 'value'], as_index=False)
      .size()
      .rename(columns={'size': 'total'})
  )

  # 7. Convert the data into long format and create a chart using sns.catplot()
  chart = sns.catplot(
      data=df_cat,
      x='variable',
      y='total',
      hue='value',
      col='cardio',
      kind='bar',
  )

  # 8. Get the figure for the output and store it in the fig variable
  fig = chart.fig

  # 9. Do not modify the next two lines
  fig.savefig('catplot.png')
  return fig


# 10. Draw the Heat Map in the draw_heat_map function
def draw_heat_map():
  # 11. Clean the data in the df_heat variable
  df_heat = df[
      (df['ap_lo'] <= df['ap_hi'])
      & (df['height'] >= df['height'].quantile(0.025))
      & (df['height'] <= df['height'].quantile(0.975))
      & (df['weight'] >= df['weight'].quantile(0.025))
      & (df['weight'] <= df['weight'].quantile(0.975))
  ]

  # 12. Calculate the correlation matrix and store it in the corr variable
  corr = df_heat.corr(numeric_only=True)

  # 13. Generate a mask for the upper triangle and store it in the mask variable
  mask = np.triu(np.ones_like(corr, dtype=bool))

  # 14. Set up the matplotlib figure
  fig, ax = plt.subplots(figsize=(12, 10))

  # 15. Plot the correlation matrix using sns.heatmap()
  sns.heatmap(
      corr,
      mask=mask,
      annot=True,
      fmt='.1f',
      center=0,
      square=True,
      linewidths=0.5,
      cbar_kws={'shrink': 0.5},
      ax=ax,
  )

  # 16. Do not modify the next two lines
  fig.savefig('heatmap.png')
  return fig