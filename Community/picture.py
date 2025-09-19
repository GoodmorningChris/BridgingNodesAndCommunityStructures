import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('importance.csv')

df = df.sort_values(by='scores', ascending=True)

plt.figure(figsize=(10, len(df) * 0.4))  # 高度根据特征数量自适应
plt.barh(df['feature'], df['scores'], color='skyblue')
plt.xlabel('Importance Score')
plt.title('Feature Importance')
plt.tight_layout()
plt.savefig('features_importance.jpg', dpi=300)

plt.show()
plt.close()