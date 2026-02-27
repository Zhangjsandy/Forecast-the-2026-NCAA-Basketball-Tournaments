import pandas as pd

print('='*60)
print('NCAA预测结果统计')
print('='*60)

df = pd.read_csv('output/sub-test.csv')

print(f'预测总数: {len(df)} 场')
print(f'平均概率: {df["Pred"].mean():.4f}')
print(f'最小概率: {df["Pred"].min():.4f}')
print(f'最大概率: {df["Pred"].max():.4f}')
print(f'标准差: {df["Pred"].std():.4f}')
print(f'中位数: {df["Pred"].median():.4f}')

print('='*60)
print('概率分布:')
print(f'  0.0-0.1: {len(df[df["Pred"] < 0.1])} 场 ({100*len(df[df["Pred"] < 0.1])/len(df):.1f}%)')
print(f'  0.1-0.3: {len(df[(df["Pred"] >= 0.1) & (df["Pred"] < 0.3)])} 场 ({100*len(df[(df["Pred"] >= 0.1) & (df["Pred"] < 0.3)])/len(df):.1f}%)')
print(f'  0.3-0.7: {len(df[(df["Pred"] >= 0.3) & (df["Pred"] < 0.7)])} 场 ({100*len(df[(df["Pred"] >= 0.3) & (df["Pred"] < 0.7)])/len(df):.1f}%)')
print(f'  0.7-0.9: {len(df[(df["Pred"] >= 0.7) & (df["Pred"] < 0.9)])} 场 ({100*len(df[(df["Pred"] >= 0.7) & (df["Pred"] < 0.9)])/len(df):.1f}%)')
print(f'  0.9-1.0: {len(df[df["Pred"] >= 0.9])} 场 ({100*len(df[df["Pred"] >= 0.9])/len(df):.1f}%)')

print('='*60)
print('样本预测:')
print(df.head(10).to_string(index=False))
print('='*60)
