# ============================================================
# PACE模型 - ASD儿童发展结果预测系统
# Predictive ASD Clinical Estimator
# 作者：PACE研究团队
# 环境：Python 3.12
# ============================================================

# ============================================================
# 【模块0】导入所有必要库
# ============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from sklearn.linear_model import LinearRegression, BayesianRidge
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.impute import SimpleImputer
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体支持（适配中文环境）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("PACE模型初始化完成")
print("=" * 60)
# ============================================================
# 【模块1】数据输入与生成
# 作用：模拟真实机构数据结构，方便替换为真实CSV数据
# 说明：实际使用时将 df = pd.read_csv('your_data.csv') 替换下方代码
# ============================================================

np.random.seed(42)  # 固定随机种子，保证结果可复现
N = 150  # 模拟150名儿童样本（汉灵50 + ELIM 100）

# ------ 生成模拟数据 ------
data = {
    # 基本人口学变量
    'child_id': [f'ASD_{i:03d}' for i in range(1, N+1)],
    'age_months': np.random.randint(24, 84, N),       # 年龄（月），范围2-7岁
    'gender': np.random.choice([0, 1], N,             # 性别：0=女，1=男
                                p=[0.2, 0.8]),         # ASD男:女约4:1

    # 临床变量（并发症采用独热编码）
    # 注：缺少用药史时，此处留空或标记为-1
    'complication_epilepsy':    np.random.choice([0, 1], N, p=[0.85, 0.15]),
    'complication_ADHD':        np.random.choice([0, 1], N, p=[0.75, 0.25]),
    'complication_intellectual': np.random.choice([0, 1], N, p=[0.60, 0.40]),
    'complication_anxiety':     np.random.choice([0, 1], N, p=[0.80, 0.20]),

    # 基线发展评估得分（起始点 - startpoint）
    # 来源：PEP-3 / VB-MAPP / Gesell三种工具
    'lang_baseline':    np.random.normal(45, 15, N).clip(5, 100),   # 语言发展
    'social_baseline':  np.random.normal(40, 12, N).clip(5, 100),   # 社交发展
    'motor_baseline':   np.random.normal(50, 18, N).clip(5, 100),   # 肌肉/运动发展

    # 终点评估得分（endpoint - 1年后）
    # 注：真实研究中这是纵向随访数据
    'lang_endpoint':    np.random.normal(60, 18, N).clip(5, 100),
    'social_endpoint':  np.random.normal(55, 15, N).clip(5, 100),
    'motor_endpoint':   np.random.normal(65, 20, N).clip(5, 100),

    # 干预指标
    'therapy_months':        np.random.randint(6, 24, N),    # 干预持续月数
    'assessment_tool':       np.random.choice(['PEP3', 'VBMAPP', 'Gesell'], N),
    'institution':           np.random.choice(['Hanling', 'ELIM'], N,
                                              p=[0.33, 0.67]),
}

df = pd.DataFrame(data)

# ------ 模拟缺失数据（反映真实数据不完整性）------
# 约15%的样本缺少某些记录
missing_idx = np.random.choice(df.index, size=int(N*0.15), replace=False)
df.loc[missing_idx[:10], 'therapy_months'] = np.nan
df.loc[missing_idx[10:], 'complication_ADHD'] = np.nan

print(f"数据加载完成：共 {N} 名儿童，{df.shape[1]} 个变量")
print(f"数据预览：\n{df.head()}")
print(f"\n缺失值统计：\n{df.isnull().sum()[df.isnull().sum() > 0]}")
# ============================================================
# 【模块2】数据预处理
# 作用：计算因变量（增长率），处理缺失值，编码分类变量
# ============================================================

print("\n" + "="*60)
print("【模块2】数据预处理")
print("="*60)

# ------ 2.1 计算核心因变量：三个领域的增长率 ------
# 公式：Y = (endpoint - startpoint) / startpoint
# 这是PACE模型的核心因变量，反映"进步速度"

df['lang_growth_rate']   = (df['lang_endpoint']   - df['lang_baseline'])   / df['lang_baseline']
df['social_growth_rate'] = (df['social_endpoint']  - df['social_baseline']) / df['social_baseline']
df['motor_growth_rate']  = (df['motor_endpoint']   - df['motor_baseline'])  / df['motor_baseline']

# 综合发展增长率（三域平均，作为主要预测目标）
df['composite_growth_rate'] = (df['lang_growth_rate'] +
                                df['social_growth_rate'] +
                                df['motor_growth_rate']) / 3

print("✓ 因变量计算完成（增长率）")
print(df[['lang_growth_rate', 'social_growth_rate',
          'motor_growth_rate', 'composite_growth_rate']].describe().round(3))

# ------ 2.2 处理缺失值 ------
# 策略：连续变量用中位数填补（对异常值稳健），分类变量用众数填补
# 理由：小样本(N≈150)不适合删除有缺失的行，会损失统计功效

imputer_median = SimpleImputer(strategy='median')
imputer_mode   = SimpleImputer(strategy='most_frequent')

continuous_cols = ['therapy_months']
categorical_cols = ['complication_ADHD', 'complication_epilepsy',
                    'complication_intellectual', 'complication_anxiety']

df[continuous_cols]  = imputer_median.fit_transform(df[continuous_cols])
df[categorical_cols] = imputer_mode.fit_transform(df[categorical_cols])

print(f"\n✓ 缺失值处理完成")
print(f"处理后缺失值总数：{df.isnull().sum().sum()}")

# ------ 2.3 编码分类变量 ------
# 性别已是0/1编码，并发症已是二值变量
# 评估工具和机构进行独热编码（避免虚假序数关系）
df_encoded = pd.get_dummies(df,
                             columns=['assessment_tool', 'institution'],
                             drop_first=True,    # 避免完全多重共线性
                             dtype=int)

# 删除不需要的列（ID和原始端点分数不进入特征矩阵）
cols_to_drop = ['child_id', 'lang_endpoint', 'social_endpoint', 'motor_endpoint',
                'lang_growth_rate', 'social_growth_rate', 'motor_growth_rate']
df_model = df_encoded.drop(columns=cols_to_drop)

print(f"\n✓ 特征工程完成，特征矩阵维度：{df_model.shape}")
print(f"特征列表：{list(df_model.columns)}")
# ============================================================
# 【模块3】Z-Score标准化
# 作用：将来自不同量表(PEP-3/VB-MAPP/Gesell)的原始分数
#       转化为统一的标准化分数，使跨工具比较具有数学可比性
# ============================================================

print("\n" + "="*60)
print("【模块3】Z-Score标准化")
print("="*60)

# 定义需要标准化的连续特征
# 注意：二值变量（性别、并发症）不需要标准化
features_to_scale = ['age_months', 'lang_baseline', 'social_baseline',
                     'motor_baseline', 'therapy_months']

# 定义目标变量
target = 'composite_growth_rate'

# 提取特征矩阵和目标向量
feature_cols = (features_to_scale +
                ['gender',
                 'complication_epilepsy', 'complication_ADHD',
                 'complication_intellectual', 'complication_anxiety'] +
                [c for c in df_model.columns if 'assessment_tool' in c or 'institution' in c])

X = df_model[feature_cols].copy()
y = df_model[target].copy()

# 标准化：Z = (X - μ) / σ
# 只对连续变量进行标准化，二值变量保持原样
scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[features_to_scale] = scaler.fit_transform(X[features_to_scale])

print("✓ Z-Score标准化完成")
print("\n标准化前后对比（age_months示例）：")
print(f"  标准化前：均值={X['age_months'].mean():.2f}, 标准差={X['age_months'].std():.2f}")
print(f"  标准化后：均值={X_scaled['age_months'].mean():.4f}, 标准差={X_scaled['age_months'].std():.4f}")
print(f"\n  → Z-Score使得μ≈0, σ≈1，不同量表的分数现在可以直接比较")

# 划分训练集和测试集（80/20，保留20%用于独立验证）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"\n✓ 数据集划分：训练集 {len(X_train)} 条，测试集 {len(X_test)} 条")
# ============================================================
# 【模块4】探索性数据分析 - 相关性热力图
# 作用：可视化各变量间的线性相关性
#       帮助识别最强预测因子，检测多重共线性风险
# ============================================================

print("\n" + "="*60)
print("【模块4】热力图分析")
print("="*60)

# 构建用于热力图的分析数据框（包含因变量）
heatmap_cols = ['composite_growth_rate', 'lang_growth_rate', 'social_growth_rate',
                'motor_growth_rate', 'age_months', 'gender',
                'lang_baseline', 'social_baseline', 'motor_baseline',
                'complication_epilepsy', 'complication_ADHD',
                'complication_intellectual', 'complication_anxiety',
                'therapy_months']

# 合并原始增长率数据
df_heatmap = df[heatmap_cols].copy()

# 计算Pearson相关矩阵
corr_matrix = df_heatmap.corr()

# 绘制热力图
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# ------ 图1：完整相关矩阵 ------
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # 只显示下三角
sns.heatmap(corr_matrix,
            mask=mask,
            annot=True,
            fmt='.2f',
            cmap='RdBu_r',      # 红(正相关)-白-蓝(负相关)
            center=0,
            vmin=-1, vmax=1,
            linewidths=0.5,
            ax=axes[0],
            cbar_kws={'label': 'Pearson r'})
axes[0].set_title('PACE模型：变量相关性热力图\n（完整矩阵下三角）',
                   fontsize=14, fontweight='bold', pad=15)
axes[0].tick_params(axis='x', rotation=45)
axes[0].tick_params(axis='y', rotation=0)

# ------ 图2：聚焦于因变量的相关性条形图 ------
target_corr = corr_matrix['composite_growth_rate'].drop('composite_growth_rate').sort_values()
colors = ['#d73027' if x > 0 else '#4575b4' for x in target_corr]
target_corr.plot(kind='barh', ax=axes[1], color=colors, edgecolor='black', linewidth=0.5)
axes[1].axvline(x=0, color='black', linewidth=1)
axes[1].axvline(x=0.3, color='gray', linewidth=1, linestyle='--', label='r=0.3 参考线')
axes[1].axvline(x=-0.3, color='gray', linewidth=1, linestyle='--')
axes[1].set_title('各预测变量与综合增长率的相关性\n（按强度排序）',
                   fontsize=14, fontweight='bold')
axes[1].set_xlabel('Pearson相关系数 (r)')
axes[1].legend()

plt.tight_layout(pad=3.0)
plt.savefig('PACE_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ 热力图已保存为 PACE_heatmap.png")

# 输出强相关变量（|r| > 0.3）
print("\n与综合增长率显著相关的变量（|r| > 0.3）：")
strong_corr = target_corr[abs(target_corr) > 0.3]
if len(strong_corr) > 0:
    print(strong_corr.to_string())
else:
    print("  → 模拟数据中暂无强相关，真实数据中可能呈现不同模式")
    # ============================================================
# 【模块5】多元线性回归模型（MLR）
# 作用：建立PACE核心预测模型
#       Y = β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ + ε
# ============================================================

print("\n" + "="*60)
print("【模块5】多元线性回归模型建立")
print("="*60)

# ------ 5.1 模型训练 ------
mlr_model = LinearRegression()
mlr_model.fit(X_train, y_train)

# ------ 5.2 预测与评估 ------
y_pred_train = mlr_model.predict(X_train)
y_pred_test  = mlr_model.predict(X_test)

# 计算核心评估指标
mae_train  = mean_absolute_error(y_train, y_pred_train)
mae_test   = mean_absolute_error(y_test, y_pred_test)
r2_train   = r2_score(y_train, y_pred_train)
r2_test    = r2_score(y_test, y_pred_test)
rmse_test  = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"{'指标':<20} {'训练集':>12} {'测试集':>12}")
print("-" * 45)
print(f"{'MAE (平均绝对误差)':<20} {mae_train:>12.4f} {mae_test:>12.4f}")
print(f"{'R² (决定系数)':<20} {r2_train:>12.4f} {r2_test:>12.4f}")
print(f"{'RMSE (均方根误差)':<20} {'---':>12} {rmse_test:>12.4f}")

# ------ 5.3 系数解析表 ------
coef_df = pd.DataFrame({
    '特征': X_train.columns,
    '系数β': mlr_model.coef_,
    '|系数|': np.abs(mlr_model.coef_)
}).sort_values('|系数|', ascending=False)

coef_df['方向'] = coef_df['系数β'].apply(lambda x: '促进进步↑' if x > 0 else '抑制进步↓')

print(f"\n截距β₀ = {mlr_model.intercept_:.4f}")
print("\n回归系数表（按重要性排序）：")
print(coef_df[['特征', '系数β', '方向']].to_string(index=False))

# ------ 5.4 K折交叉验证（防止过拟合）------
print("\n--- K=5折交叉验证（评估模型泛化能力）---")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores_r2  = cross_val_score(mlr_model, X_scaled, y, cv=kf, scoring='r2')
cv_scores_mae = cross_val_score(mlr_model, X_scaled, y, cv=kf,
                                 scoring='neg_mean_absolute_error')

print(f"R²均值: {cv_scores_r2.mean():.4f} ± {cv_scores_r2.std():.4f}")
print(f"MAE均值: {(-cv_scores_mae).mean():.4f} ± {(-cv_scores_mae).std():.4f}")

# 过拟合检测
overfit_gap = r2_train - r2_test
if overfit_gap > 0.1:
    print(f"\n⚠ 警告：训练集R²比测试集高{overfit_gap:.3f}，存在一定过拟合风险")
    print("  → 建议：收集更多数据，或考虑Ridge正则化")
else:
    print(f"\n✓ 过拟合检测通过：训练/测试R²差值={overfit_gap:.3f} < 0.10")
# ============================================================
# 【模块6】统计假设检验
# 作用：验证MLR模型的四大基本假设是否成立
#       这决定了模型推断的统计有效性
# ============================================================

print("\n" + "="*60)
print("【模块6】模型统计假设检验")
print("="*60)

residuals = y_test - y_pred_test  # 残差

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('PACE MLR模型 - 四大统计假设检验', fontsize=16, fontweight='bold')

# ------ 检验1：残差正态性（Shapiro-Wilk检验）------
stat_sw, p_sw = stats.shapiro(residuals)
axes[0, 0].hist(residuals, bins=20, edgecolor='black',
                color='steelblue', alpha=0.7, density=True)
x_norm = np.linspace(residuals.min(), residuals.max(), 100)
axes[0, 0].plot(x_norm,
                stats.norm.pdf(x_norm, residuals.mean(), residuals.std()),
                'r-', linewidth=2, label='正态分布曲线')
axes[0, 0].set_title(f'假设1：残差正态性\nShapiro-Wilk: W={stat_sw:.3f}, p={p_sw:.3f}')
axes[0, 0].set_xlabel('残差值')
axes[0, 0].legend()
conclusion_1 = "✓ 通过（p>0.05，残差近似正态）" if p_sw > 0.05 else "⚠ 违反（考虑数据转换）"
print(f"检验1 残差正态性：{conclusion_1}")

# ------ 检验2：同方差性（残差vs预测值散点图）------
axes[0, 1].scatter(y_pred_test, residuals, alpha=0.6, color='orange', edgecolor='black')
axes[0, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
# 添加LOWESS趋势线用于视觉判断
axes[0, 1].set_title('假设2：同方差性（Homoscedasticity）\n残差 vs 预测值')
axes[0, 1].set_xlabel('预测值')
axes[0, 1].set_ylabel('残差')
print("检验2 同方差性：请检查散点是否随机分散在0附近（无明显喇叭形）")

# ------ 检验3：Q-Q图（正态性可视化）------
(osm, osr), (slope, intercept, r_qq) = stats.probplot(residuals, dist='norm')
axes[1, 0].plot(osm, osr, 'o', alpha=0.5, color='green')
axes[1, 0].plot(osm, slope * np.array(osm) + intercept, 'r-', linewidth=2)
axes[1, 0].set_title(f'假设3：Q-Q正态概率图\nr={r_qq:.3f}')
axes[1, 0].set_xlabel('理论分位数')
axes[1, 0].set_ylabel('样本分位数')
print(f"检验3 Q-Q图相关系数：r={r_qq:.3f}（越接近1越正态）")

# ------ 检验4：预测值 vs 真实值 ------
axes[1, 1].scatter(y_test, y_pred_test, alpha=0.6,
                   color='purple', edgecolor='black', s=60)
perfect_line = np.linspace(y_test.min(), y_test.max(), 100)
axes[1, 1].plot(perfect_line, perfect_line, 'r--', linewidth=2, label='完美预测线')
axes[1, 1].set_title(f'预测值 vs 真实值\nR²={r2_test:.4f}, MAE={mae_test:.4f}')
axes[1, 1].set_xlabel('真实增长率')
axes[1, 1].set_ylabel('预测增长率')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('PACE_model_diagnostics.png', dpi=300, bbox_inches='tight')
plt.show()
print("\n✓ 模型诊断图已保存为 PACE_model_diagnostics.png")

# ------ 5：多重共线性检验（VIF）------
print("\n--- 方差膨胀因子(VIF)检验（多重共线性）---")
from numpy.linalg import matrix_rank

def calculate_vif(X_df):
    """计算每个特征的VIF值"""
    vif_data = []
    X_arr = X_df.values
    for i, col in enumerate(X_df.columns):
        # 用其他变量回归该变量
        others = np.delete(X_arr, i, axis=1)
        reg = LinearRegression().fit(others, X_arr[:, i])
        r2  = reg.score(others, X_arr[:, i])
        vif  = 1 / (1 - r2) if r2 < 1 else float('inf')
        vif_data.append({'特征': col, 'VIF': round(vif, 2)})
    return pd.DataFrame(vif_data).sort_values('VIF', ascending=False)

vif_df = calculate_vif(X_scaled)
print(vif_df.to_string(index=False))
print("\n判断标准：VIF < 5 = 无共线性，5-10 = 中度，>10 = 严重共线性")
high_vif = vif_df[vif_df['VIF'] > 5]
if len(high_vif) > 0:
    print(f"⚠ 以下变量存在共线性风险：{list(high_vif['特征'])}")
else:
    print("✓ 所有变量VIF < 5，无严重多重共线性")
    # ============================================================
# 【模块7】贝叶斯不确定性分析
# 作用：
#   1. 为每个预测提供置信区间（不只是点估计）
#   2. 识别"高不确定性"样本（数据稀疏区域的预测需谨慎）
#   3. 对小样本(N≈150)提供比传统MLR更稳健的推断
#   4. 量化每个特征系数的不确定性范围
# ============================================================

print("\n" + "="*60)
print("【模块7】贝叶斯不确定性分析")
print("="*60)

# ------ 7.1 贝叶斯岭回归（自动正则化 + 不确定性量化）------
# BayesianRidge同时输出预测值和预测标准差
bayesian_model = BayesianRidge(
    max_iter=500,
    tol=1e-6,
    compute_score=True   # 计算边际对数似然（模型选择依据）
)
bayesian_model.fit(X_train, y_train)

# 获取预测均值和标准差（不确定性）
y_pred_bayes, y_std_bayes = bayesian_model.predict(X_test, return_std=True)

# ------ 7.2 评估贝叶斯模型性能 ------
mae_bayes = mean_absolute_error(y_test, y_pred_bayes)
r2_bayes  = r2_score(y_test, y_pred_bayes)

print(f"\n{'对比':<30} {'传统MLR':>12} {'贝叶斯岭回归':>14}")
print("-" * 58)
print(f"{'测试集MAE':<30} {mae_test:>12.4f} {mae_bayes:>14.4f}")
print(f"{'测试集R²':<30} {r2_test:>12.4f} {r2_bayes:>14.4f}")

# ------ 7.3 置信区间可视化 ------
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('PACE模型 - 贝叶斯不确定性分析', fontsize=15, fontweight='bold')

# 按预测不确定性大小排序（便于可视化）
sort_idx = np.argsort(y_std_bayes)
x_plot   = np.arange(len(y_test))

# 图1：预测值 + 95%置信区间（±1.96σ）
ax = axes[0]
ax.fill_between(x_plot,
                y_pred_bayes[sort_idx] - 1.96 * y_std_bayes[sort_idx],
                y_pred_bayes[sort_idx] + 1.96 * y_std_bayes[sort_idx],
                alpha=0.3, color='blue', label='95% 置信区间')
ax.fill_between(x_plot,
                y_pred_bayes[sort_idx] - y_std_bayes[sort_idx],
                y_pred_bayes[sort_idx] + y_std_bayes[sort_idx],
                alpha=0.5, color='cornflowerblue', label='68% 置信区间')
ax.plot(x_plot, y_pred_bayes[sort_idx], 'b-', linewidth=2, label='贝叶斯预测均值')
ax.scatter(x_plot, y_test.values[sort_idx], color='red', s=30,
           zorder=5, label='真实值', alpha=0.7)
ax.set_xlabel('样本（按不确定性升序排列）')
ax.set_ylabel('综合增长率')
ax.set_title('预测置信区间\n（越靠右=不确定性越大）')
ax.legend(loc='upper left')

# 图2：不确定性分层 - 识别"高风险"预测样本
ax2 = axes[1]
uncertainty_threshold = np.percentile(y_std_bayes, 75)  # 75百分位为高不确定性

colors_unc = ['#d73027' if s > uncertainty_threshold else '#4575b4'
              for s in y_std_bayes]
ax2.scatter(y_pred_bayes, y_std_bayes, c=colors_unc,
            s=60, alpha=0.7, edgecolor='black', linewidth=0.5)
ax2.axhline(y=uncertainty_threshold, color='orange',
            linestyle='--', linewidth=2,
            label=f'高不确定性阈值 (σ={uncertainty_threshold:.3f})')
ax2.set_xlabel('预测增长率')
ax2.set_ylabel('预测标准差 σ（不确定性）')
ax2.set_title('预测不确定性分层图\n红色=需谨慎解读的高不确定性样本')
ax2.legend()

# 标注高不确定性比例
high_unc_pct = (y_std_bayes > uncertainty_threshold).mean() * 100
ax2.text(0.02, 0.95, f'高不确定性样本：{high_unc_pct:.0f}%',
         transform=ax2.transAxes, fontsize=10, color='red',
         verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('PACE_bayesian_uncertainty.png', dpi=300, bbox_inches='tight')
plt.show()
print("✓ 贝叶斯不确定性图已保存为 PACE_bayesian_uncertainty.png")

# ------ 7.4 系数不确定性：权重均值 ± 标准差 ------
coef_uncertainty = pd.DataFrame({
    '特征': X_train.columns,
    '系数均值': bayesian_model.coef_,
    '系数标准差': np.sqrt(np.diag(bayesian_model.sigma_)),  # 后验协方差矩阵对角线
}).assign(
    下界=lambda x: x['系数均值'] - 1.96 * x['系数标准差'],
    上界=lambda x: x['系数均值'] + 1.96 * x['系数标准差'],
    是否显著=lambda x: ~((x['下界'] < 0) & (x['上界'] > 0))  # 95%CI不跨0
).sort_values('系数均值', key=abs, ascending=False)

print("\n贝叶斯系数不确定性表（95%置信区间）：")
print(coef_uncertainty[['特征', '系数均值', '系数标准差',
                          '下界', '上界', '是否显著']].to_string(index=False))

significant_features = coef_uncertainty[coef_uncertainty['是否显著']]['特征'].tolist()
print(f"\n✓ 统计显著预测因子（95%CI不跨零）：{significant_features}")
# ============================================================
# 【模块8】Bootstrap不确定性（弥补小样本限制）
# 作用：在N≈150的小样本条件下，通过重采样
#       估计系数的采样分布，提供更可靠的置信区间
# ============================================================

print("\n" + "="*60)
print("【模块8】Bootstrap置信区间估计（针对小样本）")
print("="*60)

N_BOOTSTRAP = 1000  # Bootstrap迭代次数

bootstrap_coefs = []
bootstrap_r2    = []

np.random.seed(42)
for i in range(N_BOOTSTRAP):
    # 有放回抽样
    idx = np.random.choice(len(X_train), size=len(X_train), replace=True)
    X_boot = X_train.iloc[idx]
    y_boot = y_train.iloc[idx]

    model_boot = LinearRegression()
    model_boot.fit(X_boot, y_boot)

    bootstrap_coefs.append(model_boot.coef_)
    bootstrap_r2.append(model_boot.score(X_test, y_test))

bootstrap_coefs = np.array(bootstrap_coefs)
bootstrap_r2    = np.array(bootstrap_r2)

# 计算95%置信区间（百分位法）
ci_lower = np.percentile(bootstrap_coefs, 2.5, axis=0)
ci_upper = np.percentile(bootstrap_coefs, 97.5, axis=0)

bootstrap_summary = pd.DataFrame({
    '特征':       X_train.columns,
    'Bootstrap均值':  bootstrap_coefs.mean(axis=0).round(4),
    'Bootstrap标准误': bootstrap_coefs.std(axis=0).round(4),
    '95%CI下界':   ci_lower.round(4),
    '95%CI上界':   ci_upper.round(4),
    '稳健显著':     [(ci_lower[i] > 0 or ci_upper[i] < 0)
                      for i in range(len(X_train.columns))]
}).sort_values('Bootstrap均值', key=abs, ascending=False)

print("Bootstrap系数稳定性检验：")
print(bootstrap_summary.to_string(index=False))
print(f"\nBootstrap R²: {bootstrap_r2.mean():.4f} ± {bootstrap_r2.std():.4f}")
print(f"R² 95%CI: [{np.percentile(bootstrap_r2, 2.5):.4f}, "
      f"{np.percentile(bootstrap_r2, 97.5):.4f}]")
# ============================================================
# 【模块9】最终汇总报告
# ============================================================

print("\n" + "="*60)
print("PACE模型 - 完整分析汇总报告")
print("="*60)

print("""
╔══════════════════════════════════════════════════════════╗
║           PACE模型分析结果汇总                           ║
╠══════════════════════════════════════════════════════════╣
║ 样本量：150名ASD儿童                                     ║
║ 因变量：1年综合发展增长率                                ║
║ 预测变量：年龄、性别、并发症(4类)、三域基线分数、干预时长║
╠══════════════════════════════════════════════════════════╣""")

print(f"║ 多元线性回归 MAE:   {mae_test:.4f}                              ║")
print(f"║ 多元线性回归 R²:    {r2_test:.4f}                              ║")
print(f"║ 贝叶斯岭回归 MAE:   {mae_bayes:.4f}                              ║")
print(f"║ 贝叶斯岭回归 R²:    {r2_bayes:.4f}                              ║")
print(f"║ Bootstrap R² CI:  [{np.percentile(bootstrap_r2,2.5):.4f}, {np.percentile(bootstrap_r2,97.5):.4f}]                     ║")

print("""╠══════════════════════════════════════════════════════════╣
║ 生成文件：                                               ║
║   · PACE_heatmap.png          相关性热力图               ║
║   · PACE_model_diagnostics.png 模型假设检验图            ║
║   · PACE_bayesian_uncertainty.png 贝叶斯不确定性图       ║
╚══════════════════════════════════════════════════════════╝""")