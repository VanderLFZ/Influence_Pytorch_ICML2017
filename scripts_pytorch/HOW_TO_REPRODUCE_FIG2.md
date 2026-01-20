# 如何复现 Figure 2

## 问题分析

你的图和原始图不一样的原因：

1. **数据量问题**：原始图有500个散点，但快速测试版本（`test_influence.py`）只有10个点
2. **计算范围**：原始版本对**所有55000个训练点**计算influence，选择top 500，然后逐个retrain
3. **时间成本**：完整版本需要retrain 500次模型，耗时30-60分钟

## 三个版本的对比

### 1. 快速测试版（2-3分钟）
```bash
python test_influence.py          # 只测试10个训练点
python test_influence_viz.py      # 生成简单的可视化
```
- ✓ 快速验证代码正确性
- ✗ 只有10个点，不是Figure 2

### 2. 简化版（10-15分钟）
修改 `train_mnist_logreg.py` 中的参数：
```python
num_to_remove=50  # 改为50个点而不是500
```
然后运行：
```bash
python train_mnist_logreg.py
python fig2_approx.py
```
- ✓ 更快完成
- ✓ 可以看到趋势
- ✗ 点数较少，不完全匹配原图

### 3. 完整版（30-60分钟）⭐
```bash
python train_mnist_logreg.py      # 计算所有55000点的influence，retrain 500次
python fig2_approx.py             # 生成Figure 2
```
- ✓ 完全复现原始Figure 2
- ✓ 500个数据点
- ✗ 需要较长时间

## 原始逻辑详解

根据原始TensorFlow代码（`scripts/train_mnist_logreg.py` 和 `influence/experiments.py`）：

```python
# 步骤1：训练模型
model.train()

# 步骤2：对所有55000个训练点计算influence
# remove_type='maxinf' 意味着选择影响最大的点
all_influences = model.get_influence_on_test_loss(
    [test_idx],                              # 测试点8
    np.arange(55000),                        # 所有训练点
    approx_type='cg'                         # 使用共轭梯度
)

# 步骤3：选择top 500个影响最大的点
indices_to_remove = np.argsort(np.abs(all_influences))[-500:]

# 步骤4：对这500个点，逐个retrain模型
for idx in indices_to_remove:
    # 移除该点，retrain模型
    retrained_model = retrain_without(idx)

    # 测量实际的loss变化
    actual_diff = new_loss - original_loss

    # 和预测的influence对比
    predicted_diff = all_influences[idx]

# 步骤5：LiSSA近似
lissa_influences = model.get_influence_on_test_loss(
    [test_idx],
    indices_to_remove,
    approx_type='lissa'
)

# 步骤6：保存结果并画图
# actual vs predicted_cg  -> Linear (exact)
# actual vs lissa         -> Linear (approx)
```

## 为什么我的图只有10个点？

因为`test_influence.py`设计为快速测试：
```python
train_indices = np.arange(10)  # 只测试10个点
```

要得到完整的500点图，必须：
1. 对所有训练数据计算influence
2. 选择top 500
3. Retrain 500次

## 运行完整版本

```bash
# 确保在正确目录
cd scripts_pytorch

# 运行完整训练（预计30-60分钟）
python train_mnist_logreg.py

# 生成Figure 2
python fig2_approx.py
```

**预期输出**：
- `output_pytorch/mnist_logreg_pytorch_retraining-500.npz` - 包含500个数据点
- `output_pytorch/fig2_approx_pytorch.png` - 和原图一样的散点图

## 加速技巧

如果觉得太慢，可以：

1. **减少retraining次数**：
```python
# 在 train_mnist_logreg.py 中
num_to_remove = 100  # 从500改为100
```

2. **使用GPU**：
```python
# 在创建模型时
model = LogisticRegressionModel(
    ...,
    device='cuda'  # 使用GPU
)
```

3. **减少训练轮数**：
```python
# 在 retrain_without_point 中
num_epochs = 50  # 从100改为50
```

## 预期的Figure 2

原始图应该显示：
- **Linear (exact)**: 500个点紧密分布在对角线附近，相关系数~0.9
- **Linear (approx)**: 500个点也在对角线附近，稍微分散，相关系数~0.85
- **CNN**: 100个点（如果有CNN数据）

## 检查结果

运行后检查：
```python
import numpy as np
data = np.load('output_pytorch/mnist_logreg_pytorch_retraining-500.npz')
print(f"数据点数量: {len(data['actual_loss_diffs'])}")  # 应该是500
print(f"Influence范围: [{data['predicted_loss_diffs_cg'].min():.4f}, {data['predicted_loss_diffs_cg'].max():.4f}]")
```

如果数据点不是500个，说明训练脚本有问题。
