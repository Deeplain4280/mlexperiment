# 导入所需的库
import numpy as np
from sklearn.datasets import load_iris  # 导入鸢尾花数据集
from sklearn.model_selection import train_test_split  # 用于划分训练集和测试集
from sklearn.preprocessing import StandardScaler  # 用于特征标准化


def load_and_preprocess_data(test_size=0.2, random_state=42):
    """加载鸢尾花数据集并进行预处理"""
    # 加载数据集
    iris = load_iris()
    X, y = iris.data, iris.target  # 特征矩阵和标签向量
    feature_names = iris.feature_names  # 特征名称
    target_names = iris.target_names  # 类别名称

    # 划分训练集和测试集，使用分层抽样保持类别比例
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # 特征标准化：使每个特征的均值为0，方差为1
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)  # 在训练集上拟合并转换
    X_test = scaler.transform(X_test)  # 使用训练集的参数转换测试集

    # 构建数据集信息字典
    data_info = {
        "n_samples": X.shape[0],  # 样本总数
        "n_features": X.shape[1],  # 特征数量
        "n_classes": len(target_names),  # 类别数量
        "feature_names": feature_names,  # 特征名称列表
        "target_names": target_names.tolist(),  # 类别名称列表
        "train_size": X_train.shape[0],  # 训练集样本数
        "test_size": X_test.shape[0],  # 测试集样本数
    }

    return X_train, X_test, y_train, y_test, data_info
