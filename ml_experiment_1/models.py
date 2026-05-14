# 导入逻辑回归和K近邻分类器
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


def train_models(X_train, y_train, random_state=42):
    """训练逻辑回归和K近邻模型"""
    # 初始化逻辑回归模型，设置最大迭代次数和随机种子
    lr = LogisticRegression(max_iter=1000, random_state=random_state)
    lr.fit(X_train, y_train)  # 拟合训练数据

    # 初始化K近邻分类器，设置邻居数量为5
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)  # 拟合训练数据

    # 将训练好的模型存入字典
    models = {"Logistic Regression": lr, "K-Nearest Neighbors (K=5)": knn}
    return models
