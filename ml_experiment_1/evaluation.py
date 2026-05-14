# 导入数值计算和数据处理库
import numpy as np
import pandas as pd
# 导入 sklearn 中的评估指标
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)


def evaluate_all(models_dict, X_train, y_train, X_test, y_test, target_names):
    """评估所有模型并返回结果"""
    results = []  # 存储各模型的评估指标
    predictions_dict = {}  # 存储各模型的预测结果
    reports = {}  # 存储各模型的分类报告
    confusion_matrices = {}  # 存储各模型的混淆矩阵

    # 遍历每个模型进行评估
    for name, model in models_dict.items():
        y_pred_test = model.predict(X_test)  # 测试集预测
        y_pred_train = model.predict(X_train)  # 训练集预测

        # 计算测试集各项指标
        test_acc = accuracy_score(y_test, y_pred_test)  # 准确率
        test_precision = precision_score(y_test, y_pred_test, average="weighted")  # 加权精确率
        test_recall = recall_score(y_test, y_pred_test, average="weighted")  # 加权召回率
        test_f1 = f1_score(y_test, y_pred_test, average="weighted")  # 加权F1分数

        # 计算训练集准确率
        train_acc = accuracy_score(y_train, y_pred_train)

        # 将结果添加到列表中
        results.append({
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Precision (weighted)": round(test_precision, 4),
            "Recall (weighted)": round(test_recall, 4),
            "F1-score (weighted)": round(test_f1, 4),
        })

        predictions_dict[name] = y_pred_test  # 保存预测结果
        reports[name] = classification_report(y_test, y_pred_test, target_names=target_names)  # 保存分类报告
        confusion_matrices[name] = confusion_matrix(y_test, y_pred_test)  # 保存混淆矩阵

    results_df = pd.DataFrame(results)  # 转换为 DataFrame
    return results_df, predictions_dict, reports, confusion_matrices
