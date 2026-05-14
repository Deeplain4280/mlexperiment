# 导入所需库
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 使用非交互式后端，适用于无图形界面环境
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc


def set_chinese_font():
    """设置中文字体，防止中文显示乱码"""
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号


def plot_confusion_matrices(confusion_matrices, target_names, output_dir):
    """绘制并保存混淆矩阵图"""
    set_chinese_font()  # 设置中文字体
    n = len(confusion_matrices)  # 模型数量
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))  # 创建子图
    if n == 1:
        axes = [axes]

    # 遍历每个模型的混淆矩阵并绘制热力图
    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=target_names, yticklabels=target_names, ax=ax)
        ax.set_title(f"{name}", fontsize=14)  # 设置标题
        ax.set_xlabel("Predicted")  # x轴标签：预测值
        ax.set_ylabel("True")  # y轴标签：真实值

    plt.tight_layout()  # 自动调整子图间距
    path = os.path.join(output_dir, "confusion_matrices.png")  # 保存路径
    plt.savefig(path, dpi=150, bbox_inches="tight")  # 保存图片
    plt.close()  # 关闭图形释放内存
    return path


def plot_metrics_bar(results_df, output_dir):
    """绘制模型性能指标对比柱状图"""
    set_chinese_font()  # 设置中文字体
    metrics = ["Test Accuracy", "Precision (weighted)", "Recall (weighted)", "F1-score (weighted)"]
    x = np.arange(len(metrics))  # x轴位置
    width = 0.35  # 柱子宽度

    fig, ax = plt.subplots(figsize=(10, 6))  # 创建图形
    for i, row in results_df.iterrows():  # 遍历每个模型
        values = [row[m] for m in metrics]  # 提取指标值
        bars = ax.bar(x + i * width, values, width, label=row["Model"])  # 绘制柱状图
        for bar in bars:
            # 在柱子上方添加数值标签
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Score")  # y轴标签
    ax.set_title("Model Performance Comparison", fontsize=14)  # 标题
    ax.set_xticks(x + width * (len(results_df) - 1) / 2)  # 设置x轴刻度位置
    ax.set_xticklabels(metrics)  # 设置x轴刻度标签
    ax.set_ylim(0, 1.15)  # 设置y轴范围
    ax.legend(loc="lower right")  # 显示图例
    ax.grid(axis="y", alpha=0.3)  # 添加y轴网格线

    plt.tight_layout()
    path = os.path.join(output_dir, "model_comparison_bar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_roc_curves(models_dict, X_test, y_test, target_names, output_dir):
    """绘制并保存ROC曲线图"""
    set_chinese_font()  # 设置中文字体
    n_classes = len(target_names)  # 类别数量
    y_test_bin = label_binarize(y_test, classes=range(n_classes))  # 将标签二值化

    fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 4))  # 为每个类别创建子图
    if n_classes == 1:
        axes = [axes]

    # 遍历每个类别绘制ROC曲线
    for class_idx, ax in enumerate(axes):
        for name, model in models_dict.items():  # 遍历每个模型
            # 判断模型是否有预测概率方法
            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test)[:, class_idx]
            # 判断模型是否有决策函数方法
            elif hasattr(model, "decision_function"):
                y_score = model.decision_function(X_test)
                if y_score.ndim == 1:
                    pass
                else:
                    y_score = y_score[:, class_idx]
            else:
                continue  # 跳过不支持的模型

            fpr, tpr, _ = roc_curve(y_test_bin[:, class_idx], y_score)  # 计算假正率和真正率
            roc_auc = auc(fpr, tpr)  # 计算AUC值
            ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.3f})")  # 绘制ROC曲线

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)  # 绘制随机猜测的参考线
        ax.set_xlim([-0.02, 1.02])  # 设置x轴范围
        ax.set_ylim([-0.02, 1.02])  # 设置y轴范围
        ax.set_xlabel("False Positive Rate")  # x轴标签
        ax.set_ylabel("True Positive Rate")  # y轴标签
        ax.set_title(f"ROC - {target_names[class_idx]}")  # 子图标题
        ax.legend(loc="lower right", fontsize=8)  # 显示图例
        ax.grid(alpha=0.3)  # 添加网格

    plt.tight_layout()
    path = os.path.join(output_dir, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path
