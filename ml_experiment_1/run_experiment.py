# 导入标准库和自定义模块
import os
import sys
import data_utils  # 数据加载和预处理模块
import models  # 模型训练模块
import evaluation  # 模型评估模块
import visualization  # 可视化模块


def main():
    """主函数：执行完整的机器学习实验流程"""
    # 创建结果输出目录
    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)

    # 打印实验标题
    print("=" * 60)
    print("Machine Learning Model Comparison Experiment")
    print("Dataset: Iris | Models: Logistic Regression vs KNN")
    print("=" * 60)

    # 第1步：加载和预处理数据
    print("\n[1/5] Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, data_info = data_utils.load_and_preprocess_data()
    print(f"  Dataset: {data_info['n_samples']} samples, {data_info['n_features']} features, {data_info['n_classes']} classes")
    print(f"  Classes: {data_info['target_names']}")
    print(f"  Train: {data_info['train_size']}, Test: {data_info['test_size']}")

    # 第2步：训练模型
    print("\n[2/5] Training models: Logistic Regression & K-Nearest Neighbors...")
    models_dict = models.train_models(X_train, y_train)
    for name in models_dict:
        print(f"  {name} - trained.")

    # 第3步：评估模型
    print("\n[3/5] Evaluating models...")
    results_df, predictions_dict, reports, confusion_matrices = evaluation.evaluate_all(
        models_dict, X_train, y_train, X_test, y_test, data_info["target_names"]
    )

    # 打印性能对比表
    print("\n" + "=" * 60)
    print("Performance Comparison Table")
    print("=" * 60)
    print(results_df.to_string(index=False))
    results_csv = os.path.join(output_dir, "metrics.csv")
    results_df.to_csv(results_csv, index=False)
    print(f"\n  Metrics saved to: {results_csv}")

    # 打印每个模型的分类报告
    for name, report in reports.items():
        print(f"\n--- {name} Classification Report ---")
        print(report)

    # 第4步：生成可视化图表
    print("\n[4/5] Generating visualizations...")
    p1 = visualization.plot_confusion_matrices(confusion_matrices, data_info["target_names"], output_dir)
    print(f"  Confusion matrices saved to: {p1}")

    p2 = visualization.plot_metrics_bar(results_df, output_dir)
    print(f"  Metrics bar chart saved to: {p2}")

    p3 = visualization.plot_roc_curves(models_dict, X_test, y_test, data_info["target_names"], output_dir)
    print(f"  ROC curves saved to: {p3}")

    # 第5步：总结分析结果
    print("\n[5/5] Summary of analysis:")
    best_model = results_df.sort_values("Test Accuracy", ascending=False).iloc[0]
    print(f"  Best model: {best_model['Model']} (Test Accuracy: {best_model['Test Accuracy']})")

    highest_f1 = results_df.sort_values("F1-score (weighted)", ascending=False).iloc[0]
    print(f"  Highest F1: {highest_f1['Model']} ({highest_f1['F1-score (weighted)']})")

    # 实验完成提示
    print("\n" + "=" * 60)
    print("Experiment completed! Check results/ for outputs and report.md.")
    print("=" * 60)


if __name__ == "__main__":
    main()
