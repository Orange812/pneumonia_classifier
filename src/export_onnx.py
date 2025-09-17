import torch
# 从你的模型文件中导入创建模型的函数
from src.models import create_ablation_model
import os


def export_full_model_to_onnx(config, model_name):
    """
    (原始函数) 导出包含完整权重和结构的模型。
    """
    print("-" * 50)
    print(f"准备导出【完整版】模型: {model_name}")
    model = create_ablation_model(**config, pretrained=False)
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224)
    output_dir = "onnx_models_full"
    os.makedirs(output_dir, exist_ok=True)
    onnx_file_path = os.path.join(output_dir, f"{model_name}.onnx")

    print("开始导出...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        verbose=False,
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        export_params=True,  # <-- 关键点：导出权重
    )
    print(f"✅ 完整版模型成功导出到: {onnx_file_path}")
    print("-" * 50)


def export_simplified_model_to_onnx(config, model_name):
    """
    (新函数) 导出只包含网络结构、不含权重的简化版模型。
    非常适合用于 PPT 演示和高级结构可视化！
    """
    print("🚀" * 25)
    print(f"准备导出【简化版】模型: {model_name}")

    # 同样创建模型实例
    model = create_ablation_model(**config, pretrained=False)
    model.eval()

    # 同样需要一个伪输入来追踪计算图
    dummy_input = torch.randn(1, 3, 224, 224)

    # 将简化版模型保存在一个新文件夹中
    output_dir = "onnx_models_simplified"
    os.makedirs(output_dir, exist_ok=True)
    onnx_file_path = os.path.join(output_dir, f"{model_name}_simplified.onnx")

    print("开始导出简化版结构图...")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        verbose=False,
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        export_params=False,  # <-- ✨ 核心修改：不导出权重！
    )
    print(f"✅ 简化版模型成功导出到: {onnx_file_path}")
    print("🚀" * 25)


if __name__ == '__main__':
    # 我们为演示创建一个“完全体”模型的配置
    full_config = {
        "num_classes": 2,
        "use_fpn": True,
        "use_cbam": True,
        "drop_path_rate": 0.2,
        "dropout_p": 0.5
    }

    # 调用新的函数来生成简化版的 ONNX 文件
    export_simplified_model_to_onnx(full_config, "model_with_fpn_cbam")

    # 你仍然可以按需生成完整版模型
    # print("\n现在生成一个完整版作为对比...")
    # export_full_model_to_onnx(full_config, "model_with_fpn_cbam")

    print("\n🎉 任务完成！简化版 ONNX 文件已生成。")