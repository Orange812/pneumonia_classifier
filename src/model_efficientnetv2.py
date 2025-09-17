# src/model_efficientnetv2.py
import timm

def create_efficientnetv2_s(num_classes, pretrained=True, drop_path_rate=0.2):
    """
    Creates an EfficientNetV2-S model using timm.

    Args:
        num_classes (int): Number of output classes.
        pretrained (bool): If True, load pretrained ImageNet weights.
        drop_path_rate (float): Drop path rate for stochastic depth (if applicable).
                                For EfficientNetV2-S, timm's default might be 0.2 already,
                                but explicitly setting it can be good.
    """
    model = timm.create_model(
        'tf_efficientnetv2_s', # Using TensorFlow ported weights, often good
        pretrained=pretrained,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate
    )
    return model

if __name__ == '__main__':
    # Example usage:
    model = create_efficientnetv2_s(num_classes=2, pretrained=True)
    print("EfficientNetV2-S model created successfully:")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    # print(model) # Uncomment to print model structure
