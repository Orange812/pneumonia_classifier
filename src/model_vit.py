# src/model_vit.py
import timm

def create_vit_b16(num_classes, pretrained=True, drop_rate=0.1):
    """
    Creates a Vision Transformer (ViT-Base/16, 224x224) model using timm.

    Args:
        num_classes (int): Number of output classes.
        pretrained (bool): If True, load pretrained ImageNet weights.
        drop_rate (float): Dropout rate for attention and MLP blocks.
    """
    model = timm.create_model(
        'vit_base_patch16_224',
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate # Dropout for MLP blocks / attention
    )
    return model

if __name__ == '__main__':
    # Example usage:
    model = create_vit_b16(num_classes=2, pretrained=True)
    print("ViT-Base/16 model created successfully:")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    # print(model) # Uncomment to print model structure
