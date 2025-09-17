# src/model_swin.py
import timm

def create_swin_t(num_classes, pretrained=True, drop_path_rate=0.2, attn_drop_rate=0.0):
    """
    Creates a Swin Transformer (Swin-Tiny) model using timm.
    Input size 224x224, patch size 4, window size 7.

    Args:
        num_classes (int): Number of output classes.
        pretrained (bool): If True, load pretrained ImageNet weights.
        drop_path_rate (float): Stochastic depth rate.
        attn_drop_rate (float): Attention dropout rate.
    """
    model = timm.create_model(
        'swin_tiny_patch4_window7_224',
        pretrained=pretrained,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
        attn_drop_rate=attn_drop_rate
    )
    return model

if __name__ == '__main__':
    # Example usage:
    model = create_swin_t(num_classes=2, pretrained=True)
    print("Swin-Tiny model created successfully:")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    # print(model) # Uncomment to print model structure
