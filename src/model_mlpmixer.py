# src/model_mlpmixer.py
import timm

def create_mixer_b16(num_classes, pretrained=True, drop_rate=0.1):
    """
    Creates an MLP-Mixer (Mixer-B/16, 224x224) model using timm.

    Args:
        num_classes (int): Number of output classes.
        pretrained (bool): If True, load pretrained ImageNet weights.
        drop_rate (float): Dropout rate after MLP layers.
    """
    model = timm.create_model(
        'mixer_b16_224', # Basic MLP-Mixer B/16
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate
    )
    return model

if __name__ == '__main__':
    # Example usage:
    model = create_mixer_b16(num_classes=2, pretrained=True)
    print("MLP-Mixer B/16 model created successfully:")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    # print(model) # Uncomment to print model structure
