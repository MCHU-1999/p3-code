import argparse
from huggingface_hub import snapshot_download

def main():
    parser = argparse.ArgumentParser(description="Download pretrained models to a specified local directory.")
    parser.add_argument(
        "--model-root",
        type=str,
        required=True,
        help="Path to the directory where the model should be downloaded"
    )
    args = parser.parse_args()

    model_root = args.model_root

    print(f"Downloading model to: {model_root}")
    snapshot_download(
        repo_id="rsi/PixelsPointsPolygons",  # replace with your actual model repo
        repo_type="model",
        local_dir=model_root,
        allow_patterns=[
            "ffl/224/v5_lidar_bs2x16_mnv64/*",
            "hisup/224/lidar_pp_vit_cnn_bs2x16_mnv64/*",
            "pix2poly/224/lidar_pp_vit_bs2x16_mnv64/*",
            "backbones/dino_deitsmall8_pretrain.pth",  # ViT backbone, needed to build all three models
        ],
    )
    print(f"✅ Pretrained models successfully downloaded to: {model_root}")

if __name__ == "__main__":
    main()
