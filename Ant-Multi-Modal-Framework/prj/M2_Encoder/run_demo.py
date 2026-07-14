"""
M2-Encoder CPU-only 推理 Demo
运行方式:
    cd D:\Best_TV\M2-Encoder\Ant-Multi-Modal-Framework\prj\M2_Encoder
    conda activate m2-encoder
    python run_demo.py
"""

import json
import sys
import os

# 缓存放到 D 盘，避免 C 盘权限问题
os.environ["MODELSCOPE_CACHE"] = r"D:\Best_TV\M2-Encoder\.cache\modelscope"

# 确保 vlmo 可导入
sys.path.insert(0, r"D:\Best_TV\M2-Encoder\Ant-Multi-Modal-Framework\prj\M2_Encoder")
sys.path.insert(0, r"D:\Best_TV\M2-Encoder\Ant-Multi-Modal-Framework")

import torch
from PIL import Image
from vlmo.utils.beit_utils import load_from_config


def main():
    cfg_path = r"D:\Best_TV\M2-Encoder\Ant-Multi-Modal-Framework\prj\M2_Encoder\configs\Encoder_0.4B.json"
    img_path = r"D:\Best_TV\M2-Encoder\Ant-Multi-Modal-Framework\prj\M2_Encoder\pics\pokemon.jpeg"

    # 读取配置，CPU 下必须关闭 flash_attn
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    cfg_dict["flash_attn"] = False
    cfg_dict["precision"] = 32

    # 切到 M2_Encoder 目录，保证 tokenizer 相对路径正确
    os.chdir(r"D:\Best_TV\M2-Encoder\Ant-Multi-Modal-Framework\prj\M2_Encoder")

    print("正在加载模型（首次会从 ModelScope 下载约 1.6GB）...")
    model, (tokenizer, img_processor) = load_from_config(cfg_dict)

    device = "cpu"
    model.to(device).eval()
    print("模型加载完成！\n")

    # 图文匹配推理
    texts = ["杰尼龟", "妙蛙种子", "小火龙", "皮卡丘"]

    img = img_processor(Image.open(img_path).convert("RGB")).unsqueeze(0)
    img_data = {"image": [img.to(device)]}

    txt_encoding = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=model.hparams.config["max_text_len"],
        return_special_tokens_mask=True,
    )
    txt_data = {
        "text_ids": torch.tensor(txt_encoding["input_ids"]).to(device),
        "text_masks": torch.tensor(txt_encoding["attention_mask"]).to(device),
        "text_labels": None,
    }

    with torch.no_grad():
        img_feats = model.infer_image(img_data)["cls_vlffn_feats"]
        txt_feats = model.infer_text(txt_data)["cls_vlffn_feats"]

        logit_scale = model.logit_scale.exp()
        logits_per_img = logit_scale * img_feats @ txt_feats.t()
        probs = logits_per_img.softmax(dim=-1).cpu().numpy()

    print("=" * 50)
    print("图片: pokemon.jpeg (皮卡丘)")
    print("-" * 50)
    for txt, prob in zip(texts, probs[0]):
        bar = "#" * int(prob * 40)
        print(f"  {txt}  {prob:.4f}  {bar}")
    print("=" * 50)

    best_idx = probs[0].argmax()
    print(f"\n预测: {texts[best_idx]}  置信度: {probs[0][best_idx]:.2%}")


if __name__ == "__main__":
    main()
