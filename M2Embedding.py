import os
import torch
import requests
from io import BytesIO
from PIL import Image
from vlmo.utils.beit_utils import load_from_config
from utils.logger import get_logger

logger = get_logger(__name__)


class M2Embedding:
    def __init__(self, device='cuda'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_config = './Encoder_0.4B.json'
        self.model, (self.tokenizer, self.img_processor) = load_from_config(model_config)
        self.model.to(device).eval()

    def extract_feature(self, url):
        try:
            if isinstance(url, Image.Image):
                img = url
            else:
                if url.startswith('http'):
                    response = requests.get(url)
                    response.raise_for_status()  # 检查 HTTP 请求是否成功
                    byteStream = BytesIO(response.content)
                    img = Image.open(byteStream)
                else:
                    # 处理本地文件路径
                    if not os.path.isfile(url):
                        raise FileNotFoundError(f"File not found: {url}")
                    img = Image.open(url)
                    # img = Image.open(os.path.join('./data/images', url))
            img_tensor = self.img_processor(img).unsqueeze(0)
            img_data = {"image": [img_tensor.to(self.device)]}
            with torch.no_grad():
                image_features = self.model.infer_image(img_data)["cls_vlffn_feats"]
                image_features = torch.nn.functional.normalize(image_features)
                image_features = image_features.cpu().numpy()[0]
            return image_features
        
        except Exception as e:
            logger.exception(f"Error extracting feature from {url}:")
            return None

    def extract_text_feature(self, query_txt):
        txt_encoding = self.tokenizer([query_txt], padding="max_length", truncation=True,
        max_length=self.model.hparams.config["max_text_len"], return_special_tokens_mask=True)
        txt_data = {
            "text_ids": torch.tensor(txt_encoding["input_ids"]).to(self.device),
            "text_masks": torch.tensor(txt_encoding["attention_mask"]).to(self.device),
            "text_labels": None
        }
        with torch.no_grad():
            txt_feats = self.model.infer_text(txt_data)["cls_vlffn_feats"]
            text_features = torch.nn.functional.normalize(txt_feats)
            text_features = text_features.cpu().numpy()[0]
        return text_features
