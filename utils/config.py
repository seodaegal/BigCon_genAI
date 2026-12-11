import os
from types import SimpleNamespace

import pandas as pd
import torch
import yaml
from google import genai
from transformers import AutoTokenizer, AutoModel

# Load configuration from config.yaml
config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config.yaml')
with open(config_path, "r") as config_file:
    config = yaml.safe_load(config_file)

# [2026 배포용] API 키는 환경변수(Streamlit Cloud 의 Secrets)에서 읽는다.
# 없으면 config.yaml 의 값을 쓴다. 키를 config.yaml 에 적어 GitHub 에 올리지 말 것.
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY") or config['google_api'].get('api_key', '')
if GOOGLE_API_KEY in ("", "-"):
    GOOGLE_API_KEY = None

# Set device
device = config['device'] if torch.cuda.is_available() else "cpu"

# Model configurations
model_name = config['model']['name']
fallback_names = config['model'].get('fallback_names') or []
embedding_model_name = config['model']['embedding_model_name']


# [2026 배포용] 원본이 쓰던 google-generativeai SDK 와 gemini-1.5-flash 는 지원이 끝났다.
# 새 SDK(google-genai)로 호출하되, 나머지 파일은 고치지 않도록 원본 응답 모양
# (response.candidates[0].content.parts[0].text, response._result.candidates ...) 을 흉내 낸다.
class _Response:
    def __init__(self, text):
        part = SimpleNamespace(text=text)
        candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]))
        self.candidates = [candidate] if text else []
        self._result = SimpleNamespace(candidates=self.candidates)
        self.text = text


class _GeminiModel:
    def __init__(self, names):
        self.names = names
        self.client = genai.Client(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None

    def generate_content(self, prompt):
        if self.client is None:
            raise RuntimeError("GOOGLE_API_KEY 가 없습니다. Streamlit Cloud 의 Secrets 에 넣어 주세요.")
        last_err = None
        # 혼잡(503)·한도(429)·없는 모델(404)이면 예비 모델로 차례로 다시 시도한다
        for name in self.names:
            try:
                resp = self.client.models.generate_content(model=name, contents=prompt)
                if name != self.names[0]:
                    print(f"[generate] {self.names[0]} 대신 {name} 로 응답")
                return _Response((getattr(resp, "text", None) or "").strip())
            except Exception as e:
                msg = str(e)
                if any(code in msg for code in ("429", "503", "404", "500", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "NOT_FOUND")):
                    print(f"[generate] {name} 실패: {msg[:120]}")
                    last_err = e
                    continue
                raise
        raise last_err

    def count_tokens(self, text):
        # 원본은 로그 출력용으로만 불렀다. API 호출(=무료 한도)을 아끼려고 글자 수만 돌려준다.
        return f"(약 {len(str(text))}자)"


model = _GeminiModel([model_name] + list(fallback_names))
# Load the tokenizer and embedding model
tokenizer = AutoTokenizer.from_pretrained(embedding_model_name)
embedding_model = AutoModel.from_pretrained(embedding_model_name).to(device)

# mapbox token — [2026 배포용] 환경변수(Streamlit Secrets)에서 읽는다. 없으면 빈 문자열 → 기본 지도
mapbox_key = os.environ.get("MAPBOX_TOKEN") or (config.get('mapbox') or {}).get('mapbox_token') or ""

# Load DataFrame files (example)
df = pd.read_csv(config['data']['restaurant_data_csv'])
text2_df = pd.read_csv(config['data']['restaurant_info_data_csv'])
