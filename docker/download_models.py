"""Image build step. Loads each model once, through the calls the server makes, so the cache holds exactly
what an offline start needs (file patterns miss configs, and some repositories have no safetensors)."""

import sys

from transformers import AutoModelForSequenceClassification, AutoTokenizer

for model_id in filter(None, sys.argv[1:]):
    AutoTokenizer.from_pretrained(model_id)
    AutoModelForSequenceClassification.from_pretrained(model_id)
