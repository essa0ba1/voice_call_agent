""" 
Load configuration from config.json file and set global variables for the application.


"""

import json



configs = json.load(open("config.json", "r"))
LLM_PATH = configs['llm_path']
PIPER_ONNX_PATH = configs['piper_onnx_path']
SYSTEM_PROMPT = configs['system_prompt']
PIPER_CONFIG_PATH = configs['piper_config_path']
