from onnx_llm import ONNXQwenLLM
from piper_onnx import Piper
from fastrtc import (ReplyOnPause,Stream, get_stt_model)
import logging
from config import LLM_PATH, PIPER_ONNX_PATH,PIPER_CONFIG_PATH , SYSTEM_PROMPT
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder
from langchain_classic.memory import ConversationBufferMemory



############ initialize models ############

llm = ONNXQwenLLM(model_path=LLM_PATH, enable_thinking=False, system_prompt=SYSTEM_PROMPT)

stt_model = get_stt_model()
tts_model = Piper(PIPER_ONNX_PATH, PIPER_CONFIG_PATH)

############# set the memory ###################
memory = ConversationBufferMemory(memory_key="history", return_messages=True)

prompt = ChatPromptTemplate.from_messages([
    MessagesPlaceholder(variable_name="history"),
    HumanMessagePromptTemplate.from_template("{input}")
])


input_ = "hi, how are you doing today?"








def echo(audio):
    
    user_input  = stt_model.stt(audio)# Transcribe the audio to text
    print(f"User said: {user_input}")

    messages = memory.load_memory_variables({})["history"]
    formatted = prompt.format_messages(history=messages, input=user_input)
    print("Formatted prompt for LLM:")
    print(formatted)
    response_stream = llm.stream(formatted)

    buffer = ""
    full_ai_response = ""
    for token in response_stream:
        if token == "":
            continue
        elif token in  ['.', '?', '!']:
            buffer += token
           
            audio , sr= tts_model.create(buffer.strip(),length_scale= 1.5)
            full_ai_response += buffer
            buffer = ""
            yield (sr, audio)

            
        else:
            buffer += token
    memory.chat_memory.add_user_message(user_input)
    print(f"LLM response: {full_ai_response.strip()}")
    memory.chat_memory.add_ai_message(full_ai_response.strip())

    
   



stream = Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")
stream.ui.launch()
