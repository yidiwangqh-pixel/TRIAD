# -*- coding: utf-8 -*-
import json
import logging
import os
import time
import datetime
import base64
import hmac
import hashlib
import uuid

import requests
import random

API_VERSION = "v2.03"
AIHUB_PORT = int(os.getenv("AIHUB_PORT", "8080"))

logging.basicConfig(
    format='[%(asctime)s][%(levelname)5s][%(thread)d:%(filename)s:%(lineno)s %(funcName)s] %(message)s',
    # level=logging.INFO)
    level=logging.DEBUG)

def get_simple_auth(source, SecretId, SecretKey):
    dateTime = datetime.datetime.utcnow().strftime('%a, %d %b %Y %H:%M:%S GMT')
    auth = "hmac id=\"" + SecretId + "\", algorithm=\"hmac-sha1\", headers=\"date source\", signature=\""
    signStr = "date: " + dateTime + "\n" + "source: " + source
    sign = hmac.new(SecretKey.encode(), signStr.encode(), hashlib.sha1).digest()
    sign = base64.b64encode(sign).decode()
    sign = auth + sign + "\""
    return sign, dateTime


class Api:
    def __init__(self, host, user, apikey):
        self.host = host
        self.user = user
        self.apikey = apikey
        self.timeout = 3600  # 超时时间
        self.model_marker_dict = {
#            "gpt-4o": "api_text2text_v_openai_comm_gpt-4o",
            "gpt-4o": "api_azure_openai_gpt-4o",
            "wenxin4_8k": "api_text2text_bd_ernie4-8k-latest",
            "qwen-max": "api_text2text_ali_qwen-max", ##need model_name
            "Doubao-pro-128k-240628": "api_text2text_doubao_Doubao-pro-128k-240628",
            "Doubao-pro-32k-240615": "api_text2text_doubao_Doubao-pro-32k-240615",
            "deepseek-chat": "api_text2text_deepseek_deepseek-chat", ##need model_name
            "o1-preview": "api_azure_openai_o1-preview",
            "Doubao-pro-32k-240828": "api_text2text_doubao_Doubao-pro-32k-240828",
            "qwen-max-latest": "api_text2text_ali_qwen-max-latest", ##need model_name
            "glm-4-plus": "api_text2text_zhipu_glm-4-plus", ##need model_name
            "qwen-max-online": "api_text2text_ali_qwen-max", ##need model_name and {"enable_search": true}
            "gpt-4o-1120": "api_openai_gpt-4o-2024-11-20",
            "wenxin-turbo-128k": "api_bd_ernie-4.0-turbo-128k",
            "deepseek-R1": "api_deepseek_deepseek-reasoner",
            "doubao_deepseek_R1": "api_doubao_DeepSeek-R1-250120",
            "doubao_1.5": "api_doubao_Doubao-1.5-pro-32k-250115",
            "grok3":"web_text2text_grok3",
            "codex":"api_openai_codex-mini-latest",
            "seed-thinking": "api_doubao_Doubao-Seed-1.6-thinking-250615",
            "O3-pro":"api_openai_o3-pro-2025-06-10",
            "O3":"api_openai_o3",
            "grok4": "api_xai_grok-4-latest",
            "qwen3-max":"api_ali_qwen3-max",
            "seed-1015": "api_doubao_doubao-seed-1-6-251015",
            "gemini-flash": "api_google_gemini-2.5-flash-preview-09-2025",
            "GPT-5.1":"api_openai_gpt-5.1-response"
        }

    def get_header(self):
        source = 'xxxxxx'  # 签名水印值，可填写任意值
        sign, dateTime = get_simple_auth(source, self.user, self.apikey)
        headers = {'Apiversion': API_VERSION, 'Authorization': sign, 'Date': dateTime, 'Source': source}
        return headers

    def call_data_eval(self, model_name, prompt, history=[]):
        message_list = []
        request_id = uuid.uuid4().hex
        session_id = f"session_{request_id}"
        for item in history:
            role = item['role']
            content = item['content']
            new_dict = {'role': role, 'content': [{"type": "text", "value": content}]}
            message_list.append(new_dict)
        message_list.append({'role': 'user', 'content': [{"type": "text", "value": prompt}]})
        try:
            model_marker = self.model_marker_dict[model_name]
        except Exception as e:
            print(e)
            return {}
        base_url = self.host + '/api/v1/data_eval'
        if model_name in ['wenxin4_8k', "gpt-4o", "Doubao-pro-128k-240628", "Doubao-pro-32k-240615", "o1-preview",
                          "Doubao-pro-32k-240828", "gpt-4o-1120", "wenxin-turbo-128k","deepseek-R1"]:
            data = {
                "request_id": request_id,
                # "model_marker": "api_text2text_bd_ernie4-8k-latest",
                "model_marker": model_marker,
                "session_id": session_id,
                "messages": message_list,
#                "params": {"model": model_name},
                "timeout": 2100
            }
        elif model_name == "qwen-max-online":
            data = {
                "request_id": request_id,
                # "model_marker": "api_text2text_bd_ernie4-8k-latest",
                "model_marker": model_marker,
                "session_id": session_id,
                "messages": message_list,
                "params": {"model": "qwen-max", "enable_search": True},
                "timeout": 2100
            }
        elif model_name == "grok4":
            data = {
                "request_id": request_id,
                # "model_marker": "api_text2text_bd_ernie4-8k-latest",
                "model_marker": model_marker,
                "session_id": session_id,
                "messages": message_list,
                "params": {"max_tokens":400000},
                "timeout": 1800
            }
        elif model_name == "seed-1015":
            data = {
                "request_id": request_id,
                # "model_marker": "api_text2text_bd_ernie4-8k-latest",
                "model_marker": model_marker,
                "session_id": session_id,
                "messages": message_list,
                "params": {"max_tokens": 32000, "reasoning_effort": "high"},
                "timeout": 1800
            }
        elif model_name == "gemini-flash":
            data = {
                "request_id": request_id,
                # "model_marker": "api_text2text_bd_ernie4-8k-latest",
                "model_marker": model_marker,
                "session_id": session_id,
                "messages": message_list,
                "params": {"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}},
                "timeout": 1800
            }
        elif model_name == "GPT-5.1":
            data = {
                "request_id": request_id,
                # "model_marker": "api_text2text_bd_ernie4-8k-latest",
                "model_marker": model_marker,
                "session_id": session_id,
                "messages": message_list,
                "params": {"reasoning": {"effort": "high"}},
                "timeout": 1800
            }
        elif model_name == "O3-pro" or model_name == "O3":
            data = {
                "request_id": request_id,
                # "model_marker": "api_text2text_bd_ernie4-8k-latest",
                "model_marker": model_marker,
                "session_id": session_id,
                "messages": message_list,
                "params": {"reasoning": {"effort": "medium", "summary": "auto"},"stream":True},
                "timeout": 2100
            }
        else:
            data = {
                "request_id": request_id,
                # "model_marker": "api_text2text_bd_ernie4-8k-latest",
                "model_marker": model_marker,
                "session_id": session_id,
                "messages": message_list,
                "params": {"max_tokens": 16000},
                "timeout": 2100
            }
        print(data)

        headers = dict(self.get_header())
        rsp = requests.post(url=base_url, headers=headers, json=data, timeout=self.timeout)
        return rsp

def _required_env(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def build_api_from_env():
    host = _required_env("AIHUB_HOST")
    user_name = _required_env("AIHUB_USER")
    user_token = _required_env("AIHUB_TOKEN")
    return Api(f"http://{host}:{AIHUB_PORT}", user_name, user_token)


api = None


if __name__ == "__main__":
    api = build_api_from_env()
    # for i in range(1):
        # ret = api.call()
    # ret = api.call_get_task()
        # ret = api.call_update_account_cookie()
        # ret = api.call_task_callback()
        # ret = api.call_bd_image2text()
        # ret = api.call_xf_image2text()
    # ret = api.call_ali_text2text_web()
        # ret = api.call_openai_image()
        # ret = api.call_ali_image2text()
        # ret = api.call_pika()
    # ret = api.call_yuewen()
    test_history = [{"role": 'user', 'content': '春季通常是哪几个月份？'},
                    {'role': 'assistant', 'content': '春季通常在北半球是3月、4月和5月，而在南半球是9月、10月和11月。'},
                    {"role": 'user', 'content': '在春季，什么植物最先开花？'},
                    {'role': 'assistant', 'content': '在春季，最先开花的植物因地区和气候条件而异。然而，通常有一些常见的植物会在春季早期开花，如：\n'
                                                        '樱花：樱花是春天的象征之一，很多地区的樱花节都是在春季早期举行的。\n'
                                                        '郁金香：郁金香原产于土耳其，但在荷兰等国家也非常受欢迎。春季早期，郁金香开始绽放出美丽的花朵。\n'
                                                        '水仙：水仙是早春时节的使者，它的花朵美丽动人，是中国传统的观赏花卉之一。\n'
                                                        '蓝雪花：蓝雪花是一种灌木，它的花朵呈淡蓝色，非常漂亮。蓝雪花喜欢温暖湿润的环境，适合在南方地区种植。\n'
                                                        '紫荆花：紫荆花，又称紫藤花，是春天的代表花卉之一。它的花朵呈紫色或粉红色，非常美丽。\n'
                                                        '此外，不同地区的气候条件和地理环境也会影响哪些植物最先开花。在一些地区，'
                                                        '春季早期开花的植物还包括迎春花、玉兰花和海棠花等。'},
                    {'role': 'user', 'content': '关于植物，光合作用是白天进行还是夜晚进行？'},
                    {'role': 'assistant', 'content': '植物的光合作用主要在白天进行。光合作用是植物利用光能将二氧化碳和水转化为葡萄糖和氧气的过程。'
                                                        '这一过程需要光合色素（如叶绿素）和光照。在白天，阳光充足，植物可以进行光合作用。'
                                                        '而在夜晚，由于没有光照，植物无法进行光合作用。\n'
                                                        '然而，在某些情况下，如人工光源的照射下，植物在夜晚也能进行一定程度的光合作用。'
                                                        '当光照强度达到一定程度时，植物可以进行光合作用。'
                                                        '此外，一些植物在特定的生长阶段或特定的环境条件下，会在夜晚进行主要的光合作用。'
                                                        '例如，在一些高纬度地区，植物在冬季的夜晚会进行主要的光合作用，以适应低温和短日照的环境条件。'}]
    test_prompt = "你是谁"

#    ret = api.call_data_eval("qwen-max", test_prompt, test_history)
#    ret = api.call_data_eval("wenxin4_8k", test_prompt, test_history)
#     ret = api.call_data_eval("gpt-4o-1120", test_prompt, test_history)
#     df = pd.read_excel('')
    ans_list = []

    ret = api.call_data_eval("gpt-4o", test_prompt, [])
    logging.info(json.dumps(ret.json(), indent=2, ensure_ascii=False))  # r.json()是json对象，indent表示缩进，ensure_ascii设置编码
    ans = ret.json()["answer"][0]['value']
    print(ans)
    ans1 = ret.json()["request_detail"]['response']['usage']
    print(ans1)
    # print(ans)
    # print(ret.json()['answer'])
    # for row in range(df.shape[0]):
    #     s = df.iloc[row]
    #     prompt = '请解释一下下面这个数学类目的含义：{}-{}-{}-{}'.format(s['一级类目'],s['二级类目'],san,si)
    #     ret = api.call_data_eval("doubao_deepseek_R1", test_prompt, [])
    #
    #     #print(ret.json()["answer"]["value"])
    #
    #     logging.info('%s, %s', ret.status_code, ret.text)
    #     logging.info(ret.json())
    #     logging.info(json.dumps(ret.json(), indent=2, ensure_ascii=False))  # r.json()是json对象，indent表示缩进，ensure_ascii设置编码
    #     ans = ret.json()["answer"][0]['value']
    #     print(ans)
    #     # time.sleep(2)
    #     ans_list.append(ans)
    # df['anwer'] = ans_list
    # df.to_excel
