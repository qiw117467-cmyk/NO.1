import os
import json
import time
import re
import requests
from google import genai
from google.genai import errors
from dotenv import load_dotenv

# --- 步骤 0: 初始化 ---
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CUSTOM_SEARCH_API_KEY = os.getenv("GOOGLE_CUSTOM_SEARCH_API_KEY")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID")

if not GOOGLE_API_KEY:
    raise ValueError("请在 .env 文件中设置 GOOGLE_API_KEY")

client = genai.Client(api_key=GOOGLE_API_KEY)

# ==========================================
# 关键修复：使用你列表中真实存在的模型名字
# ==========================================
# 我们移除了会报错的 1.5-flash，换成了你列表里的最新型号
MODEL_POOL = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash"
]


def smart_call(contents, is_json=False):
    """
    策略一：自动轮询模型池，解决 429 和 404 报错
    """
    config = {"response_mime_type": "application/json"} if is_json else None

    for model_id in MODEL_POOL:
        try:
            print(f"正在尝试模型: {model_id}...")
            return client.models.generate_content(
                model=model_id,
                contents=contents,
                config=config
            ), model_id
        except errors.ClientError as e:
            error_str = str(e)
            # 处理 429 (频率限制)
            if "429" in error_str:
                print(f"⚠️ 模型 {model_id} 配额满，切换下一个...")
                continue
                # 处理 404 (找不到模型) - 自动跳过并尝试池中下一个
            elif "404" in error_str:
                print(f"⚠️ 无法找到模型 {model_id}，可能版本不支持，切换下一个...")
                continue
            else:
                raise e

                # 如果池子里所有模型都试过了
    wait_time = 30
    print(f"🛑 [策略三] 所有模型均达到上限或不可用，强制冷却 {wait_time} 秒...")
    time.sleep(wait_time)
    return smart_call(contents, is_json)


# --- Step 1: 路由分类 ---
def classify_prompt(prompt: str) -> dict:
    system_instruction = (
        "You are a classifier. Categories: simple, reasoning, internet_search.\n"
        "Respond ONLY with JSON: { \"classification\": \"...\" }"
    )
    response, _ = smart_call(f"{system_instruction}\n\nUser: {prompt}", is_json=True)
    return json.loads(response.text)


# --- Step 2: 搜索函数 (保持不变) ---
def google_search(query: str, num_results=1) -> list:
    url = "https://www.googleapis.com/customsearch/v1"
    params = {"key": GOOGLE_CUSTOM_SEARCH_API_KEY, "cx": GOOGLE_CSE_ID, "q": query, "num": num_results}
    try:
        res = requests.get(url, params=params)
        return [{"title": i['title'], "snippet": i['snippet']} for i in res.json().get("items", [])]
    except:
        return []


# --- Step 3: 生成最终回答 ---
def generate_response(prompt: str, classification: str, search_results=None) -> tuple:
    if classification == "internet_search":
        context = "\n".join([f"Title: {i['title']}\nSnippet: {i['snippet']}" for i in (search_results or [])])
        full_prompt = f"Results:\n{context}\n\nQuery: {prompt}"
    elif classification == "reasoning":
        # 复杂任务可以专门提示模型
        full_prompt = f"请详细分析并推理：{prompt}"
    else:
        full_prompt = prompt

    return smart_call(full_prompt)


# --- Step 4: 综合调度器 ---
def handle_prompt(prompt: str):
    # 1. 分类
    class_res = classify_prompt(prompt)
    category = class_res["classification"]
    print(f"✅ 路由结果: {category}")

    # --- 策略三：强制呼吸时间 ---
    print("⏳ 等待 3 秒资源缓冲区...")
    time.sleep(3)

    # 2. 搜索
    results = google_search(prompt) if category == "internet_search" else None

    # 3. 回答
    response, final_model = generate_response(prompt, category, results)
    return {"answer": response.text, "model": final_model}


# --- 测试 ---
if __name__ == "__main__":
    test_q = ("2024年巴黎奥运会金牌榜第一是谁")
    try:
        res = handle_prompt(test_q)
        print("\n" + "=" * 50)
        print(f"最终响应模型: {res['model']}")
        print(f"回答内容:\n{res['answer']}")
    except Exception as final_e:
        print(f"运行失败: {final_e}")