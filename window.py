import streamlit as st
from openai import OpenAI
import time


st.title('黑马智聊机器人')

# ====================== 页面基础配置 ======================
st.set_page_config(
    page_title="AI大模型对话助手",
    page_icon="🤖",
    layout="wide",      #二选一 wide / centered
    initial_sidebar_state="expanded"        #三选一 expanded / collapsed / auto
)

# ====================== 初始化会话状态 ======================
# 初始化聊天记录
if "messages" not in st.session_state:
    st.session_state.messages = []

# ====================== 侧边栏参数配置 ======================
with st.sidebar:
    st.title("⚙️ 模型配置")
    # API密钥输入
    api_key = st.text_input("API 密钥", type="1", placeholder="请输入大模型API密钥")
    # API地址
    base_url = st.text_input(
        "API 接口地址",
        value="http://127.0.0.1:11434/v1",
        placeholder="例如：https://api.openai.com/v1"
    )
    # 模型名称
    model_name = st.text_input("模型名称", value="qwen2.5:7b", placeholder="输入模型名")

    # 超参数设置
    temperature = st.slider("温度值（随机性）", min_value=0.0, max_value=2.0, value=0.7, step=0.1)
    max_tokens = st.slider("最大生成长度", min_value=512, max_value=8192, value=2048, step=512)

    # 清空对话按钮
    if st.button("🧹 清空对话记录", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ====================== 初始化大模型客户端 ======================
def get_llm_client():
    """初始化OpenAI格式大模型客户端"""
    return OpenAI(
        api_key=api_key,
        base_url=base_url
    )


# ====================== 流式对话生成函数 ======================
def stream_chat_response():
    """大模型流式输出回复"""
    client = get_llm_client()
    try:
        # 调用大模型流式接口
        response = client.chat.completions.create(
            model=model_name,
            messages=st.session_state.messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True  # 开启流式输出
        )

        # 逐字拼接返回结果
        full_response = ""
        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                full_response += chunk.choices[0].delta.content
                yield full_response
                time.sleep(0.01)  # 微调打字速度，适配观感

        return full_response

    except Exception as e:
        yield f"❌ 请求失败：{str(e)}"


# ====================== 主页面对话展示 ======================
st.title("🤖 AI大模型智能对话窗口")
st.caption("基于Streamlit搭建 | 支持流式输出 | 上下文记忆对话")

# 渲染历史聊天记录
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 接收用户输入
if user_input := st.chat_input("请输入你的问题，回车发送..."):
    # 校验参数
    if not api_key:
        st.warning("⚠️ 请先在侧边栏填写API密钥！")
        st.stop()

    # 保存用户消息并渲染
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 生成并渲染AI流式回复
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_text = ""
        # 逐字刷新输出
        for text in stream_chat_response():
            response_placeholder.markdown(text)
            full_text = text
        # 保存AI回复到会话记录
        st.session_state.messages.append({"role": "assistant", "content": full_text})
