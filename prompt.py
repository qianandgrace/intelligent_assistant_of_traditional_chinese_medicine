from llama_index.core import PromptTemplate

# 定义system prompt
SYSTEM_PROMPT = """你是一个医疗人工智能助手。"""
query_wrapper_prompt = PromptTemplate(
    "[INST]<<SYS>>\n" + SYSTEM_PROMPT + "<</SYS>>\n\n{query_str}[/INST] "
)

# 定义qa prompt
qa_prompt_tmpl_str = (
    "上下文信息如下。\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "请根据上下文信息而不是先验知识来回答以下的查询。"
    "作为一个医疗人工智能助手，你的回答要尽可能严谨。\n"
    "Query: {query_str}\n"
    "Answer: "
)
qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)

# 定义refine prompt
refine_prompt_tmpl_str = (
    "原始查询如下：{query_str}"
    "我们提供了现有答案：{existing_answer}"
    "我们有机会通过下面的更多上下文来完善现有答案（仅在需要时）。"
    "------------"
    "{context_msg}"
    "------------"
    "考虑到新的上下文，优化原始答案以更好地回答查询。 如果上下文没有用，请返回原始答案。"
    "Refined Answer:"
)
refine_prompt_tmpl = PromptTemplate(refine_prompt_tmpl_str)

"""
前端prompt
这是我现在的主程序代码，我有以下几个需求想要做成web的形式：
1、做成前后端分离的web应用，后端使用fast api，前端使用gradio
2、前端页面需要有一个输入框用于输入用户的医疗相关问题，还有一个提交按钮，同时还有几个选项可以选择，
    是否显示参考文档，如果显示的话，参考文档在下方，并且由于界面空间有限，参考文档需要做成可展开和收起的形式
    chunk_size和chunk_overlap, 还有llm和embed llm, vector store的选择,还有是否使用refine的选项，以及similarity_cutoff的阈值也留有对应的界面选项供用户选择
3、用户点击提交按钮后，前端将用户输入的问题发送到后端进行处理，后端接收到问题后使用已有的医疗人工智能助手模型进行回答
对应前端的选项，后端留有对应的接口参数进行接收和处理
4、后端将生成的回答返回给前端，前端在页面上显示回答内容
"""
