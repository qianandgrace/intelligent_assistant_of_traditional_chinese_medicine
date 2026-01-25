import gradio as gr
import requests

API_URL = "http://localhost:8000/chat"


def chat(
    query,
    chunk_size,
    chunk_overlap,
    llm_type,
    embed_type,
    vector_type,
    similarity_cutoff,
    use_refine,
    show_refs,
):
    resp = requests.post(
        API_URL,
        json={
            "query": query,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "llm_type": llm_type,
            "embed_type": embed_type,
            "vector_type": vector_type,
            "similarity_cutoff": similarity_cutoff,
            "use_refine": use_refine,
            "show_refs": show_refs,
        },
    ).json()

    refs_md = ""
    if show_refs:
        for i, r in enumerate(resp["references"]):
            refs_md += f"<details><summary>参考 {i+1}</summary>{r}</details>\n"

    return resp["answer"], refs_md


with gr.Blocks() as demo:
    gr.Markdown("# 🏥 医疗智能问答助手")

    query = gr.Textbox(label="请输入医疗问题")

    with gr.Row():
        chunk_size = gr.Number(value=256, label="chunk_size")
        chunk_overlap = gr.Number(value=50, label="chunk_overlap")

    with gr.Row():
        llm_type = gr.Dropdown(["qwen"], label="LLM")
        embed_type = gr.Dropdown(["bge"], label="Embedding")
        vector_type = gr.Dropdown(["chroma"], label="Vector Store")

    similarity_cutoff = gr.Slider(0, 1, 0.4, label="Similarity Cutoff")

    with gr.Row():
        use_refine = gr.Checkbox(value=True, label="使用 Refine")
        show_refs = gr.Checkbox(value=True, label="显示参考文档")

    submit = gr.Button("提交")

    answer = gr.Textbox(label="回答")
    refs = gr.HTML(label="参考文档")

    submit.click(
        chat,
        inputs=[
            query,
            chunk_size,
            chunk_overlap,
            llm_type,
            embed_type,
            vector_type,
            similarity_cutoff,
            use_refine,
            show_refs,
        ],
        outputs=[answer, refs],
    )

demo.launch()
