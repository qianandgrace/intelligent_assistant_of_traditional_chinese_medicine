import logging
import os

from llama_index.core import Settings, get_response_synthesizer, QueryBundle
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.schema import MetadataMode
from llama_index.core.callbacks import LlamaDebugHandler, CallbackManager
from llama_index.core.indices.vector_store import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import SimilarityPostprocessor

from llm import initialize_embedding, initialize_llm
from vector_save import vector_save
from prompt import query_wrapper_prompt, qa_prompt_tmpl, refine_prompt_tmpl

# 设置日志模版
logging.basicConfig(level=logging.INFO,
                     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_rag(
    query: str,
    chunk_size: int,
    chunk_overlap: int,
    llm_type: str,
    embed_type: str,
    vector_type: str,
    similarity_cutoff: float,
    use_refine: bool,
    show_refs: bool,
):
    # 初始化模型
    Settings.llm = initialize_llm(llm_type)
    Settings.embed_model = initialize_embedding(embed_type)

    # 使用LlamaDebugHandler构建事件回溯器，以追踪LlamaIndex执行过程中发生的事件
    llama_debug = LlamaDebugHandler(print_trace_on_end=True)
    callback_manager = CallbackManager([llama_debug])
    Settings.callback_manager = callback_manager
    logger.info(f"Initialized LLM: {llm_type}, Embed Model: {embed_type}")

    # 构建索引（生产环境可缓存）
    index = vector_save(
        "./assets/clean_data",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embed_model_type=embed_type,
        vector_type=vector_type,
    )

    retriever = VectorIndexRetriever(
        index=index, # type: ignore
        similarity_top_k=5,
    )

    response_synthesizer = get_response_synthesizer(
        response_mode=ResponseMode.REFINE if use_refine else ResponseMode.COMPACT
    )

    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=[
            SimilarityPostprocessor(similarity_cutoff=similarity_cutoff)
        ],
    )

    query_engine.update_prompts(
        {
            "response_synthesizer:text_qa_template": qa_prompt_tmpl,
            "response_synthesizer:refine_template": refine_prompt_tmpl,
        }
    )

    # 获取参考文档
    refs = []
    if show_refs:
        nodes = query_engine.retrieve(QueryBundle(query))
        for n in nodes:
            refs.append(
                n.node.get_content(metadata_mode=MetadataMode.LLM)
            )

    response = query_engine.query(query)

    return {
        "answer": str(response),
        "references": refs,
    }

if __name__ == "__main__":
    # 测试运行
    result = run_rag(
        query="不耐疲劳，口燥、咽干可能是哪些疾病导致的?",
        chunk_size=256,
        chunk_overlap=50,
        llm_type="qwen",
        embed_type="bge",
        vector_type="chroma",
        similarity_cutoff=0.4,
        use_refine=True,
        show_refs=True,
    )
    print("Answer:", result["answer"])
    print("References:", result["references"])