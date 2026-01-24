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

# 初始化LLM和嵌入模型
Settings.llm = initialize_llm('qwen')
Settings.embed_model = initialize_embedding('bge')

# 使用LlamaDebugHandler构建事件回溯器，以追踪LlamaIndex执行过程中发生的事件
llama_debug = LlamaDebugHandler(print_trace_on_end=True)
callback_manager = CallbackManager([llama_debug])
Settings.callback_manager = callback_manager


# 工作流，workflow
def workflow():
    #  数据预处理，构建索引库
    directory = "./assets/clean_data"
    index = vector_save(directory, chunk_size=256, chunk_overlap=50, embed_model_type='bge', vector_type="chroma")

    # 检索阶段, 构查询引擎
    # query_engine = index.as_query_engine(similarity_top_k=5)
    # 构建retriever
    retriever = VectorIndexRetriever(
        index = index, # type: ignore
        similarity_top_k = 5,
        )
    # 构建response synthesizer
    response_synthesizer = get_response_synthesizer(
        response_mode = ResponseMode.REFINE
    )
    
    # 构建查询引擎
    query_engine = RetrieverQueryEngine(
        retriever = retriever,
        response_synthesizer = response_synthesizer,
        node_postprocessors = [SimilarityPostprocessor(similarity_cutoff=0.4)]
    )

    # 更新查询引擎中的prompt template
    prompts_dict = query_engine.get_prompts()
    logger.info(list(prompts_dict.keys()))
    query_engine.update_prompts(
        {
            "response_synthesizer:text_qa_template": qa_prompt_tmpl,
            "response_synthesizer:refine_template": refine_prompt_tmpl
        }
    )
    query = "不耐疲劳，口燥、咽干可能是哪些疾病导致的?"
    # 获取相似度top_k的节点元数据
    contexts = query_engine.retrieve(QueryBundle(query))
    logger.info('-' * 10 + 'ref' + '-' * 10)
    for i, context in enumerate(contexts):
        logger.info('#' * 10 + f'chunk {i} start' + '#' * 10)
        content = context.node.get_content(metadata_mode=MetadataMode.LLM)
        logger.info(content)
        logger.info('#' * 10 + f'chunk {i} end' + '#' * 10)
    logger.info('-' * 10 + 'ref' + '-' * 10)
    # 查询阶段
    response = query_engine.query(query)
    logger.info('-' * 10 + 'answer' + '-' * 10)
    logger.info(response)
    return response

    # get_llm_inputs_outputs 返回每个LLM调用的开始/结束事件
    # event_pairs = llama_debug.get_llm_inputs_outputs()
    # breakpoint()


if __name__ == "__main__":
    response = workflow()