import logging
import os

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings,load_index_from_storage, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
import chromadb

from llm import initialize_embedding, initialize_llm 

# 设置日志模版
logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

Settings.llm = initialize_llm('qwen')

# 获取文件夹中的所有文本文件
def load_text_files_from_directory(directory_path):
    documents = SimpleDirectoryReader(directory_path, required_exts=[".md"]).load_data()
    return documents

# 构建向量索引,使用llama index自带的vector store index
def build_simple_vector_index(documents, chunk_size=512, chunk_overlap=20):
    transformations = [SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)]
    # 不设置的话默认是openai的embedding model,需要有api key才不会报错
    index = VectorStoreIndex.from_documents(documents, transformations=transformations) # type: ignore
    return index

# 固件向量索引，使用
def build_chroma_vector_index(documents, basic_index_path, chunk_size=512, chunk_overlap=20, embed_model_type='qwen'):
    # create client and a new collection
    db = chromadb.PersistentClient(path=basic_index_path)
    collection_name = f"chroma_collection_{embed_model_type}_{chunk_size}_{chunk_overlap}"
    chroma_collection = db.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, embed_model=Settings.embed_model
    )
    return index

# 主程序，获取文件，构建向量索引，保存后并进行查询
def vector_save(directory_path, chunk_size=512, chunk_overlap=20, embed_model_type='qwen',vector_type="simple"):
    # 初始化嵌入模型,保证一致性
    Settings.embed_model = initialize_embedding(embed_model_type)
    # 加载文本文件
    documents = load_text_files_from_directory(directory_path)
    logger.info(f"Loaded {len(documents)} documents from directory.")
    # 判断路径是否存在索引，存在即加载索引
    basic_index_path = f'./vector_index/{vector_type}_{embed_model_type}_{chunk_size}_{chunk_overlap}'
    if os.path.exists(basic_index_path):
        logger.info(f"Loading existing index from {basic_index_path}")
        # 从存储文件中读取embedding向量和向量索引
        if vector_type == "simple":
            storage_context = StorageContext.from_defaults(persist_dir=basic_index_path)
            index = load_index_from_storage(storage_context)
        elif vector_type == "chroma":
            db = chromadb.PersistentClient(path=basic_index_path)
            collection_name = f"chroma_collection_{embed_model_type}_{chunk_size}_{chunk_overlap}"
            chroma_collection = db.get_or_create_collection(collection_name)
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
            index = VectorStoreIndex.from_vector_store(
                vector_store,
                embed_model=Settings.embed_model,
            )
        logger.info("Index loaded successfully.")
        return index
    # 构建向量索引
    os.makedirs(basic_index_path, exist_ok=True)
    if vector_type == "simple":
        index = build_simple_vector_index(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        index.storage_context.persist(persist_dir=basic_index_path)
    elif vector_type == "chroma":
        index = build_chroma_vector_index(documents, basic_index_path,
                                          chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                          embed_model_type=embed_model_type)
        index.storage_context.persist(persist_dir=basic_index_path)
    logger.info("Vector index built successfully.")
    return index

if __name__ == "__main__":
    # 加载文本文件
    directory = "./assets/clean_data"
    # 构建向量索引
    index = vector_save(directory, chunk_size=512, chunk_overlap=200, embed_model_type='bge', vector_type="chroma")
    # 构建索引并查询
    query_engine = index.as_query_engine(streaming=True, similarity_top_k=5)
    response = query_engine.query("不耐疲劳，口燥、咽干可能是哪些证候？")
    print(response)
    logger.info("Query executed successfully.")