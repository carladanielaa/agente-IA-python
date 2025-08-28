from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from dotenv import load_dotenv
from transformers import pipeline

load_dotenv()

CAMINHO_DB = "db"

prompt_template = """
Responda a pergunta do usuário: 
{pergunta}

com base nessas informações:

{base_conhecimento}
"""

# Carrega o modelo local de linguagem
gerador = pipeline("text2text-generation", model="google/flan-t5-small")

def perguntar():
    pergunta = input("Digite a pergunta:   ")

    # carregar o banco de dados com o mesmo modelo de embeddings usado na indexação
    funcao_embedding = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(persist_directory=CAMINHO_DB, embedding_function=funcao_embedding)

    # comparar a pergunta do usuario (embeddings) com o banco de dados
    resultados = db.similarity_search_with_relevance_scores(pergunta, k=4)
    print("Resultados da busca:", resultados)
    if len(resultados) == 0 or resultados[0][1] > 0.8:
        print("Desculpe, não consegui encontrar uma resposta para a sua pergunta na base.")
        return

    # Mostra sempre o melhor resultado encontrado
    melhor_score = resultados[0][1] if isinstance(resultados[0], tuple) else None
    if melhor_score is not None and melhor_score < 0.15:
        print("A similaridade foi baixa, mas mostrando o melhor trecho encontrado para depuração.")

    textos_resultado = []
    for resultado in resultados:
        texto = resultado[0].page_content if isinstance(resultado, tuple) else resultado.page_content
        textos_resultado.append(texto)

    base_conhecimento = "\n\n----\n\n".join(textos_resultado)
    base_conhecimento = base_conhecimento[:2000]  # Limita o contexto

    # Gera resposta com modelo local
    prompt = prompt_template.format(pergunta=pergunta, base_conhecimento=base_conhecimento)
    resposta = gerador(prompt, max_new_tokens=100)[0]['generated_text']
    print("\nResposta do chatbot:\n", resposta)

# Para rodar a função:
if __name__ == "__main__":
    perguntar()