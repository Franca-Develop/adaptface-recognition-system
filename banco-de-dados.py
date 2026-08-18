import os
import pickle
import face_recognition
from PIL import Image

PASTA_CADASTROS = "fotos"
ARQUIVO_SAIDA = "banco.pkl"

encodings_cadastrados = []

print("=== GERANDO BANCO DE DADOS DE ENCODINGS ===")

if not os.path.exists(PASTA_CADASTROS):
    os.makedirs(PASTA_CADASTROS)
    print(f"Pasta '{PASTA_CADASTROS}' criada! Adicione as fotos e rode novamente.")
    exit()

for arquivo in os.listdir(PASTA_CADASTROS):

    if arquivo.lower().endswith((".jpg", ".jpeg", ".png")):

        caminho_foto = os.path.abspath(
            os.path.join(PASTA_CADASTROS, arquivo)
        )

        try:
            print(f"\nProcessando: {arquivo}")

            # Abre a imagem usando Pillow
            imagem_pil = Image.open(caminho_foto)

            # Converte qualquer formato para RGB
            imagem_pil = imagem_pil.convert("RGB")

            # Converte para um array que o face_recognition entende
            imagem = __import__("numpy").array(imagem_pil)

            # Procura os rostos
            encodings = face_recognition.face_encodings(imagem)

            if len(encodings) > 0:

                # Salva apenas o primeiro rosto encontrado
                encodings_cadastrados.append(encodings[0])

                print(f"✅ Rosto salvo com sucesso: {arquivo}")

            else:
                print(f"⚠️ Nenhum rosto encontrado na foto: {arquivo}")

        except Exception as e:

            print(f"❌ Erro ao ler a foto '{arquivo}': {e}")

# Salva o banco
with open(ARQUIVO_SAIDA, "wb") as f:
    pickle.dump(encodings_cadastrados, f)

print(
    f"\n✨ Concluído! Total de rostos salvos em "
    f"'{ARQUIVO_SAIDA}': {len(encodings_cadastrados)}"
)
