<p align="center">
  <img src="openVAR_logo.png" alt="Logo do openVAR" width="200">
</p>
<h1 align="center">openVAR</h1>
 
<p align="center">
  Uma tentativa de automatizar a marcação de impedimentos no futebol.
</p>
---
 
## Sobre o projeto
 
O **openVAR** é um projeto aberto que busca automatizar a marcação de impedimentos no futebol a partir de imagens. A ideia é detectar jogadores em campo, localizar as linhas do gramado e, com isso, indicar se houve ou não posição irregular no momento do passe.
 
> ⚠️ Projeto experimental, desenvolvido com fins de estudo. Os resultados **não** substituem a decisão de uma arbitragem oficial.
 
## Funcionalidades
 
- Detecção dos jogadores na imagem (`detection/`)
- Reconhecimento e mapeamento do campo e de suas linhas (`field/`)
- Interface gráfica para carregar a imagem e visualizar a marcação (`ui/`)
- Ponto de entrada único da aplicação (`main.py`)
## Estrutura do repositório
 
```
openVAR/
├── detection/        # Detecção de jogadores
├── field/            # Processamento do campo e das linhas
├── image/            # Imagens de exemplo / recursos visuais
├── ui/               # Interface da aplicação
├── main.py           # Ponto de entrada
├── openVAR_logo.png  # Logo do projeto
└── .gitignore
```
 
## Requisitos
 
- Python 3.10 ou superior
- Dependências do projeto (veja a seção abaixo)
## Instalação
 
```bash
# 1. Clone o repositório
git clone https://github.com/FilipeFiorio/openVAR.git
cd openVAR
 
# 2. (Recomendado) Crie um ambiente virtual
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows
 
# 3. Instale as dependências
pip install -r requirements.txt
```
 
> 📝 O repositório ainda não possui um `requirements.txt`. Gere um com `pip freeze > requirements.txt` ou liste as bibliotecas usadas (por exemplo, OpenCV, NumPy e a biblioteca de interface escolhida).
 
## Como usar
 
```bash
python main.py
```
 
1. Abra a aplicação.
2. Carregue uma imagem de uma jogada.
3. Execute a detecção para que o openVAR identifique jogadores e linhas do campo.
4. Confira a linha de impedimento desenhada sobre a imagem.
## Como funciona
 
1. **Detecção:** os jogadores são localizados na imagem e separados por equipe.
2. **Campo:** as linhas do gramado são identificadas para criar uma referência de perspectiva.
3. **Marcação:** a posição do penúltimo defensor e do atacante é comparada ao longo da linha de fundo, e a linha de impedimento é traçada sobre a imagem.
## Limitações conhecidas
 
- Dependência da qualidade e do ângulo da imagem.
- Perspectiva e distorções de câmera podem afetar a precisão.
- Ainda não considera o instante exato do passe nem as partes do corpo válidas para a regra.
## Roadmap
 
- [ ] Melhorar a precisão da detecção em jogadas com muitos jogadores sobrepostos
- [ ] Calibração automática de perspectiva
- [ ] Suporte a vídeo, não apenas imagens
- [ ] Testes automatizados
- [ ] Exemplos e documentação das etapas
## Contribuindo
 
Contribuições são bem-vindas! Para colaborar:
 
1. Faça um fork do projeto
2. Crie uma branch: `git checkout -b minha-feature`
3. Faça o commit: `git commit -m "Adiciona minha feature"`
4. Envie para o seu fork: `git push origin minha-feature`
5. Abra um Pull Request
## Licença
 
Este projeto ainda não possui uma licença definida. Adicione um arquivo `LICENSE` (por exemplo, MIT) para deixar claro como o código pode ser usado.
 
## Autor
 
Feito por [Filipe Fiorio](https://github.com/FilipeFiorio).
