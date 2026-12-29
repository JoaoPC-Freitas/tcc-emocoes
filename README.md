# TCC Emoções — Classificação de Emoções em Textos

Projeto de Trabalho de Conclusão de Curso (TCC) desenvolvido para explorar a classificação automática de emoções em textos publicados no Reddit, utilizando processamento de linguagem natural (NLP) e modelos de aprendizado de máquina.

A aplicação coleta publicações e comentários de comunidades do Reddit, classifica os textos em categorias emocionais e apresenta uma visão agregada dos resultados por meio de uma API e de uma interface web.

## 🎯 Objetivo

Investigar a aplicação de técnicas de processamento de linguagem natural na identificação de emoções em textos escritos, utilizando como referência o modelo de emoções de Paul Ekman, adaptado para seis emoções básicas e uma categoria adicional.

As sete categorias utilizadas são:

- **Alegria**
- **Tristeza**
- **Raiva**
- **Medo**
- **Nojo**
- **Surpresa**
- **Desprezo**

O projeto tem finalidade acadêmica e experimental. Suas classificações são estimativas produzidas por um modelo computacional e não representam avaliações definitivas do estado emocional dos autores.

## ✨ Funcionalidades

- **Coleta de dados:** obtenção de publicações e comentários de subreddits por meio da API do Reddit.
- **Classificação de emoções:** inferência utilizando um modelo Transformer treinado para as categorias emocionais adotadas no projeto.
- **Análise agregada:** consolidação das classificações para observar a distribuição de emoções nos textos coletados.
- **Visualização de resultados:** apresentação dos resultados por meio de uma interface web.
- **Exploração de exemplos:** consulta de textos classificados e filtragem de exemplos por categoria emocional.
- **Análise textual:** destaque de trechos e identificação de termos relevantes para exploração dos resultados.

## 🛠️ Tecnologias

| Tecnologia | Utilização |
|---|---|
| Python | Linguagem principal |
| FastAPI | Construção da API e disponibilização da aplicação |
| PyTorch | Execução do modelo de aprendizado profundo |
| Hugging Face Transformers | Carregamento e utilização do modelo Transformer |
| scikit-learn | Ferramentas de aprendizado de máquina utilizadas no projeto |
| PRAW | Integração com a API do Reddit |
| Docker | Empacotamento da aplicação |
| Docker Compose | Configuração e execução do contêiner |

## 🧠 Fluxo de processamento

O fluxo principal da aplicação pode ser representado pelas seguintes etapas:

1. **Coleta:** recuperação de publicações e comentários de um subreddit.
2. **Preparação:** organização dos textos para processamento.
3. **Classificação:** aplicação do modelo Transformer para estimar a categoria emocional de cada texto.
4. **Agregação:** consolidação das classificações e probabilidades produzidas.
5. **Apresentação:** disponibilização dos resultados para consulta pela API e pela interface web.

## 🏗️ Arquitetura

A aplicação utiliza uma API construída com FastAPI para coordenar a coleta de dados, a classificação e a apresentação dos resultados.

O módulo de classificação utiliza um modelo Transformer previamente treinado, carregado a partir dos arquivos locais do modelo. A integração com o Reddit depende das credenciais e configurações necessárias para acessar sua API.

## 📋 Pré-requisitos

Para executar o projeto localmente, você precisará de:

- Python 3.11, compatível com a imagem Docker utilizada pelo projeto.
- Git.
- Credenciais válidas para acessar a API do Reddit.
- Os arquivos do modelo Transformer treinado.
- Docker e Docker Compose, caso opte pela execução em contêiner.

## 🚀 Como executar localmente

### 1. Clone o repositório

```bash
git clone https://github.com/JoaoPC-Freitas/tcc-emocoes.git
cd tcc-emocoes
```

### 2. Crie um ambiente virtual

No Windows, utilizando PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Instale as dependências

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure as variáveis de ambiente

Crie um arquivo `.env` a partir do exemplo disponibilizado:

```powershell
Copy-Item .env.example .env
```

Revise as configurações e preencha as credenciais necessárias para a integração com o Reddit, utilizando os nomes de variáveis esperados pela aplicação.

**Importante:** não publique arquivos `.env` nem credenciais reais no GitHub.

### 5. Disponibilize os arquivos do modelo

O modelo Transformer treinado não é distribuído junto com o repositório. Disponibilize os arquivos necessários no diretório:

```text
models/ekman_transformer/
```

O diretório deve conter os arquivos exigidos pelo carregamento do modelo, incluindo os pesos treinados, a configuração e os arquivos do tokenizador. O arquivo `labels.json` também é utilizado quando disponível.

Sem os arquivos necessários, a aplicação não conseguirá inicializar o classificador.

### 6. Inicie a aplicação

Com as dependências, as configurações e os arquivos do modelo disponíveis:

```powershell
python -m uvicorn app.main:app --reload
```

A aplicação estará disponível localmente em:

- Interface web: http://localhost:8000/ui
- Página inicial: http://localhost:8000/
- Documentação interativa da API: http://localhost:8000/docs
- Verificação de saúde: http://localhost:8000/healthz

## 🐳 Execução com Docker

O projeto possui um `Dockerfile` e uma configuração do Docker Compose.

Antes de iniciar, verifique se o Docker está instalado e em execução e se o arquivo `.env.docker` existe, contendo as configurações necessárias para o contêiner.

Com os arquivos do modelo disponíveis no contexto de build, execute:

```bash
docker compose up --build
```

Para executar em segundo plano:

```bash
docker compose up --build -d
```

Para acompanhar os logs:

```bash
docker compose logs -f web
```

Para encerrar:

```bash
docker compose down
```

A aplicação utiliza a porta `8000` por padrão. O acesso à interface e aos endpoints é feito pelas URLs indicadas na seção de execução local.

> **Nota:** a execução com Docker também depende da disponibilidade dos arquivos do modelo Transformer e das configurações necessárias para acessar o Reddit. O arquivo `.env.docker` é uma configuração local e não deve ser versionado.

## 🔌 Endpoints disponíveis

| Método | Endpoint | Descrição |
|---|---|---|
| GET | `/` | Página inicial da aplicação |
| GET | `/healthz` | Verificação de saúde da aplicação |
| GET | `/ui` | Interface web para análise de subreddits |
| GET | `/reddit/analyze_subreddit` | Coleta e análise de publicações e comentários de um subreddit |

### Exemplo de requisição

```http
GET /reddit/analyze_subreddit?subreddit=brasil&posts=20
```

Essa requisição solicita a análise de um conjunto de publicações do subreddit `brasil`, utilizando o parâmetro `posts` para definir a quantidade solicitada.

Os demais parâmetros disponíveis permitem configurar aspectos da coleta e da apresentação dos resultados, como quantidade de comentários, ordenação e filtros de exemplos.

## ⚠️ Limitações conhecidas

- **Dependência dos dados externos:** a coleta depende da disponibilidade e das condições de acesso à API do Reddit.
- **Disponibilidade do modelo:** os pesos treinados não estão incluídos no repositório e precisam ser disponibilizados separadamente.
- **Interpretação contextual:** sarcasmo, ironia, ambiguidades e ausência de contexto podem prejudicar a classificação.
- **Natureza probabilística:** as categorias e probabilidades produzidas pelo modelo não devem ser interpretadas como uma medição objetiva das emoções de uma pessoa.
- **Reprodutibilidade:** os resultados podem variar conforme os dados coletados, a configuração utilizada e a versão dos artefatos do modelo.

## 🎓 Contexto acadêmico

Este projeto foi desenvolvido no contexto de um Trabalho de Conclusão de Curso em Ciência da Computação, com foco na aplicação de técnicas de processamento de linguagem natural e aprendizado de máquina à análise de textos.

O repositório reúne componentes de aplicação, integração com fontes externas e inferência de um modelo de classificação emocional, servindo como registro do desenvolvimento técnico do trabalho.

## 📄 Licença

Nenhuma licença de uso deve ser presumida enquanto não houver um arquivo de licença definido no repositório. O uso de bibliotecas, modelos e dados de terceiros permanece sujeito aos respectivos termos e condições.

