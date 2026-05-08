# 📘 Bag of Words — Vetorização de Texto com BoW e TF-IDF

## 📌 Sobre a Atividade

Esta atividade é baseada no tutorial **[Bag of Words Model for Beginners](https://www.kaggle.com/code/vipulgandhi/bag-of-words-model-for-beginners)** disponível no Kaggle. O objetivo é compreender e implementar duas técnicas clássicas de vetorização de texto em NLP (Processamento de Linguagem Natural):

- **BoW (Bag of Words)** — representa textos pela contagem de palavras, ignorando ordem e contexto.
- **TF-IDF (Term Frequency–Inverse Document Frequency)** — representa textos pelo peso de cada palavra, penalizando termos muito comuns e valorizando termos mais específicos.

Os modelos foram testados com **25 frases em inglês** (corpus de Jane Austen) e **25 frases em português** (corpus de Machado de Assis), ambos obtidos via `nltk`.

---

## 🛠️ Tecnologias e Bibliotecas Utilizadas

| Biblioteca     | Uso                                                  |
| -------------- | ---------------------------------------------------- |
| `scikit-learn` | `CountVectorizer` (BoW) e `TfidfVectorizer` (TF-IDF) |
| `nltk`         | Corpora `gutenberg` (EN) e `machado` (PT), stopwords |
| `pandas`       | Manipulação das matrizes vetorizadas                 |
| `matplotlib`   | Gráficos de barras e WordClouds                      |
| `seaborn`      | Heatmaps comparativos                                |
| `wordcloud`    | Visualização das palavras mais relevantes            |

---

## 🗂️ Estrutura do Notebook — Célula por Célula

---

### Célula 1 — Importação das Bibliotecas

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import seaborn as sns
import nltk
```

**O que foi feito:** Importação de todas as bibliotecas necessárias para vetorização, manipulação de dados e visualizações.

---

### Célula 2 — Carregamento dos Dados

```python
nltk.download('gutenberg')
nltk.download('machado')

sentences_eng = list(gutenberg.sents('austen-emma.txt'))[:25]
sentences_pt  = list(machado.sents())[:25]
```

**O que foi feito:**

- Download dos corpora `gutenberg` (inglês) e `machado` (português) via `nltk`.
- Extração das primeiras 25 sentenças de cada corpus.
- As sentenças são listas de tokens, então foram unidas com `' '.join()` para formar strings.
- Também foram carregadas as stopwords em inglês e português para filtragem posterior.

**💡 Insight:** O corpus de Gutenberg (Jane Austen) é significativamente mais rico em vocabulário do que o corpus de Machado de Assis nas primeiras 25 frases, pois as primeiras linhas do corpus Machado contêm principalmente metadados (título, editora, ano), resultando em vocabulário bem menor.

---

### Célula 3 — Instanciação dos Vetorizadores

```python
vectorizer_bow_eng = CountVectorizer()
vectorizer_idf_eng = TfidfVectorizer()

vectorizer_bow_pt = CountVectorizer()
vectorizer_idf_pt = TfidfVectorizer()
```

**O que foi feito:** Criação de instâncias **separadas** para cada idioma e cada método. Isso é fundamental — compartilhar instâncias entre idiomas causaria sobrescrita do vocabulário e resultados zerados.

---

### Célula 4 — Markdown: "Construindo e comparando vocabulários (BoW e TF-IDF)"

Seção de separação visual para organização do notebook.

---

### Célula 5 — Vocabulário em Inglês

```python
vectorizer_bow_eng.fit(senteces_eng_filtered)
vectorizer_idf_eng.fit(senteces_eng_filtered)
print(sorted(vectorizer_bow_eng.vocabulary_))
```

**O que foi feito:** Ajuste (`fit`) dos vetorizadores nas frases em inglês para aprender o vocabulário. Os vocabulários do BoW e TF-IDF são **idênticos** — ambos aprendem as mesmas palavras únicas. A diferença entre eles está na etapa de transformação, não na construção do vocabulário.

**💡 Insight:** BoW e TF-IDF constroem o mesmo vocabulário de 327 palavras. O que os diferencia é como cada palavra é **representada numericamente** — frequência bruta vs. peso ponderado.

---

### Célula 6 — Vocabulário em Português

```python
vectorizer_bow_pt.fit(senteces_pt_filtered)
vectorizer_idf_pt.fit(senteces_pt_filtered)
print(sorted(vectorizer_bow_pt.vocabulary_))
```

**O que foi feito:** Mesmo processo aplicado às frases em português.

**💡 Insight:** O vocabulário PT resultou em apenas 49 palavras únicas, contra 327 do inglês. Isso se deve ao conteúdo das primeiras frases do corpus Machado, que são índices e metadados da obra, com pouca diversidade lexical.

---

### Célula 7 — Comparação do Tamanho dos Vocabulários

```python
print(f"Vocabulário BoW  EN: {len(vectorizer_bow_eng.vocabulary_)} palavras")
print(f"Vocabulário BoW  PT: {len(vectorizer_bow_pt.vocabulary_)} palavras")
```

**Output:**

```
Vocabulário BoW  EN: 327 palavras
Vocabulário BoW  PT: 49 palavras
Vocabulário TFIDF EN: 327 palavras
Vocabulário TFIDF PT: 49 palavras
```

**💡 Insight:** Confirma que BoW e TF-IDF produzem vocabulários de mesmo tamanho, e que a diferença entre EN e PT é reflexo do conteúdo das frases selecionadas, não do idioma em si.

---

### Célula 8 — Markdown: "Comparando a vetorização entre os dois"

---

### Célula 9 — Vetorização das Frases em Inglês

```python
vector_bow_eng = vectorizer_bow_eng.transform(senteces_eng_filtered)
vector_idf_eng = vectorizer_idf_eng.transform([senteces_eng_filtered[0]])
```

**Output:**

```
(25, 327)   # BoW — 25 frases x 327 palavras
(1, 327)    # TF-IDF — 1 frase x 327 palavras
```

**O que foi feito:** Transformação das frases em vetores numéricos. A matriz resultante é **esparsa** — a maioria dos valores é zero porque cada frase usa apenas uma fração do vocabulário total.

**💡 Insight:** No BoW, os valores são inteiros (0, 1, 2...) representando contagem. No TF-IDF, os valores são decimais (ex: `0.504`, `0.375`) representando a relevância ponderada da palavra naquela frase em relação ao corpus inteiro.

---

### Célula 10 — Vetorização das Frases em Português

```python
vector_bow_pt = vectorizer_bow_pt.transform(senteces_pt_filtered)
vector_idf_pt = vectorizer_idf_pt.transform([senteces_pt_filtered[0]])
```

**Output:**

```
(25, 49)   # BoW — 25 frases x 49 palavras
(1, 49)    # TF-IDF — 1 frase x 49 palavras
```

**💡 Insight:** O vocabulário menor (49 palavras) resulta em vetores mais densos comparativamente — cada frase representa uma proporção maior do vocabulário total.

---

### Célula 11 — Markdown: "Diferença entre Frequência das Palavras, entre métodos"

---

### Células 12 e 13 — Gráficos de Barras: Top 10 Palavras (EN e PT)

```python
top_bow_eng = bow_freq_eng.sum().sort_values(ascending=False).head(10)
top_tfidf_eng = tfidf_freq_eng.sum().sort_values(ascending=False).head(10)
# Plotagem lado a lado para BoW e TF-IDF
```

**O que foi feito:** Soma de todas as ocorrências/pesos por coluna (palavra) para encontrar as mais relevantes em cada método. Plotagem em gráficos de barras lado a lado.

**💡 Insight:** As top palavras do BoW tendem a ser **stopwords e conectivos** (the, of, to, and) — palavras muito frequentes mas pouco informativas. No TF-IDF, essas palavras comuns recebem peso menor, fazendo com que termos mais **específicos e informativos** apareçam no topo. Isso é a principal vantagem do TF-IDF sobre o BoW.

---

### Célula 14 — Markdown: "Wordcloud BoW vs TF-IDF"

---

### Células 15 e 16 — WordClouds (EN e PT)

```python
wc_bow   = WordCloud().generate_from_frequencies(top_bow_eng.to_dict())
wc_tfidf = WordCloud().generate_from_frequencies(top_tfidf_eng.to_dict())
```

**O que foi feito:** Geração de nuvens de palavras a partir das frequências/pesos do BoW e TF-IDF, tanto para inglês quanto para português.

**💡 Insight:** A WordCloud do BoW visualmente destaca palavras genéricas com maior tamanho, enquanto a do TF-IDF dá mais destaque a palavras semanticamente ricas e únicas do corpus. É uma forma intuitiva de perceber como o TF-IDF "filtra ruído".

---

### Célula 17 — Markdown: "Heatmap"

---

### Células 18 e 19 — Heatmaps (EN e PT)

```python
sns.heatmap(bow_freq_eng[top_words_eng],   cmap='Blues')
sns.heatmap(tfidf_freq_eng[top_words_eng], cmap='Oranges')
```

**O que foi feito:** Heatmaps comparativos das 20 palavras mais frequentes, mostrando como cada uma das 25 frases se relaciona com cada palavra.

**💡 Insight:** No heatmap do BoW, palavras muito frequentes aparecem com cores uniformemente intensas em várias frases, o que "achata" as diferenças entre documentos. No heatmap do TF-IDF, a variação de cores é mais rica — palavras raras e específicas ficam em destaque apenas nas frases onde realmente importam, tornando a representação mais **discriminativa entre documentos**.

---

## 📊 Resumo dos Insights

| Aspecto              | BoW                | TF-IDF                         |
| -------------------- | ------------------ | ------------------------------ |
| Tipo de valor        | Inteiro (contagem) | Decimal (peso ponderado)       |
| Palavras valorizadas | As mais frequentes | As mais específicas            |
| Sensível a stopwords | ✅ Sim (muito)     | ⚠️ Menos (penaliza frequentes) |
| Representação        | Simples e direta   | Mais informativa               |
| Vocabulário gerado   | Igual ao TF-IDF    | Igual ao BoW                   |
| Esparsidade          | Alta               | Alta (similar)                 |

---

## ▶️ Como Executar

1. Abra o notebook no **Google Colab** ou **Jupyter**.
2. Execute as células em ordem.
3. Certifique-se de ter as bibliotecas instaladas:

```bash
pip install scikit-learn nltk pandas matplotlib seaborn wordcloud
```

4. Os corpora do NLTK são baixados automaticamente na Célula 2.
