# 📚 Asistente Semántico de Estudio IA

Aplicación web de procesamiento de lenguaje natural basada en **Deep Learning (Transformers)** y **búsqueda vectorial** diseñada para consultar múltiples documentos PDF por su significado, generar guías de estudio sin redundancias y crear exámenes tipo test automáticos.

🌐 **Aplicación en vivo:** [asistente-estudio.streamlit.app](https://asistente-estudio.streamlit.app)

---

## 🧠 Arquitectura del Sistema

A diferencia de los buscadores tradicionales por palabras clave (`Ctrl + F`), este sistema proyecta tanto las preguntas del usuario como los párrafos de los apuntes en un espacio vectorial denso de **384 dimensiones**:

```text
[Documentos PDF (Multi-archivo)]
       │
       ▼
1. Procesamiento y Segmentación Inteligente (pypdf + Regex)
   └── Limpieza de saltos de línea y agrupación por oraciones completas con solapamiento
       │
       ▼
2. Red Neuronal Transformer (Sentence-Transformers / PyTorch)
   └── Modelo multilingüe 'paraphrase-multilingual-MiniLM-L12-v2' (Embeddings 384D)
       │
       ├──► 🔍 Búsqueda Semántica (Similitud del Coseno)
       │        └── Localiza archivo, página exacta y extrae la oración respuesta
       │
       ├──► 📝 Resumen Extractivo MMR (Maximal Marginal Relevance)
       │        └── Selecciona ideas centrales penalizando la repetición y exporta a Markdown
       │
       └──► 🎯 Simulador de Examen con IA
                └── Detecta conceptos clave y elige 3 distractores semánticamente cercanos
```

---

## ✨ Funcionalidades Principales

* **Soporte Multi-PDF Simultáneo:** Permite cargar varios temas o guías de estudio al mismo tiempo e indica el archivo y número de página exactos de cada hallazgo.
* **Búsqueda por Significado (Similitud del Coseno):** Encuentra respuestas relevantes aunque la pregunta utilice sinónimos o estructuras distintas a las del texto original.
* **Resúmenes Diversificados (Algoritmo MMR):** Combina proximidad al centroide temático del documento con diversidad vectorial para construir guías de estudio descargables en formato `.md`.
* **Generador de Exámenes con Distractores Semánticos:** Extrae siglas y términos técnicos de los apuntes y utiliza la red neuronal para seleccionar opciones incorrectas plausibles dentro del propio temario.

---

## 📁 Estructura del Repositorio

```text
asistente-estudio-ia/
├── app.py              # Interfaz Streamlit, motor vectorial, algoritmo MMR y simulador de test
├── requirements.txt    # Dependencias optimizadas (PyTorch CPU + Sentence-Transformers)
└── README.md           # Documentación técnica del proyecto
```

---

## 🛠️ Stack Tecnológico

* **Lenguaje:** Python 3
* **Deep Learning & NLP:** PyTorch (CPU), Sentence-Transformers (Hugging Face)
* **Cálculo Vectorial y PDF:** NumPy, pypdf
* **Interfaz y Despliegue:** Streamlit Community Cloud

---

## 💻 Ejecución en Local

```bash
git clone [https://github.com/HUGOOOGARC/asistente-estudio-ia.git](https://github.com/HUGOOOGARC/asistente-estudio-ia.git)
cd asistente-estudio-ia
pip install -r requirements.txt
streamlit run app.py
```
