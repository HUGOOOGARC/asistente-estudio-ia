import re
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Asistente de Estudio con Deep Learning",
    page_icon="📚",
    layout="centered",
)


# 1. Cargar red neuronal Transformer (se guarda en caché para no recargarla)
@st.cache_resource
def cargar_red_neuronal():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


modelo = cargar_red_neuronal()


# 2. Extraer texto por páginas y dividirlo en fragmentos con solapamiento (Chunking)
def procesar_pdf(archivo_pdf, tamano_bloque=550, solapamiento=100):
    lector = PdfReader(archivo_pdf)
    fragmentos = []
    paginas = []

    for num_pag, pagina in enumerate(lector.pages, start=1):
        texto_bruto = pagina.extract_text() or ""
        # Limpiar saltos de línea rotos y espacios múltiples
        texto_limpio = re.sub(r"\s+", " ", texto_bruto).strip()
        if not texto_limpio:
            continue

        inicio = 0
        while inicio < len(texto_limpio):
            fin = inicio + tamano_bloque
            trozo = texto_limpio[inicio:fin].strip()
            if len(trozo) > 40:
                fragmentos.append(trozo)
                paginas.append(num_pag)
            inicio += tamano_bloque - solapamiento

    return len(lector.pages), fragmentos, paginas


# 3. Extraer la oración más relevante dentro de un fragmento
def extraer_oracion_clave(texto_fragmento, emb_pregunta):
    oraciones = [
        o.strip()
        for o in re.split(r"(?<=[.!?])\s+", texto_fragmento)
        if len(o.strip()) > 20
    ]
    if not oraciones:
        return texto_fragmento

    embs_oraciones = modelo.encode(oraciones, normalize_embeddings=True)
    similitudes = np.dot(embs_oraciones, emb_pregunta)
    mejor_idx = int(np.argmax(similitudes))
    return oraciones[mejor_idx]


# 4. Generar resumen extractivo usando diversidad vectorial (MMR)
def generar_resumen_mmr(fragmentos, paginas, embeddings, num_puntos=5):
    centroide = np.mean(embeddings, axis=0)
    centroide = centroide / np.linalg.norm(centroide)

    sim_centroide = np.dot(embeddings, centroide)
    seleccionados = []
    candidatos = list(range(len(fragmentos)))

    for _ in range(min(num_puntos, len(fragmentos))):
        mejor_score = -999.0
        mejor_idx = None

        for idx in candidatos:
            relevancia = sim_centroide[idx]
            if not seleccionados:
                redundancia = 0.0
            else:
                redundancia = max(
                    np.dot(embeddings[idx], embeddings[s]) for s in seleccionados
                )
            # Equilibrio 70% relevancia central / 30% evitar repetir ideas
            score = 0.7 * relevancia - 0.3 * redundancia
            if score > mejor_score:
                mejor_score = score
                mejor_idx = idx

        if mejor_idx is not None:
            seleccionados.append(mejor_idx)
            candidatos.remove(mejor_idx)

    # Ordenar cronológicamente según aparecen en el PDF
    seleccionados.sort()
    return [(paginas[i], fragmentos[i]) for i in seleccionados]


# --- INTERFAZ DE USUARIO ---
st.title("📚 Asistente Semántico de Estudio")
st.caption(
    "Búsqueda vectorial y resumen con Deep Learning (Transformer Multilingüe 384D)"
)

archivo = st.file_uploader(
    "Sube tus apuntes, guía de estudio o manual en PDF:", type=["pdf"]
)

if archivo is not None:
    id_archivo = f"{archivo.name}_{archivo.size}"

    # Vectorizar el PDF solo una vez y guardarlo en memoria de sesión
    if st.session_state.get("id_actual") != id_archivo:
        with st.spinner("🧠 Leyendo PDF y generando vectores semánticos..."):
            total_pags, fragmentos, paginas = procesar_pdf(archivo)
            if not fragmentos:
                st.error(
                    "No se pudo extraer texto de este PDF (puede ser un documento escaneado como imagen)."
                )
                st.stop()

            embeddings = modelo.encode(
                fragmentos, normalize_embeddings=True, show_progress_bar=False
            )
            st.session_state.id_actual = id_archivo
            st.session_state.total_pags = total_pags
            st.session_state.fragmentos = fragmentos
            st.session_state.paginas = paginas
            st.session_state.embeddings = embeddings

    # Métricas del documento cargado
    c1, c2, c3 = st.columns(3)
    c1.metric("Páginas leídas", st.session_state.total_pags)
    c2.metric("Bloques vectorizados", len(st.session_state.fragmentos))
    c3.metric("Dimensiones IA", "384D")

    tab_buscar, tab_resumen = st.tabs(
        ["🔍 Preguntar al PDF", "📝 Resumen Automático"]
    )

    with tab_buscar:
        pregunta = st.text_input(
            "Haz una pregunta o busca un concepto por su significado:",
            placeholder="Ej: ¿Qué medidas protegen una red frente a accesos no autorizados?",
        )

        num_resultados = st.slider(
            "Número de fragmentos a mostrar:", min_value=1, max_value=5, value=3
        )

        if pregunta.strip():
            emb_pregunta = modelo.encode([pregunta], normalize_embeddings=True)[0]
            # Producto escalar de vectores normalizados = Similitud del Coseno
            similitudes = np.dot(st.session_state.embeddings, emb_pregunta)
            top_indices = np.argsort(similitudes)[::-1][:num_resultados]

            mejor_idx = top_indices[0]
            mejor_sim = round(float(similitudes[mejor_idx]) * 100, 1)
            oracion_directa = extraer_oracion_clave(
                st.session_state.fragmentos[mejor_idx], emb_pregunta
            )

            st.subheader("💡 Respuesta más relevante encontrada")
            st.success(
                f"**Página {st.session_state.paginas[mejor_idx]}** *(Afinidad semántica: {mejor_sim}%)*\n\n"
                f"«{oracion_directa}»"
            )

            st.markdown("#### 📄 Contexto completo en el documento")
            for pos, idx in enumerate(top_indices, start=1):
                afinidad = round(float(similitudes[idx]) * 100, 1)
                pag = st.session_state.paginas[idx]
                texto_frag = st.session_state.fragmentos[idx]

                with st.expander(
                    f"#{pos} · Página {pag} — Coincidencia semántica: {afinidad}%",
                    expanded=(pos == 1),
                ):
                    st.write(f"...{texto_frag}...")

    with tab_resumen:
        st.write(
            "Extrae los puntos centrales del documento seleccionando los fragmentos más representativos y diversos:"
        )
        num_ideas = st.slider(
            "Cantidad de ideas clave:", min_value=3, max_value=8, value=5
        )
        if st.button("✨ Generar resumen clave", type="primary"):
            puntos = generar_resumen_mmr(
                st.session_state.fragmentos,
                st.session_state.paginas,
                st.session_state.embeddings,
                num_puntos=num_ideas,
            )
            for pag, texto in puntos:
                st.info(f"**📌 Página {pag}:** ...{texto}...")
else:
    st.info(
        "👆 Sube cualquier PDF arriba para empezar a hacerle preguntas o resumirlo."
    )
