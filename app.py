import random
import re
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Asistente Semántico de Estudio IA",
    page_icon="📚",
    layout="centered",
)


@st.cache_resource
def cargar_red_neuronal():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


modelo = cargar_red_neuronal()

STOPWORDS_ES = {
    "sobre", "entre", "desde", "hasta", "hacia", "mediante", "durante",
    "según", "contra", "porque", "aunque", "cuando", "donde", "quien",
    "cuales", "estos", "estas", "aquel", "aquella", "aquellos", "siendo",
    "haber", "tiene", "tienen", "puede", "pueden", "deben", "forma",
    "manera", "ejemplo", "parte", "punto", "través", "dentro", "fuera",
    "mismo", "misma", "otros", "otras", "todos", "todas", "cada", "solo",
    "también", "además", "embargo", "tanto", "menos", "mayor", "menor",
}


# 1. Limpieza y segmentación inteligente por oraciones completas (sin cortar palabras)
def dividir_en_oraciones(texto_bruto):
    # Unir palabras cortadas por guion al final de línea en PDFs
    texto = re.sub(r"-\s+", "", texto_bruto)
    texto = re.sub(r"\s+", " ", texto).strip()
    if not texto:
        return []

    oraciones = [
        o.strip()
        for o in re.split(r"(?<=[.!?])\s+", texto)
        if len(o.strip()) >= 25
    ]

    # Si el PDF son diapositivas sin puntos finales, dividir por palabras sin cortar ninguna
    if len(oraciones) <= 1 and len(texto) > 550:
        palabras = texto.split(" ")
        oraciones = []
        actual = []
        for p in palabras:
            actual.append(p)
            if len(" ".join(actual)) >= 450:
                oraciones.append(" ".join(actual))
                actual = []
        if actual:
            oraciones.append(" ".join(actual))

    return oraciones


def procesar_multiples_pdfs(lista_pdfs, max_caracteres=580):
    fragmentos = []
    metadatos = []  # Guarda (nombre_archivo, num_pagina)
    oraciones_globales = []  # Guarda (oracion, nombre_archivo, num_pagina)
    total_paginas = 0

    for pdf in lista_pdfs:
        lector = PdfReader(pdf)
        total_paginas += len(lector.pages)

        for num_pag, pagina in enumerate(lector.pages, start=1):
            texto_bruto = pagina.extract_text() or ""
            oraciones = dividir_en_oraciones(texto_bruto)
            if not oraciones:
                continue

            for orac in oraciones:
                if 55 <= len(orac) <= 280:
                    oraciones_globales.append((orac, pdf.name, num_pag))

            # Agrupar oraciones completas hasta alcanzar max_caracteres con solapamiento de 1 oración
            bloque_actual = []
            longitud_actual = 0

            for orac in oraciones:
                if longitud_actual + len(orac) > max_caracteres and bloque_actual:
                    fragmentos.append(" ".join(bloque_actual))
                    metadatos.append((pdf.name, num_pag))
                    # Mantener la última oración como contexto de solapamiento
                    bloque_actual = [bloque_actual[-1], orac]
                    longitud_actual = len(bloque_actual[0]) + len(orac)
                else:
                    bloque_actual.append(orac)
                    longitud_actual += len(orac)

            if bloque_actual:
                fragmentos.append(" ".join(bloque_actual))
                metadatos.append((pdf.name, num_pag))

    return total_paginas, fragmentos, metadatos, oraciones_globales


# 2. Extraer la oración más relevante dentro del bloque ganador
def extraer_oracion_clave(texto_fragmento, emb_pregunta):
    oraciones = [
        o.strip()
        for o in re.split(r"(?<=[.!?])\s+", texto_fragmento)
        if len(o.strip()) >= 20
    ]
    if not oraciones:
        return texto_fragmento

    embs = modelo.encode(oraciones, normalize_embeddings=True)
    similitudes = np.dot(embs, emb_pregunta)
    return oraciones[int(np.argmax(similitudes))]


# 3. Resumen extractivo MMR (Diversidad vectorial)
def generar_resumen_mmr(fragmentos, metadatos, embeddings, num_puntos=6):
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
            redundancia = (
                0.0
                if not seleccionados
                else max(np.dot(embeddings[idx], embeddings[s]) for s in seleccionados)
            )
            score = 0.7 * relevancia - 0.3 * redundancia
            if score > mejor_score:
                mejor_score = score
                mejor_idx = idx

        if mejor_idx is not None:
            seleccionados.append(mejor_idx)
            candidatos.remove(mejor_idx)

    seleccionados.sort()
    return [(metadatos[i][0], metadatos[i][1], fragmentos[i]) for i in seleccionados]


# 4. Generador de Test con Distractores Semánticos (IA)
def generar_test_ia(oraciones_globales, num_preguntas=5):
    pares_validos = []
    vocabulario_tecnico = set()

    for orac, archivo, pag in oraciones_globales:
        palabras = re.findall(r"\b[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9-]{3,}\b", orac)
        candidatas_oracion = []

        for i, p in enumerate(palabras):
            p_min = p.lower()
            if p_min in STOPWORDS_ES or p.isdigit():
                continue
            # Priorizar siglas (WPA2, SSL, RAID, DNS) o palabras técnicas largas
            es_sigla = bool(re.match(r"^[A-ZÁÉÍÓÚÑ]{2,}[0-9-]*$", p))
            es_tecnica = len(p) >= 6 and i > 0

            if es_sigla or es_tecnica:
                vocabulario_tecnico.add(p)
                candidatas_oracion.append((p, 2 if es_sigla else 1))

        if candidatas_oracion:
            candidatas_oracion.sort(key=lambda x: x[1], reverse=True)
            termino_elegido = candidatas_oracion[0][0]
            pares_validos.append((orac, termino_elegido, archivo, pag))

    lista_vocab = list(vocabulario_tecnico)
    if len(pares_validos) < 2 or len(lista_vocab) < 5:
        return []

    embs_vocab = modelo.encode(lista_vocab, normalize_embeddings=True)
    mapa_idx = {palabra: idx for idx, palabra in enumerate(lista_vocab)}

    random.shuffle(pares_validos)
    preguntas_generadas = []
    oraciones_usadas = set()

    for orac, correcta, archivo, pag in pares_validos:
        if len(preguntas_generadas) >= num_preguntas:
            break
        if orac in oraciones_usadas:
            continue

        idx_corr = mapa_idx[correcta]
        sims = np.dot(embs_vocab, embs_vocab[idx_corr])

        # Buscar términos semánticamente cercanos en los apuntes pero distintos (no plurales/subcadenas)
        indices_ordenados = np.argsort(sims)[::-1]
        distractores = []
        for idx_cand in indices_ordenados:
            cand = lista_vocab[idx_cand]
            if (
                cand.lower() != correcta.lower()
                and cand.lower() not in correcta.lower()
                and correcta.lower() not in cand.lower()
                and sims[idx_cand] < 0.88
            ):
                distractores.append(cand)
            if len(distractores) == 3:
                break

        if len(distractores) < 3:
            continue

        enunciado = re.sub(
            rf"\b{re.escape(correcta)}\b",
            " **[ ______ ]** ",
            orac,
            count=1,
        )
        opciones = distractores + [correcta]
        random.shuffle(opciones)

        preguntas_generadas.append(
            {
                "enunciado": enunciado,
                "opciones": opciones,
                "correcta": correcta,
                "original": orac,
                "fuente": f"{archivo} · Pág. {pag}",
            }
        )
        oraciones_usadas.add(orac)

    return preguntas_generadas


# --- INTERFAZ DE USUARIO ---
st.title("📚 Asistente Semántico de Estudio IA")
st.caption(
    "Motor Multi-PDF con Deep Learning · Búsqueda Vectorial, Resúmenes y Simulador de Examen"
)

archivos = st.file_uploader(
    "Sube uno o varios PDFs (apuntes, temas o guías de estudio):",
    type=["pdf"],
    accept_multiple_files=True,
)

if archivos:
    id_sesion = "_".join(f"{a.name}_{a.size}" for a in archivos)

    if st.session_state.get("id_sesion") != id_sesion:
        with st.spinner("🧠 Analizando documentos y generando espacio vectorial..."):
            total_pags, fragmentos, metadatos, oraciones_glob = procesar_multiples_pdfs(
                archivos
            )
            if not fragmentos:
                st.error(
                    "No se pudo extraer texto de los archivos (pueden ser PDFs escaneados como imagen)."
                )
                st.stop()

            embeddings = modelo.encode(
                fragmentos, normalize_embeddings=True, show_progress_bar=False
            )
            st.session_state.id_sesion = id_sesion
            st.session_state.total_pags = total_pags
            st.session_state.fragmentos = fragmentos
            st.session_state.metadatos = metadatos
            st.session_state.oraciones_glob = oraciones_glob
            st.session_state.embeddings = embeddings
            st.session_state.quiz_actual = []

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Archivos", len(archivos))
    c2.metric("Páginas", st.session_state.total_pags)
    c3.metric("Bloques IA", len(st.session_state.fragmentos))
    c4.metric("Vectores", "384D")

    tab_buscar, tab_resumen, tab_test = st.tabs(
        ["🔍 Preguntar a los PDFs", "📝 Resumen y Descarga", "🎯 Simulador de Examen"]
    )

    # --- PESTAÑA 1: BÚSQUEDA SEMÁNTICA ---
    with tab_buscar:
        pregunta = st.text_input(
            "Pregunta o busca un concepto por su significado:",
            placeholder="Ej: ¿Qué diferencia hay entre seguridad activa y pasiva?",
        )
        num_res = st.slider("Fragmentos de contexto a mostrar:", 1, 5, 3)

        if pregunta.strip():
            emb_preg = modelo.encode([pregunta], normalize_embeddings=True)[0]
            similitudes = np.dot(st.session_state.embeddings, emb_preg)
            top_indices = np.argsort(similitudes)[::-1][:num_res]

            mejor_idx = top_indices[0]
            mejor_sim = round(float(similitudes[mejor_idx]) * 100, 1)
            arch_top, pag_top = st.session_state.metadatos[mejor_idx]
            oracion_clave = extraer_oracion_clave(
                st.session_state.fragmentos[mejor_idx], emb_preg
            )

            st.subheader("💡 Respuesta más relevante")
            st.success(
                f"**{arch_top} · Página {pag_top}** *(Afinidad semántica: {mejor_sim}%)*\n\n"
                f"«{oracion_clave}»"
            )

            st.markdown("#### 📄 Contexto completo en tus apuntes")
            for pos, idx in enumerate(top_indices, start=1):
                afin = round(float(similitudes[idx]) * 100, 1)
                arch, pag = st.session_state.metadatos[idx]
                with st.expander(
                    f"#{pos} · {arch} (Pág. {pag}) — Coincidencia: {afin}%",
                    expanded=(pos == 1),
                ):
                    st.write(st.session_state.fragmentos[idx])

    # --- PESTAÑA 2: RESUMEN AUTOMÁTICO + DESCARGA ---
    with tab_resumen:
        st.write(
            "Extrae los puntos esenciales eliminando información repetida mediante relevancia marginal máxima (MMR):"
        )
        num_ideas = st.slider("Número de bloques clave:", 3, 10, 6)

        if st.button("✨ Generar guía de estudio", type="primary"):
            puntos = generar_resumen_mmr(
                st.session_state.fragmentos,
                st.session_state.metadatos,
                st.session_state.embeddings,
                num_puntos=num_ideas,
            )
            st.session_state.ultimo_resumen = puntos

        if st.session_state.get("ultimo_resumen"):
            texto_descarga = "# Guía de Estudio Generada con IA\n\n"
            for arch, pag, texto in st.session_state.ultimo_resumen:
                st.info(f"**📌 {arch} · Página {pag}**\n\n{texto}")
                texto_descarga += f"### {arch} (Página {pag})\n{texto}\n\n"

            st.download_button(
                label="⬇️ Descargar resumen en formato Markdown (.md)",
                data=texto_descarga,
                file_name="resumen_estudio_ia.md",
                mime="text/markdown",
            )

    # --- PESTAÑA 3: SIMULADOR DE EXAMEN TIPO TEST ---
    with tab_test:
        st.write(
            "La IA selecciona conceptos clave de tus apuntes y genera opciones trampa semánticamente relacionadas:"
        )
        col_q1, col_q2 = st.columns([2, 1])
        with col_q1:
            num_q = st.slider("Cantidad de preguntas:", 3, 10, 5)
        with col_q2:
            st.write("")
            if st.button("🎲 Nuevo Test", type="primary", use_container_width=True):
                st.session_state.quiz_actual = generar_test_ia(
                    st.session_state.oraciones_glob, num_preguntas=num_q
                )

        quiz = st.session_state.get("quiz_actual", [])
        if quiz:
            respuestas_usuario = {}
            for i, q in enumerate(quiz):
                st.markdown(f"**{i + 1}. Completa el concepto ({q['fuente']}):**")
                st.write(q["enunciado"])
                respuestas_usuario[i] = st.radio(
                    f"Selecciona una opción para la pregunta {i + 1}:",
                    q["opciones"],
                    index=None,
                    key=f"preg_{i}_{q['correcta']}",
                    label_visibility="collapsed",
                )
                st.divider()

            if st.button("✅ Corregir Examen", type="primary", use_container_width=True):
                aciertos = sum(
                    1 for i, q in enumerate(quiz) if respuestas_usuario[i] == q["correcta"]
                )
                nota = (aciertos / len(quiz)) * 10
                st.metric(
                    "Resultado del Test",
                    f"{aciertos} / {len(quiz)} aciertos",
                    f"Nota: {nota:.1f} / 10",
                )

                for i, q in enumerate(quiz):
                    if respuestas_usuario[i] == q["correcta"]:
                        st.success(f"**Pregunta {i + 1}: ¡Correcta!** ({q['correcta']})")
                    else:
                        st.error(
                            f"**Pregunta {i + 1}: Incorrecta.** Elegiste `{respuestas_usuario[i]}` · "
                            f"La respuesta correcta era **{q['correcta']}**.\n\n"
                            f"*Texto original ({q['fuente']}):* «{q['original']}»"
                        )
        else:
            st.info("Pulsa **🎲 Nuevo Test** para generar un examen a partir de tus PDFs.")
else:
    st.info(
        "👆 Sube uno o varios archivos PDF arriba para activar el buscador, el resumen y el simulador de examen."
    )
