import re
import math
from collections import Counter
from typing import List, Tuple, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from src.utils.logger import get_logger

class ClassicSimilarity:
    """
    Implementa 4 algoritmos clásicos de similitud textual con explicación matemática detallada
    """

    def __init__(self):
        self.logger = get_logger("ClassicSimilarity")

    def calculate_all(self, text1: str, text2: str, show_explanation: bool = False) -> List[Tuple[str, float, str]]:
        """Calcula todos los algoritmos clásicos y retorna resultados con explicaciones"""
        results = []
        
        # 1. Distancia de Levenshtein
        lev_score, lev_explanation = self.levenshtein_similarity(text1, text2, show_explanation)
        results.append(("Levenshtein Distance", lev_score, lev_explanation))
        
        # 2. Similitud de Coseno con TF-IDF
        cos_score, cos_explanation = self.cosine_tfidf_similarity(text1, text2, show_explanation)
        results.append(("Cosine Similarity (TF-IDF)", cos_score, cos_explanation))
        
        # 3. Similitud de Jaccard
        jac_score, jac_explanation = self.jaccard_similarity(text1, text2, show_explanation)
        results.append(("Jaccard Similarity", jac_score, jac_explanation))
        
        # 4. Distancia de Jaro-Winkler
        jw_score, jw_explanation = self.jaro_winkler_similarity(text1, text2, show_explanation)
        results.append(("Jaro-Winkler Distance", jw_score, jw_explanation))
        
        return results

    def levenshtein_similarity(self, text1: str, text2: str, show_explanation: bool = False) -> Tuple[float, str]:
        """
        Calcula similitud basada en Distancia de Levenshtein
        
        EXPLICACIÓN MATEMÁTICA:
        La distancia de Levenshtein d(s1,s2) es el número mínimo de operaciones de edición
        (inserción, eliminación, sustitución) necesarias para transformar s1 en s2.
        
        ALGORITMO:
        1. Crear matriz D de tamaño (m+1) x (n+1) donde m=len(s1), n=len(s2)
        2. Inicializar D[i][0] = i y D[0][j] = j
        3. Para cada i,j: D[i][j] = min(
           D[i-1][j] + 1,      # eliminación
           D[i][j-1] + 1,      # inserción  
           D[i-1][j-1] + cost  # sustitución, cost = 0 si s1[i]==s2[j], sino 1
        )
        4. Similitud = 1 - (distancia / max(len(s1), len(s2)))
        
        COMPLEJIDAD: O(m*n) tiempo, O(m*n) espacio
        """
        
        # Limpiar textos
        s1 = re.sub(r'[^\w\s]', '', text1.lower())
        s2 = re.sub(r'[^\w\s]', '', text2.lower())
        
        m, n = len(s1), len(s2)
        
        # Casos base
        if m == 0: return (0.0, "Primer texto vacío")
        if n == 0: return (0.0, "Segundo texto vacío")
        if s1 == s2: return (1.0, "Textos idénticos")
        
        # Crear matriz de programación dinámica
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        # Inicializar primera fila y columna
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        # Llenar matriz con algoritmo de programación dinámica
        operations_count = {"insertions": 0, "deletions": 0, "substitutions": 0}
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if s1[i-1] == s2[j-1]:
                    dp[i][j] = dp[i-1][j-1]  # Sin costo
                else:
                    # Tomar el mínimo de las tres operaciones
                    deletion = dp[i-1][j] + 1
                    insertion = dp[i][j-1] + 1
                    substitution = dp[i-1][j-1] + 1
                    
                    dp[i][j] = min(deletion, insertion, substitution)
                    
                    # Contar operaciones para explicación
                    if dp[i][j] == deletion:
                        operations_count["deletions"] += 1
                    elif dp[i][j] == insertion:
                        operations_count["insertions"] += 1
                    else:
                        operations_count["substitutions"] += 1
        
        distance = dp[m][n]
        max_len = max(m, n)
        similarity = 1.0 - (distance / max_len)
        
        explanation = f"Distancia Levenshtein: {distance}. " \
                     f"Operaciones: {operations_count['insertions']} inserciones, " \
                     f"{operations_count['deletions']} eliminaciones, " \
                     f"{operations_count['substitutions']} sustituciones. " \
                     f"Similitud normalizada: {similarity:.3f}"
        
        if show_explanation:
            self.logger.info(f"LEVENSHTEIN EXPLICACIÓN DETALLADA:")
            self.logger.info(f"Texto 1 longitud: {m} caracteres")
            self.logger.info(f"Texto 2 longitud: {n} caracteres")
            self.logger.info(f"Distancia de edición: {distance}")
            self.logger.info(f"Similitud calculada: 1 - ({distance}/{max_len}) = {similarity:.3f}")
        
        return similarity, explanation

    def cosine_tfidf_similarity(self, text1: str, text2: str, show_explanation: bool = False) -> Tuple[float, str]:
        """
        Calcula similitud usando Coseno con TF-IDF
        
        EXPLICACIÓN MATEMÁTICA:
        1. TF-IDF: tf-idf(t,d) = tf(t,d) * idf(t)
           donde tf(t,d) = frecuencia del término t en documento d
           idf(t) = log(N / df(t)), N = total documentos, df(t) = documentos que contienen t
        
        2. Similitud Coseno: cos(A,B) = (A·B) / (||A|| * ||B||)
           donde A·B = suma de productos componente a componente
           ||A|| = norma euclidiana = sqrt(suma de cuadrados)
        
        ALGORITMO:
        1. Tokenizar textos y crear vocabulario
        2. Calcular TF-IDF para cada término en cada texto
        3. Representar textos como vectores TF-IDF
        4. Calcular producto punto y normas
        5. Aplicar fórmula del coseno
        
        COMPLEJIDAD: O(V) donde V es el tamaño del vocabulario
        """
        
        if not text1.strip() or not text2.strip():
            return 0.0, "Uno de los textos está vacío"
        
        # Crear vectorizador TF-IDF
        vectorizer = TfidfVectorizer(
            stop_words='english',
            lowercase=True,
            token_pattern=r'\b[a-zA-Z]{2,}\b'
        )
        
        try:
            # Crear matriz TF-IDF
            tfidf_matrix = vectorizer.fit_transform([text1, text2])
            
            # Calcular similitud coseno
            similarity_matrix = cosine_similarity(tfidf_matrix)
            cosine_sim = float(similarity_matrix[0][1])
            
            # Información detallada para explicación
            feature_names = vectorizer.get_feature_names_out()
            tfidf_array = tfidf_matrix.toarray()
            
            # Encontrar términos más importantes
            text1_vector = tfidf_array[0]
            text2_vector = tfidf_array[1]
            
            # Calcular estadísticas
            vocab_size = len(feature_names)
            common_terms = sum(1 for i in range(vocab_size) if text1_vector[i] > 0 and text2_vector[i] > 0)
            
            # Términos con mayor TF-IDF en cada texto
            top_terms_text1 = [(feature_names[i], text1_vector[i]) 
                              for i in np.argsort(text1_vector)[-3:] if text1_vector[i] > 0]
            top_terms_text2 = [(feature_names[i], text2_vector[i]) 
                              for i in np.argsort(text2_vector)[-3:] if text2_vector[i] > 0]
            
            explanation = f"Vocabulario: {vocab_size} términos únicos. " \
                         f"Términos comunes: {common_terms}. " \
                         f"Similitud coseno: {cosine_sim:.3f}. " \
                         f"Top términos T1: {[t[0] for t in top_terms_text1[-2:]]}. " \
                         f"Top términos T2: {[t[0] for t in top_terms_text2[-2:]]}"
            
            if show_explanation:
                self.logger.info(f"COSENO TF-IDF EXPLICACIÓN DETALLADA:")
                self.logger.info(f"Vocabulario total: {vocab_size} términos")
                self.logger.info(f"Términos compartidos: {common_terms}")
                self.logger.info(f"Norma texto 1: {np.linalg.norm(text1_vector):.3f}")
                self.logger.info(f"Norma texto 2: {np.linalg.norm(text2_vector):.3f}")
                self.logger.info(f"Producto punto: {np.dot(text1_vector, text2_vector):.3f}")
                self.logger.info(f"Similitud coseno final: {cosine_sim:.3f}")
            
            return cosine_sim, explanation
            
        except Exception as e:
            self.logger.error(f"Error en cálculo TF-IDF: {e}")
            return 0.0, f"Error en cálculo: {str(e)}"

    def jaccard_similarity(self, text1: str, text2: str, show_explanation: bool = False) -> Tuple[float, str]:
        """
        Calcula Similitud de Jaccard
        
        EXPLICACIÓN MATEMÁTICA:
        La similitud de Jaccard entre dos conjuntos A y B se define como:
        J(A,B) = |A ∩ B| / |A ∪ B|
        
        Para textos:
        1. Tokenizar cada texto en conjuntos de palabras/n-gramas
        2. Calcular intersección (palabras en común)
        3. Calcular unión (todas las palabras únicas)
        4. Dividir intersección entre unión
        
        PROPIEDADES:
        - Rango: [0, 1]
        - J(A,A) = 1 (idénticos)
        - J(A,∅) = 0 (sin intersección)
        
        COMPLEJIDAD: O(|A| + |B|) para conjuntos
        """
        
        # Tokenizar textos
        def tokenize(text):
            # Limpiar y dividir en palabras
            clean_text = re.sub(r'[^\w\s]', '', text.lower())
            return set(clean_text.split())
        
        set1 = tokenize(text1)
        set2 = tokenize(text2)
        
        if not set1 and not set2:
            return 1.0, "Ambos textos vacíos"
        if not set1 or not set2:
            return 0.0, "Uno de los conjuntos está vacío"
        
        # Calcular intersección y unión
        intersection = set1.intersection(set2)
        union = set1.union(set2)
        
        # Calcular similitud de Jaccard
        jaccard_sim = len(intersection) / len(union)
        
        # Información adicional
        unique_to_text1 = set1 - set2
        unique_to_text2 = set2 - set1
        
        explanation = f"Conjunto 1: {len(set1)} palabras. " \
                     f"Conjunto 2: {len(set2)} palabras. " \
                     f"Intersección: {len(intersection)} palabras. " \
                     f"Unión: {len(union)} palabras. " \
                     f"Jaccard: {len(intersection)}/{len(union)} = {jaccard_sim:.3f}"
        
        if show_explanation:
            self.logger.info(f"JACCARD EXPLICACIÓN DETALLADA:")
            self.logger.info(f"Palabras únicas texto 1: {len(set1)}")
            self.logger.info(f"Palabras únicas texto 2: {len(set2)}")
            self.logger.info(f"Palabras en común: {len(intersection)} - {list(intersection)[:5]}")
            self.logger.info(f"Palabras solo en texto 1: {len(unique_to_text1)}")
            self.logger.info(f"Palabras solo en texto 2: {len(unique_to_text2)}")
            self.logger.info(f"Similitud Jaccard: {jaccard_sim:.3f}")
        
        return jaccard_sim, explanation

    def jaro_winkler_similarity(self, text1: str, text2: str, show_explanation: bool = False) -> Tuple[float, str]:
        """
        Calcula Similitud de Jaro-Winkler
        
        EXPLICACIÓN MATEMÁTICA:
        Jaro-Winkler = Jaro + (prefix_length * p * (1 - Jaro))
        
        donde:
        - Jaro = (m/|s1| + m/|s2| + (m-t)/m) / 3
        - m = número de caracteres que coinciden
        - t = número de transposiciones / 2
        - prefix_length = longitud del prefijo común (máximo 4)
        - p = factor de escala (típicamente 0.1)
        
        ALGORITMO:
        1. Calcular ventana de coincidencia: max(|s1|,|s2|)/2 - 1
        2. Encontrar caracteres que coinciden dentro de la ventana
        3. Contar transposiciones (caracteres coincidentes en orden diferente)
        4. Calcular Jaro base
        5. Aplicar bonus de prefijo común para Jaro-Winkler
        
        COMPLEJIDAD: O(|s1| * |s2|) en el peor caso
        """
        
        # Limpiar textos
        s1 = text1.lower().strip()
        s2 = text2.lower().strip()
        
        if not s1 and not s2:
            return 1.0, "Ambos textos vacíos"
        if not s1 or not s2:
            return 0.0, "Uno de los textos está vacío"
        if s1 == s2:
            return 1.0, "Textos idénticos"
        
        len1, len2 = len(s1), len(s2)
        
        # Calcular ventana de coincidencia
        match_window = max(len1, len2) // 2 - 1
        if match_window < 0:
            match_window = 0
        
        # Arrays para marcar caracteres coincidentes
        s1_matches = [False] * len1
        s2_matches = [False] * len2
        
        matches = 0
        transpositions = 0
        
        # Fase 1: Encontrar coincidencias
        for i in range(len1):
            start = max(0, i - match_window)
            end = min(i + match_window + 1, len2)
            
            for j in range(start, end):
                if s2_matches[j] or s1[i] != s2[j]:
                    continue
                s1_matches[i] = s2_matches[j] = True
                matches += 1
                break
        
        if matches == 0:
            return 0.0, "Sin coincidencias de caracteres"
        
        # Fase 2: Contar transposiciones
        k = 0
        for i in range(len1):
            if not s1_matches[i]:
                continue
            while not s2_matches[k]:
                k += 1
            if s1[i] != s2[k]:
                transpositions += 1
            k += 1
        
        # Calcular similitud de Jaro
        jaro = (matches/len1 + matches/len2 + (matches - transpositions/2)/matches) / 3.0
        
        # Calcular prefijo común (máximo 4 caracteres)
        prefix_length = 0
        for i in range(min(len1, len2, 4)):
            if s1[i] == s2[i]:
                prefix_length += 1
            else:
                break
        
        # Aplicar bonus de Jaro-Winkler
        p = 0.1  # Factor de escala estándar
        jaro_winkler = jaro + (prefix_length * p * (1 - jaro))
        
        explanation = f"Coincidencias: {matches}. " \
                     f"Transposiciones: {transpositions}. " \
                     f"Jaro base: {jaro:.3f}. " \
                     f"Prefijo común: {prefix_length} chars. " \
                     f"Jaro-Winkler: {jaro_winkler:.3f}"
        
        if show_explanation:
            self.logger.info(f"JARO-WINKLER EXPLICACIÓN DETALLADA:")
            self.logger.info(f"Longitud texto 1: {len1}")
            self.logger.info(f"Longitud texto 2: {len2}")
            self.logger.info(f"Ventana de coincidencia: {match_window}")
            self.logger.info(f"Caracteres coincidentes: {matches}")
            self.logger.info(f"Transposiciones detectadas: {transpositions}")
            self.logger.info(f"Similitud Jaro: {jaro:.3f}")
            self.logger.info(f"Prefijo común: '{s1[:prefix_length]}' ({prefix_length} chars)")
            self.logger.info(f"Similitud Jaro-Winkler final: {jaro_winkler:.3f}")
        
        return jaro_winkler, explanation
