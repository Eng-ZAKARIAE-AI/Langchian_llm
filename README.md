# TP8 - Systèmes Multi-Agents (SMA) : Développement d'Agents Intelligents avec LangChain

Ce projet constitue le support pratique du **TP8** sur les **Systèmes Multi-Agents (SMA)**. L'objectif est d'explorer la conception, la configuration et le déploiement d'agents basés sur des Modèles de Langage (LLM) en utilisant l'écosystème LangChain et LangGraph.

## 🌟 Concepts Essentiels

1.  **Agent vs LLM** : Un LLM est un moteur de prédiction de texte. Un **Agent** est un système qui utilise un LLM comme "cerveau" pour raisonner.
2.  **Outils (Tools)** : Fonctions spécifiques que l'agent peut exécuter (ex: recherche web, calcul).
3.  **Mémoire (Memory)** : Persistance du contexte des échanges (Threads).
4.  **Middleware & Intercepteurs** : Couches logiques s'exécutant avant/après l'appel au modèle.
5.  **RAG (Retrieval Augmented Generation)** : Enrichissement des réponses via une base de connaissances.
6.  **Sortie Structurée (Structured Output)** : Réponses selon un format précis (Pydantic).

---

## 🛠️ Structure du Projet (Modulaire)

Le projet a été refactorisé pour suivre une structure professionnelle :

```text
tp8/
├── src/
│   ├── agents.py           # Logique de création et configuration des agents
│   ├── config.py           # Configuration centralisée (LLM, Embeddings, .env)
│   ├── middleware/         # Intercepteurs et middleware personnalisés
│   │   └── agent_middleware.py
│   ├── tools/              # Définition des outils (Custom, Search, Code)
│   │   └── custom_tools.py
│   ├── schemas.py          # Modèles de données Pydantic
│   └── utils.py            # Fonctions utilitaires (affichage, etc.)
├── main.py                 # Point d'entrée principal (Exécution des sections du TP)
├── .env                    # Variables d'environnement (Clés API)
├── pyproject.toml          # Configuration du projet Python
└── requirements.txt        # Liste des dépendances
```

### Sections Pédagogiques (dans `main.py`)
- **Section 1 & 2** : Fondations et configuration du modèle.
- **Section 3 & 4** : Sélection dynamique de modèle et gestion de la mémoire.
- **Section 5** : Utilisation d'outils (Custom, DuckDuckGo, Tavily, PythonREPL).
- **Section 6 & Advanced** : Gestion d'erreurs, prompts dynamiques, RAG et middleware personnalisé.

---

## 🚀 Installation et Configuration

### Prérequis
- Python 3.11+
- Clé API OpenAI (et optionnellement Tavily)

### Étapes d'installation

1. **Cloner le projet**
2. **Créer un environnement virtuel** :
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   .venv\Scripts\activate     # Windows
   ```
3. **Installer les dépendances** :
   ```bash
   pip install -r requirements.txt
   ```
4. **Configurer l'environnement** :
   Créez un fichier `.env` à la racine :
   ```env
   OPENAI_API_KEY=votre_cle_ici
   TAVILY_API_KEY=votre_cle_tavily_ici
   ```

---

## 📖 Utilisation

Pour exécuter l'ensemble des démonstrations :

```bash
python main.py
```

Vous pouvez modifier le bloc `if __name__ == "__main__":` dans `main.py` pour isoler certaines sections.

---
*Développé dans le cadre du module SMA - S8.- ZAKARIAE EL HADDOUCHI*
