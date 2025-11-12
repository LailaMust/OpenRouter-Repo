import os
import json
import numpy as np
import faiss
import requests
import logging
import httpx
from pathlib import Path
from typing import List, Dict
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from tqdm import tqdm

# ==========================================================
# LOAD .ENV CONFIG
# ==========================================================
load_dotenv()

# ==========================================================
# CONFIGURATION
# ==========================================================
class Config:
    OPENROUTER_KEY: str = os.getenv("OPENROUTER_KEY", "")
    OPENROUTER_URL: str = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions")
    MODEL: str = os.getenv("MODEL", "z-ai/glm-4.5")

    # Embedding & RAG config
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
    TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", "5"))

    # Grading config
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.65"))
    TEMPERATURE = 0.0

    # Folder config
    DATA_FOLDER = "data"
    OUTPUT_FOLDER = "output"
    RUBRIC_FILE = "data/rubrik.json"

    # Logging config
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FILE = os.getenv("LOG_FILE", "rag_system.log")

    # Moodle upload config
    MOODLE_UPLOAD_URL = os.getenv(
        "MOODLE_UPLOAD_URL",
        "https://moodle.pahril.me/webservice/pluginfile.php/25/assignsubmission_file/submission_files/6/"
    )
    MOODLE_TOKEN = os.getenv("MOODLE_TOKEN", "0f087ba729c44eb31235146842c67101")

    @classmethod
    def validate(cls):
        errors = []
        if not cls.OPENROUTER_KEY:
            errors.append("❌ OPENROUTER_KEY belum diatur di file .env.")
        if not cls.MOODLE_TOKEN:
            errors.append("❌ Token Moodle (MOODLE_TOKEN) belum diatur.")
        return errors


# ==========================================================
# LOGGING SETUP
# ==========================================================
def setup_logging():
    log_level = getattr(logging, Config.LOG_LEVEL.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(Config.LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logging.info("=" * 60)
    logging.info("RAG AUTO-GRADING SYSTEM (OpenRouter + Moodle Upload)")
    logging.info("=" * 60)


# ==========================================================
# PDF EXTRACTOR
# ==========================================================
class PDFExtractor:
    @staticmethod
    def extract_text_with_metadata(pdf_path: str) -> Dict:
        try:
            reader = PdfReader(pdf_path)
            pages = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append({"page_num": i + 1, "text": text.strip()})
            text = "\n".join([p["text"] for p in pages])
            filename = Path(pdf_path).stem
            return {
                "text": text,
                "filename": filename,
                "page_count": len(pages),
                "metadata": {"kelompok": filename},
            }
        except Exception as e:
            logging.error(f"Error extracting PDF {pdf_path}: {e}")
            return None


# ==========================================================
# RAG ENGINE
# ==========================================================
class RAGEngine:
    def __init__(self, model_name: str = Config.EMBEDDING_MODEL):
        self.embedder = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    def build_index(self, text: str, chunk_size: int = Config.CHUNK_SIZE, chunk_overlap: int = Config.CHUNK_OVERLAP):
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.chunks = splitter.split_text(text)
        embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True)
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(np.array(embeddings, dtype=np.float32))

    def search(self, query: str, k: int = Config.TOP_K_RETRIEVAL) -> List[str]:
        if not self.index:
            return []
        q_emb = self.embedder.encode([query], convert_to_numpy=True)
        D, I = self.index.search(np.array(q_emb, dtype=np.float32), k)
        return [self.chunks[i] for i in I[0] if i < len(self.chunks)]

    def search_multi_query(self, queries: List[str], k: int = 3) -> List[str]:
        seen, results = set(), []
        for q in queries:
            for r in self.search(q, k):
                if r not in seen:
                    seen.add(r)
                    results.append(r)
        return results


# ==========================================================
# GRADING ENGINE (OpenRouter)
# ==========================================================
class GradingEngine:
    def __init__(self, config: Config = Config()):
        self.config = config

    def grade_document(self, rag_engine: RAGEngine, rubric_data: Dict) -> Dict:
        criteria = rubric_data.get("rubric", {}).get("rubric_criteria", [])
        evidence_map = {}
        for crit in criteria:
            queries = [f"Cari bagian terkait {crit.get('description', '')}"]
            evidence = rag_engine.search_multi_query(queries)
            evidence_map[str(crit.get("id"))] = evidence

        evidence_text = "\n".join(sum(evidence_map.values(), []))
        prompt = self._build_prompt(rubric_data, evidence_text)
        response = self._call_llm_openrouter(prompt)
        return self._parse_response(response)

    def _build_prompt(self, rubric_data: Dict, evidence: str) -> str:
        rubric_json = json.dumps(rubric_data, indent=2, ensure_ascii=False)
        return f"""
Anda adalah sistem penilaian otomatis.
Gunakan hanya evidence berikut untuk menilai dokumen berdasarkan rubrik.

--- RUBRIK ---
{rubric_json}

--- EVIDENCE ---
{evidence}

Keluarkan hasil dalam format JSON persis berikut:

{{
  "advancedgradingdata": {{
    "rubric": {{
      "criteria": [
        {{
          "criterionid": <int>,
          "fillings": [
            {{
              "criterionid": <int>,
              "levelid": <int>,
              "remark": "<penjelasan hasil dan skor>",
              "confidence": <float antara 0-1>
            }}
          ]
        }}
      ]
    }}
  }}
}}

Hanya keluarkan JSON, tanpa teks tambahan.
"""

    def _call_llm_openrouter(self, prompt: str) -> str:
        try:
            headers = {
                "Authorization": f"Bearer {self.config.OPENROUTER_KEY}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": self.config.MODEL,
                "messages": [
                    {"role": "system", "content": "Kamu hanya menjawab dengan JSON valid."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": self.config.TEMPERATURE,
            }
            resp = requests.post(self.config.OPENROUTER_URL, headers=headers, json=payload, timeout=120)
            if resp.status_code == 401:
                raise PermissionError("Unauthorized: Periksa API key OpenRouter kamu di .env.")
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            logging.error(f"LLM call failed: {e}")
            return "{}"

    def _parse_response(self, response: str) -> Dict:
        try:
            if not response or response.strip() == "{}":
                logging.warning("Response kosong dari LLM, menggunakan fallback default.")
                return {
                    "advancedgradingdata": {"rubric": {"criteria": []}}
                }

            if "```" in response:
                response = response.split("```")[1].replace("json", "").strip()

            data = json.loads(response.strip())
            return data
        except json.JSONDecodeError as e:
            logging.error(f"Error parsing LLM response: {e}")
            return {"advancedgradingdata": {"rubric": {"criteria": []}}}


# ==========================================================
# UPLOADER KE MOODLE
# ==========================================================
class MoodleUploader:
    def __init__(self, config: Config = Config()):
        self.config = config

    def upload_result(self, file_path: Path):
        try:
            logging.info(f"Mengirim hasil ke Moodle: {file_path.name}")
            with open(file_path, "rb") as f:
                response = httpx.post(
                    self.config.MOODLE_UPLOAD_URL + file_path.name,
                    data={"token": self.config.MOODLE_TOKEN},
                    files={"file": (file_path.name, f, "application/json")},
                    timeout=60
                )
            response.raise_for_status()
            logging.info(f"✅ Upload berhasil: {response.text}")
        except httpx.HTTPStatusError as e:
            logging.error(f"HTTP error {e.response.status_code}: {e.response.text}")
        except httpx.RequestError as e:
            logging.error(f"Request error saat upload: {e}")


# ==========================================================
# BATCH PROCESSOR
# ==========================================================
class BatchProcessor:
    def __init__(self, config: Config = Config()):
        self.config = config
        self.pdf_extractor = PDFExtractor()
        self.grading_engine = GradingEngine(config)
        self.uploader = MoodleUploader(config)
        os.makedirs(self.config.OUTPUT_FOLDER, exist_ok=True)

    def process_folder(self, folder_path: str, rubric_path: str):
        with open(rubric_path, "r", encoding="utf-8") as f:
            rubric_data = json.load(f)
        pdf_files = list(Path(folder_path).glob("*.pdf"))

        for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
            extracted = self.pdf_extractor.extract_text_with_metadata(str(pdf_file))
            if not extracted:
                continue

            rag_engine = RAGEngine()
            rag_engine.build_index(extracted["text"])

            result = self.grading_engine.grade_document(rag_engine, rubric_data)
            result["document_info"] = extracted

            output_file = Path(self.config.OUTPUT_FOLDER) / f"{extracted['filename']}_result.json"
            with open(output_file, "w", encoding="utf-8") as f_out:
                json.dump(result, f_out, ensure_ascii=False, indent=2)

            logging.info(f"Hasil grading disimpan ke {output_file}")
            self.uploader.upload_result(output_file)


# ==========================================================
# MAIN
# ==========================================================
def main():
    setup_logging()
    errors = Config.validate()
    if errors:
        for e in errors:
            print(e)
        return

    processor = BatchProcessor()
    processor.process_folder(Config.DATA_FOLDER, Config.RUBRIC_FILE)

    print("\n" + "=" * 80)
    print("✅ Semua hasil grading sudah disimpan dan dikirim ke Moodle.")
    print("=" * 80)


if __name__ == "__main__":
    main()
