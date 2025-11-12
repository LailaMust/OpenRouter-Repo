from fastapi import FastAPI, UploadFile, File, Form
import tempfile
import json
import httpx
from rag_grading_improved import PDFExtractor, RAGEngine, GradingEngine, Config

app = FastAPI(title="Auto Grading API v1")


@app.post("/api/v1/grade")
async def grade_assignment(
    assignment_id: str = Form(...),
    user_id: str = Form(...),
    rubric: UploadFile = File(...),
    assignment_url: str = Form(...),
):
    # Baca file rubric JSON
    rubric_data = json.loads((await rubric.read()).decode("utf-8"))

    # Unduh file PDF dari assignment_url
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                assignment_url,
                data={
                    "token": "0f087ba729c44eb31235146842c67101",
                },
            )
            response.raise_for_status()

            # Simpan file hasil unduhan ke file sementara
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
                temp_pdf.write(response.content)
                pdf_path = temp_pdf.name

    except httpx.HTTPStatusError as e:
        return {
            "error": f"HTTP error occurred: {e.response.status_code} - {e.response.text}"
        }
    except httpx.RequestError as e:
        return {"error": f"Request error occurred: {e}"}

    # Ekstraksi teks dari PDF
    extracted = PDFExtractor.extract_text_with_metadata(pdf_path)
    if not extracted:
        return {"error": "Gagal membaca file tugas / format PDF rusak"}

    # Bangun index untuk RAG
    rag_engine = RAGEngine()
    rag_engine.build_index(extracted["text"])

    # Proses penilaian menggunakan RAG dan rubric
    grader = GradingEngine(Config)
    grading_result = grader.grade_document(rag_engine, rubric_data)

    # Bangun response akhir
    final_response = {
        "assignment_id": assignment_id,
        "user_id": user_id,
        "advancedgradingdata": grading_result["advancedgradingdata"],
    }

    return final_response
