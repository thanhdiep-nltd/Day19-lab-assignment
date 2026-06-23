# LAB DAY 19: XÂY DỰNG HỆ THỐNG GRAPHRAG VỚI TECH COMPANY CORPUS

Dự án này triển khai một hệ thống **GraphRAG** hoàn chỉnh sử dụng thư viện **NodeRAG** và **LangExtract** (được cung cấp bởi Google) và so sánh hiệu năng trực tiếp với **Flat RAG** (Vector Database ChromaDB + LangChain) dựa trên 20 tài liệu đầu tiên của tập dữ liệu U.S. Electric Vehicle (Tech Company Corpus).

---

## ⚙️ Yêu cầu môi trường & Cài đặt

Bài lab chạy tối ưu trên **Python 3.11**.

### 1. Khởi tạo và kích hoạt môi trường ảo
```bash
# Tạo virtual environment
py -3.11 -m venv .venv

# Kích hoạt môi trường (Windows PowerShell)
.venv\Scripts\activate
```

### 2. Cài đặt các thư viện cần thiết
```bash
uv pip install -r requirements.txt
# hoặc sử dụng pip truyền thống nếu không cài uv:
# pip install -r requirements.txt
```

### 3. Cấu hình khóa API (API Keys)
Tạo file `.env` tại thư mục gốc dự án (dựa trên file mẫu [.env.example](.env.example)) và cấu hình khóa API DeepSeek của bạn:
```env
DEEPSEEK_API_KEY=your_actual_deepseek_api_key_here
```
*(Nếu bạn có sẵn `OPENAI_API_KEY`, hệ thống sẽ tự động dùng OpenAI Embeddings. Nếu không, hệ thống sẽ kích hoạt **Local Mock Embedding Client** để chạy hoàn toàn miễn phí mà không báo lỗi).*


---

## 📁 Cấu trúc thư mục dự án (Project Directory Structure)
Dưới đây là sơ đồ bố trí các tệp nguồn, cơ sở dữ liệu và kết quả báo cáo trong dự án:

```text
.
├── dataset/                     # Thư mục chứa 70 tài liệu gốc của bài lab
├── dataset_subset/              # Thư mục con chứa bản sao tài liệu dùng để lập chỉ mục (doc_1.txt -> doc_20.txt)
├── chroma_db/                   # Cơ sở dữ liệu vector của Flat RAG (ChromaDB)
├── noderag_project/             # Dự án NodeRAG (chứa đồ thị tri thức và cấu hình)
│   ├── cache/                   # Bộ nhớ đệm đồ thị (graph.pkl) và các trạng thái chạy trung gian
│   ├── info/                    # Nhật ký build (info.log) và thông tin cấu hình chỉ mục
│   ├── input/                   # Các tài liệu đầu vào dùng cho NodeRAG (doc_1.txt -> doc_20.txt)
│   └── Node_config.yaml         # File cấu hình của NodeRAG (LLM, Embedding, chunking, v.v.)
├── .env                         # Cấu hình API keys (DEEPSEEK_API_KEY, OPENAI_API_BASE, v.v.)
├── .env.example                 # File cấu hình mẫu
├── .gitignore                   # Cấu hình loại bỏ các thư mục dữ liệu cồng kềnh khỏi Git (.venv, chroma_db, noderag_project)
├── requirements.txt             # Các thư viện Python cần cài đặt
├── README.md                    # Hướng dẫn chạy dự án này
├── LAB DAY 19.md                # Tài liệu mô tả yêu cầu bài Lab
├── report.md                    # Báo cáo phân tích chi phí đồ thị và so sánh kết quả
├── extract_triples.py           # Bước 1: Trích xuất thực thể & quan hệ (LangExtract)
├── extracted_triples.json       # Kết quả trích xuất thực thể & quan hệ dưới dạng JSON
├── build_noderag.py             # Bước 2: Xây dựng đồ thị tri thức (NodeRAG)
├── flat_rag.py                  # Bước 3: Xây dựng baseline Flat RAG
├── evaluate.py                  # Bước 4: Chạy truy vấn đánh giá 20 câu hỏi benchmark
├── visualize_graph.py           # Bước 5: Trực quan hóa đồ thị tri thức thành hình ảnh
├── knowledge_graph.png          # File ảnh kết quả trực quan hóa đồ thị tri thức (dạng chữ)
├── evaluation_results.md        # File kết quả so sánh chi tiết dạng bảng Markdown
└── evaluation_results.csv       # File kết quả so sánh thô dạng CSV
```


---

## 🚀 Quy trình thực hiện từng bước (Execution Steps)

Hãy chạy tuần tự các file python sau trong Terminal:

### Bước 1: Trích xuất thực thể & quan hệ (Indexing)
Sử dụng thư viện **LangExtract** để đọc 20 tài liệu đầu tiên và chuyển đổi thành bộ ba quan hệ Triples `(subject, relation, object)`.
```bash
python extract_triples.py
```
*   **Input:** File tài liệu từ `dataset/` (doc_1.txt đến doc_20.txt)
*   **Output:** File `extracted_triples.json` chứa các triples được trích xuất và lưu thư mục dữ liệu con tại `dataset_subset/`.

### Bước 2: Xây dựng đồ thị tri thức (GraphRAG Construction)
Khởi tạo NodeRAG và xây dựng cơ sở dữ liệu đồ thị tri thức (heterogeneous graph) từ dữ liệu đã chuẩn bị.
```bash
python build_noderag.py
```
*   **Output:** Khởi tạo thư mục dự án `noderag_project/` chứa đồ thị tại `noderag_project/cache/graph.pkl`.

### Bước 3: Lập chỉ mục Baseline (Flat RAG Baseline)
Xây dựng cơ sở dữ liệu vector đối chứng sử dụng ChromaDB.
```bash
python flat_rag.py
```
*   **Output:** Tạo thư mục lưu trữ Vector DB tại `chroma_db/`.

### Bước 4: Chạy đánh giá và so sánh (Evaluation)
Chạy bộ kiểm thử tự động gồm 20 câu hỏi phức tạp (cần suy luận đa bước) trên cả 2 hệ thống Flat RAG và GraphRAG.
```bash
python evaluate.py
```
*   **Output:** 
    *   `evaluation_results.csv`: Dữ liệu thô của các kết quả chạy.
    *   `evaluation_results.md`: Báo cáo so sánh chi tiết dạng bảng (thời gian phản hồi, nội dung câu trả lời).

### Bước 5: Trực quan hóa đồ thị tri thức (Visualization)
Đọc cơ sở dữ liệu đồ thị của NodeRAG để vẽ sơ đồ trực quan và lưu thành ảnh.
```bash
python visualize_graph.py
```
*   **Output:** Ảnh chụp đồ thị tri thức `knowledge_graph.png`.

---

## 📦 Sản phẩm nộp bài (Deliverables)

Thư mục dự án sau khi chạy xong sẽ sinh ra đầy đủ các file cần nộp bao gồm:
1. Mã nguồn toàn bộ các bước (`extract_triples.py`, `build_noderag.py`, `flat_rag.py`, `evaluate.py`, `visualize_graph.py`).
2. Ảnh chụp đồ thị tri thức: `knowledge_graph.png`.
3. Bảng so sánh kết quả 20 câu hỏi benchmark: `evaluation_results.md` (hoặc file `.csv`).
4. Báo cáo phân tích thời gian chạy và câu trả lời trong bảng so sánh.
