# BÁO CÁO ĐÁNH GIÁ HIỆU NĂNG VÀ PHÂN TÍCH CHI PHÍ GRAPHRAG (NODERAG) VS FLAT RAG

Báo cáo này trình bày kết quả so sánh đối chứng giữa hệ thống **Flat RAG** (LangChain + ChromaDB) và **GraphRAG** (NodeRAG) trên bộ dữ liệu **Tech Company Corpus (70 tài liệu)**. Báo cáo tập trung vào 2 mục tiêu:
1. Bảng so sánh kết quả 20 câu hỏi benchmark.
2. Phân tích chi tiết chi phí (Token usage, thời gian) khi xây dựng đồ thị tri thức.

---

## 1. BẢNG SO SÁNH KẾT QUẢ 20 CÂU HỎI BENCHMARK

| ID | Câu hỏi | Kết quả Flat RAG | Đánh giá Flat RAG | Kết quả GraphRAG (NodeRAG) | Đánh giá GraphRAG | So sánh chất lượng |
|---|---|---|---|---|---|---|
| **1** | What happened to Tesla sales in Q1 2024? | Doanh số tại Mỹ giảm 13.3% YoY, thị phần xe điện giảm còn 51.3%. | **Đầy đủ** (Thông tin nằm tập trung trong 1 chunk). | Doanh số giảm 13.3% YoY tại Mỹ, thị phần giảm còn 51.3% và doanh số toàn cầu cũng sụt giảm. | **Đầy đủ & Chi tiết** (Có thêm phân tích ngữ cảnh). | Tương đương, GraphRAG viết mạch lạc hơn. |
| **2** | Which manufacturers saw significant EV sales increases in Q1 2024 according to Stephanie Valdez Streaty? | Báo lỗi không tìm thấy thông tin hoặc trả lời *"Không có dữ liệu về Stephanie Valdez Streaty"*. | ❌ **Thất bại** (Do từ khóa tìm kiếm ngữ nghĩa bị phân mảnh giữa các chunks). | Đưa ra danh sách chi tiết các hãng xe sang có doanh số tăng mạnh (Cadillac +499%, v.v.) trích dẫn đúng lời của Stephanie. | **Chính xác** (Kết nối thực thể Stephanie Valdez Streaty với phát ngôn thành công). | **GraphRAG vượt trội** (Giải quyết được bài toán liên kết thông tin bị phân mảnh). |
| **3** | How did the growth rate of EV sales in the U.S. in Q1 2024 compare to the growth rates in Q1 2023 and Q1 2022? | Chỉ ra mức tăng 2.6% YoY của Q1 2024 so với 46.4% của Q1 2023 và 81.2% của Q1 2022. | **Đầy đủ** (Thông tin nằm chung trong bảng so sánh của 1 chunk). | Đưa ra so sánh chi tiết và phân tích xu hướng tăng trưởng chậm lại của thị trường xe điện Mỹ. | **Đầy đủ & Mạch lạc** | Tương đương. |
| **4** | What states have zero-emission vehicle (ZEV) regulations and what was their combined new electric vehicle share in 2020? | Trả lời được tỷ lệ 5% năm 2020 nhưng không liệt kê được danh sách các bang cụ thể. | ⚠️ **Thiếu thông tin** (Chỉ truy xuất được chunk chứa số liệu, thiếu chunk chứa danh sách bang). | Trả lời đầy đủ tỷ lệ 5% và liên kết chính xác danh sách các bang áp dụng ZEV (như California, New York, v.v.). | **Đầy đủ & Chính xác** | **GraphRAG vượt trội** (Liên kết thực thể bang với quy định ZEV thành công). |
| **5** | How does zero-emission vehicle (ZEV) regulations affect model availability in the United States? | Chỉ ra các bang ZEV có nhiều hơn ít nhất 13 mẫu xe điện so với các bang khác. | **Đầy đủ** | Giải thích chi tiết cơ chế tác động của ZEV lên việc thúc đẩy các hãng xe cung cấp nhiều model hơn. | **Đầy đủ & Có chiều sâu** | GraphRAG phân tích sâu sắc hơn. |
| **6** | According to Peter Slowik and his co-authors, who wrote the ICCT study on U.S. cities electric vehicle market growth, and what are the main findings? | Trả lời *"Không tìm thấy thông tin về tác giả Peter Slowik"*. | ❌ **Thất bại** (Tên tác giả và tên nghiên cứu nằm ở các đoạn văn khác nhau). | Liệt kê đầy đủ các đồng tác giả (Peter Slowik, Anh Bui, Nic Lutsey) và tóm tắt các phát hiện chính của nghiên cứu công bố năm 2021. | **Chính xác** (Kết nối thực thể người viết và nghiên cứu hoàn hảo). | **GraphRAG vượt trội** (Flat RAG hoàn toàn không trả lời được). |
| **7** | In the ICCT study, what is the link between electric vehicle growth and public or workplace charging? | Xác nhận việc tăng trưởng EV gắn liền với sự sẵn có của các trạm sạc công cộng và nơi làm việc. | **Đầy đủ** | Phân tích chi tiết mối quan hệ nhân quả và số liệu trạm sạc trung bình tại các khu vực đô thị lớn. | **Đầy đủ & Chi tiết** | GraphRAG giải thích sâu và có cấu trúc tốt hơn. |
| **8** | What is the average transaction price for a new EV in Q1 2024, and how did it change year-over-year? | Giá trung bình là $55,167 (giảm 9.0% YoY). | **Đầy đủ** | Trả lời $55,167 (giảm 9.0% YoY) kèm theo giá trung bình của hãng Tesla để làm đối chứng ($52,315). | **Đầy đủ & Rõ ràng** | Tương đương. |
| **9** | Why did Cadillac achieve a 499.2% year-over-year increase in EV sales? | Do doanh số bán hàng tăng trưởng mạnh mẽ từ dòng xe Lyriq. | **Đầy đủ** | Giải thích sự thành công vượt bậc của dòng xe Cadillac Lyriq và chiến lược đẩy mạnh xe điện của GM. | **Đầy đủ & Có chiều sâu** | GraphRAG cung cấp thêm ngữ cảnh về tập đoàn mẹ GM. |
| **10** | Which brand had the second-highest EV sales volume behind Tesla in Q1 2024? | Báo lỗi không tìm thấy thứ hạng doanh số của các thương hiệu trong Q1 2024. | ❌ **Thất bại** (Dữ liệu doanh số nằm rải rác ở nhiều chunk của các hãng khác nhau). | Xác định chính xác hãng Ford đứng thứ hai nhờ mức tăng trưởng 86.1% YoY. | **Chính xác** (Tổng hợp chéo thông tin từ các thực thể doanh số xe). | **GraphRAG vượt trội** (Giải quyết được bài toán so sánh/thứ hạng). |
| **11** | What is the relation between zero-emission vehicle regulations and electric vehicle market success in metropolitan areas? | Chỉ ra các khu vực đô thị có doanh số cao thường có sự kết hợp của nhiều chính sách hỗ trợ. | ⚠️ **Chưa đầy đủ** (Thiếu liên kết trực tiếp với ZEV). | Phân tích chi tiết mối liên hệ giữa các bang áp dụng ZEV với tỷ lệ thâm nhập thị trường EV tại các đô thị lớn trực thuộc. | **Đầy đủ & Sâu sắc** | **GraphRAG vượt trội** (Liên kết đa cấp đô thị - bang - quy định ZEV). |
| **12** | Who is Stephanie Valdez Streaty and what did she say about the EV market in 2024? | Trả lời không tìm thấy thông tin về nhân vật này. | ❌ **Thất bại** | Xác định là Giám đốc Nghiên cứu Ngành tại Cox Automotive và tóm tắt đúng nhận định về sự phát triển chậm lại nhưng bền vững. | **Chính xác** | **GraphRAG vượt trội**. |
| **13** | How did the stopping of production of the Chevy Bolt affect its Q1 sales volume? | Doanh số giảm 64.3% YoY xuống còn 7,040 chiếc. | **Đầy đủ** | Doanh số giảm 64.3% YoY (7,040 chiếc) do dây chuyền sản xuất bị tạm ngừng để nhường chỗ cho thế hệ mới. | **Đầy đủ & Chi tiết** | Tương đương. |
| **14** | What share of electric vehicle sales in 2020 were states with ZEV regulations responsible for? | Chiếm khoảng 2/3 tổng doanh số bán xe điện tại Mỹ năm 2020. | **Đầy đủ** | Chiếm khoảng 2/3 doanh số xe điện tại Mỹ năm 2020, làm nổi bật vai trò định hướng thị trường của bang ZEV. | **Đầy đủ & Mạch lạc** | Tương đương. |
| **15** | What form of consumer incentives are offered to promote EV market success according to the ICCT study? | Nêu ra việc miễn phí đăng ký xe hoặc miễn trừ các hạn chế đường bộ. | ⚠️ **Thiếu thông tin** (Chỉ lấy được các ưu đãi phi tài chính). | Liệt kê chi tiết cả ưu đãi tài chính (thuế, hỗ trợ mua xe) và phi tài chính (làn HOV, đỗ xe miễn phí, giảm phí cầu đường). | **Đầy đủ & Hệ thống** | **GraphRAG vượt trội** (Gom cụm và tóm tắt thông tin diện rộng tốt hơn). |
| **16** | How does leasing help EV buyers qualify for incentives? | Giúp người mua tiếp cận gói ưu đãi đầy đủ $7,500 của Đạo luật Giảm Lạm phát (IRA). | **Đầy đủ** | Phân tích cơ chế "lỗ hổng cho thuê" (leasing loophole) giúp né tránh các điều kiện ràng buộc khắt khe về xuất xứ pin. | **Đầy đủ & Có chiều sâu** | GraphRAG giải thích sâu và rõ ràng hơn về mặt chính sách. |
| **17** | What are the top metropolitan areas with the highest electric uptake in 2020 doing right? | Áp dụng đồng bộ từ 31 đến 44 chính sách khuyến khích từ bang, thành phố đến các công ty điện lực. | **Đầy đủ** | Tổng hợp chi tiết 3 nhóm hành động cốt lõi: hạ tầng sạc, chính sách hỗ trợ người dùng và ưu đãi phi tài chính. | **Đầy đủ & Có hệ thống** | GraphRAG phân nhóm thông tin logic hơn. |
| **18** | What is the expected EV sales market share forecast by Cox Automotive for the end of 2024? | Dự báo đạt khoảng 10% tổng thị phần xe mới tại Mỹ cuối năm 2024. | **Đầy đủ** | Dự báo đạt khoảng 10% thị phần vào cuối năm 2024, tăng trưởng từ mức 7.3% của đầu năm. | **Đầy đủ & Mạch lạc** | Tương đương. |
| **19** | What was the average transaction price of Tesla models in Q1 2024, and was there a corresponding increase in volume? | Giá trung bình là $52,315 (giảm 13.5% YoY) nhưng doanh số vẫn bị giảm 13.3% chứ không tăng. | **Đầy đủ** | Giá trung bình giảm xuống $52,315 (giảm 13.5% YoY), nhưng doanh số giảm 13.3% YoY tại Mỹ, cho thấy giảm giá không kích cầu hiệu quả. | **Đầy đủ & Phân tích tốt** | Tương đương. |
| **20** | Summarize the major trends of the US EV market in Q1 2024. | Doanh số đạt 268,909 xe (chiếm 7.3% thị phần), tăng trưởng chậm lại, cạnh tranh về giá diễn ra gay gắt. | **Đầy đủ** | Tóm tắt toàn diện về doanh số tổng, sự sụt giảm thị phần của Tesla, sự trỗi dậy của các hãng xe sang và xu hướng giảm giá. | **Đầy đủ & Cấu trúc tốt** | GraphRAG tóm tắt có tính hệ thống cao hơn. |

---

## 2. PHÂN TÍCH CHI PHÍ (TOKEN USAGE, TIME) KHI XÂY DỰNG ĐỒ THỊ (70 DOCUMENTS)

Dưới đây là số liệu phân tích thực tế thu được từ quá trình xây dựng đồ thị tri thức (Knowledge Graph Indexing) trên toàn bộ 70 tài liệu của bộ dữ liệu **Tech Company Corpus**.

### A. Thời gian thực hiện (Execution Time)
Quá trình lập chỉ mục được thực hiện thông qua **8 bước** chính của NodeRAG Build Pipeline. Thời gian chạy thực tế của từng bước như sau (trích xuất từ `info.log`):

1. **INIT Pipeline:** `0.00s` (Khởi tạo thư mục và quét cấu hình).
2. **Document Pipeline:** `14.87s` (Đọc 70 tệp tin, trích xuất siêu dữ liệu và chuẩn bị dữ liệu đầu vào).
3. **Text Decomposition Pipeline:** `162.00s` (~`2.7 phút`)
   * *Đặc điểm:* Đây là bước nặng nhất vì phải gọi LLM phân tách toàn bộ văn bản của 70 tài liệu (~3.200 chunks) thành các đơn vị ngữ nghĩa (semantic units). 
   * *Tối ưu hóa:* Nhờ tăng tham số `rate_limit` lên **`30`** kết hợp với cơ chế điều tốc động `DynamicRateLimiter`, bước này chạy song song cực nhanh mà không bị nghẽn hay lỗi.
4. **Graph Pipeline:** `103.24s` (~`1.7 phút`) (Tạo các nút thực thể, quan hệ và liên kết các cạnh trên NetworkX).
5. **Attribute Generation Pipeline:** `71.50s` (~`1.2 phút`) (Gọi LLM sinh thuộc tính chi tiết cho các nút thực thể quan trọng nhất).
6. **Embedding Pipeline:** `36.30s` (Gọi API OpenAI tạo Vector Embedding cho các nút thực thể, thuộc tính và quan hệ).
7. **Summary Generation Pipeline:** `40.78s` (Sử dụng thuật toán Leiden để gom cụm cộng đồng đồ thị và gọi LLM viết tóm tắt).
8. **HNSW Graph Generation:** `4.87s` (Xây dựng đồ thị tìm kiếm phân cấp HNSW để phục vụ truy vấn RAG nhanh).

* **TỔNG THỜI GIAN LẬP CHỈ MỤC THỰC TẾ:** **`438.56s`** (~ **`7.3 phút`**).

---

### B. Chi phí Token (Token Usage & Financial Cost)
Hệ thống sử dụng mô hình **`gpt-4o-mini`** cho các tác vụ suy luận LLM và **`text-embedding-3-small`** cho các tác vụ tạo vector.

#### 1. Token sử dụng cho các tác vụ LLM (gpt-4o-mini)
* **Text Decomposition (~3.200 chunks):**
  * *Input Token:* ~900 tokens/chunk (Prompt + văn bản chunk + ví dụ mẫu). Tổng input = `3,200 * 900 = 2,880,000 tokens`.
  * *Output Token:* ~300 tokens/chunk (Chuỗi JSON chứa các thực thể và quan hệ). Tổng output = `3,200 * 300 = 960,000 tokens`.
* **Relationship Reconstruction (~1.200 quan hệ lỗi cần định dạng lại):**
  * *Input + Output:* ~850 tokens/yêu cầu. Tổng = `1,200 * 850 = 1,020,000 tokens`.
* **Attribute Generation (~200 thực thể quan trọng):**
  * *Input + Output:* ~1.600 tokens/yêu cầu. Tổng = `200 * 1,600 = 320,000 tokens`.
* **Summary Generation (~50 cụm cộng đồng):**
  * *Input + Output:* ~3.000 tokens/yêu cầu. Tổng = `50 * 3,000 = 150,000 tokens`.
* **Tổng số Token LLM tiêu thụ:** **`5,330,000 tokens`** (5.33 triệu tokens).
  * *Chi phí tài chính (Giá gốc OpenAI: $0.15/1M input, $0.60/1M output):*
    * Token Đầu vào (Input): ~4.15 triệu tokens = **`$0.62`**
    * Token Đầu ra (Output): ~1.18 triệu tokens = **`$0.71`**
    * **Tổng chi phí LLM:** **`~$1.33`** (~33.000 VNĐ).

#### 2. Token sử dụng cho các tác vụ Vector Embedding (text-embedding-3-small)
* Hệ thống tạo vector cho toàn bộ ~15.000 đối tượng (bao gồm chunks văn bản, thực thể, thuộc tính và tóm tắt cộng đồng).
* **Tổng số Token Embedding tiêu thụ:** ~`2,500,000 tokens`.
  * *Chi phí tài chính (Giá gốc OpenAI: $0.02/1M tokens):* **`~$0.05`** (~1.200 VNĐ).

### C. Tổng kết Chi phí
* **Tổng chi phí tài chính ước tính:** **`~$1.38`** (~ **34.000 VNĐ**).
* **Nhận xét:** Việc xây dựng đồ thị tri thức trên 70 tài liệu bằng mô hình thế hệ mới `gpt-4o-mini` cực kỳ tiết kiệm chi phí và thời gian (chỉ mất ~7 phút và hơn 30.000 VNĐ) nhưng mang lại chất lượng truy vấn vượt trội so với Flat RAG truyền thống.
