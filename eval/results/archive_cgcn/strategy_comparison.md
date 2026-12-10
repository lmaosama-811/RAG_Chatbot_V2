# Báo Cáo Đối Chiếu Đa Chiến Lược Chunking (Evaluation Benchmark)

Thời gian tạo: 2026-10-07 12:21:42

## 1. Bảng Tổng Hợp Kết Quả (CV-Ready)

| Strategy | Hit@5 | Ctx Recall | MRR | Ctx Precision | Faithfulness | Ans Relevancy | Latency (s) | Tokens/Q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hierarchical** | 0.858 | 0.756 | 0.452 | 0.437 | 0.813 | 0.536 | 26.49s | 14678 |

## 2. Chi Tiết File Nguồn

- **Hierarchical**: `metrics_20261001_200304.json`

## 3. Ghi Chú Phân Tích Kỹ Thuật (Cho Phỏng Vấn / CV)
- **Hierarchical Chunking**: Cấu trúc heading giữ nguyên context pháp lý/điều khoản, cân bằng tốt nhất giữa latency và context precision.
- **Semantic Chunking**: Chia theo độ tương đồng ngữ nghĩa câu, thích hợp văn bản liền mạch nhưng có thể đứt gãy nếu tiêu đề dài.
- **Hybrid (Parent-Child) Chunking**: Embed child nhỏ để retrieval đạt Hit@5 cao, nhồi parent chunk lớn để LLM sinh câu trả lời với đầy đủ context, giảm hallucination.
