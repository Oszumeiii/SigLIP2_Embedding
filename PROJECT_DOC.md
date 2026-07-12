# SIGLIP2 Video Embedding Project

## Mục tiêu

Dự án này xây dựng một pipeline production-ready để:

- đọc các frame video đã được cắt sẵn từ thư mục hoặc file zip,
- tạo embedding hình ảnh bằng SigLIP2,
- chạy object detection bằng Co-DETR,
- lưu metadata và embedding vào Milvus local,
- hỗ trợ tìm kiếm tương đồng theo hình ảnh ở mức cơ bản.

## Kiến trúc tổng quan

Pipeline được chia thành các module riêng biệt theo trách nhiệm:

- Loader: đọc frame từ thư mục hoặc archive zip.
- Embedding: tạo vector biểu diễn hình ảnh bằng SigLIP2.
- Detection: phát hiện object và trích xuất metadata.
- Database: kết nối và lưu dữ liệu vào Milvus.
- Services: phối hợp indexing và search.

## Cấu trúc thư mục

```text
SIGLIP2/
├── project/
│   ├── config.py
│   ├── main.py
│   ├── database/
│   │   └── MilvusManager.py
│   ├── detection/
│   │   └── ObjectDetector.py
│   ├── embedding/
│   │   └── SigLIPEngine.py
│   ├── loaders/
│   │   └── FrameLoader.py
│   ├── models/
│   │   ├── detection.py
│   │   └── frame.py
│   ├── services/
│   │   ├── IndexService.py
│   │   └── SearchService.py
│   └── utils/
├── requirements.txt
├── siglip2_video_embedding.py
├── video_pipeline.py
├── keyframes.zip
└── PROJECT_DOC.md
```

## Thành phần chính

### 1. FrameLoader

Đọc dữ liệu đầu vào từ:

- thư mục chứa ảnh frame, hoặc
- file zip chứa các ảnh.

### 2. SigLIPEngine

Sử dụng model:

- Google SigLIP2 base patch16 224

Nhiệm vụ:

- chuyển ảnh sang embedding vector,
- chuẩn hóa vector để dùng cho tìm kiếm tương đồng.

### 3. ObjectDetector

Sử dụng model:

- Microsoft Conditional DETR ResNet-50

Nhiệm vụ:

- phát hiện object trên mỗi frame,
- trích xuất nhãn, confidence, bounding box,
- tính màu trung bình của vùng phát hiện,
- tính tâm bounding box.

### 4. MilvusManager

Quản lý:

- kết nối tới Milvus local,
- tạo schema cho hai collection:
  - frame_embeddings
  - object_metadata

### 5. IndexService

Điều phối pipeline:

1. load frame,
2. tạo embedding,
3. phát hiện object,
4. ghi dữ liệu vào Milvus.

### 6. SearchService

Hiện tại hỗ trợ:

- tìm kiếm tương đồng theo ảnh đầu vào.

Text-based search đã được scaffold nhưng chưa được triển khai đầy đủ.

## Cấu hình mặc định

Các giá trị mặc định được định nghĩa trong [project/config.py](project/config.py):

- Milvus URI: ./milvus.db
- Collection frame: frame_embeddings
- Collection object: object_metadata
- SigLIP2 model: google/siglip2-base-patch16-224
- Co-DETR model: microsoft/conditional-detr-resnet-50
- Batch size: 16
- Object detection batch size: 8
- Threshold: 0.5
- Embedding dimension: 768

## Cách chạy

### 1. Tạo môi trường ảo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Chạy indexing pipeline

```bash
python -m project.main --source ./keyframes.zip --video-id demo
```

Trong đó:

- --source: đường dẫn tới thư mục frame hoặc file zip,
- --video-id: id của video để gắn metadata.

## Ví dụ đầu vào

Đầu vào có thể là:

- thư mục ảnh như:

```text
frames/
  frame_0001.jpg
  frame_0002.jpg
```

- hoặc file zip chứa nhiều ảnh.

## Lưu ý quan trọng

- Dự án hiện đang giả định rằng các frame đã được cắt sẵn từ video.
- Các mô hình Hugging Face sẽ được tải lần đầu và có thể tốn thời gian và băng thông.
- Vì các model là nặng, việc chạy trên CPU có thể chậm.
- Nếu cần tốc độ tốt hơn, nên chạy trên GPU.

## Mở rộng trong tương lai

Có thể mở rộng thêm:

- text-to-image search,
- OCR,
- ASR,
- face recognition,
- caption generation,
- metadata enrichment từ video/audio.

## Ghi chú

Dự án đã được refactor theo hướng module hóa để dễ bảo trì và mở rộng hơn so với phiên bản single-file ban đầu.
