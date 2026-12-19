# rodoviasCV

Projeto de estudo e prática de visão computacional aplicado a rodovias, com detecção e anotação de objetos em imagens e vídeos.

## O que o projeto faz

- Analisa vídeos com OpenCV e modelos YOLO (`analyze_video_cv2.py`, `analyze_video_yolov5.py`, `analyze_video_yolov5_pt.py`).
- Usa pesos de modelo YOLOv5 (`yolov5n.pt`, `yolov5s.pt`) e integração com Roboflow (`analyze_video_roboflow.py`).
- Inclui scripts de apoio e teste (`main.py`, `teste.py`, `gerador.py`) e um vídeo de exemplo (`video.mp4`).

## Tecnologias

- Python
- OpenCV
- YOLOv5
- Roboflow

## Como executar

Instale as dependências listadas em `requirements.txt` e execute um dos scripts de análise, por exemplo:

```bash
pip install -r requirements.txt
python analyze_video_yolov5.py
```

## Estrutura

- `analyze_video_*.py` — scripts de análise de vídeo
- `main.py`, `teste.py`, `gerador.py` — scripts de apoio
- `requirements.txt` — dependências
- `yolov5n.pt`, `yolov5s.pt` — pesos dos modelos
- `video.mp4` — vídeo de exemplo
